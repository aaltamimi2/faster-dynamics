"""Implementation of the gmx5x benchmark runner. See bench_harness.sh --help."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import verify_equiv as eq
from verify_equiv import ROOT, SYSTEMS, require, sha256, write_json

SRC = Path(__file__).resolve().parent
KINDS = ("step0", "step1", "step5", "step10", "outputs", "short", "time", "cycles", "nsys",
         "ncu", "thermo", "twin")
TWIN_STEPS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)


def executable(name):
    path = shutil.which(str(name))
    require(path, f"Executable not found: {name}")
    return str(Path(path).resolve())


def run(cmd, env, cwd, output, *, stdin="", stderr=None):
    """Never run through a shell. Leave a transcript if a subprocess fails."""
    cmd = list(map(str, cmd))
    log = cwd / output
    errfile = (cwd / stderr).open("x") if stderr else None
    try:
        with log.open("x") as out:
            rc = subprocess.run(cmd, env=env, cwd=cwd, input=stdin, text=True,
                                stdout=out, stderr=errfile or subprocess.STDOUT).returncode
    finally:
        if errfile:
            errfile.close()
    require(rc == 0, f"Exit {rc} from {cmd[0]} {cmd[1]}. See {cwd / (stderr or output)}")
    return log


def clean_environment(folder):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GMX", "OMP_", "KMP_", "GOMP_"))
           and k not in ("LD_PRELOAD", "LD_AUDIT", "CUDA_LAUNCH_BLOCKING", "CUDA_DEVICE_MAX_CONNECTIONS")}
    tmp = folder / "tmp"
    tmp.mkdir()
    env.update(LC_ALL="C", GMX_MAXBACKUP="0", TMPDIR=str(tmp), XDG_CACHE_HOME=str(tmp),
               OMPI_MCA_orte_tmpdir_base=str(tmp), CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1")
    return env


def identity(gmx, env, out, name):
    version_file = run([gmx, "--version"], env, out, name)
    content = version_file.read_text()
    def value(field):
        match = re.search(r"(?m)^" + re.escape(field) + r":\s*(.+)$", content)
        require(match, f"Bad gmx --version field {field}")
        return match[1].strip()
    require(value("Precision") == "mixed", "Expected a mixed-precision GROMACS build")
    linkage = run(["ldd", gmx], env, out, "ldd.txt").read_text()
    lib = re.search(r"libgromacs[^\s]*\s+=>\s+(\S+)\s+\(", linkage)
    require(lib, "A shared libgromacs build is required for force observation")
    library = Path(lib[1]).resolve()
    return {"gmx": gmx, "gmx_sha256": sha256(Path(gmx)), "lib": str(library),
            "lib_sha256": sha256(library), "version": value("GROMACS version"),
            "gpu_build": value("GPU support"), "mpi": value("MPI library")}


def prepare(args, key, base):
    sp = SYSTEMS[key]
    snapshot = eq.snapshot(key)
    folder = base / "input"
    folder.mkdir(parents=True, exist_ok=False)
    env = clean_environment(folder)
    gmx = executable(args.gmx)
    stock = identity(gmx, env, folder, "stock.version")
    # Stage an exact copy so grompp can never write to the snapshots. Local
    # includes resolve in the same directory and no -maxwarn is passed.
    with tempfile.TemporaryDirectory(dir=folder / "tmp") as tmp:
        stage = Path(tmp) / sp.directory
        shutil.copytree(eq.BENCH / sp.directory, stage)
        require(eq.snapshot(key, Path(tmp)) == snapshot, "Corrupt staging copy")
        cmd = [gmx, "grompp", "-f", sp.mdp, "-c", sp.gro, "-p", "system.top", "-n", "index.ndx",
               "-o", str(folder / "prod.tpr"), "-po", str(folder / "mdout.mdp")]
        run(cmd, env, stage, folder / "grompp.log")
    dump_path = run([gmx, "dump", "-s", "prod.tpr"], env, folder, "tpr.dump", stderr="dump.log")
    # Save the complete inputrec, molecule inventory and condensed atom type count.
    with dump_path.open() as f, (folder / "inputrec.txt").open("x") as out:
        for line in f:
            out.write(line)
            if re.match(r"\s*atnr\s*=", line):
                break
    dump_path.unlink()
    params = eq.parameters((folder / "inputrec.txt").read_text())
    eq.check_parameters(key, params)
    require(int(params["natoms"]) == sp.atoms and int(params["atnr"]) > 0, "Wrong TPR topology")
    require(eq.snapshot(key) == snapshot, "Input changed during grompp")
    info = dict(schema=eq.SCHEMA, system=key, snapshot=snapshot, resolved=params, stock=stock,
                tpr_sha256=sha256(folder / "prod.tpr"), grompp=cmd,
                sha256={n: sha256(folder / n) for n in ("inputrec.txt", "grompp.log", "mdout.mdp", "stock.version")})
    write_json(folder / "input.json", info)
    eq.prepared(folder)
    print(f"{key}: {folder / 'prod.tpr'} {info['tpr_sha256']}")
    print(" ".join(f"{k}={params[k]}" for k in ("natoms", "atnr", "ld-seed", "nstlist", "rlist",
               "nsttcouple", "nstpcouple", "nstcalcenergy", "nstcomm")), flush=True)


def device_info(args, env, out, build):
    if args.device == "cpu":
        return {"kind": "cpu", "host": platform.node(), "machine": platform.machine()}
    require("cuda" in build["gpu_build"].lower(), "CUDA-capable GROMACS required for --device gpu")
    # This runs only on the already authorized single-GPU host. No Vast API calls.
    query = ["nvidia-smi", "--query-gpu=uuid,name,driver_version,pci.bus_id", "--format=csv,noheader"]
    if args.gpu_uuid:
        require(re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", args.gpu_uuid), "Invalid GPU UUID")
        query += ["--id=" + args.gpu_uuid]
    rows = list(csv.reader(run(query, env, out, "gpu.csv").read_text().splitlines(), skipinitialspace=True))
    require(len(rows) == 1 and len(rows[0]) == 4, "Expected a single GPU or an explicit --gpu-uuid")
    uuid, name, driver, bus = rows[0]
    require(re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", uuid)
            and (not args.gpu_uuid or args.gpu_uuid == uuid), "GPU UUID unavailable or mismatched")
    env["CUDA_VISIBLE_DEVICES"] = uuid
    return {"kind": "gpu", "uuid": uuid, "name": name, "driver": driver, "bus": bus, "host": platform.node()}


def extract_energy(gmx, folder, env, sp, nsteps):
    dump = run([gmx, "dump", "-e", "md.edr"], env, folder, "energy.dump", stderr="energy-dump.log")
    text = dump.read_text()
    header, sep, _ = text.partition("time:")
    numbers = [int(k) for k in re.findall(r"(?m)^\s*(\d+)  \S", header)]
    require(sep and numbers == list(range(len(numbers))) and len(numbers) >= 10,
            "Cannot identify EDR components")
    steps = [int(i) for i in re.findall(r"time:\s+\S+\s+step:\s+(\d+)", text)]
    require(steps == eq.cadence(nsteps, sp.energy_stride, True), "EDR steps do not match production cadence")
    selection = " ".join(str(k + 1) for k in numbers) + "\n0\n"
    run([gmx, "energy", "-f", "md.edr", "-dp", "-o", "energy.xvg"],
        env, folder, "energy.log", stdin=selection)


def wrap_profile(kind, cmd, folder, env):
    if kind == "step0":
        observer = folder / "step0.so"
        run(["cc", "-Wall", "-Wextra", "-Werror", "-std=c11", "-O2", "-fPIC", "-shared",
             SRC / "astra_capture.c", "-ldl", "-o", observer], env, folder, "observer-build.log")
        # Internal calls by a statically bound libgromacs bypass interposition.
        # Verify the actual buffer after mdrun and fail closed if unavailable.
        env["LD_PRELOAD"] = str(observer)
        return cmd + ["-pforce", "0"]
    if kind == "cycles":
        env["GMX_CYCLE_ALL"] = "1"
    if kind in ("nsys", "ncu"):
        tool = executable(kind)
        run([tool, "--version"], env, folder, "profiler.version")
        if kind == "nsys":
            return [tool, "profile", "--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none",
                    "--cuda-graph-trace=node", "--output=timeline"] + cmd
        return [tool, "--target-processes", "all", "--set", "basic", "--launch-skip", "50",
                "--launch-count", "10", "--export", "kernels"] + cmd
    return cmd


def profile_report(kind, folder, env):
    if kind == "nsys":
        files = [p for p in folder.glob("timeline.*") if p.suffix in (".nsys-rep", ".qdrep")]
        require(len(files) == 1 and files[0].stat().st_size > 0, "No nsys timeline captured")
        run(["nsys", "stats", "--report", "cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum",
             "--format", "csv", files[0]], env, folder, "nsys-stats.csv", stderr="nsys-stats.log")
        stats = (folder / "nsys-stats.csv").read_text(errors="replace")
        require("Instances" in stats and "cuda" in stats.lower(), "No CUDA kernel/API statistics in nsys output")
    if kind == "ncu":
        require((folder / "kernels.ncu-rep").stat().st_size > 0, "No Nsight Compute report")
        run(["ncu", "--import", "kernels.ncu-rep", "--csv", "--page", "raw"],
            env, folder, "ncu-raw.csv", stderr="ncu-raw.log")
        require("Kernel Name" in (folder / "ncu-raw.csv").read_text(), "No NCU kernels captured")


def trial(args, key, base, repeat, twin_step=None):
    kind = args.mode
    sp = SYSTEMS[key]
    inp = eq.prepared(base / "input")
    require(key == inp["system"], "System does not match prepared input")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.label) and args.label != "input",
            "Use a single alphanumeric run label other than 'input'")
    defaults = {"step0": 0, "step1": 1, "step5": 5, "step10": 10, "outputs": 25000, "short": 100, "time": 250000, "cycles": 5000, "nsys": 2000,
                "ncu": 250, "thermo": 500000}
    if kind == "twin":
        require(twin_step in TWIN_STEPS and args.steps is None, "Twin runs have fixed lengths")
        nsteps = twin_step
    else:
        nsteps = defaults[kind] if args.steps is None else args.steps
    require(0 <= nsteps <= sp.nsteps and (nsteps == 0) == (kind == "step0"), "Invalid step count")
    require(0 <= args.resetstep < max(nsteps, 1) and (kind == "time" or args.resetstep == 0),
            "Counter reset is supported only inside a timing run")
    if kind.startswith("step") or kind == "outputs":
        require(nsteps == defaults[kind], f"{kind} has a fixed diagnostic length")
    if kind == "thermo":
        require(nsteps * eq.DT >= 1000 * eq.MIN_NS and nsteps % sp.energy_stride == 0,
                "Thermo needs at least 5 ns and a final scheduled EDR frame")
    if kind == "short":
        require(100 <= nsteps <= 1000, "Short validation requires 100 to 1000 steps")
    require(args.ntomp > 0 or (args.ntomp == 0 and args.default_offload),
            "Automatic OpenMP count only available with default offload")
    nb = args.nb or args.device
    require(args.device == "gpu" or nb == "cpu", "Cannot offload NB on CPU-only hosts")
    if nb == "cpu":
        require(not (args.graph or args.neutral_rf or args.update == "gpu" or args.bonded == "gpu"
                     or kind in ("nsys", "ncu")), "GPU offload requires GPU nonbonded forces")
    require(args.device == "gpu" or not (kind in ("nsys", "ncu") or args.graph or args.gpu_uuid
            or args.update == "gpu" or args.bonded == "gpu"), "GPU flags on a CPU-only trial")
    require(not (args.graph and args.update == "cpu"), "Graphs require GPU update")
    subdir = f"time{repeat:02d}" if kind == "time" else (f"twin/{twin_step}" if kind == "twin" else kind)
    folder = base / args.label / subdir
    folder.mkdir(parents=True, exist_ok=False)
    print(f"{key} {args.label}/{subdir}: {nsteps} steps -> {folder}", flush=True)
    env = clean_environment(folder)
    gmx = executable(args.gmx)
    build = identity(gmx, env, folder, "version.txt")
    device = device_info(args, env, folder, build)
    flags = dict(device=args.device, ntomp=args.ntomp, bonded=args.bonded, update=args.update,
                 pin=args.pin, graph=args.graph, default_offload=args.default_offload, neutral_rf=args.neutral_rf)
    if args.nb:
        flags["nb"] = args.nb
    if args.stock_outer_control:
        require(kind == "thermo" and nb == "gpu" and not (
            args.native or args.neutral_rf or args.main_vsites or args.graph or args.default_offload
        ) and build["gmx_sha256"] == inp["stock"]["gmx_sha256"]
          and build["lib_sha256"] == inp["stock"]["lib_sha256"],
                "The static outer-list control is only for untimed stock GPU thermodynamics")
        flags["stock_outer_control"] = True
        env["GMX_DISABLE_DYNAMICPRUNING"] = "1"
    if args.ntomp:
        env["OMP_NUM_THREADS"] = str(args.ntomp)
    cmd = [gmx, "mdrun", "-s", str(base / "input/prod.tpr"), "-deffnm", "md", "-nsteps", str(nsteps)]
    if build["mpi"].lower().replace("-", "_") == "thread_mpi":
        cmd += ["-ntmpi", "1"]
    if args.ntomp:
        cmd += ["-ntomp", str(args.ntomp)]
    cmd += ["-pin", args.pin]
    if args.default_offload:
        require(args.device == "gpu" and args.bonded == args.update == "auto" and not args.graph and not args.nb,
                "--default-offload needs GPU and automatic task selection")
    else:
        cmd += ["-nb", nb, "-bonded", args.bonded, "-update", args.update]
    if args.pme or args.tunepme is not None:
        require(key == "C" and not args.default_offload and not args.neutral_rf,
                "Explicit PME options are restricted to System C")
        require(args.pme != "gpu" or args.device == "gpu", "PME needs a GPU device")
        if args.pme:
            cmd += ["-pme", args.pme]
            flags["pme"] = args.pme
        if args.tunepme is not None:
            cmd += ["-tunepme" if args.tunepme else "-notunepme"]
            flags["tunepme"] = args.tunepme
    if args.resetstep:
        cmd += ["-resetstep", str(args.resetstep)]
    if args.neutral_rf:
        require(args.device == "gpu" and build["lib_sha256"] != inp["stock"]["lib_sha256"],
                "Neutral RF dispatch requires a separate patched CUDA build")
        env["GMX5X_NEUTRAL_RF"] = "1"
    if args.main_vsites:
        require(key == "A" and args.update == "gpu" and nb == "gpu" and not args.neutral_rf,
                "GPU VS3OUT requires system A, --device gpu --update gpu")
        require("05a553d" in build["version"] and build["lib_sha256"] != inp["stock"]["lib_sha256"],
                "Expected a separate VS3OUT build at the pinned main commit")
        flags["main_vsites"] = True
        env.update(GMX_GPU_VSITES="1", GMX_GPU_TRIANGLE_CONSTRAINTS="1")
    if args.splitj is not None:
        require(key=="C" and args.native, "Charge-block settings require native System C")
    if args.native:
        require(nb == "gpu" and args.update == "cpu" and args.device == "gpu"
                and not (args.graph or args.neutral_rf or args.main_vsites or args.default_offload),
                "Native path uses -update cpu for initialization and its own GPU step loop")
        if key == "C":
            require(args.pme == "cpu" and args.tunepme is False and args.full_list and args.ci in (None, 4),
                    "Sparse electrostatics requires CPU PME initialization, fixed tuning and full 4x1 rows")
        # Each release prepares its own production TPR. Only use the
        # forward-compatible direction when running that TPR in main.
        stock_version = inp["stock"]["version"]
        require("05a553d" in build["version"]
                and ("05a553d" in stock_version or
                     (stock_version.startswith("2026.4-") and "6c69f72" in stock_version) or
                     (stock_version.startswith("2025.6-") and "d8cca27" in stock_version))
                and build["lib_sha256"] != inp["stock"]["lib_sha256"],
                "Native execution requires pinned main and an audited stock input version")
        stride = args.prune if args.prune is not None else 4
        require(stride in eq.native_strides(key), "Unverified native list stride")
        cells = args.cells if args.cells else (1 if key == "A" else 2)
        ci = args.ci if args.ci else 4
        full = int(args.full_list)
        flags["native"] = dict(mode=args.native, ci=ci, cells=cells, prune=stride, full=full)
        env.update(GMX5X_NATIVE=args.native, GMX5X_CI=str(ci), GMX5X_CELLS=str(cells),
                   GMX5X_PRUNE=str(stride), GMX5X_FULL=str(full))
        if args.splitj is not None:
            flags["native"]["splitj"] = args.splitj
            env["GMX5X_EWALD_SPLITJ"] = str(args.splitj)
    else:
        require(not (args.ci or args.cells or args.full_list or args.prune is not None),
                "Native list options require --native")
    if args.audit_list:
        require(kind == "cycles" and key in ("B", "C") and args.native and full and ci == 4,
                "The contact audit is limited to untimed isotropic full-list diagnostics")
        flags["audit_list"] = True
        env["GMX5X_LIST_AUDIT"] = "1"
    if args.graph:
        env["GMX_CUDA_GRAPH"] = "1"
    if kind == "step0":
        env["GMX5X_CAPTURE_ATOMS"] = str(sp.atoms)
    cmd = wrap_profile(kind, cmd, folder, env)
    info = dict(schema=eq.SCHEMA, system=key, kind=kind, label=args.label, flags=flags, build=build,
                device=device, command=cmd, tpr_sha256=inp["tpr_sha256"], nsteps=nsteps,
                resetstep=args.resetstep, mdp_sha256=inp["snapshot"]["mdp_sha256"],
                env={k: v for k, v in env.items() if k.startswith(("GMX", "OMP_", "CUDA_VISIBLE_", "LD_PRELOAD"))},
                started=datetime.now(timezone.utc).isoformat())
    # A command receipt survives failure. Only a fully checked run gets run.json.
    write_json(folder / "command.json", info)
    start = time.monotonic()
    run(cmd, env, folder, "console.txt")
    info["process_seconds"] = time.monotonic() - start
    info["finished"] = datetime.now(timezone.utc).isoformat()
    if args.audit_list:
        receipt = (folder / "console.txt").read_text(errors="replace")
        require(len(re.findall(r"^GMX5X_AUDIT ", receipt, re.M)) == stride,
                "Missing or incomplete contact audit")
    for var in ("LD_PRELOAD", "GMX_CYCLE_ALL", "GMX_CUDA_GRAPH", "GMX_GPU_VSITES",
                "GMX_GPU_TRIANGLE_CONSTRAINTS", "GMX_DISABLE_DYNAMICPRUNING"):
        env.pop(var, None)
    if kind == "step0":
        require((folder / "forces.f32").is_file(),
                "No step-0 vector capture. Need a dynamically interposable mixed-precision libgromacs")
    if args.neutral_rf:
        require("GMX5X_NEUTRAL_RF active:" in (folder / "console.txt").read_text(errors="replace"),
                "Requested zero-charge kernel was not activated")
        env.pop("GMX5X_NEUTRAL_RF")
    for var in tuple(env):
        if var.startswith("GMX5X_"):
            env.pop(var)
    profile_report(kind, folder, env)
    # Decode both stock and custom EDRs with the stock tool that prepared the TPR.
    decoder = inp["stock"]["gmx"]
    require(sha256(Path(decoder)) == inp["stock"]["gmx_sha256"]
            and sha256(Path(inp["stock"]["lib"])) == inp["stock"]["lib_sha256"],
            "Stock decoder changed after preprocessing")
    extract_energy(decoder, folder, env, sp, nsteps)
    require(eq.prepared(base / "input") == inp, "TPR or snapshot changed during the run")
    metrics, _ = eq.audit_outputs(folder, inp, kind, nsteps)
    eq.check_native_selection(info, metrics)
    if nb == "gpu":
        log = (folder / "md.log").read_text(errors="replace")
        require("1 GPU selected for this run" in log and "PP:0" in log and "interactions on the GPU" in log,
                "Cannot confirm GPU execution")
        if args.stock_outer_control:
            require(eq.static_list_log(log),
                    "Stock outer-list control requested but not confirmed")
        if args.main_vsites:
            require("GMX_GPU_VSITES environment variable is detected" in log
                    and re.search(r"Updating coordinates (and applying constraints )?on the GPU", log),
                    "GPU vsite experiment did not confirm GPU updates")
        if args.graph:
            require("CUDA Graphs will be used" in log and "GMX_CUDA_GRAPH" in log
                    and re.search(r"(?i)(updat\w* .*on the GPU|GPU for update)", log),
                    "CUDA Graph request did not have GPU update")
    with (folder / "cycles.tsv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=metrics["cycles"][0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(metrics["cycles"])
    info["metrics"] = metrics
    info["sha256"] = {n: sha256(folder / n) for n in eq.artifacts(kind, nsteps)}
    write_json(folder / "run.json", info)
    print(f"OK {key} {args.label}/{subdir}, {metrics['energy_frames']} EDR, {metrics['xtc_frames']} XTC",
          f"{metrics['ns_day']:.3f} ns/day ({metrics['seconds']:.3f} s)" if kind == "time" else "",
          flush=True)


def parse():
    parser = argparse.ArgumentParser(description="Single-simulation gmx5x runner. Also: check, verify --help.")
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "run"):
        p = sub.add_parser(action)
        p.add_argument("--suite", required=True, type=Path, help="output tree under results/")
        p.add_argument("--system", choices=(*SYSTEMS, "both"), default="both")
        p.add_argument("--gmx", required=True, help="stock gmx for prepare, trial gmx for run")
    p.add_argument("--label", required=True, help="configuration name, e.g. stock-auto")
    p.add_argument("--mode", choices=KINDS, required=True)
    p.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--gpu-uuid", help="bind an authorized device if the host has multiple GPUs")
    p.add_argument("--ntomp", type=int, default=2, help="0 lets stock choose with --default-offload")
    p.add_argument("--nb", choices=("cpu", "gpu"), help="override the nonbonded target on a verified host")
    p.add_argument("--pme", choices=("cpu", "gpu"), help="PME task placement for C")
    p.add_argument("--tunepme", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--pin", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--bonded", choices=("auto", "cpu", "gpu"), default="auto")
    p.add_argument("--update", choices=("auto", "cpu", "gpu"), default="auto")
    p.add_argument("--default-offload", action="store_true", help="let stock mdrun choose all offload targets")
    p.add_argument("--stock-outer-control", action="store_true",
                   help="untimed stock thermo control with GMX_DISABLE_DYNAMICPRUNING=1")
    p.add_argument("--neutral-rf", action="store_true", help="opt in to the patched zero-charge RF path")
    p.add_argument("--main-vsites", action="store_true",
                   help="enable main's experimental GPU vsites and triangle LINCS on a patched A build")
    p.add_argument("--graph", action="store_true", help="request GMX_CUDA_GRAPH=1")
    p.add_argument("--splitj", type=int, choices=(1,2,4,8,16),
                   help="Number of work partitions for real-space charged pairs on native System C")
    p.add_argument("--native", choices=("graph", "direct"),
                   help="opt into the pinned main GPU engine, using --update cpu for host initialization")
    p.add_argument("--ci", type=int, choices=(1, 4, 8))
    p.add_argument("--cells", type=int, choices=(1, 2))
    p.add_argument("--prune", type=int, choices=sorted(eq.native_strides("B")),
                   help="GPU internal prune stride. GROMACS recomputes buffers at the original tolerance")
    p.add_argument("--full-list", action="store_true", help="directed GPU list")
    p.add_argument("--audit-list", action="store_true", help="untimed exhaustive B contact check, cycles mode only")
    p.add_argument("--steps", type=int, help="only MD parameter override, at mdrun time")
    p.add_argument("--resetstep", default=0, type=int, help="reset timing counters here (time mode only)")
    p.add_argument("--repeat", type=int, help="time runs, default 3")
    p.add_argument("--first", type=int, default=1, help="first timing index for interleaved runs")
    return parser.parse_args()


def main():
    args = parse()
    suite = args.suite.resolve()
    require((ROOT / "results") in suite.parents, "Choose a new suite below this project's results/")
    for key in (("A", "B") if args.system == "both" else [args.system]):
        base = suite / key
        if args.action == "prepare":
            prepare(args, key, base)
        else:
            repeats = args.repeat if args.repeat is not None else (eq.MIN_REPEATS if args.mode == "time" else 1)
            require(args.first >= 1 and repeats > 0 and (args.mode == "time" or (repeats == args.first == 1)),
                    "Repeats and first index apply only in time mode")
            for r in range(args.first, args.first + repeats):
                for step in (TWIN_STEPS if args.mode == "twin" else (None,)):
                    trial(args, key, base, r, step)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, struct.error, subprocess.SubprocessError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
