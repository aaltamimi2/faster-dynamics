#!/usr/bin/env python3
"""AA-V2 wrapper and binary restart regression. CPU unless --live is explicit.

Supply --engine /path/to/executable, --docker-bin /path/to/ELF, or
--sif /path/to/release.sif. The live Docker test runs on one locked card.
The default paths select VERA's pinned 21k fixtures and the NPT DDAO arm.
An --inputs directory from aa_v2_site_check.py --pack is also supported.
Use VERA's aa_v2_site_check.py for the release gate. This script checks
checkpoint integrity, prefix rollback and idempotence only.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
WRAPPER = ROOT / "container/gmx5x_aa_hpc_run.sh"
INPUTS = ROOT / ".work/aa_inputs"
STARTS = ROOT / ".work/vera/aa_v2/parity/inputs"
GPU_LOCK = Path("/tmp/gmx5x_local_rtx4080.lock")


def need(ok, text):
    if not ok:
        raise RuntimeError(text)


def sha(file):
    h = hashlib.sha256()
    with Path(file).open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def engine_env(text):
    variables = {}
    for assignment in text.split(";"):
        if not assignment:
            continue
        key, eq, value = assignment.partition("=")
        if (not eq or not re.fullmatch(r"GMX5X_AA_[A-Z0-9_]+|CUDA_DISABLE_PTX_JIT", key)
                or key == "GMX5X_AA_BIN" or key in variables or not re.fullmatch(r"[a-zA-Z0-9_.+-]+", value)):
            raise argparse.ArgumentTypeError(f"invalid or repeated engine setting {key}")
        variables[key] = value
    return variables


def wrapper_test():
    """Use an isolated process to check PID, quoting, guards and TERM forwarding."""
    with tempfile.TemporaryDirectory(prefix="aa-wrapper-") as d:
        fake = Path(d) / "fake binary"
        fake.write_text("""#!/usr/bin/env python3
import json,os,signal,sys
args=sys.argv[1:]
signal.signal(signal.SIGTERM,lambda a,b:sys.exit(99))
print(json.dumps([os.getpid(),args]),flush=True)
if "wait" in args:signal.pause()
""")
        fake.chmod(0o700)
        env = {**os.environ, "GMX5X_AA_BIN": str(fake)}
        for args, auto in [(["mdrun", "--mdp", "a b.mdp", "--out-dir", "a* b"], True),
                           (["--mode", "bench"], False), (["--mode", "g0"], False),
                           (["--mode", "g2-npt", "--same-sm"], True),
                           (["--mode", "md", "--resume", "x"], False),
                           (["--mode", "md", "--auto-resume"], True)]:
            result = subprocess.check_output([WRAPPER, *args], env=env, text=True)
            _, forwarded = json.loads(result)
            expected = args[int(args[0] == "mdrun"):]
            need(forwarded[:len(expected)] == expected, "wrapper changed original arguments")
            need(forwarded.count("--same-sm") == 1 and forwarded.count("--auto-resume") == int(auto), "wrapper guards")
        p = subprocess.Popen([WRAPPER, "--mode", "md", "--dir", "wait"], env=env, stdout=subprocess.PIPE, text=True)
        try:
            identity, _ = json.loads(p.stdout.readline())
            need(p.pid == identity, "wrapper must exec the actual engine")
            p.send_signal(signal.SIGTERM)
            need(p.wait(timeout=5) == 99, "wrapper did not forward SIGTERM and exit code")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()


def checkpoint(path):
    data = path.read_bytes()
    need(data[:8] == b"AAV2CPT\0" and hashlib.sha256(data[:-32]).digest() == data[-32:], "CPT file digest")
    version, endian, hsize, csize, sm, sol, water, done, step, target = struct.unpack_from("<4I4i2q", data, 8)
    extra = 32 if version == 2 else 0
    need(version in (1, 2) and endian == 0x01020304 and hsize + csize + (sol + 3*water)*24 + extra + 32 == len(data),
         "CPT header")
    need(hsize == 336 and sol >= 0 and water > 0 and sm > 0 and 0 <= step <= target and done in (0, 1)
         and (not done or step == target), "invalid checkpoint state")
    if version == 2:
        need(done == 1, "interrupted checkpoint with final summary")
    if done:
        summary = path.with_name("run_summary.json")
        need(not summary.is_symlink() and summary.is_file() and summary.stat().st_size > 0, "missing summary")
        if version == 2:
            need(sha(summary) == data[-64:-32].hex(), "completed run summary checksum mismatch")
        else:
            legacy = json.loads(summary.read_bytes())
            need(legacy["GMX5X_AA_TRACK"] == "A" and legacy["status"] == "OK" and legacy["checkpoint"] is True and
                 legacy["sm"] == sm and legacy["nsteps"] == step and legacy["overflow_flags"] == 0 and
                 legacy["constraint_warnings"] == 0, "legacy summary mismatch")
    # Five {uint64 bytes, uint8 sha256[32]} records end the common header.
    for idx, name in enumerate(("energies.csv", "traj.trr", "solute.trr", "solute.xtc", "traj.xtc")):
        size, digest = struct.unpack_from("<Q32s", data, hsize - 40*(5-idx))
        file = path.with_name(name)
        if digest == bytes(32):
            need(size == 0 and not file.exists(), f"unexpected output {name}")
        else:
            need(file.stat().st_size == size and sha(file) == digest.hex(), f"checkpoint output mismatch {name}")
    return dict(sm=sm, n_solute=sol, waters=water, step=step, target=target, complete=done,
                sha256=sha(path))


def verify_receipt(folder, receipt):
    """Re-evaluate immutable artifacts without executing the MD engine."""
    need(receipt["ok"] and receipt["live"], "expected successful live evidence")
    for entry in receipt["runs"]:
        need(sha(folder / (entry["label"] + ".log")) == entry["log_sha256"], "changed log")
    for name, digest in receipt["artifacts"].items():
        need(sha(folder / name) == digest, "changed output " + name)
    need(checkpoint(folder / "state.cpt") == receipt["finished"], "checkpoint changed")
    need(json.loads((folder / "run_summary.json").read_text()) == receipt["summary"], "summary changed")
    mid, end, summary = (receipt[k] for k in ("interrupted", "finished", "summary"))
    step, target = mid["step"], mid["target"]
    rc = {entry["label"]: entry["rc"] for entry in receipt["runs"]}
    need(rc.get("interrupt") == 99 and rc.get("resume") == rc.get("idempotent") == 0 and
         0 < step < target and mid["complete"] == 0 and end["complete"] == 1 and
         end["step"] == end["target"] == summary["nsteps"] == target and
         end["sm"] == mid["sm"] == summary["sm"] and summary["resume_step"] == step and
         summary["meas_steps"] == target-step, "partial or inconsistent restart evidence")
    event = f"checkpoint step={step} complete=0 sm={end['sm']} signal=15"
    need(event in (folder / "interrupt.log").read_text(), "SIGTERM receipt missing")


def arc(a, fixture, args, out, tag):
    # Pass only declared engine settings and preserve the scheduler's GPU mask.
    env = {k: v for k, v in os.environ.items() if not k.startswith((
        "GMX5X_AA_", "APPTAINERENV_", "SINGULARITYENV_"))}
    settings = dict(a.engine_env)
    if not a.live:
        settings["CUDA_VISIBLE_DEVICES"] = ""
    elif "CUDA_VISIBLE_DEVICES" in env and not a.docker_bin:
        settings["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"]
    entry = [str(WRAPPER)]
    if a.engine:
        env.update(settings)
        env["GMX5X_AA_BIN"] = str(a.engine.resolve())
        return entry + args, env
    if a.sif:
        tool = a.runtime or shutil.which("apptainer") or shutil.which("singularity")
        need(tool, "no apptainer or singularity found")
        cmd = [tool, "exec", *(["--nv"] if a.live else []), "--cleanenv", "--contain", "--no-home",
               "--bind", f"{fixture[0]}:/in:ro", "--bind", f"{fixture[1]}:/start:ro",
               "--bind", f"{out}:/w", "--pwd", "/w"]
        if a.live and Path("/dev/dxg").exists():
            # A contained WSL2 launch needs both the device and its driver libraries.
            cmd += ["--bind", "/dev/dxg", "--bind", "/usr/lib/wsl:/usr/lib/wsl:ro"]
        for k, v in settings.items():
            cmd.extend(["--env", f"{k}={v}"])
        paths = {str(fixture[0]): "/in", str(fixture[1] / "start.trr"): "/start/start.trr", str(out): "/w"}
        return cmd + [str(a.sif.resolve()), "/opt/gmx5x_aa/bin/gmx5x_aa_hpc_run.sh",
                      *(paths.get(x, x) for x in args)], env
    cmd = ["docker", "run", "--rm", "--name", tag, "--network", "none", "--cpus", "1",
           "-u", f"{os.getuid()}:{os.getgid()}"]
    if a.live:
        cmd += ["--gpus", "device=0"]
    for k, v in settings.items():
        cmd.extend(["-e", f"{k}={v}"])
    for path in fixture:
        cmd += ["-v", f"{path}:{path}:ro"]
    cmd += ["-v", f"{WRAPPER}:/opt/aa_entry:ro", "-v", f"{a.docker_bin.resolve()}:/opt/aa_bin:ro",
            "-v", f"{out}:{out}", "-w", str(out), "-e", "GMX5X_AA_BIN=/opt/aa_bin", "--entrypoint", "/opt/aa_entry",
            a.image, *args]
    return cmd, env


def test_engine(a, output):
    ddao = a.system == "ddao"
    inp = (a.inputs/a.system).resolve()
    top = "SURF74__q0__pH4p8-AA.top" if ddao else "w7018.top"
    gro = "pre_em.gro" if ddao else "w7018.gro"
    phase = "start4" if a.hmr else "start2"
    packed = a.inputs / (a.system + "_" + phase)
    start_dir = packed if a.starts is None and packed.is_dir() else (a.starts or STARTS)/a.system/phase
    start = (start_dir/"start.trr").resolve()
    mdp = "npt.mdp" if a.ensemble == "npt" else "md.mdp"
    for path in [inp/top, inp/gro, inp/mdp, start]:
        need(path.is_file(), f"missing input {path}")
    target = a.steps
    common = ["mdrun", "--dir", str(inp), "--top", top, "--gro", gro, "--mdp", mdp, "--trr", str(start),
              "--nsteps", str(target), "--out-dir", str(output), "--nstlist", "25", "--prune", "5",
              "--dt", "4" if a.hmr else "2", "--npme", str(a.npme), "--nstcalcenergy", "100",
              "--nstenergy", "100", "--nstlog", "100", "--ld-seed", "451260",
              "--checkpoint-every", "1001", "--trr-every", "2000"]
    if a.hmr:
        common.extend(["--hmr", "--lincs-order", "6", "--lincs-iter", "2"])
    receipt = {"schema": "aa-v2-restart-1", "live": a.live, "system": a.system, "ensemble": a.ensemble,
               "hmr": a.hmr, "npme": a.npme, "checkpoint_every": 1001, "nstlist": 25,
               "engine_sha256": sha(a.engine or a.docker_bin or a.sif), "wrapper_sha256": sha(WRAPPER) if not a.sif else None,
               "inputs": {p.name: sha(p) for p in [inp/top, inp/gro, inp/mdp, start, *sorted(inp.glob("*.itp"))]},
               "engine_env": a.engine_env, "tool_sha256": sha(__file__), "runs": []}

    def invoke(label, args, rc=0, interrupt=False):
        tag = "gmx5x-aa-cpt-" + uuid.uuid4().hex[:12]
        cmd, env = arc(a, (inp, start.parent), args, output, tag)
        log = output/(label + ".log")
        t0 = time.monotonic()
        with log.open("w") as f:
            p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)

            def send(sig):
                if a.docker_bin:
                    subprocess.run(["docker", "kill", "-s", sig.name, tag], check=False, capture_output=True, timeout=8)
                else:
                    p.send_signal(sig)

            try:
                if interrupt:
                    while p.poll() is None and time.monotonic() - t0 < 60:
                        if re.search(r"checkpoint step=[1-9]\d* complete=0", log.read_text()):
                            send(signal.SIGTERM)
                            break
                        time.sleep(.02)
                p.wait(timeout=90)
            finally:
                if p.poll() is None:
                    send(signal.SIGTERM)
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        send(signal.SIGKILL)
                        p.wait(timeout=10)
        text = log.read_text()
        receipt["runs"].append(dict(label=label, rc=p.returncode, time_s=round(time.monotonic()-t0, 4), log_sha256=sha(log)))
        need(p.returncode == rc, f"{label} wanted {rc}, got {p.returncode}\n{text[-1800:]}")
        return text

    preflight = invoke("check", common + ["--check-inputs"])
    result = json.loads(preflight.splitlines()[-1])
    need(result["natoms"] == (21089 if ddao else 21054) and result["npme"] == a.npme and
         result["hmr"] == a.hmr and result["grid"] == [52]*3, "incorrect engine preflight")
    receipt["preflight"] = result
    if a.hmr and ddao:
        bad = common.copy()
        bad[bad.index("--lincs-iter")+1] = "1"
        need("lincs-iter >= 2" in invoke("unsafe", bad + ["--check-inputs"], 2), "unsafe HMR was not refused")
    if a.live:
        invoke("interrupt", common, 99, interrupt=True)
        state = output/"state.cpt"
        interrupted = checkpoint(state)
        need(0 < interrupted["step"] < target and not interrupted["complete"], "checkpoint not intermediate")
        receipt["interrupted"] = interrupted
        csvpath = output/"energies.csv"
        prefix = csvpath.read_bytes()
        with csvpath.open("ab") as f:
            f.write(b"broken,uncommitted,tail")
        with (output/"traj.trr").open("ab") as f:
            f.write(b"uncommitted")
        invoke("resume", common)
        finished = checkpoint(state)
        need(finished["complete"] == 1 and finished["step"] == target and finished["sm"] == interrupted["sm"], "incomplete resume")
        receipt["finished"] = finished
        summary = json.loads((output/"run_summary.json").read_text())
        need(summary["status"] == "OK" and summary["resume_step"] == interrupted["step"] and
             summary["meas_steps"] == target-interrupted["step"] and summary["graph_steps"] > 0 and
             not summary["overlap"] and not summary["plain_conc"] and summary["constraint_warnings"] == 0 and
             summary["overflow_flags"] == 0 and summary["npme"] == a.npme, "bad replay summary")
        receipt["summary"] = summary
        need(csvpath.read_bytes().startswith(prefix) and b"broken" not in csvpath.read_bytes(), "wrong CSV prefix recovery")
        need(b"uncommitted" not in (output/"traj.trr").read_bytes(), "wrong TRR recovery")
        with csvpath.open() as f:
            rows = list(csv.DictReader(f))
        expect = sorted(set(range(0, target+1, 100)) | {target})
        need([int(row["step"]) for row in rows] == expect and
             all(math.isfinite(float(v)) for row in rows for v in row.values()), "missing, duplicate or invalid energies")
        receipt["energy_records"] = len(rows)
        before = {p.name: sha(p) for p in output.iterdir() if p.suffix in {".trr",".xtc",".csv",".cpt"}}
        need("already complete" in invoke("idempotent", common), "completed restart executed more steps")
        need(all(sha(output/f) == s for f, s in before.items()), "completed restart changed outputs")
        receipt["artifacts"] = before
    receipt["ok"] = True
    if a.live:
        verify_receipt(output, receipt)
    (output/"receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--engine", type=Path)
    group.add_argument("--docker-bin", type=Path)
    group.add_argument("--sif", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--system", choices=["ddao","w7018"], default="ddao")
    p.add_argument("--ensemble", choices=["npt","nvt"], default="npt")
    p.add_argument("--npme", choices=[1,2], type=int, default=2)
    p.add_argument("--hmr", action="store_true")
    p.add_argument("--steps", type=int, default=18037)
    p.add_argument("--inputs", type=Path, default=INPUTS)
    p.add_argument("--starts", type=Path, help="overrides the start layout from aa_v2_site_check --pack")
    p.add_argument("--runtime", help="Apptainer or Singularity executable")
    p.add_argument("--engine-env", type=engine_env, default="", help="NAME=value;NAME=value")
    p.add_argument("--gpu-lock", "--lock", type=Path, default=GPU_LOCK)
    p.add_argument("--verify-receipt", type=Path, metavar="DIR", help="recheck an existing result offline")
    p.add_argument("--image", default="nvidia/cuda:12.2.2-devel-ubuntu22.04")
    p.add_argument("--wait-lock", action="store_true", help="queue directly on the local GPU flock")
    p.add_argument("--live", action="store_true", help="run a signed, exclusive one-GPU preemption test")
    a = p.parse_args()
    if a.verify_receipt:
        need(not (a.live or a.engine or a.sif or a.docker_bin or a.out), "verify only takes a result directory")
        old = json.loads((a.verify_receipt / "receipt.json").read_text())
        verify_receipt(a.verify_receipt, old)
        print("Checkpoint and committed output hashes PASS")
        return
    wrapper_test()
    print("Wrapper PASS, PID inheritance, quoting, TERM and 99 exit")
    if a.engine or a.docker_bin or a.sif:
        need(a.out and a.steps >= 3000, "specify a new --out and at least 3000 steps")
        out = a.out.resolve()
        if a.live:
            with a.gpu_lock.open("a") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | (0 if a.wait_lock else fcntl.LOCK_NB))
                out.mkdir(parents=True)
                test_engine(a, out)
        else:
            out.mkdir(parents=True)
            test_engine(a, out)
        print("Live resume PASS" if a.live else "CPU checks PASS")
    else:
        need(not a.live, "specify an engine for live testing")


if __name__ == "__main__":
    main()
