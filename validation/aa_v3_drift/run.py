#!/usr/bin/env python3
"""Runs the kit on the card, one stage after the other. NEON starts it. It takes the card's lock for every single run, never touches the hold file, and can be
stopped and started again: finished stages are skipped, an interrupted one goes on from its checkpoint.

  run.py ENGINE OUT [--program md] [--env AA_JOINT=0] [--set short|long|all] [--only dhfr,popc] [--stages nve,nvt] [--dry]
    ENGINE   the program aa_v3_md for sm_89 (built with CUDA 12.2). It runs from a copy in the work folder
    --program, --env   first word after ENGINE, and settings NAME=VALUE for its environment: SOLIS's all_89 holds several programs, "all_89 md" is aa_v3_md.
             Both belong to the engine: other settings need another OUT
    OUT      folder of the results on the lab drive, OUT/SYSTEM/STAGE/; the same folder again goes on with it. Another ENGINE needs another OUT.
    --set    short: everything but the long runs for the averages; long: these runs; all (default): short, then long. kit.py list shows the times
    --longer popc/npt,opc/npt   doubles the length of finished runs, once per run (for rows that score.py calls OPEN)
    --work   local folder of the running stage (default .work/aa_v3/opus/work): the program can't write its checkpoints to the lab drive. A finished stage
             moves to OUT at once, so at most 80 MB lie here (popc/npt; twice that with --longer). It stops when less than 10.5 GiB would stay free on the local disk
    --dry    prints the runs, writes nothing
    --direct runs ENGINE as it is, without container and lock: on a cluster node, or a program for the CPU from tests/cuda_on_cpu/build.sh
    --steps N   shortens every stage, for a rehearsal
    --again  repeats stages that failed. Without it they are left alone. The failure stays in run.json and in the table of score.py
Afterwards: reduce.py OUT, then score.py OUT."""
import argparse, hashlib, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit, tpr

CHUNK_H = 0.17; LOCK = "/tmp/gmx5x_local_rtx4080.lock"; IMAGE = "nvidia/cuda:12.2.2-devel-ubuntu22.04"; FREE = 10.5 * 2 ** 30; WAIT, BUSY = 3600, 75          # seconds to wait for the card's lock, and the exit code if it doesn't get free
EVALUATED = ("run.json", "reduce.json", "reduce.npz", "judge.json")
now = lambda: time.strftime("%Y-%m-%d %H:%M:%S")


def sha(p):
    with open(p, "rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()


def say(out, s):
    s = f"{time.strftime('%H:%M:%S')} {s}"; print(s, flush=True)
    with open(out / "run.log", "a") as f: f.write(s + "\n")


def finished(d):
    try: return json.loads((d / "run.json").read_text())["exit"] == 0
    except (OSError, ValueError, KeyError): return False


def copy(f, to):
    shutil.copyfile(f, str(to) + ".part")
    if sha(str(to) + ".part") != sha(f): raise SystemExit(f"{to}: the copy differs from its original")
    os.replace(str(to) + ".part", to)


def move(d, to):
    """a stage from the work folder to the results; run.json goes last, it marks the stage as complete"""
    to.mkdir(parents=True, exist_ok=True); files = sorted((f for f in d.iterdir() if f.is_file()), key=lambda f: (f.name == "run.json", f.name))
    for f in files: copy(f, to / f.name)
    for f in files: f.unlink()


def clear(name):
    """after the end of a run or a signal: waits until its container is gone. A time limit ends only the docker client, not the container"""
    for _ in range(40):
        if not subprocess.run(["docker", "ps", "-q", "--filter", f"name=^{name}$"], capture_output=True, text=True).stdout.strip(): return
        time.sleep(0.5)
    subprocess.run(["docker", "kill", name], capture_output=True)


def guarded(d, cmd, name, seconds, env=None):
    """runs cmd in folder d, output to console.txt, and returns its exit code. name: the container that cmd starts. It gets the card's lock and a time limit, and is gone afterwards in any case; None: a program without container"""
    if name: cmd = ["flock", "-E", str(BUSY), "-w", str(WAIT), LOCK, "timeout", "-k", "20", str(int(seconds))] + cmd
    with open(d / "console.txt", "a") as f:
        p = subprocess.Popen(cmd, cwd=d, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try: code = p.wait()
        except BaseException:                                              # stopped by hand or by a signal: the program gets it too and writes its checkpoint
            if name: subprocess.run(["docker", "kill", "--signal", "TERM", name], capture_output=True)
            os.killpg(p.pid, signal.SIGTERM); p.wait()                     # without container the program itself, otherwise flock while it waits for the card
            if name: clear(name)
            raise
        if name: clear(name)
        return code


def launch(a, d, args, seconds):
    """one start of the engine; returns its exit code"""
    with open(d / "console.txt", "a") as f: f.write(f"== {now()} {' '.join(args)}\n")
    args = a.program.split() + args; name = None if a.direct else f"gmx5x_aa_v3_drift_{os.getpid()}"
    if a.direct: cmd = ["nice", "-n", "10", "env"] + a.env + [str(a.local)] + args
    else: cmd = ["docker", "run", "--rm", "--init", "--name", name, "--pull", "never", "--network", "none", "--gpus", "all", "--cpus", "2", "-m", "4g", "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                 *(x for e in a.env for x in ("-e", e)), "-v", f"{a.local}:/aa_v3_md:ro", "-v", f"{d}:/w", "-w", "/w", "--entrypoint", "/aa_v3_md", IMAGE] + args
    return guarded(d, cmd, name, seconds)


def room(folder, bytes_):
    return shutil.disk_usage(folder).free >= FREE + bytes_


def stop_with_children():
    """a stop from outside also ends the running program"""
    for n in (signal.SIGTERM, signal.SIGHUP): signal.signal(n, lambda *_: sys.exit(143))


def stage(a, system, name):
    d, final, q, ps = a.work / system / name, a.out / system / name, kit.SYSTEMS[system], kit.length(system, name); longer = f"{system}/{name}" in a.longer.split(","); tell = lambda s: say(a.out, f"{system} {name}: {s}")
    if not ps or (finished(final) and not longer): return True
    steps = (a.steps or round(ps / tpr.read(kit.base(system)).ir.dt)) * (2 if longer else 1); start = a.out / system / "eq" if name != "eq" and kit.length(system, "eq") else None
    old = json.loads((final / "run.json").read_text()) if (final / "run.json").exists() and not longer else None
    if old and not a.again and not a.dry: tell(f"failed before ({old.get('last', '')[:120]}), left alone; repeat it with --again"); return False
    failed = (old["failed_before"] + [{k: old.get(k) for k in ("finished", "exit", "last")}]) if old else []
    if a.dry: print(f"{system} {name}: {steps} steps, about {steps * q['us'] / 1e6 / (2 if longer else 1):.0f} s" + (", starts from the eq stage" if start else "")); return True
    if longer and finished(final) and json.loads((final / "run.json").read_text()).get("longer"): tell("has its double length already"); return True
    if start and not finished(start): tell("skipped, its eq stage isn't complete"); return False
    if not room(a.work, (9e7 if (system, name) == ("popc", "npt") else 4e7) * (2 if longer else 1)): tell("stopped, less than 10.5 GiB would stay free on the local disk"); raise SystemExit(3)
    owner = f"{a.out} {a.sha} {'longer' if longer else ''}"; d.mkdir(parents=True, exist_ok=True); mark = d / "owner.txt"
    if mark.exists() and mark.read_text() != owner: raise SystemExit(f"{d} holds an unfinished stage of another program or another folder: {mark.read_text()}")
    if not mark.exists():                                                  # a new stage
        if longer:
            if not finished(final): tell("not complete, so it can't become longer"); return False
            for f in final.iterdir():
                if f.is_file() and f.name not in EVALUATED + ("owner.txt",) and not f.name.startswith("short_"): copy(f, d / f.name)
        else: kit.make_input(system, name, start / "md.trr" if start else None, d / "in.tpr", a.steps)
        mark.write_text(owner)
    args = ["-s", "in.tpr", "-deffnm", "md", "-npme", str(q["npme"]), "-cpi", "-cpt", "5", "-maxh", str(CHUNK_H)] + (["-nsteps", str(steps)] if longer else []); begin = time.time(); parts = 0; code = 99
    while code == 99 and parts < 200: code = launch(a, d, args, 3600 * CHUNK_H + 120); parts += 1          # long runs give the card back every ten minutes and go on from the checkpoint
    if code == BUSY: tell("the card was in use for an hour, stopped"); raise SystemExit(4)
    log = (d / "md.log").read_text(errors="replace") if (d / "md.log").exists() else ""; speed = re.findall(r"([\d.]+) us per step, ([\d.]+) ns/day", log); warn = re.findall(r"LINCS warnings so far: (\d+)", log)
    lists = [sum(map(int, n)) for n in zip(*re.findall(r"pair lists: (\d+) rebuilds and (\d+) prunes", log))] or [None, None]; anew = len(re.findall(r"note: new pair lists at step|Going on from the last checkpoint", log))      # one line per part
    done = code == 0 and log.rstrip().endswith("Complete."); t = tpr.read(d / "in.tpr").ir; took = time.time() - begin
    info = dict(system=system, stage=name, exit=0 if done else (code or 1), seconds=round(took, 1), steps=steps, longer=longer, dt=t.dt, seed=int(t.ld_seed), npme=q["npme"], engine=a.sha, input_sha256=sha(d / "in.tpr"),
                base_sha256=sha(kit.base(system)), finished=now(), parts=parts, us_per_step=float(speed[-1][0]) if speed else None, ns_per_day=float(speed[-1][1]) if speed else None, lincs_warnings=int(warn[-1]) if warn else 0,
                rebuilds=lists[0], prunes=lists[1], planned_anew=anew, direct=a.direct, failed_before=failed)
    last = (d / "console.txt").read_text(errors="replace").strip().splitlines()[-1:] or [""]; info["last"] = last[0][:300]; (d / "run.json").write_text(json.dumps(info, indent=1))
    if longer:
        for f in EVALUATED:                                                # what belongs to the shorter run keeps its values under another name
            if (final / f).exists(): os.replace(final / f, final / f"short_{f}")
    move(d, final); tell((f"complete, {took:.0f} s" if done else f"EXIT {code}: {last[0][:160]}") + (f", {speed[-1][0]} us per step, {speed[-1][1]} ns/day" if speed else "")); return done


def main():
    p = argparse.ArgumentParser(); p.add_argument("engine", type=Path); p.add_argument("out", type=Path); p.add_argument("--program", default=""); p.add_argument("--env", action="append", default=[]); p.add_argument("--set", default="all", choices=("short", "long", "all")); p.add_argument("--only", default=""); p.add_argument("--stages", default=""); p.add_argument("--longer", default="")
    p.add_argument("--work", type=Path, default=kit.AA / ".work/aa_v3/opus/work"); p.add_argument("--dry", action="store_true"); p.add_argument("--direct", "--cpu", action="store_true"); p.add_argument("--again", action="store_true"); p.add_argument("--steps", type=int); a = p.parse_args(); a.engine, a.out, a.work = a.engine.resolve(), a.out.resolve(), a.work.resolve()
    systems = a.only.split(",") if a.only else list(kit.SYSTEMS); unknown = [s for s in systems if s not in kit.SYSTEMS]
    if unknown: raise SystemExit(f"unknown system {unknown}")
    if not a.dry:
        if str(a.out).startswith("/mnt/r/") and not os.path.ismount("/mnt/r"): raise SystemExit("the lab drive isn't mounted")
        for x in (Path(__file__).resolve().parent / "inputs.sha256").read_text().splitlines():
            h, f = x.split()
            if f.split("/")[0] in systems and f.endswith("base.tpr") and sha(kit.INPUTS / f) != h: raise SystemExit(f"{f} isn't the start file of this kit")
        stop_with_children()
        a.sha = sha(a.engine); a.out.mkdir(parents=True, exist_ok=True); a.work.mkdir(parents=True, exist_ok=True); mark = a.out / "engine.sha256"
        a.sha = " ".join([a.sha] + a.program.split() + sorted(a.env))
        if mark.exists() and mark.read_text().strip() != a.sha: raise SystemExit(f"{a.out} holds results of another program or of other settings ({mark.read_text().strip()}): use a new folder")
        mark.write_text(a.sha + "\n"); a.local = a.work / f"program_{a.sha[:12]}"
        if not a.local.exists(): copy(a.engine, a.local); a.local.chmod(0o755)
        if sha(a.local) != a.sha[:64]: raise SystemExit(f"{a.local} isn't a good copy of {a.engine}")
    want = a.stages.split(",") if a.stages else {"short": ["eq", "nve", "nvt", "probe"], "long": ["eq", "npt"], "all": ["eq", "nve", "nvt", "probe", "npt"]}[a.set]
    todo = [w.split("/") for w in a.longer.split(",")] if a.longer else [(s, n) for r in ([w for w in want if w != "npt"], [w for w in want if w == "npt"]) for s in systems for n in r]      # the short runs of all systems first: an engine error shows early
    bad = sum(not stage(a, *w) for w in todo)
    if not a.dry: say(a.out, "all runs complete" if not bad else f"{bad} runs are not complete")
    return bool(bad)


if __name__ == "__main__": sys.exit(main())
