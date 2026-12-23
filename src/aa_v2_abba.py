#!/usr/bin/env python3
"""VERA (0.3): paired timing of the AA-V2 engine against stock GROMACS 2026.4 on one local card.

  aa_v2_abba.py stock-probe --out DIR                      fastest stock layout on this host (threads, CUDA graph, PME tuning)
  aa_v2_abba.py run   --out DIR --engine KIND:PATH ...     paired legs in mirrored order (s2 s4 m1 m2 m3a m3b | m3b m3a m2 m1 s4 s2)
  aa_v2_abba.py score --out DIR                            table and receipt.json from the finished legs
  aa_v2_abba.py selftest                                   everything except the GPU, with stand-ins for both programs

Arms
  s2   stock, 2 fs (the archived AA-M0 run input, physics untouched: -notunepme)
  s4   stock, 4 fs with repartitioned hydrogen masses, solute and water (like-for-like partner of m3a and m3b)
  m1   engine, 2 fs, PME every step        m2   engine, 2 fs, PME every 2nd step (r-RESPA)
  m3a  engine, 4 fs with HMR, PME every step   m3b  engine, 4 fs with HMR, PME every 2nd step

Rules
  * one lock hold per leg (/tmp/gmx5x_local_rtx4080.lock), never longer than --max-hold seconds (default 58);
  * every speed is recomputed from steps, time step and wall time; the printed value must agree within 0.5 %;
  * an engine leg counts only if its own run_summary.json confirms the mode (dt, npme, hmr, natoms) and all counters are 0;
  * a stock leg counts only if md.log confirms the time step, the finished run and the unchanged PME grid;
  * both programs write output at the same physical intervals (energies 10 ps, coupling 0.2 ps, solute frames 2 ps);
  * the ratio of a repeat is mean(engine legs)/mean(stock legs) of that repeat; the headline is the median over repeats;
    every engine arm is compared with s2, the 4 fs arms also with s4 (the gain of the engine alone).
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aa_bench as B  # noqa: E402  (telemetry sampler, md.log parser, pinned stock hashes; same author)

SCHEMA = "vera.aa_v2.abba/1"
ROOT = HERE.parent
WORK = ROOT / ".work" / "vera" / "aa_v2"
LOCK = Path("/tmp/gmx5x_local_rtx4080.lock")
STOCK_IMAGE = "python:3.11-slim"  # Debian 13: the pinned stock build needs glibc 2.38 and libstdc++ 6.0.32
ENGINE_BIN_IMAGE = "nvidia/cuda:12.2.2-devel-ubuntu22.04"
ENGINE_IN_IMAGE = "/opt/gmx5x_aa/bin/gmx5x_aa_v2"
NS_DAY_TOL = 0.005
SYSTEMS = {
    "ddao": {"natoms": 21089, "engine": ["--full-ddao"], "gro": "pre_em.gro", "bonded": "gpu", "xtc_ps": 2.0},
    "w7018": {"natoms": 21054, "engine": ["--water-only"], "gro": "w7018.gro", "bonded": "cpu", "xtc_ps": 0.0},
}
ENGINE_ARMS = {"m1": (0.002, 1, False), "m2": (0.002, 2, False), "m3a": (0.004, 1, True), "m3b": (0.004, 2, True)}
STOCK_ARMS = {"s2": (0.002, "nvt.tpr"), "s4": (0.004, "nvt_hmr4.tpr")}
LINCS = {0.002: (4, 1), 0.004: (6, 2)}  # order, iterations. 4 fs needs two: with one the solute heats up (KIRA; NEON's decision of 2026-12-23)
MDLOG_LINCS_RE = re.compile(r"(?m)^\s*lincs-(order|iter)\s*=\s*(\d+)\s*$")
# output and coupling intervals in ps, those of the archived stock input at 2 fs
CADENCE_PS = {"nstcalcenergy": 2.0, "nstenergy": 10.0, "nstlog": 100.0, "nsttcouple": 0.2, "nstcomm": 0.2}
PROFILES = {"dev": dict(window=8.0, warm=2.0, reps=1), "cert": dict(window=32.0, warm=4.0, reps=3)}
GUESS_STEPS_S = {"s2": 6500.0, "s4": 6500.0, "m1": 10000.0, "m2": 12000.0, "m3a": 10000.0, "m3b": 12000.0}
RUN_LINE = re.compile(r"^RUN COMPLETE \(([^)]*)\): meas_steps=(\d+) wall=([0-9.]+) s \| ([0-9.]+) us/step \| ([0-9.]+) ns/day", re.M)
# settings that change the forces or the list validity; timing and parity runs must share them (checked by the release gate)
SETTINGS = ("water_mode", "pme_mode", "ewald_mode", "npme", "hmr", "dt", "lincs_order", "lincs_iter", "grid", "nstlist", "prune_stride", "shd_conditional_rebuild_stride", "rlist_outer", "rlist_inner", "rlist_outer_sw")
COUNTERS = ("missed_pairs", "dup_pairs", "core_violations", "overflow_flags", "constraint_warnings")


MAX_REPEATS = 2  # of a leg that was disturbed from outside


class LegError(RuntimeError):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cpu_times():
    v = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    return sum(v[:8]), v[3] + v[4]


# ------------------------------------------------------------------------------------------------- commands of a leg
def stock_mdrun(src, out, name, graph, args):
    """docker command that runs the pinned stock mdrun on run input `src` with /w = out"""
    if not Path(src).is_file():
        raise LegError(f"missing stock input {src}")
    S = WORK / "stock"
    env = {"LD_LIBRARY_PATH": "/opt/rt", "GMX_MAXBACKUP": "-1"}
    if graph:
        env["GMX_CUDA_GRAPH"] = "1"
    a = ["docker", "run", "--rm", "--init", "--network", "none", "--gpus", "all", "--name", name, "-u",
         f"{os.getuid()}:{os.getgid()}", "-v", f"{S}/build/v2026.4:/opt/stock:ro", "-v", f"{S}/rt:/opt/rt:ro",
         "-v", f"{src}:/in/run.tpr:ro", "-v", f"{out}:/w", "-w", "/w"]
    for k, v in env.items():
        a += ["-e", f"{k}={v}"]
    return a + [STOCK_IMAGE, "/opt/stock/bin/gmx", "mdrun", "-s", "/in/run.tpr", "-deffnm", "leg", *args]


def stock_cmd(sysk, arm, out, layout, nsteps, reset, name, tuned=False):
    a = ["-nsteps", str(nsteps), "-resetstep", str(reset), "-ntmpi", "1", "-ntomp", str(layout["ntomp"]), "-pin", "on", "-nb", "gpu",
         "-pme", "gpu", "-pmefft", "gpu", "-update", "gpu", "-bonded", SYSTEMS[sysk]["bonded"], "-noconfout"]
    return stock_mdrun(WORK / "ref_m0" / sysk / STOCK_ARMS[arm][1], out, name, layout["graph"], a + ([] if tuned else ["-notunepme"]))


def list_args(a, dt):
    """Always explicit, so that timing, parity and site runs use the same lists. ATLAS's list checks every 10 steps whether it is still good and builds a
    new one if not; --nstlist is only the longest time without a new list. 4 fs has its own value, because the atoms move twice as far in one step."""
    n, p = (a.nstlist, a.prune) if dt < 0.003 else (a.nstlist4, a.prune4)
    return ["--nstlist", str(n), "--prune", str(p)]


def last(args, flag):
    """the value that counts if a flag is given more than once"""
    return int([v for f, v in zip(args, args[1:]) if f == flag][-1])


def add_list_options(q):
    q.add_argument("--nstlist", type=int, default=100, help="most steps between list builds at 2 fs (ATLAS, 2026-12-23, for the list db21ae4e960e)")
    q.add_argument("--prune", type=int, default=5)
    q.add_argument("--nstlist4", type=int, default=40, help="the same at 4 fs")
    q.add_argument("--prune4", type=int, default=5)


def lincs_args(dt):
    return ["--lincs-order", str(LINCS[dt][0]), "--lincs-iter", str(LINCS[dt][1])]


def stock_lincs(log_text):
    """(order, iterations) as printed in md.log"""
    got = dict(MDLOG_LINCS_RE.findall(log_text))
    return tuple(int(got[k]) if k in got else None for k in ("order", "iter"))


def engine_args(sysk, arm, nsteps, warm_steps, nstlist, extra):
    dt, npme, hmr = ENGINE_ARMS[arm]
    s = SYSTEMS[sysk]
    a = ["--mode", "bench", *s["engine"], "--dir", "/in", "--gro", s["gro"], "--trr", "/start/start.trr", "--nsteps", str(nsteps),
         "--dt", f"{dt:g}", "--npme", str(npme), "--warmup-epochs", str(max(1, round(warm_steps / nstlist))), "--out-dir", "/w"]
    if hmr:
        a += ["--hmr"]
    a += lincs_args(dt)
    for k, ps in CADENCE_PS.items():
        a += ["--" + k, str(round(ps / dt))]
    if s["xtc_ps"]:
        a += ["--solute-xtc-every", str(round(s["xtc_ps"] / dt))]
    return a + list(extra)


def engine_cmd(eng, sysk, out, indir, args, env, name, start=None):
    start = start or WORK / "ref_m0" / sysk
    kind, path = eng["kind"], eng["path"]
    if kind == "sif":
        wsl = ["--bind", "/usr/lib/wsl:/usr/lib/wsl:ro"] if Path("/dev/dxg").exists() else []  # WSL2: --nv alone does not reach the card
        a = ["apptainer", "exec", "--nv", *wsl, "--cleanenv", "--no-home", "--pwd", "/w", "--bind",
             f"{indir}:/in:ro,{start}:/start:ro,{out}:/w"]
        for k, v in env.items():
            a += ["--env", f"{k}={v}"]
        return a + [path, ENGINE_IN_IMAGE, *args]
    a = ["docker", "run", "--rm", "--init", "--network", "none", "--gpus", "all", "--name", name, "-u",
         f"{os.getuid()}:{os.getgid()}", "-v", f"{indir}:/in:ro", "-v", f"{start}:/start:ro", "-v", f"{out}:/w", "-w", "/w"]
    for k, v in env.items():
        a += ["-e", f"{k}={v}"]
    if kind == "bin":
        return a + ["-v", f"{path}:/opt/engine:ro", "-v", f"{WORK}/stock/rt:/opt/rt:ro", "-e", "LD_LIBRARY_PATH=/opt/rt",
                    "--entrypoint", "/opt/engine", ENGINE_BIN_IMAGE, *args]
    return a + ["--entrypoint", ENGINE_IN_IMAGE, path, *args]


def engine_identity(spec):
    """KIND:PATH with KIND bin (a compiled file), image (a docker tag) or sif (the release file)."""
    kind, _, path = spec.partition(":")
    if kind not in ("bin", "image", "sif", "fake") or not path:
        raise SystemExit(f"--engine wants bin:FILE, image:TAG or sif:FILE, not {spec}")
    if kind == "image":
        p = subprocess.run(["docker", "image", "inspect", path, "--format", "{{.Id}}"], capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(f"no docker image {path}")
        return dict(kind=kind, path=path, sha256=p.stdout.strip().split(":")[-1])
    path = str(Path(path).resolve())
    return dict(kind=kind, path=path, sha256=sha256(path))


# ------------------------------------------------------------------------------------------------- one leg
def signal_leg(p, cmd, name, sig):
    """A signal to the docker client would leave the container running, so containers are addressed by name."""
    if cmd[0] == "docker":
        subprocess.run(["docker", "kill", "-s", sig, name], capture_output=True)
    elif p.poll() is None:
        p.send_signal(getattr(signal, "SIG" + sig))


class CardBusy(LegError):
    """Nothing ran: the card was in use although the lock was free."""


def epoch_rows(path, t_from, t_to):
    """(time, values) of the lines of an nvidia-smi loop that starts each line with a timestamp"""
    out = []
    for ln in path.read_text(errors="replace").splitlines():
        v = [x.strip() for x in ln.split(",")]
        t = B.nvsmi_epoch(v[0])
        if t is not None and t_from <= t <= t_to:
            out.append((t, v))
    return out


def disturbance(out, t_from, t_to):
    """None, or why the speed measured between two times is not the card's own. It looks at the card only, never at the speed.
    Seen on 2026-12-23: Windows put the card into P5 (memory at 810 instead of 10801 MHz) for 33 s in the middle of a stock leg,
    and in another leg a second program computed for 17 s without holding the lock."""
    head = [h.strip() for h in (out / "gpu.csv").read_text(errors="replace").split("\n", 1)[0].split(",")]
    rows = [dict(zip(head, v)) for _, v in epoch_rows(out / "gpu.csv", t_from, t_to) if len(v) == len(head)]
    if len(rows) < 4:
        return f"only {len(rows)} readings of the card"
    slow = [r for r in rows if r["pstate"] not in ("P0", "P1", "P2")]
    if slow:
        return f"the card was in power state {slow[0]['pstate']} with its memory at {slow[0]['clocks.mem']} MHz in {len(slow)} of {len(rows)} readings"
    n, most, last_t = 0, 0, -9.0  # one query prints one line per program; programs in two containers can show the same process number
    for t, _ in epoch_rows(out / "apps.csv", t_from, t_to):
        n = 1 if t - last_t > 0.4 else n + 1
        most, last_t = max(most, n), t
    return f"{most} programs computed on the card at the same time" if most > 1 else None


def take_lock(lk, wait):
    """Waits in the kernel's queue. A tool that polls loses against every lane that waits with `flock`."""
    def late(*_):
        raise LegError(f"the card stayed locked for {wait} s")
    old = signal.signal(signal.SIGALRM, late)
    signal.setitimer(signal.ITIMER_REAL, max(wait, 0.01))
    try:
        fcntl.flock(lk, fcntl.LOCK_EX)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def run_leg(rec, cmd, out, a, fake=None, soft=None, log_name="console.txt"):
    """Holds the card for one command; returns the leg record with timing, telemetry and host load.
    soft: seconds after which the program is asked to stop (SIGTERM); a.max_hold: seconds after which it is killed."""
    out.mkdir(parents=True, exist_ok=True)
    log = out / log_name
    with open(a.lock, "a+") as lk:
        t_wait = time.monotonic()
        take_lock(lk, a.lock_wait)
        rec["lock_wait_s"] = round(time.monotonic() - t_wait, 1)
        sampler = apps = None
        if fake is None:
            pre = B.nvml_sample()
            t_busy = time.monotonic()
            while (pre.get("utilization.gpu") or 0) > 10:
                if time.monotonic() - t_busy > 5:
                    raise CardBusy(f"the card is busy without the lock (utilization {pre.get('utilization.gpu')} %)")
                time.sleep(1.0)
                pre = B.nvml_sample()
            rec["gpu_before"] = {k: v for k, v in pre.items() if k != "timestamp"}
            sampler = B.GpuSampler(out / "gpu.csv", period_ms=500)
            sampler.start()
            with open(out / "apps.csv", "w") as f:
                apps = subprocess.Popen([B.NVSMI, "--query-compute-apps=timestamp,pid", "--format=csv,noheader", "-i", "0", "-lms", "1000"], stdout=f,
                                        stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=B.nvsmi_env(), preexec_fn=B.die_with_parent)
        c0, t0, w0 = cpu_times(), time.monotonic(), time.time()
        with open(log, "wb") as f:
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            try:
                try:
                    rec["rc"] = p.wait(timeout=soft or a.max_hold)
                except subprocess.TimeoutExpired:
                    if soft is None:
                        raise
                    signal_leg(p, cmd, rec["name"], "TERM")
                    rec["rc"] = p.wait(timeout=a.max_hold - soft)
            except subprocess.TimeoutExpired:
                rec["rc"], rec["timeout"] = None, True
                signal_leg(p, cmd, rec["name"], "KILL")
                p.kill()
                p.wait()
        t1, c1, rec["t_end"] = time.monotonic(), cpu_times(), time.time()
        if sampler is not None:
            sampler.stop()
            apps.terminate()
            apps.wait()
    rec["elapsed_s"] = round(t1 - t0, 3)
    rec["wall_clock_skew_s"] = round((time.time() - w0) - (time.monotonic() - t0), 3)
    rec["host"] = dict(loadavg=list(os.getloadavg()), cpu_busy=round(1 - (c1[1] - c0[1]) / max(1, c1[0] - c0[0]), 3))
    if sampler is not None:
        tel = B.telemetry_summary(out / "gpu.csv")
        rec["gpu"] = dict(busy=tel["busy"], samples=tel["samples"], power_limit_w=tel["enforced_power_limit_w"] or tel["power_limit_w"])
    return rec


def read_stock(rec, out, dt, nsteps, reset, graph, tuned):
    p = out / "leg.log"
    if rec["rc"] != 0 or not p.is_file():
        raise LegError(f"stock ended with rc={rec['rc']}")
    txt = p.read_text(errors="replace")
    m = B.parse_mdlog(txt)
    d = B.MDLOG_DT_RE.search(txt)
    if m["fatal"] or not m["finished"] or m["ns_day"] is None:
        raise LegError(f"stock run not finished: {m['fatal'][:1]}")
    if d is None or abs(float(d.group(1)) - dt) > 1e-9:
        raise LegError("md.log shows another time step")
    if stock_lincs(txt) != LINCS[dt]:
        raise LegError(f"md.log shows LINCS order and iterations {stock_lincs(txt)}, {dt * 1000:g} fs needs {LINCS[dt]}")
    if m["constraint_warnings"]:
        raise LegError("constraint warnings in the stock run")
    if graph and not m["graph_env_seen"]:
        raise LegError("CUDA graph was requested but md.log does not mention it")
    if not tuned and m["pme_tune_timed_setups"]:
        raise LegError("PME tuning ran although it was switched off")
    # GROMACS counts one step more than the difference (the last step is timed as well)
    steps = nsteps - reset + 1
    ns = steps * dt * 1e-3 / m["wall_s"] * 86400.0
    rec.update(steps=steps, wall_s=m["wall_s"], ns_day=ns, ns_day_printed=m["ns_day"], lists=m["lists"][-2:] if tuned else m["lists"][:2],
               pme=m["pme_tune_optimal"], gpu_line=m["gpu_lines"][:1])


def read_engine(rec, out, arm, sysk, nsteps):
    dt, npme, hmr = ENGINE_ARMS[arm]
    if rec["rc"] != 0:
        raise LegError(f"engine ended with rc={rec['rc']}")
    m = RUN_LINE.findall((out / "console.txt").read_text(errors="replace"))
    js = out / "run_summary.json"
    if len(m) != 1 or not js.is_file():
        raise LegError("no single RUN COMPLETE line or no run_summary.json")
    s = json.loads(js.read_text())
    if s.get("status") != "OK":
        raise LegError(f"engine status {s.get('status')}")
    want = dict(npme=npme, natoms=SYSTEMS[sysk]["natoms"], lincs_order=LINCS[dt][0], lincs_iter=LINCS[dt][1])
    for k, v in want.items():
        if s.get(k) != v:
            raise LegError(f"run_summary {k}={s.get(k)}, the arm needs {v}")
    if bool(s.get("hmr")) != hmr or "hmr" not in s:
        raise LegError(f"run_summary hmr={s.get('hmr')}, the arm needs {hmr}")
    if s.get("dt") is None or abs(float(s["dt"]) - dt) > 1e-8:
        raise LegError(f"run_summary dt={s.get('dt')}, the arm needs {dt}")
    bad = {k: s.get(k) for k in COUNTERS if s.get(k) not in (0,) and not (k in ("missed_pairs", "dup_pairs", "core_violations")
                                                                          and not s.get("audit_enabled"))}
    if bad:
        raise LegError(f"counters not zero: {bad}")
    steps, wall = int(m[0][1]), float(m[0][2])
    if not 0 < steps <= nsteps or wall <= 0 or wall > rec["elapsed_s"]:
        raise LegError(f"impossible timing: {steps} steps in {wall} s")
    rec.update(steps=steps, wall_s=wall, ns_day=steps * dt * 1e-3 / wall * 86400.0, ns_day_printed=float(m[0][4]),
               summary={k: s.get(k) for k in (*SETTINGS, "overlap", "graph_variants")})


def do_leg(n, sysk, arm, rep, size, a, layout, eng, legs_file, tuned=False):
    """One leg. If the card was disturbed from outside, the leg stays in the record as such and is repeated at the same place in the order."""
    refused = 0
    for attempt in range(1 + MAX_REPEATS):
        while True:
            try:
                rec = one_leg(n, sysk, arm, rep, size, a, layout, eng, tuned, attempt)
                break
            except CardBusy as e:
                refused += 1
                if refused > a.retries:
                    rec = dict(n=n, system=sysk, arm=arm, rep=rep, ok=False, why=f"{e}, {refused} times")
                    break
                print(f"{n:03d} {sysk:6s} {arm:4s} not started: {e}", flush=True)
                time.sleep(a.busy_pause)
        with open(legs_file, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{n:03d} {sysk:6s} {arm:4s} r{rep} " + (f"{rec['ns_day']:9.1f} ns/day  {rec['wall_s']:6.1f} s measured, "
              f"{rec['elapsed_s']:5.1f} s held, host {rec['host']['cpu_busy']*100:3.0f} % busy" if rec["ok"]
              else f"{'REPEAT' if rec.get('external') else 'VOID'}: {rec['why']}"), flush=True)
        if not rec.get("external"):
            break
    return rec


def one_leg(n, sysk, arm, rep, size, a, layout, eng, tuned, attempt):
    out = Path(a.out).resolve() / "legs" / (f"{n:03d}_{sysk}_{arm}_r{rep}" + "abc"[attempt].replace("a", ""))
    rec = dict(n=n, system=sysk, arm=arm, rep=rep, name=f"aa_v2_abba_{os.getpid()}_{n}_{attempt}", utc=B.utc_now(), tuned=tuned)
    fake = getattr(a, "fake", None)
    nsteps, warm = size
    try:
        if arm in STOCK_ARMS:
            dt = STOCK_ARMS[arm][0]
            cmd = stock_cmd(sysk, arm, out, layout, nsteps, warm, rec["name"], tuned)
            if fake:
                cmd = [sys.executable, "-B", "-I", fake, "stock", str(out), arm, sysk, str(nsteps), str(warm)]
            rec["layout"] = dict(layout)
        else:
            dt = ENGINE_ARMS[arm][0]
            indir = ROOT / ".work" / "aa_inputs" / sysk  # the original masses: --hmr repartitions them as stock does
            extra = list_args(a, dt) + a.engine_args.split() + a.mode_args.get(arm, "").split()
            args = engine_args(sysk, arm, nsteps, warm, last(extra, "--nstlist"), extra)
            # with the old velocities rigid water of the new masses would start at about twice the temperature
            start = WORK / "ref_m0" / sysk / ("start4" if ENGINE_ARMS[arm][2] else ".")
            if not fake and not (start / "start.trr").is_file():
                raise LegError(f"no start frame in {start}")
            cmd = engine_cmd(eng, sysk, out, indir, args, a.engine_env, rec["name"], start)
            if fake:
                cmd = [sys.executable, "-B", "-I", fake, "engine", str(out), arm, sysk, str(nsteps), str(warm)]
            rec["env"] = dict(a.engine_env)
        rec["argv"] = [x for x in cmd if "seed" not in x]
        run_leg(rec, cmd, out, a, fake)
        if rec.get("timeout"):
            raise LegError(f"stopped after {a.max_hold} s")
        if arm in STOCK_ARMS:
            read_stock(rec, out, dt, nsteps, warm, layout["graph"], tuned)
        else:
            read_engine(rec, out, arm, sysk, nsteps)
            asked = {"nstlist": last(args, "--nstlist"), "prune_stride": last(args, "--prune")}
            if any(rec["summary"].get(k) != v for k, v in asked.items()):
                raise LegError(f"list settings {asked} were asked for, the engine ran {({k: rec['summary'].get(k) for k in asked})}")
        if abs(rec["ns_day_printed"] / rec["ns_day"] - 1) > NS_DAY_TOL:
            raise LegError(f"printed {rec['ns_day_printed']} ns/day, recomputed {rec['ns_day']:.1f}")
        if abs(rec["wall_clock_skew_s"]) > 1.0:
            raise LegError(f"the clock jumped by {rec['wall_clock_skew_s']} s during the leg")
        rec["ok"] = True
        why = disturbance(out, rec["t_end"] - rec["wall_s"] - 1.0, rec["t_end"] - 0.5) if (out / "gpu.csv").exists() else None
        if why:
            rec.update(ok=False, external=True, why=why)
    except CardBusy:
        raise
    except LegError as e:
        rec["ok"], rec["why"] = False, str(e)
    return rec


def steps_for(rate, seconds, every):
    return max(every, int(math.ceil(rate * seconds / every)) * every)


def size_leg(rate, prof, dt):
    """(total steps, warm-up steps): whole 100 ps log intervals would be too coarse, 2 ps blocks keep every output on the grid"""
    q = round(2.0 / dt)
    warm = steps_for(rate, prof["warm"], q)
    return warm + steps_for(rate, prof["window"], q), warm


# ------------------------------------------------------------------------------------------------- sub-commands
def cmd_probe(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f, rows, n = out / "probe_legs.jsonl", [], 0
    prof = dict(window=a.window, warm=2.0)
    for graph in (True, False):
        for nt in a.ntomp:
            n += 1
            r = do_leg(n, a.system, "s2", 0, size_leg(GUESS_STEPS_S["s2"], prof, 0.002), a, dict(ntomp=nt, graph=graph), None, f)
            if r["ok"]:
                rows.append((r["ns_day"], nt, graph))
    if not rows:
        raise SystemExit("no stock layout ran")
    top = max(rows)[0]
    # the archived campaign's rule: the fastest; within 2 % of it the fewest threads
    best = min((r for r in rows if r[0] >= 0.98 * top), key=lambda r: (r[1], -r[0]))
    n += 1
    lay = dict(ntomp=best[1], graph=best[2])
    t = do_leg(n, a.system, "s2", 0, size_leg(best[0] / 86400 * 1e3 / 0.002, dict(window=a.window, warm=9.0), 0.002), a, lay, None, f, tuned=True)
    res = dict(schema=SCHEMA, kind="stock-layout", **lay, ns_day=best[0], fastest=top, tuned_ns_day=t.get("ns_day"), tuned_pme=t.get("pme"),
               rows=[dict(ns_day=x, ntomp=y, graph=z) for x, y, z in rows])
    (out / "stock_layout.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("ntomp", "graph", "ns_day", "tuned_ns_day")}))
    return 0


def check_stock_pins():
    S = WORK / "stock" / "build" / "v2026.4"
    got = (sha256(S / "bin/gmx"), sha256(S / "lib/libgromacs.so.11.0.0"))
    if got != (B.STOCK["gmx_sha256"], B.STOCK["lib_sha256"]):
        raise SystemExit("the stock build is not the pinned one")
    return dict(gmx=got[0], libgromacs=got[1], cufft=sha256(WORK / "stock/rt/libcufft.so.11"), version=B.STOCK["version_line"])


def cmd_run(a):
    out = Path(a.out)
    if (out / "legs.jsonl").exists():
        raise SystemExit(f"{out} already holds legs; use a new folder")
    out.mkdir(parents=True, exist_ok=True)
    prof = dict(PROFILES[a.profile])
    reps = a.reps or prof["reps"]
    layout = dict(ntomp=a.ntomp[0], graph=not a.no_graph)
    if a.layout:
        j = json.loads(Path(a.layout).read_text())
        layout = dict(ntomp=j["ntomp"], graph=j["graph"])
    eng = engine_identity(a.engine)
    meta = dict(schema=SCHEMA, profile=a.profile, window_s=prof["window"], reps=reps, systems=a.systems, arms=a.arms, layout=layout,
                engine=eng, engine_env=a.engine_env, engine_args=a.engine_args, mode_args=a.mode_args,
                stock=None if a.fake else check_stock_pins(), started=B.utc_now(), tool_sha256=sha256(__file__))
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    rate, n, legs = {}, 0, out / "legs.jsonl"
    order = a.arms + a.arms[::-1]
    for sysk in a.systems:
        for arm in a.arms:  # a short leg per arm gives its speed, so that the timed windows have the wanted length
            n += 1
            dt = (STOCK_ARMS.get(arm) or ENGINE_ARMS[arm])[0]
            r = do_leg(n, sysk, arm, 0, size_leg(GUESS_STEPS_S[arm], dict(window=3.0, warm=1.0), dt), a, layout, eng, legs)
            if r["ok"]:
                rate[sysk, arm] = r["steps"] / r["wall_s"]
        for rep in range(1, reps + 1):
            for arm in order:
                if (sysk, arm) not in rate:
                    continue
                n += 1
                dt = (STOCK_ARMS.get(arm) or ENGINE_ARMS[arm])[0]
                do_leg(n, sysk, arm, rep, size_leg(rate[sysk, arm], prof, dt), a, layout, eng, legs)
    return cmd_score(a)


def score(meta, legs):
    """Ratios per system and engine arm. A repeat counts only with two valid legs of the arm and two of stock."""
    res, void = {}, [dict(n=r["n"], system=r["system"], arm=r["arm"], rep=r["rep"], why=r.get("why")) for r in legs if not r["ok"] and not r.get("external")]
    again = [dict(n=r["n"], system=r["system"], arm=r["arm"], rep=r["rep"], why=r["why"], ns_day=r.get("ns_day")) for r in legs if r.get("external")]
    timed = [r for r in legs if r["rep"] > 0]
    caps = sorted({w for r in timed for w in (r.get("gpu") or {}).get("power_limit_w", [])})
    for sysk in meta["systems"]:
        for arm, ref in [(x, "s2") for x in meta["arms"] if x != "s2"] + [(x, "s4") for x in meta["arms"] if x in ("m3a", "m3b") and "s4" in meta["arms"]]:
            key, rows = f"{sysk}/{arm}" + ("" if ref == "s2" else "/s4"), []
            for rep in range(1, meta["reps"] + 1):
                g = {x: [r for r in timed if r["ok"] and r["system"] == sysk and r["arm"] == x and r["rep"] == rep] for x in (ref, arm)}
                if len(g[ref]) == 2 and len(g[arm]) == 2:
                    s, e = ([r["ns_day"] for r in g[x]] for x in (ref, arm))
                    rows.append(dict(rep=rep, stock=s, engine=e, ratio=statistics.mean(e) / statistics.mean(s),
                                     shortest_window_s=min(r["wall_s"] for x in g.values() for r in x),
                                     host_busy=max(r["host"]["cpu_busy"] for x in g.values() for r in x)))
            if not rows:
                res[key] = dict(status="NOT-RUN", reps=0, stock_arm=ref)
                continue
            q = [r["ratio"] for r in rows]
            st, en = [v for r in rows for v in r["stock"]], [v for r in rows for v in r["engine"]]
            res[key] = dict(
                stock_arm=ref, status="OK" if len(rows) == meta["reps"] else "INCOMPLETE", reps=len(rows), ratio=statistics.median(q), ratio_min=min(q),
                ratio_max=max(q), ratio_worst_case=min(en) / max(st), engine_ns_day=statistics.median(en), stock_ns_day=statistics.median(st),
                stock_spread=max(st) / min(st) - 1, engine_spread=max(en) / min(en) - 1, shortest_window_s=min(r["shortest_window_s"] for r in rows),
                host_busy_max=max(r["host_busy"] for r in rows), rows=rows)
    return dict(schema=SCHEMA, kind="paired-timing", engine_sha256=meta["engine"]["sha256"], engine=meta["engine"], stock=meta["stock"],
                layout=meta["layout"], profile=meta["profile"], reps=meta["reps"], power_limit_w=caps, configs=res, void_legs=void, disturbed_legs=again,
                legs=len(legs), complete=bool(res) and all(r["status"] == "OK" for r in res.values()) and len(caps) <= 1)


def cmd_score(a):
    out = Path(a.out)
    meta = json.loads((out / "meta.json").read_text())
    legs = [json.loads(x) for x in (out / "legs.jsonl").read_text().splitlines()]
    r = score(meta, legs)
    r["legs_sha256"] = sha256(out / "legs.jsonl")
    (out / "receipt.json").write_text(json.dumps(r, indent=1) + "\n")
    print(f"\n{'config':13s} {'engine':>9s} {'stock':>9s} {'ratio':>7s}  {'range':>13s} {'worst':>6s} {'stock spread':>12s} {'window':>7s} {'host busy':>9s}")
    for k, v in r["configs"].items():
        print(f"{k:13s} " + (f"{v['engine_ns_day']:9.1f} {v['stock_ns_day']:9.1f} {v['ratio']:6.3f}x  {v['ratio_min']:.3f}-{v['ratio_max']:.3f} "
              f"{v['ratio_worst_case']:6.3f} {v['stock_spread']*100:10.1f} % {v['shortest_window_s']:5.0f} s {v['host_busy_max']*100:7.0f} %"
              if v["reps"] else v["status"]))
    print(f"legs {r['legs']}, void {len(r['void_legs'])}, power limit {r['power_limit_w']} W, complete: {r['complete']}")
    return 0 if r["complete"] else 1


# ------------------------------------------------------------------------------------------------- self-test
FAKE = r'''
import json, pathlib, sys, time
kind, out, arm, sysk, nsteps, warm = sys.argv[1:7]
out = pathlib.Path(out); nsteps = int(nsteps); warm = int(warm)
cfg = json.loads((pathlib.Path(__file__).with_name("fake.json")).read_text())
f = cfg.get(arm, {}); us = f.get("us", 100.0); time.sleep(0.02)
dt = {"s2": .002, "s4": .004, "m1": .002, "m2": .002, "m3a": .004, "m3b": .004}[arm]
if kind == "stock":
    steps = nsteps - warm + 1; wall = steps*us*1e-6; ns = steps*dt*1e-3/wall*86400*f.get("lie", 1.0)
    dtp = f.get("dt", dt); lo, li = f.get("lincs", [6, 2] if dt > .003 else [4, 1])
    (out/"leg.log").write_text(f"   dt                             = {dtp}\n   lincs-order                    = {lo}\n   lincs-iter                     = {li}\nGMX_CUDA_GRAPH environment variable is detected. The experimental CUDA Graphs feature will be used\n"
      f"               Core t (s)   Wall t (s)        (%)\n       Time:     {wall*8:.3f}      {wall:.3f}      800.0\n                 (ns/day)    (hour/ns)\nPerformance:     {ns:.3f}        0.010\nFinished mdrun on rank 0 Wed\n")
else:
    steps = nsteps - warm; wall = steps*us*1e-6
    if f.get("rc"): sys.exit(f["rc"])
    print(f"RUN COMPLETE (bench): meas_steps={steps} wall={wall:.3f} s | {us:.2f} us/step | {steps*dt*1e-3/wall*86400:.2f} ns/day | missed=0")
    s = dict(status="OK", npme=2 if arm in ("m2", "m3b") else 1, hmr=arm.startswith("m3"), dt=dt, natoms=21089 if sysk == "ddao" else 21054, nstlist=40 if dt > .003 else 100, prune_stride=5,
             lincs_order=6 if dt > .003 else 4, lincs_iter=2 if dt > .003 else 1, audit_enabled=False, overflow_flags=0, constraint_warnings=0)
    s.update(f.get("summary", {})); (out/"run_summary.json").write_text(json.dumps(s))
d = f.get("disturb")
if d:  # readings of the card: the first attempt of every timed leg is disturbed, or all attempts
    hit = out.name.endswith("_r1") or d == "always"; now = time.time()
    ts = lambda t: time.strftime("%Y/%m/%d %H:%M:%S.", time.gmtime(t)) + "%03d" % int(t % 1 * 1000)
    rows = [now - 6 + .5*i for i in range(11)]; slow = lambda i: hit and d != "two" and i > 5
    (out/"gpu.csv").write_text("timestamp,clocks.mem,pstate\n" + "".join("%s, %d, %s\n" % (ts(t), 810 if slow(i) else 10801, "P5" if slow(i) else "P2") for i, t in enumerate(rows)))
    (out/"apps.csv").write_text("".join("%s, 7\n" % ts(t) + ("%s, 7\n" % ts(t) if hit and d == "two" and i == 2 else "") for i, t in enumerate(rows[::2])))
'''


def cmd_selftest(a):
    tmp = Path(tempfile.mkdtemp(prefix="aa_v2_abba_"))
    fails = []

    def case(tag, cfg, expect, arms="s2,s4,m1,m2,m3a,m3b", reps=1, busy=0):
        busy = [busy]
        d = tmp / tag
        d.mkdir()
        (d / "fake.py").write_text(FAKE)
        (d / "fake.json").write_text(json.dumps(cfg))
        (d / "engine").write_text("x")
        b = build_parser().parse_args(["run", "--out", str(d / "o"), "--engine", f"fake:{d/'engine'}", "--arms", arms, "--reps", str(reps),
                                       "--systems", "ddao", "--lock", str(d / "lock"), "--busy-pause", "0"])
        b.fake = str(d / "fake.py")
        # the stand-ins report a wall time far above the real one; the plausibility check needs elapsed >= wall
        old = globals()["run_leg"]

        def patched(rec, cmd, out, aa, fake=None):
            if busy[0]:
                busy[0] -= 1
                raise CardBusy("the card is busy without the lock")
            old(rec, cmd, out, aa, fake)
            rec["elapsed_s"] = 1e9
            return rec
        globals()["run_leg"] = patched
        try:
            with open(os.devnull, "w") as nul:
                so, sys.stdout = sys.stdout, nul
                try:
                    rc = cmd_run(b)
                finally:
                    sys.stdout = so
        finally:
            globals()["run_leg"] = old
        r = json.loads((d / "o" / "receipt.json").read_text())
        try:
            expect(rc, r)
            print(f"  ok    {tag}")
        except AssertionError as e:
            fails.append(tag)
            print(f"  FAIL  {tag}: {e}")

    # the lock: a holder of 0.4 s is waited for, a longer one is given up on after the limit
    lock = tmp / "l"
    with subprocess.Popen(["flock", str(lock), "sleep", "0.4"]), open(lock, "a+") as lk:
        time.sleep(0.1)
        t0, why = time.monotonic(), ""
        try:
            take_lock(lk, 0.1)
        except LegError as e:
            why = str(e)
        take_lock(lk, 5)
        ok = "stayed locked" in why and 0.15 < time.monotonic() - t0 < 2
    print(f"  {'ok   ' if ok else 'FAIL '} lock queue")
    if not ok:
        fails.append("lock queue")

    base = {"s2": {"us": 150.0}, "s4": {"us": 150.0}, "m1": {"us": 75.0}, "m2": {"us": 60.0}, "m3a": {"us": 75.0}, "m3b": {"us": 60.0}}

    def good(rc, r):
        want = {"ddao/m1": 2.0, "ddao/m2": 2.5, "ddao/m3a": 4.0, "ddao/m3b": 5.0, "ddao/s4": 2.0, "ddao/m3a/s4": 2.0, "ddao/m3b/s4": 2.5}
        assert rc == 0 and r["complete"], (rc, r["void_legs"])
        for k, v in want.items():
            assert abs(r["configs"][k]["ratio"] / v - 1) < 2e-3, (k, r["configs"][k]["ratio"])

    def void(arm, text):
        def f(rc, r):
            assert rc == 1 and not r["complete"], "accepted"
            assert any(v["arm"] == arm and text in v["why"] for v in r["void_legs"]), r["void_legs"][:2]
            assert r["configs"].get(f"ddao/{arm}", {}).get("reps", 0) == 0, "a void arm got a ratio"
        return f

    def mod(arm, **kw):
        c = json.loads(json.dumps(base))
        c[arm].update(kw)
        return c
    case("ratios", base, good, reps=2)
    case("mode_ignored_npme", mod("m2", summary={"npme": 1}), void("m2", "npme"), arms="s2,m2")
    case("mode_ignored_dt", mod("m3a", summary={"dt": 0.002}), void("m3a", "dt="), arms="s2,m3a")
    case("mode_ignored_hmr", mod("m3a", summary={"hmr": False}), void("m3a", "hmr"), arms="s2,m3a")
    case("one_lincs_iteration_at_4fs", mod("m3a", summary={"lincs_iter": 1}), void("m3a", "lincs_iter"), arms="s2,m3a")
    case("other_nstlist", mod("m1", summary={"nstlist": 25}), void("m1", "list settings"), arms="s2,m1")
    case("counter", mod("m1", summary={"constraint_warnings": 3}), void("m1", "counters"), arms="s2,m1")
    case("missed_pairs", mod("m1", summary={"audit_enabled": True, "missed_pairs": 1, "dup_pairs": 0, "core_violations": 0}), void("m1", "counters"), arms="s2,m1")
    case("void_status", mod("m1", summary={"status": "VOID"}), void("m1", "status"), arms="s2,m1")
    case("crash", mod("m1", rc=3), void("m1", "rc=3"), arms="s2,m1")
    case("wrong_atoms", mod("m1", summary={"natoms": 21054}), void("m1", "natoms"), arms="s2,m1")

    def repeated(text, rc_want=0):
        def f(rc, r):
            assert rc == rc_want and r["complete"] == (rc_want == 0) and not r["void_legs"], (rc, r["void_legs"][:1])
            assert r["disturbed_legs"] and all(text in v["why"] and v["ns_day"] for v in r["disturbed_legs"]), r["disturbed_legs"][:1]
            assert rc_want or (len(r["disturbed_legs"]) == 2 and abs(r["configs"]["ddao/m1"]["ratio"] / 2 - 1) < 2e-3), len(r["disturbed_legs"])
        return f
    case("card_slowed_down", mod("s2", disturb="p5"), repeated("power state P5 with its memory at 810"), arms="s2,m1")
    case("second_program", mod("m1", disturb="two"), repeated("2 programs"), arms="s2,m1")
    case("always_slowed_down", mod("s2", disturb="always"), repeated("power state P5", 1), arms="s2,m1")

    def after_waiting(rc, r):
        assert rc == 0 and r["complete"] and r["legs"] == 6, (rc, r["legs"])
    case("card_busy_twice", base, after_waiting, arms="s2,m1", busy=2)

    def stock_bad(rc, r):
        assert rc == 1 and all(v["reps"] == 0 for v in r["configs"].values()), "accepted a bad stock leg"
    case("stock_wrong_dt", mod("s2", dt=0.004), stock_bad, arms="s2,m1")
    case("stock_4fs_with_old_lincs", mod("s4", lincs=[4, 1]), void("s4", "LINCS"), arms="s2,s4,m3a")
    case("stock_printed_speed_off", mod("s2", lie=1.02), stock_bad, arms="s2,m1")
    # order of the timed legs is mirrored
    arms = ["s2", "m1", "m2"]
    legs = [json.loads(x) for x in (tmp / "ratios" / "o" / "legs.jsonl").read_text().splitlines()]
    o = [r["arm"] for r in legs if r["rep"] == 1]
    if o != o[::-1] or o[0] != "s2":
        fails.append("order")
    a1 = engine_args("ddao", "m3b", 1000, 100, 25, [])
    want = {"--dt": "0.004", "--npme": "2", "--nsttcouple": "50", "--nstenergy": "2500", "--solute-xtc-every": "500"}
    if any(a1[a1.index(k) + 1] != v for k, v in want.items()) or "--hmr" not in a1 or "--hmr" in engine_args("ddao", "m1", 1000, 100, 25, []):
        fails.append("engine_args")
    shutil.rmtree(tmp)
    del arms
    print("selftest", "FAIL " + ", ".join(fails) if fails else "PASS (21 checks)")
    return 1 if fails else 0


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def kv(s):
        return dict(x.split("=", 1) for x in s.split(";") if x)
    for name in ("run", "stock-probe", "score"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        if name == "score":
            continue
        q.add_argument("--lock", default=str(LOCK))
        q.add_argument("--lock-wait", type=float, default=900)
        q.add_argument("--busy-pause", type=float, default=15.0, help="seconds to wait, without the lock, when the card is in use although the lock is free")
        q.add_argument("--retries", type=int, default=40)
        q.add_argument("--max-hold", type=float, default=58)
        q.add_argument("--ntomp", type=lambda s: [int(x) for x in s.split(",")], default=[4, 6, 8, 12, 16] if name != "run" else [8])
        q.set_defaults(fake=None)
        if name == "stock-probe":
            q.add_argument("--system", default="ddao", choices=list(SYSTEMS))
            q.add_argument("--window", type=float, default=8.0)
            continue
        q.add_argument("--engine", required=True, help="bin:FILE, image:TAG or sif:FILE")
        q.add_argument("--profile", default="dev", choices=list(PROFILES))
        q.add_argument("--reps", type=int, default=0)
        q.add_argument("--systems", type=lambda s: s.split(","), default=["ddao", "w7018"])
        q.add_argument("--arms", type=lambda s: s.split(","), default=["s2", "s4", "m1", "m2", "m3a", "m3b"])
        q.add_argument("--layout", help="stock_layout.json of stock-probe")
        q.add_argument("--no-graph", action="store_true")
        add_list_options(q)
        q.add_argument("--engine-args", default="")
        q.add_argument("--mode-args", type=kv, default={}, help="m1=--flag value;m3a=...")
        q.add_argument("--engine-env", type=kv, default={}, help="NAME=value;NAME=value")
    sub.add_parser("selftest")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd == "run":
        unknown = [x for x in a.arms if x not in STOCK_ARMS and x not in ENGINE_ARMS]
        if unknown or a.arms[0] != "s2":
            raise SystemExit(f"--arms starts with s2 and uses {list(STOCK_ARMS) + list(ENGINE_ARMS)}")
    return {"run": cmd_run, "stock-probe": cmd_probe, "score": cmd_score, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
