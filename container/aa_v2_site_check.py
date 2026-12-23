#!/usr/bin/env python3
"""VERA (0.3): the same short check of a released AA-V2 .sif on every site. Python 3.6, standard library only.

  aa_v2_site_check.py --site rtx4080|expanse|euler --sif FILE.sif --inputs DIR --out DIR [--lanes 3] [--lock FILE] [--stock-sif FILE.sif]
  aa_v2_site_check.py --pack DIR        collect the inputs (on the workstation), about 7 MB
  aa_v2_site_check.py --selftest        the logic with a stand-in for the engine, no GPU

1 SHA-256 of the .sif as read on this site, card, driver
2 one run per mode (2 fs, 2 fs with PME every 2nd step, 4 fs, 4 fs with PME every 2nd step), list audit on
3 --lanes runs at the same time on the one card, in production mode: the audit of the checked modes adds kernels to the graph. Last week's crash with
  three programs on Euler's cards came about once per 372,000 steps, so 1.2 million steps would have shown it with 96 % probability.
  On the workstation, where the lock must not be held for a minute, use --lane-steps 100000
4 SIGTERM in the middle of a run: exit 99, then resume to the target step through the container's launcher
5 Xid events of the card during all of it (NVML)
6 the raw files of one G0 evaluation (DDAO, 2 fs) and of 12 steps of Mode 2 in OUT/lyra, laid out as by LYRA's run_engine.py. On the workstation, in gmx5x-aa:
    bash .work/lyra/v2/score_all.sh OUT/lyra NEW_DIR
    python3 -B src/aa_fp64_md.py follow --top .work/aa_inputs/ddao/SURF74__q0__pH4p8-AA.top --spots OUT/lyra/fwd_ddao_m2 --npme 2 --out NEW_DIR/follow.json
A run counts as clean with exit 0, status OK, zero missed pairs, flags and constraint warnings, and sane energies: a run that
blew up can be fast and have all counters at zero. The result, OUT/site_<site>.json, is what aa_v2_release_qual_gate.py reads.

With --stock-sif the job also times all modes against stock GROMACS on this card (about 18 min): short runs find stock's fastest settings, then
every program runs twice in mirrored order. Stock is the GROMACS 2028.0-dev inside the released gmx5x V76.1b container, which has code for all
cards and whose own engine is off by default. The result is OUT/timing_<site>.json.
"""
import argparse
import csv
import ctypes
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

LAUNCHER = "/opt/gmx5x_aa/bin/gmx5x_aa_hpc_run.sh"
SYSTEMS = {"ddao": ("--full-ddao", "pre_em.gro", -278668.0), "w7018": ("--water-only", "w7018.gro", -278700.0)}
MODES = {"m1": (0.002, 1, False), "m2": (0.002, 2, False), "m3a": (0.004, 1, True), "m3b": (0.004, 2, True)}
LINCS = {0.002: (4, 1), 0.004: (6, 2)}  # order, iterations: with one iteration the solute heats up at 4 fs
LISTS = {0.002: ("25", "5"), 0.004: ("10", "5")}  # steps between list builds and prunes, as in aa_v2_abba.py
LANES = (("ddao", "m1"), ("ddao", "m3a"), ("w7018", "m1"), ("w7018", "m3b"))
COUNTERS = ("missed_pairs", "overflow_flags", "constraint_warnings")
ENGINE = "/opt/gmx5x_aa/bin/gmx5x_aa_v2"
STOCK_GMX = "/opt/gmx5x/v76/bin/gmx"
STOCK = {"s2": (0.002, "nvt.tpr"), "s4": (0.004, "nvt_hmr4.tpr")}
ARMS = ("s2", "s4", "m1", "m2", "m3a", "m3b")
CADENCE_PS = (("nstcalcenergy", 2.0), ("nstenergy", 10.0), ("nstlog", 100.0), ("nsttcouple", 0.2), ("nstcomm", 0.2))  # as in aa_v2_abba.py
DONE = re.compile(r"^RUN COMPLETE \([^)]*\): meas_steps=(\d+) wall=([0-9.]+) s", re.M)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def card_index():
    """The card of this job: the number in CUDA_VISIBLE_DEVICES, or 0 when the scheduler shows only one card."""
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return int(v) if v.isdigit() else 0


def output(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    return p.stdout.strip() if p.returncode == 0 else ""


class XidWatch(threading.Thread):
    """Counts critical Xid events of the first visible card. count stays None where NVML offers no events (WSL2)."""

    class Event(ctypes.Structure):
        _fields_ = [("device", ctypes.c_void_p), ("type", ctypes.c_ulonglong), ("data", ctypes.c_ulonglong), ("gi", ctypes.c_uint), ("ci", ctypes.c_uint)]

    def __init__(self):
        threading.Thread.__init__(self, daemon=True)
        self.count, self.codes, self.stop = None, [], False
        try:
            self.n = ctypes.CDLL("libnvidia-ml.so.1")
            dev, self.set = ctypes.c_void_p(), ctypes.c_void_p()
            self.wait = self.n.nvmlEventSetWait_v2  # looked up here: a missing function must not look like "no events"
            if self.n.nvmlInit_v2() == 0 and self.n.nvmlDeviceGetHandleByIndex_v2(card_index(), ctypes.byref(dev)) == 0 and self.n.nvmlEventSetCreate(ctypes.byref(self.set)) == 0 \
                    and self.n.nvmlDeviceRegisterEvents(dev, ctypes.c_ulonglong(8), self.set) == 0:
                self.count = 0
        except (OSError, AttributeError):
            pass

    def run(self):
        while self.count is not None and not self.stop:
            e = self.Event()
            if self.wait(self.set, ctypes.byref(e), 500) == 0:
                self.count += 1
                self.codes.append(int(e.data))


class Card(threading.Thread):
    """Reads the card during a timed run: (time, power state, core and memory clock, power, power limit, temperature, programs on the card)"""

    def __init__(self):
        threading.Thread.__init__(self, daemon=True)
        self.rows, self.stop = [], False

    def run(self):
        q = ["nvidia-smi", "-i", str(card_index()), "--format=csv,noheader,nounits"]
        while not self.stop:
            now, g = time.time(), output(q + ["--query-gpu=pstate,clocks.sm,clocks.mem,power.draw,enforced.power.limit,temperature.gpu"])
            if g:
                self.rows.append([now] + [x.strip() for x in g.splitlines()[0].split(",")] + [len(output(q + ["--query-compute-apps=pid"]).splitlines())])
            time.sleep(1.0)

    def problem(self, begin, end):
        """Why the speed between two times is not the card's own, or None. It looks at the card only, never at the speed."""
        rows = [r for r in self.rows if begin <= r[0] <= end]
        slow = [r for r in rows if r[1] not in ("P0", "P1", "P2")]
        if slow:
            return "power state %s, memory at %s MHz in %d of %d readings" % (slow[0][1], slow[0][3], len(slow), len(rows))
        if any(r[7] > 1 for r in rows):
            return "%d programs computed on the card" % max(r[7] for r in rows)
        return None


class Site:
    def __init__(self, a):
        self.a, self.runs, self.legs, self.card_class = a, [], [], Card
        self.tool = shutil.which("apptainer") or shutil.which("singularity")
        self.env = dict(x.split("=", 1) for x in a.engine_env.split(";") if x)
        self.mode_args = dict(x.split("=", 1) for x in a.mode_args.split(";") if x)

    def command(self, sysk, mode, steps, out, audited=True):
        dt, npme, hmr = MODES[mode]
        flag, gro, _ = SYSTEMS[sysk]
        e = str(int(round(0.2 / dt)))
        args = ["mdrun", "--mode", "g2-nvt" if audited else "md", flag, "--dir", "/in", "--gro", gro, "--trr", "/start/start.trr", "--nsteps", str(steps), "--dt", "%g" % dt, "--npme", str(npme),
                "--nstlist", LISTS[dt][0], "--prune", LISTS[dt][1], "--nstcalcenergy", e, "--nstenergy", e, "--nsttcouple", e, "--nstcomm", e, "--nstlog", str(int(round(100 / dt))),
                "--checkpoint", "/w/state.cpt", "--out-dir", "/w"] + (["--hmr"] if hmr else []) + ["--lincs-order", str(LINCS[dt][0]), "--lincs-iter", str(LINCS[dt][1])] + self.mode_args.get(mode, "").split()
        if self.a.fake:
            return [sys.executable, self.a.fake, out] + args
        return self.inside(self.a.sif, sysk, out, self.env, "%s_start%d" % (sysk, 4 if hmr else 2)) + [LAUNCHER] + args

    def inside(self, sif, inputs, out, env, start=None):
        """The start of a command line that runs a program inside a container with /in, /start and the output folder /w."""
        env = dict(env)
        if os.environ.get("CUDA_VISIBLE_DEVICES"):
            env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
        c = [self.tool, "exec", "--nv", "--cleanenv", "--contain", "--no-home", "--bind", "%s:/in:ro" % os.path.join(self.a.inputs, inputs), "--bind", "%s:/w" % out, "--pwd", "/w"]
        if os.path.exists("/dev/dxg"):  # WSL2: --nv alone does not reach the card
            c += ["--bind", "/dev/dxg", "--bind", "/usr/lib/wsl:/usr/lib/wsl:ro"]
        if start:
            c += ["--bind", "%s:/start:ro" % os.path.join(self.a.inputs, start)]
        for k, v in sorted(env.items()):
            c += ["--env", "%s=%s" % (k, v)]
        return c + [sif]

    def start(self, name, sysk, mode, steps, log="console.txt", audited=True):
        out = os.path.join(self.a.out, name)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, log), "wb") as f:
            return out, subprocess.Popen(self.command(sysk, mode, steps, out, audited), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def judge(self, name, sysk, mode, out, rc, steps, log="console.txt", audited=True):
        """The row of one finished run; rc becomes a text if the exit code was 0 but the result is not usable."""
        r = dict(name=name, system=sysk, mode=mode, rc=rc, steps=steps, audited=audited)
        try:
            with open(os.path.join(out, "run_summary.json")) as f:
                s = json.load(f)
            r.update({k: s.get(k) for k in COUNTERS + ("status", "npme", "hmr", "dt", "lincs_order", "lincs_iter", "sm", "nstlist", "water_mode")})
            dt, npme, hmr = MODES[mode]
            with open(os.path.join(out, log), errors="replace") as f:
                m = DONE.findall(f.read())
            r["measured_steps"], r["wall_s"] = int(m[-1][0]), float(m[-1][1])
            with open(os.path.join(out, "energies.csv")) as f:
                rows = list(csv.DictReader(f))
            half = rows[len(rows) // 2:]
            t, u = (sum(float(x[k]) for x in half) / len(half) for k in ("Temperature", "Potential"))
            r.update(temperature=round(t, 2), potential=round(u, 1), last_step=int(float(rows[-1]["step"])))
            if rc == 0:
                if s.get("status") != "OK" or s.get("npme") != npme or bool(s.get("hmr")) != hmr or abs(float(s.get("dt") or 0) - dt) > 1e-8 \
                        or (s.get("lincs_order"), s.get("lincs_iter")) != LINCS[dt]:
                    r["rc"] = "another mode ran, or status is not OK"
                elif abs(t - 300) > 5 or abs(u / SYSTEMS[sysk][2] - 1) > 0.005:
                    r["rc"] = "energies are not those of this system"
                elif r["last_step"] != steps:
                    r["rc"] = "stopped before the target step"
        except (OSError, ValueError, KeyError, IndexError, ZeroDivisionError) as e:
            r["rc"] = rc if rc else "no usable output: %s" % e
        self.runs.append(r)
        self.say("%-14s rc=%s T=%s U=%s %s" % (name, r["rc"], r.get("temperature"), r.get("potential"), " ".join("%s=%s" % (k, r.get(k)) for k in COUNTERS)))
        return r

    def say(self, text):
        if not self.a.quiet:
            print(text, flush=True)

    def locked(self, fn):
        if not self.a.lock:
            return fn()
        with open(self.a.lock, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            return fn()

    def finish(self, p, limit):
        try:
            return p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            return "not finished within its time limit"

    def single(self, mode):
        out, p = self.start(mode, "ddao", mode, self.a.steps)
        return self.judge(mode, "ddao", mode, out, self.finish(p, self.a.limit), self.a.steps)

    def parallel(self):
        a = self.a
        end = time.time() + a.limit * (1 if a.lock else 4)  # one deadline for all of them, or they could hold the lock for several limits
        jobs = [("lane%d_%s_%s" % (i, s, m), s, m) for i, (s, m) in enumerate((LANES * 3)[:a.lanes])]
        ps = [(j,) + self.start(j[0], j[1], j[2], a.lane_steps, audited=False) for j in jobs]
        rcs = [self.finish(p, max(0.1, end - time.time())) for _, _, p in ps]
        return [self.judge(j[0], j[1], j[2], out, rc, a.lane_steps, audited=False) for (j, out, _), rc in zip(ps, rcs)]

    def resume(self, rate):
        """Stop after about a third of a run of about 25 s, then let the launcher resume it."""
        target = max(1, int(rate * 25 / 1000)) * 1000

        def first():
            out, p = self.start("resume", "ddao", "m1", target, "stop.txt")
            begin = time.time()
            while not os.path.exists(os.path.join(out, "state.cpt")) and p.poll() is None and time.time() - begin < 60:
                time.sleep(0.05)  # the engine writes a first checkpoint when it is ready; a container can need long to start
            time.sleep(self.a.stop_after)
            p.send_signal(signal.SIGTERM)
            return out, self.finish(p, 60)
        out, rc1 = self.locked(first)

        def second():
            _, p = self.start("resume", "ddao", "m1", target, "resume.txt")
            return self.finish(p, self.a.limit)
        have = os.path.exists(os.path.join(out, "state.cpt"))
        r = self.judge("resume", "ddao", "m1", out, self.locked(second), target, "resume.txt")
        # steps done by the second process alone tell whether it really went on from the checkpoint
        done = r.get("measured_steps") or 0
        return dict(stopped_rc=rc1, checkpoint_written=have, resumed_rc=r["rc"], checkpoint_step=target - done, final_step=r.get("last_step"), target_step=target)

    def for_lyra(self, sif_sha):
        """Two short runs from LYRA's start frame, for her scorers: G0 runs the kernels of steps with energies, and steps 3-5 and 8-11 of the 12-step run of Mode 2 run the shared launch of
        plain steps (notes/AA_V2_SOLUTE_HMR_CONTRACT.md, section 4). True if both wrote their files."""
        rows, base = [], [SYSTEMS["ddao"][0], "--gro", SYSTEMS["ddao"][1], "--dir", "/in", "--trr", "/start/start.trr", "--dt", "0.002"]
        rest = ["--prune", LISTS[0.002][1], "--nstlist", LISTS[0.002][0], "--lincs-order", str(LINCS[0.002][0]), "--lincs-iter", str(LINCS[0.002][1])]
        for name, mode, npme, more, last in (("g0_ddao_m1", "m1", "1", ["--mode", "g0"], "g0_step01.trr"),
                                             ("fwd_ddao_m2", "m2", "2", ["--mode", "g1-nve", "--nsteps", "12", "--spot-steps", "0,1,2,6,7,12"], "spot_12.trr")):
            out = os.path.join(self.a.out, "lyra", name)
            os.makedirs(out)
            args = base + ["--npme", npme] + rest + more + ["--out-dir", "/w"]
            c = [sys.executable, self.a.fake, out] if self.a.fake else self.inside(self.a.sif, "ddao", out, self.env, "ddao_g0") + [ENGINE]
            with open(os.path.join(out, "log.txt"), "wb") as f:
                rc = self.finish(subprocess.Popen(c + args, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL), self.a.limit / 2.0)
            rows.append(dict(name=name, system="ddao", mode=mode, rc=rc, args=args, written=os.path.exists(os.path.join(out, last))))
            self.say("%-14s rc=%s, files %s" % (name, rc, "written" if rows[-1]["written"] else "MISSING"))
        ok = all(r["rc"] == 0 and r["written"] for r in rows)
        with open(os.path.join(self.a.out, "lyra", "runs.json"), "w") as f:
            json.dump(dict(engine=dict(kind="sif", path=os.path.basename(self.a.sif), sha256=sif_sha), env=self.env, tool_sha256=sha256(os.path.abspath(__file__)), rows=rows, ok=ok), f, indent=1)
        return ok

    def check(self):
        a = self.a
        if not a.fake and not os.path.exists(os.path.join(a.inputs, "ddao_g0", "start.trr")):
            sys.exit("%s was packed by an older version of this script" % a.inputs)
        os.makedirs(a.out)
        res = dict(schema="vera.aa_v2.site/1", site=a.site, sif_sha256=sha256(a.sif), tool_sha256=sha256(os.path.abspath(__file__)), started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   card=output(["nvidia-smi", "-i", str(card_index()), "--query-gpu=name,driver_version", "--format=csv,noheader"]).splitlines()[:1], mode_args=self.mode_args, engine_env=self.env)
        w = XidWatch()
        w.start()
        res["lyra_files"] = self.locked(lambda: self.for_lyra(res["sif_sha256"]))
        rows = [self.locked(lambda m=m: self.single(m)) for m in MODES]
        if a.lanes > 1:
            self.locked(self.parallel)
        rate = next((r["measured_steps"] / r["wall_s"] for r in rows if r["rc"] == 0 and r["mode"] == "m1"), None)
        res["resume"] = self.resume(rate) if rate else dict(why="Mode 1 did not run")
        time.sleep(1.0)
        w.stop = True
        sms = sorted({f"sm_{r['sm']}" if str(r.get("sm")).isdigit() else str(r.get("sm")) for r in self.runs})  # the engine writes the number 89
        res.update(arch=sms[0] if len(sms) == 1 else sms, runs=self.runs, parallel_lanes=a.lanes, xid_events=w.count, xid_codes=w.codes, xid_watch="NVML" if w.count is not None else "not supported here")
        res["clean"] = all(r["rc"] == 0 and all(r.get(k) == 0 for k in COUNTERS if r["audited"] or k != "missed_pairs") for r in self.runs) and not w.count and res["resume"].get("stopped_rc") == 99 and res["lyra_files"]
        path = os.path.join(a.out, "site_%s.json" % a.site)
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        self.say("resume %s\nXid events %s\n%s: %s" % (res["resume"], w.count, "CLEAN" if res["clean"] else "NOT CLEAN", path))
        return 0 if res["clean"] else 1


    # ---------------------------------------------------------------------------------------------- paired timing against stock
    def timed_command(self, sysk, arm, steps, warm, layout, out):
        if arm in STOCK:
            threads, graph, pin = layout
            args = ["mdrun", "-s", "/in/" + STOCK[arm][1], "-deffnm", "leg", "-nsteps", str(steps), "-resetstep", str(warm), "-ntmpi", "1", "-ntomp", str(threads), "-pin", "on" if pin else "off", "-nb", "gpu",
                    "-pme", "gpu", "-pmefft", "gpu", "-update", "gpu", "-bonded", "gpu" if sysk == "ddao" else "cpu", "-notunepme", "-noconfout"]
            head = [STOCK_GMX]
            c = None if self.a.fake else self.inside(self.a.stock_sif, sysk + "_stock", out, dict({"GMX_MAXBACKUP": "-1"}, **({"GMX_CUDA_GRAPH": "1"} if graph else {})))
        else:
            dt, npme, hmr = MODES[arm]
            args = ["--mode", "bench", SYSTEMS[sysk][0], "--dir", "/in", "--gro", SYSTEMS[sysk][1], "--trr", "/start/start.trr", "--nsteps", str(steps), "--dt", "%g" % dt, "--npme", str(npme),
                    "--warmup-epochs", str(max(1, int(round(warm / float(LISTS[dt][0]))))), "--out-dir", "/w"] + (["--hmr"] if hmr else []) + ["--lincs-order", str(LINCS[dt][0]), "--lincs-iter", str(LINCS[dt][1])]
            for k, ps in CADENCE_PS:
                args += ["--" + k, str(int(round(ps / dt)))]
            args += (["--solute-xtc-every", str(int(round(2.0 / dt)))] if sysk == "ddao" else []) + ["--nstlist", LISTS[dt][0], "--prune", LISTS[dt][1]] + self.mode_args.get(arm, "").split()
            head = [ENGINE]
            c = None if self.a.fake else self.inside(self.a.sif, sysk, out, self.env, "%s_start%d" % (sysk, 4 if hmr else 2))
        return ([sys.executable, self.a.fake, out] if self.a.fake else c + head) + args

    @staticmethod
    def read_stock(out, dt, steps, warm):
        with open(os.path.join(out, "leg.log"), errors="replace") as f:
            t = f.read()
        said = dict(re.findall(r"(?m)^\s*(dt|lincs-order|lincs-iter)\s*=\s*(\S+)\s*$", t))
        if "Finished mdrun on rank 0" not in t or re.search(r"(?mi)^Fatal error|LINCS WARNING", t):
            raise ValueError("stock did not finish cleanly")
        if (float(said["dt"]), int(said["lincs-order"]), int(said["lincs-iter"])) != (dt,) + LINCS[dt]:
            raise ValueError("stock ran with %s" % said)
        with open(os.path.join(out, "console.txt"), errors="replace") as f:
            if "GMX5X_" in t + f.read():  # every line that the container's own engine prints has this mark
                raise ValueError("the gmx5x engine was on, this is not stock")
        if "update and constrain coordinates on the GPU" not in t:
            raise ValueError("stock did not update on the card")
        wall = float(re.findall(r"(?m)^\s*Time:\s+[\d.]+\s+([\d.]+)\s+[\d.]+\s*$", t)[-1])
        return dict(steps=steps - warm + 1, wall_s=wall, printed=float(re.findall(r"(?m)^Performance:\s+([\d.]+)", t)[-1]), version=re.search(r"(?m)^GROMACS version:\s*(\S+)", t).group(1),
                    lists=[x.strip() for x in re.findall(r"(?m)^\s*(?:outer|inner) list:.*|^\s*updated every.*", t)][:2], graph=bool(re.search(r"(?i)cuda graph", t)))

    @staticmethod
    def read_engine(out, arm):
        with open(os.path.join(out, "run_summary.json")) as f:
            s = json.load(f)
        dt, npme, hmr = MODES[arm]
        if s.get("status") != "OK" or s.get("npme") != npme or bool(s.get("hmr")) != hmr or abs(float(s.get("dt") or 0) - dt) > 1e-8 or (s.get("lincs_order"), s.get("lincs_iter")) != LINCS[dt]:
            raise ValueError("another mode ran, or status is not OK")
        if s.get("overflow_flags") != 0 or s.get("constraint_warnings") != 0:
            raise ValueError("flags %s, constraint warnings %s" % (s.get("overflow_flags"), s.get("constraint_warnings")))
        with open(os.path.join(out, "console.txt"), errors="replace") as f:
            t = f.read()
        m = DONE.findall(t)
        return dict(steps=int(m[-1][0]), wall_s=float(m[-1][1]), printed=float(re.findall(r"us/step \| ([\d.]+) ns/day", t)[-1]), summary={k: v for k, v in s.items() if isinstance(v, (bool, int, float, str)) or k == "grid"})

    def leg(self, sysk, arm, rep, steps, warm, layout):
        """One timed run, repeated up to twice if the card was disturbed from outside. Every attempt stays in the record."""
        dt = STOCK[arm][0] if arm in STOCK else MODES[arm][0]
        for _ in range(3):
            n = len(self.legs) + 1
            out = os.path.join(self.a.out, "timing", "%03d_%s_%s" % (n, sysk, arm))
            os.makedirs(out)
            r = dict(n=n, system=sysk, arm=arm, rep=rep, ok=False, load=round(os.getloadavg()[0], 1))

            def go():
                card = self.card_class()
                card.start()
                with open(os.path.join(out, "console.txt"), "wb") as f:
                    p = subprocess.Popen(self.timed_command(sysk, arm, steps, warm, layout, out), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                    r["rc"] = self.finish(p, self.a.limit)
                end, card.stop = time.time(), True
                return card, end
            card, end = self.locked(go)
            try:
                if r["rc"] != 0:
                    raise ValueError("exit code %s" % r["rc"])
                r.update(self.read_stock(out, dt, steps, warm) if arm in STOCK else self.read_engine(out, arm))
                r["ns_day"] = r["steps"] * dt * 86.4 / r["wall_s"]
                if abs(r["printed"] / r["ns_day"] - 1) > 0.005:
                    raise ValueError("printed %s ns/day, recomputed %.1f" % (r["printed"], r["ns_day"]))
                r["why"] = card.problem(end - r["wall_s"] - 1.0, end - 0.5)
                r["ok"], r["external"] = r["why"] is None, r["why"] is not None
                seen = [x for x in card.rows if x[0] >= end - r["wall_s"] - 1.0]
                r["card"] = dict(zip(("pstate", "mhz", "memory_mhz", "watt", "limit_watt", "celsius"), seen[len(seen) // 2][1:7])) if seen else None
            except (OSError, ValueError, KeyError, IndexError, AttributeError, ZeroDivisionError) as e:
                r["why"] = str(e) or type(e).__name__
            self.legs.append(r)
            self.say("%03d %-5s %-3s r%d %s" % (n, sysk, arm, rep, "%.1f ns/day over %.1f s" % (r["ns_day"], r["wall_s"]) if r["ok"] else ("REPEAT: " if r.get("external") else "VOID: ") + r["why"]))
            if not r.get("external"):
                break
        return r

    def timing(self, sif_sha):
        a = self.a
        cpus = min(16, len(os.sched_getaffinity(0)), int(os.environ.get("SLURM_CPUS_PER_TASK") or 16))
        res = dict(schema="vera.aa_v2.site_timing/1", site=a.site, sif_sha256=sif_sha, stock_sif_sha256=sha256(a.stock_sif), tool_sha256=sha256(os.path.abspath(__file__)), cpus=cpus, reps=a.reps, window_s=a.window,
                   card=output(["nvidia-smi", "-i", str(card_index()), "--query-gpu=name,driver_version", "--format=csv,noheader"]).splitlines()[:1], mode_args=self.mode_args, engine_env=self.env)

        def short(sysk, arm, layout):  # a short run gives the speed, so that the timed windows have the wanted length
            r = self.leg(sysk, arm, 0, 20000, 4000, layout)
            return r["steps"] / r["wall_s"] if r["ok"] else 0.0
        tries = [(cpus, True, True), (cpus, False, True), (max(1, cpus // 2), True, True), (cpus, True, False)]
        speed = [short("ddao", "s2", x) for x in tries]
        layout = tries[speed.index(max(speed))]
        res["stock_layout"] = dict(threads=layout[0], graph=layout[1], pinned=layout[2], tried=[dict(threads=x[0], graph=x[1], pinned=x[2], ns_day=round(v * 0.1728, 1)) for x, v in zip(tries, speed)])
        for sysk in SYSTEMS:
            rate = {arm: short(sysk, arm, layout) for arm in ARMS}
            for rep in range(1, a.reps + 1):
                for arm in ARMS + ARMS[::-1]:
                    if rate[arm]:
                        steps = [max(1, int(rate[arm] * s / 1000.0) + 1) * 1000 for s in (4.0, a.window)]
                        self.leg(sysk, arm, rep, sum(steps), steps[0], layout)
        res.update(paired(self.legs, a.reps), legs=self.legs)
        path = os.path.join(a.out, "timing_%s.json" % a.site)
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
        for k, v in sorted(res["configs"].items()):
            self.say("%-13s %s" % (k, "%.2fx  (%.0f against %.0f ns/day)" % (v["ratio"], v["engine_ns_day"], v["stock_ns_day"]) if v else "incomplete"))
        self.say("%s: %s" % ("COMPLETE" if res["complete"] else "NOT COMPLETE", path))
        return 0 if res["complete"] else 1


def paired(legs, reps):
    """Speed ratios of every mode over stock at 2 fs, for the 4 fs modes also over stock at 4 fs ("/s4"). A repeat counts only with two good runs of both."""
    out = {}
    for sysk in SYSTEMS:
        for arm, ref in [(m, "s2") for m in sorted(MODES)] + [("m3a", "s4"), ("m3b", "s4")]:
            q, e, s = [], [], []
            for rep in range(1, reps + 1):
                g = [[r["ns_day"] for r in legs if r["ok"] and (r["system"], r["arm"], r["rep"]) == (sysk, x, rep)] for x in (arm, ref)]
                if len(g[0]) == 2 and len(g[1]) == 2:
                    q.append(sum(g[0]) / sum(g[1]))
                    e, s = e + g[0], s + g[1]
            q.sort()
            out[sysk + "/" + arm + ("" if ref == "s2" else "/s4")] = dict(ratio=(q[(reps - 1) // 2] + q[reps // 2]) / 2, lowest=q[0], highest=q[-1], engine_ns_day=sum(e) / len(e), stock_ns_day=sum(s) / len(s)) if len(q) == reps else None
    return dict(configs=out, complete=all(out.values()))


def pack(dst):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(dst)
    for s in SYSTEMS:
        shutil.copytree(os.path.join(root, ".work/aa_inputs", s), os.path.join(dst, s))
        for k in (2, 4):
            d = os.path.join(dst, "%s_start%d" % (s, k))
            os.makedirs(d)
            shutil.copyfile(os.path.join(root, ".work/vera/aa_v2/parity/inputs", s, "start%d" % k, "start.trr"), os.path.join(d, "start.trr"))
        if s == "ddao":  # LYRA's G0 scorer accepts only this frame
            os.makedirs(os.path.join(dst, "ddao_g0"))
            shutil.copyfile(os.path.join(root, ".work/vera/aa_v2/ref_m0/ddao/start.trr"), os.path.join(dst, "ddao_g0", "start.trr"))
        os.makedirs(os.path.join(dst, s + "_stock"))
        for _, name in STOCK.values():
            shutil.copyfile(os.path.join(root, ".work/vera/aa_v2/ref_m0", s, name), os.path.join(dst, s + "_stock", name))
    return 0


FAKE = r'''
import json, os, signal, sys, time
out, args = sys.argv[1], sys.argv[2:]
v = lambda k, d=None: args[args.index(k) + 1] if k in args else d
cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfg.json")))
RATE = dict(s2=4000., s4=4100., m1=8000., m2=9000., m3a=8100., m3b=9100.)
if v("-s"):  # stock
    arm = "s4" if "hmr4" in v("-s") else "s2"
    n, k = int(v("-nsteps")), int(v("-resetstep")); dt = {"s2": .002, "s4": .004}[arm]
    w = (n - k + 1) / RATE[arm] * (1.0 if v("-ntomp") == "2" and "on" == v("-pin") else 1.25)
    print(open(os.path.join(out, "leg.log"), "w").write("""GROMACS version:     2028.0-dev
   dt                             = %g
   lincs-order                    = %d
   lincs-iter                     = %d
PP task will update and constrain coordinates on the %s
CUDA Graphs will be used, provided there are no CPU force computations.
       Time:      288.397       %.3f      600.0
Performance:       %.3f        0.487        3.503            6.020 
Finished mdrun on rank 0 Wed Dec 23 03:13:41 2026
""" % (dt, 6 if arm == "s4" else 4, cfg.get("stock_iter", 2) if arm == "s4" else 1, cfg.get("stock_update", "GPU"), w, (n - k + 1) * dt * 86.4 / w))); print(cfg.get("stock_says", "")); sys.exit(0)
if v("--mode") == "bench":
    n, dt, npme, hmr = int(v("--nsteps")), float(v("--dt")), int(v("--npme")), "--hmr" in args
    arm = ("m3" + "ab"[npme - 1]) if hmr else "m%d" % npme
    k = n - int(v("--warmup-epochs")) * int(v("--nstlist")); w = k / RATE[arm]
    d = dict(status="OK", npme=npme, hmr=hmr, dt=dt, lincs_order=int(v("--lincs-order")), lincs_iter=int(v("--lincs-iter")), sm=89, overflow_flags=0, constraint_warnings=0, nstlist=int(v("--nstlist")), prune_stride=int(v("--prune")))
    d.update(cfg.get("bench_" + arm, {})); json.dump(d, open(os.path.join(out, "run_summary.json"), "w"))
    print("RUN COMPLETE (bench): meas_steps=%d wall=%.6f s | %.3f us/step | %.3f ns/day | missed=0" % (k, w, w / k * 1e6, k * dt * 86.4 / w)); sys.exit(0)
if v("--mode") == "g0" or v("--spot-steps"):
    k = "g0" if v("--mode") == "g0" else "fwd"
    if not cfg.get(k + "_silent"):
        open(os.path.join(out, "g0_step01.trr" if k == "g0" else "spot_12.trr"), "w").close()
    sys.exit(cfg.get(k + "_rc", 0))
target, dt, npme, hmr = int(v("--nsteps")), float(v("--dt")), int(v("--npme")), "--hmr" in args
key = ("m3" + "ab"[npme - 1]) if hmr else "m%d" % npme
c = cfg.get(os.path.basename(out), {})
cpt, begin, stop = os.path.join(out, "state.cpt"), 0, []
if os.path.exists(cpt) and not cfg.get("forget"): begin = int(open(cpt).read())
time.sleep(cfg.get("start_s", 0)); signal.signal(signal.SIGTERM, lambda *_: stop.append(1)); open(cpt, "w").write(str(begin))
u = -278700.0 + c.get("du", 0)
f = open(os.path.join(out, "energies.csv"), "a" if begin else "w")
if not begin: f.write("step,time,Potential,Temperature\n")
s = begin
while s < target and not stop:
    s += 1000; time.sleep(cfg.get("sleep", 0.0005)); f.write("%d,%g,%g,300.1\n" % (s, s*dt, u))
f.close()
if stop:
    open(cpt, "w").write(str(s)); sys.exit(cfg.get("stop_rc", 99))
d = dict(status="OK", npme=npme, hmr=hmr, dt=dt, lincs_order=int(v("--lincs-order")), lincs_iter=int(v("--lincs-iter")), sm=89, missed_pairs=0, overflow_flags=0, constraint_warnings=0)
if v("--mode") == "md": d.pop("missed_pairs")
d.update(c.get("summary", {}))
json.dump(d, open(os.path.join(out, "run_summary.json"), "w"))
print("RUN COMPLETE (g2-nvt): meas_steps=%d wall=%.3f s | 1.0 us/step | 1 ns/day | missed=0" % (s - begin, (s - begin)*1e-5))
sys.exit(c.get("rc", 0))
'''


def selftest():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import aa_v2_release_qual_gate as Q
    top, wrong = tempfile.mkdtemp(prefix="aa_v2_site_"), []

    def case(name, cfg, fails=None):
        d = os.path.join(top, name)
        os.makedirs(d)
        with open(os.path.join(d, "fake.py"), "w") as f:
            f.write(FAKE)
        with open(os.path.join(d, "cfg.json"), "w") as f:
            json.dump(dict({"sleep": 0.0005}, **cfg), f)
        with open(os.path.join(d, "x.sif"), "w") as f:
            f.write("x")
        a = parser().parse_args(["--site", "euler", "--sif", os.path.join(d, "x.sif"), "--inputs", d, "--out", os.path.join(d, "o"), "--steps", "20000", "--lane-steps", "20000", "--stop-after", "0.5"])
        a.fake = os.path.join(d, "fake.py")
        a.quiet = True
        Site(a).check()
        p = os.path.join(d, "o", "site_euler.json")
        with open(p) as f:
            r = json.load(f)
        r["xid_events"] = r["xid_events"] or 0  # this host may offer no Xid events
        with open(p, "w") as f:
            json.dump(r, f)
        g = Q.Gate({"provenance": {"sif_sha256": sha256(a.sif)}, "sites": {"euler": {"path": p, "sha256": sha256(p)}}}, "/")
        g.sites()
        bad = [x for x in g.bad if "euler" in x]
        ok = not bad if fails is None else any(fails in x for x in bad)
        with open(os.path.join(d, "o", "lyra", "runs.json")) as f:
            ok = ok and json.load(f)["ok"] is r["lyra_files"] is (not any(k[:2] in ("g0", "fw") for k in cfg)) and (r["lyra_files"] or not r["clean"])
        print("  %s %s" % ("ok   " if ok else "WRONG", name), "" if ok else bad)
        if not ok:
            wrong.append(name)
        return 1
    def timed(name, cfg, fails=None, disturb=0):
        """the paired timing alone, judged by the release gate's own section"""
        d = os.path.join(top, name)
        os.makedirs(d)
        for f, text in (("fake.py", FAKE), ("cfg.json", json.dumps(cfg)), ("x.sif", "x"), ("stock.sif", "s")):
            with open(os.path.join(d, f), "w") as h:
                h.write(text)
        a = parser().parse_args(["--site", "euler", "--sif", os.path.join(d, "x.sif"), "--inputs", d, "--out", os.path.join(d, "o"), "--stock-sif", os.path.join(d, "stock.sif"), "--timing-only"])
        a.fake, a.quiet = os.path.join(d, "fake.py"), True
        s, left = Site(a), [disturb]

        class Reading(Card):
            def run(self):
                self.rows = [[time.time() + i, "P0", "1000", "7000", "100", "130", "60", 1] for i in range(-90, 2)]
                if len(s.legs) >= 12 and left[0]:
                    left[0] -= 1
                    self.rows[80][1:4] = ["P5", "1000", "810"]
        s.card_class = Reading
        rc = s.timing(sha256(a.sif))
        p = os.path.join(d, "o", "timing_euler.json")
        with open(p) as f:
            r = json.load(f)
        g = Q.Gate({"provenance": {"sif_sha256": sha256(a.sif)}, "site_timing": {"euler": {"path": p, "sha256": sha256(p)}}}, "/")
        g.site_timing()
        if fails is None:
            c = r["configs"]
            good = [abs(c[k]["ratio"] / v - 1) < 2e-3 for k, v in (("ddao/m1", 2.0), ("w7018/m2", 2.25), ("ddao/m3b", 4.55), ("w7018/m3a/s4", 8100 / 4100.0))]
            ok = rc == 0 and not g.bad and all(good) and r["stock_layout"]["threads"] == 2 and sum(bool(x.get("external")) for x in r["legs"]) == disturb and any("ddao/m1 on euler" in x for x in g.report)
        else:
            ok = rc == 1 and any(fails in x for x in g.bad)
        print("  %s %s" % ("ok   " if ok else "WRONG", name), "" if ok else (rc, g.bad[:3], r["configs"], r["stock_layout"]))
        if not ok:
            wrong.append(name)
        return 1
    real, Q.STOCK_SIF, os.environ["SLURM_CPUS_PER_TASK"] = Q.STOCK_SIF, hashlib.sha256(b"s").hexdigest()[:16], "4"
    try:
        clean, stop = "all modes run clean", "SIGTERM gives exit 99"
        cases = [("clean", {}), ("missed_pair", {"m3a": {"summary": {"missed_pairs": 1}}}, clean), ("blown_up", {"m2": {"du": 40000}}, clean), ("mode_ignored", {"m3b": {"summary": {"npme": 1}}}, clean),
                 ("old_lincs", {"m3a": {"summary": {"lincs_iter": 1}}}, clean), ("lane_crash", {"lane1_ddao_m3a": {"rc": 3}}, clean), ("wrong_stop_code", {"stop_rc": 0}, stop), ("restart_from_zero", {"forget": True}, stop), ("slow_start", {"start_s": 1.5}), ("g0_stops", {"g0_rc": 3}), ("no_forward_files", {"fwd_silent": 1}), ("lane_with_another_mode", {"lane2_w7018_m1": {"summary": {"npme": 2}}}, clean)]
        void = "no void run"
        timings = [("timing", {}), ("timing_with_disturbed_runs", {}, None, 2), ("timing_of_another_mode", {"bench_m3b": {"npme": 1}}, void), ("timing_stock_updates_on_the_cpu", {"stock_update": "CPU"}, void),
                   ("timing_stock_with_old_lincs", {"stock_iter": 1}, void), ("timing_stock_with_our_engine", {"stock_says": "GMX5X_NATIVE active mode=x"}, void)]
        with ThreadPoolExecutor(4) as pool:  # they mostly wait
            if sum(pool.map(lambda c: c[0](*c[1]), [(timed, c) for c in timings] + [(case, c) for c in cases])) != 18:
                wrong.append("not all cases ran")
    finally:
        Q.STOCK_SIF = real
        shutil.rmtree(top)
    print("selftest", "FAIL " + ", ".join(wrong) if wrong else "PASS (18 checks)")
    return 1 if wrong else 0


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", choices=["rtx4080", "expanse", "euler"])
    for k in ("--sif", "--inputs", "--out", "--lock", "--pack"):
        p.add_argument(k)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--lanes", type=int, default=3)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--lane-steps", type=int, default=400000)
    p.add_argument("--stop-after", type=float, default=7.0, help="seconds from the engine's first checkpoint to SIGTERM")
    p.add_argument("--limit", type=float, default=300.0, help="seconds after which a run is killed; use 55 with --lock. Without --lock the simultaneous runs get four times as long")
    p.add_argument("--mode-args", default="", help="m1=--flag value;m3a=...  the certified settings if they are not the engine's defaults")
    p.add_argument("--engine-env", default="", help="NAME=value;NAME=value")
    p.add_argument("--stock-sif", help="the released gmx5x V76.1b container: also time all modes against the stock GROMACS in it")
    p.add_argument("--timing-only", action="store_true", help="leave out the checks")
    p.add_argument("--reps", type=int, default=1, help="repeats of the mirrored order")
    p.add_argument("--window", type=float, default=30.0, help="seconds measured per run")
    p.set_defaults(fake=None, quiet=False)
    return p


def main():
    a = parser().parse_args()
    if a.selftest:
        return selftest()
    if a.pack:
        return pack(a.pack)
    if not (a.site and a.sif and a.inputs and a.out):
        parser().error("--site, --sif, --inputs and --out are needed")
    a.inputs, a.out, a.sif = (os.path.abspath(x) for x in (a.inputs, a.out, a.sif))
    a.stock_sif = os.path.abspath(a.stock_sif) if a.stock_sif else None
    s = Site(a)
    rc = 0 if a.timing_only else s.check()
    return max(rc, s.timing(sha256(a.sif))) if a.stock_sif else rc


if __name__ == "__main__":
    sys.exit(main())
