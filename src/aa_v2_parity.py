#!/usr/bin/env python3
"""VERA (0.3): energy conservation and equilibrium parity of the AA-V2 modes against stock GROMACS on the same card.

  aa_v2_parity.py inputs --out DIR                         stock run inputs and start frames (CPU only, a few minutes)
  aa_v2_parity.py timing-inputs --out DIR                  the 4 fs start frames and stock inputs of aa_v2_abba.py
  aa_v2_parity.py run    --out DIR [--engine KIND:PATH] RUN ...   runs in chunks below 60 s, one lock hold per chunk
  aa_v2_parity.py score  --out DIR                         rows and verdicts per system and mode -> DIR/parity.json
  aa_v2_parity.py selftest                                 scoring on synthetic data with planted faults

RUN is <system>.<ensemble>.<arm>, e.g. ddao.nvt.m3a. Ensembles: nve, nvt, npt.
  stock   s2 2 fs   s2m 2 fs, PME every 2nd step (nve only)   s4 4 fs, H masses x 3   s4m the same, PME every 2nd step (nve only)
  engine  m1 2 fs   m2 2 fs, PME every 2nd step               m3a 4 fs, H masses x 3  m3b the same, PME every 2nd step

Two questions, kept apart
  1. Does the mode sample the same state as 2 fs stock with normal masses (reference s2)? These rows decide.
  2. Does the engine agree with stock at the SAME settings? Energy conservation is judged against that partner, because
     drift and fluctuation of the total energy depend on the time step. For the averages the partner is only reported.
Limits and estimators are LYRA's (docs/aa_verification_spec.md via aa_dyn_score.py), none is new: N1-N3, T1-T3, P1-P3, the
G2 rows, G2-NPT density and G2-RDF. Averages use her rule: PASS if |d| + 2 SE <= limit, FAIL if |d| - 2 SE > limit.
All averages of all arms use the original masses (Rg would otherwise change by definition).
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aa_dyn_score as D  # noqa: E402  (LYRA, frozen)
import aa_v2_abba as A  # noqa: E402

SCHEMA = "vera.aa_v2.parity/1"
ROOT, WORK = A.ROOT, A.WORK
STOCK = {"s2": (0.002, 1), "s2m": (0.002, 2), "s4": (0.004, 1), "s4m": (0.004, 2)}
PARTNER = {"m1": "s2", "m2": "s2m", "m3a": "s4", "m3b": "s4m"}
SAME_DT = {"m1": "s2", "m2": "s2", "m3a": "s4", "m3b": "s4", "s4": "s4"}
# NEON's ruling of 2026-12-23, made before any run: the 4 fs step alone raises the mean Bond and Angle energy of DDAO in every exact engine
# (OPUS, corrected at 03:03: +1.06 and +1.24 kJ/mol), so Mode 3 is judged on these two against stock at 4 fs. The same
# for the potential energy (ruling of 03:22, before any stock run at constant temperature: OPUS expects about -51 kJ/mol from the water).
# All other averages: stock at 2 fs. Limits unchanged. The certificate quotes the shift that stock itself shows (shift_4fs_minus_2fs).
SAME_STEP_ROWS = {"m3a": ("Potential", "Bond", "Angle"), "m3b": ("Potential", "Bond", "Angle")}
NS = {("ddao", "nve"): 0.1, ("ddao", "nvt"): 20.2, ("ddao", "npt"): 5.2, ("w7018", "nve"): 0.1, ("w7018", "nvt"): 6.2, ("w7018", "npt"): 3.2}
# Constant temperature: the engine runs are as long as stock's (OPUS, approved by NEON on 2026-12-23 at 06:06, before the first engine run at constant
# temperature). With the errors of stock's finished runs, a perfect engine passes all averages of all modes in 56 % of cases at once, and in over 99 % after the one
# extension that the spec allows for an INCONCLUSIVE run, to 40.2 and 12.2 ns with --ns, stock too. A FAIL is not extended.
# At constant pressure 5 ns are plenty: they give the density to 0.02 %, the limit is 0.4 %.
# Constant energy: all engine runs and s2 last 500 ps, for the water structure rows. With 490 frames on both sides a correct engine misses a limit in less
# than 0.1 % of all eight comparisons together, with 90 frames on the engine's side in 11 % (OPUS, approved by NEON at 03:52). rows_nve has its own windows.
NS_REF = {("ddao", "nve", "s2"): 0.5, ("w7018", "nve", "s2"): 0.5}
NS_NVE = 0.5  # engine, and stock with DDAO at 4 fs: a solute that heats up blew up only after 245 to 385 ps in KIRA's runs
FOUR_FS = ("s4", "s4m", "m3a", "m3b")
# Every engine run draws its own thermostat and barostat numbers: the engine's built-in start value plus the position in this list, from 1. With one value for all,
# a single chance event counts in several modes (SOLIS, 2026-12-23: both 4 fs modes of W7018 would come out 0.15 K too warm). Fixed before any run of record and
# without looking at what the new values give. Stock's run inputs have random values of their own.
OWN_NOISE = [(s, e, m) for s in ("ddao", "w7018") for e in ("nvt", "npt") for m in ("m1", "m2", "m3a", "m3b")]
BUILT_IN_SEED = 12345
DISCARD_PS = 200.0
START = {"ddao": ROOT / ".work/lyra/runs/g2start_e6a2b98/ddao_chtc.trr", "w7018": WORK / "ref_m0/w7018/start.trr"}
TOP = {"ddao": "SURF74__q0__pH4p8-AA.top", "w7018": "w7018.top"}
TERMS = ["Potential", "Total Energy", "Conserved En.", "Temperature", "Pressure", "Volume", "Bond", "Angle"]


# stock's factor 3, and LINCS 6/2 (NEON after KIRA's test, 2026-12-23): with one iteration the solute heats up by 511 kJ/mol per ns at 4 fs
MDP_4FS = {"mass-repartition-factor": 3, "lincs-order": 6, "lincs-iter": 2}


def steps(ps, dt):
    return int(round(ps / dt))


def run_ps(sysk, ens, arm):
    if ens == "nve" and (arm in A.ENGINE_ARMS or sysk == "ddao" and arm in FOUR_FS):
        return 1000 * NS_NVE
    return 1000 * NS_REF.get((sysk, ens, arm), NS[sysk, ens])


# ------------------------------------------------------------------------------------------------- inputs (CPU)
def mdp(sysk, ens, arm, equil=False):
    dt, npme = STOCK[arm]
    base = (ROOT / ".work/aa_inputs" / sysk / ("npt.mdp" if ens == "npt" else "md.mdp")).read_text()
    e = steps(0.2, dt)  # energies every 0.2 ps, as in LYRA's G1 and G2
    s = {"dt": dt, "nsteps": steps(run_ps(sysk, ens, arm), dt), "nstcalcenergy": e, "nstenergy": e, "nstlog": steps(100, dt), "nstcomm": e,
         "nstxout-compressed": steps(2.0, dt) if sysk == "ddao" and ens != "nve" else 0, "gen-vel": "no", "continuation": "yes",
         "nstxout": steps(1.0, dt) if ens == "nve" else 0}
    if ens != "nve":
        s["nsttcouple"] = e
    if ens == "npt":
        s["nstpcouple"] = e
    if ens == "nve":
        s["tcoupl"] = "no"
    if dt == 0.004:
        s.update(MDP_4FS)
    if npme > 1:
        s.update({"mts": "yes", "mts-levels": 2, "mts-level2-forces": "longrange-nonbonded", "mts-level2-factor": npme})
    if equil:  # new masses need new velocities: rigid water would otherwise start at about twice the temperature
        s.update({"nsteps": steps(25, dt), "gen-vel": "yes", "gen-temp": 300, "continuation": "no", "nstxout": steps(25, dt),
                  "nstvout": steps(25, dt), "nstxout-compressed": 0})
    return merged(base, s)


def merged(base, s):
    """mdp text `base` with the settings s, each replaced in place or added at the end"""
    out, seen = [], set()
    for ln in base.splitlines():
        k = ln.split(";")[0].split("=")[0].strip().replace("_", "-").lower()
        if k in s:
            seen.add(k)
            ln = f"{k} = {s[k]}"
        out.append(ln)
    return "\n".join(out + [f"{k} = {v}" for k, v in s.items() if k not in seen]) + "\n"


def gmx_cpu(wd, *args, threads=2):
    env = dict(os.environ, STOCK_CPUS=str(threads))
    p = subprocess.run([str(WORK / "tools/stock_gmx.sh"), "cpu", str(wd), *map(str, args)], capture_output=True, text=True, env=env)
    if p.returncode:
        raise SystemExit(f"gmx {args[0]} in {wd} ended with {p.returncode}:\n" + (p.stdout + p.stderr)[-1500:])
    return p.stdout + p.stderr


def grompp(wd, name, text, trr, ndx, conf="conf.gro"):
    (wd / f"{name}.mdp").write_text(text)
    gmx_cpu(wd, "grompp", "-f", f"{name}.mdp", "-c", conf, "-t", trr, "-p", "run.top", *(["-n", "grompp.ndx"] if ndx else []),
            "-o", f"{name}.tpr", "-po", f"{name}.out.mdp", "-maxwarn", "0")


def equilibrate(wd, sysk, start, ndx):
    """25 ps at 4 fs with the new masses on the CPU; returns the last frame (x, v, box) as a one-frame .trr.
    grompp draws velocities before it changes the masses, so the run starts at about 635 K and cools within 10 ps."""
    grompp(wd, "equil", mdp(sysk, "nvt", "s4", equil=True), start, ndx)
    gmx_cpu(wd, "mdrun", "-s", "equil.tpr", "-deffnm", "equil", "-ntmpi", "1", "-ntomp", "2", "-notunepme")
    raw, fr = (wd / "equil.trr").read_bytes(), D.O.read_trr(wd / "equil.trr")
    if len(fr) != 2 or len(raw) % 2 or fr[1]["step"] != steps(25, 0.004) or "v" not in fr[1]:
        raise SystemExit(f"{wd}/equil.trr is not two equal frames with velocities")
    return raw[len(raw) // 2:]


def cmd_timing_inputs(a):
    """4 fs inputs of the timing arms (aa_v2_abba.py s4, m3a, m3b), in the box of the archived 2 fs inputs"""
    for sysk in a.systems:
        wd, inp = WORK / "ref_m0" / sysk, Path(a.out).resolve() / "inputs" / sysk
        for f in inp.iterdir():
            if f.suffix in (".itp", ".ndx", ".top", ".gro"):
                shutil.copyfile(f, wd / f.name)
        ndx = (wd / "grompp.ndx").exists()
        (wd / "start4").mkdir(exist_ok=True)
        frame = (inp / "start4.trr").read_bytes() if sysk == "w7018" else equilibrate(wd, sysk, "start.trr", ndx)  # W7018 has the same box in both sets
        (wd / "start4/start.trr").write_bytes(frame)
        grompp(wd, "nvt_hmr4", merged((wd / "nvt_hmr4.mdp").read_text(), MDP_4FS), "start4/start.trr", ndx)
        print(sysk, "timing inputs", A.sha256(wd / "nvt_hmr4.tpr")[:12])
    return 0


def cmd_inputs(a):
    man = {}
    for sysk in a.systems:
        wd = Path(a.out).resolve() / "inputs" / sysk
        if (wd / "done").exists():
            continue
        wd.mkdir(parents=True, exist_ok=True)
        src = ROOT / ".work/aa_inputs" / sysk
        for f in src.iterdir():
            if f.suffix in (".itp", ".ndx"):
                shutil.copyfile(f, wd / f.name)
        shutil.copyfile(src / TOP[sysk], wd / "run.top")
        shutil.copyfile(src / A.SYSTEMS[sysk]["gro"], wd / "conf.gro")
        ndx = (wd / "grompp.ndx").exists()
        shutil.copyfile(START[sysk], wd / "start2.trr")
        if not (wd / "start4.trr").exists():
            (wd / "start4.trr").write_bytes(equilibrate(wd, sysk, "start2.trr", ndx))
        for arm, (dt, npme) in STOCK.items():
            for ens in ("nve",) if npme > 1 else ("nvt", "npt", "nve"):
                # NVE takes its buffer from the velocities in -c, as the archived runs did; from a .gro without velocities it would be 10 %
                conf = f"nvt.{arm[:2]}.tpr" if ens == "nve" else "conf.gro"
                grompp(wd, f"{ens}.{arm}", mdp(sysk, ens, arm), "start2.trr" if dt == 0.002 else "start4.trr", ndx, conf)
        for d in ("start2", "start4"):  # the engine finds its start frame as start.trr
            (wd / d).mkdir(exist_ok=True)
            shutil.copyfile(wd / f"{d}.trr", wd / d / "start.trr")
        man[sysk] = {f.name: A.sha256(f) for f in sorted(wd.iterdir()) if f.suffix in (".tpr", ".trr", ".itp", ".top")}
        (wd / "sha256.json").write_text(json.dumps(man[sysk], indent=1) + "\n")
        (wd / "done").touch()
        print(sysk, len(list(wd.glob("*.tpr"))), "run inputs")
    return 0


# ------------------------------------------------------------------------------------------------- runs
def next_chunk(chunks, seconds):
    """Steps for the next chunk, from the speed of the last one. Multiples of 5,000 fit all list, coupling and output intervals."""
    last = next((c for c in reversed(chunks) if c.get("summary")), None)
    if last is None:
        return 25000
    s = last["summary"]
    return max(1, int(0.85 * (seconds - (last["elapsed_s"] - s["wall_s"])) * 1e6 / s["us_per_step"] / 5000)) * 5000


def engine_run_args(sysk, ens, arm, a, to_step):
    dt, npme, hmr = A.ENGINE_ARMS[arm]
    e = str(steps(0.2, dt))
    x = ["--mode", {"nve": "g1-nve", "nvt": "g2-nvt", "npt": "g2-npt"}[ens], *A.SYSTEMS[sysk]["engine"], "--dir", "/in", "--gro",
         A.SYSTEMS[sysk]["gro"], "--trr", "/start/start.trr", "--nsteps", str(to_step), "--dt", f"{dt:g}",
         "--npme", str(npme), "--out-dir", "/w", "--nstcalcenergy", e, "--nstenergy", e, "--nstcomm", e, "--nstlog", str(steps(100, dt))]
    x += (["--hmr"] if hmr else []) + A.lincs_args(dt)
    x += ["--nsttcouple", e] if ens != "nve" else []
    x += ["--nstpcouple", e] if ens == "npt" else []
    x += ["--ld-seed", str(BUILT_IN_SEED + 1 + OWN_NOISE.index((sysk, ens, arm)))] if ens != "nve" else []
    x += ["--checkpoint", "/w/state.cpt", "--auto-resume"] + (["--trr-every", str(steps(1.0, dt))] if ens == "nve" else [])
    if sysk == "ddao" and ens != "nve":
        x += ["--solute-xtc-every", str(steps(2.0, dt))]
    return x + A.list_args(a, dt) + a.engine_args.split() + a.mode_args.get(arm, "").split()


class Crash(RuntimeError):
    """One run failed; the others don't depend on it."""


def one_run(name, a, eng, layout):
    sysk, ens, arm = name.split(".")
    top = Path(a.out).resolve()
    inp, out = top / "inputs" / sysk, top / "runs" / name
    st = out / "state.json"
    state = json.loads(st.read_text()) if st.exists() else dict(run=name, chunks=[], done=False, engine=eng if arm in A.ENGINE_ARMS else None)
    planned = state.setdefault("target_ps", run_ps(sysk, ens, arm))
    longer = inp / f"{ens}.{arm}.long.tpr"  # for the one extension that the spec allows: the same run input with more steps (gmx convert-tpr)
    if a.ns and 1000 * a.ns > planned:
        if arm not in A.ENGINE_ARMS and not longer.exists():
            raise SystemExit(f"{name}: the length of a stock run is fixed in its run input")
        state.update(target_ps=1000 * a.ns, done=False)
    if arm in STOCK and state["done"] and planned < run_ps(sysk, ens, arm):  # the plan got longer: go on from the last checkpoint with the longer run input
        state.update(target_ps=run_ps(sysk, ens, arm), done=False)
    if state["done"]:
        return state
    if arm in A.ENGINE_ARMS and state["engine"]["sha256"] != eng["sha256"]:
        raise SystemExit(f"{name} was started with another engine file")
    refused = 0

    def on_card(rec, cmd, **kw):
        """False if the card was not free: nothing ran, the same chunk is tried again later"""
        nonlocal refused
        try:
            A.run_leg(rec, cmd, out, a, **kw)
        except A.LegError as e:
            refused += 1
            print(f"{name} chunk {rec['n']}: {e}, trying again ({refused})", flush=True)
            if refused > a.retries:
                raise SystemExit(f"{name}: the card was not free {refused} times in a row")
            return False
        refused = 0
        return True

    while not state["done"]:
        if (top / "HOLD").exists():  # NEON drops this file during timed benchmarks and removes it afterwards
            print(f"{name}: HOLD file present, waiting between chunks", flush=True)
            while (top / "HOLD").exists():
                time.sleep(min(5.0, a.pause + 0.2))
        k = len(state["chunks"])
        if k or refused or a.started:
            time.sleep(a.pause if not refused else a.busy_pause)  # the lock is free meanwhile, so that waiting lanes get the card
        a.started = True
        rec = dict(n=k, name=f"aa_v2_parity_{os.getpid()}_{k}", utc=A.B.utc_now())
        if arm in STOCK:
            dt, npme = STOCK[arm]
            args = ["-ntmpi", "1", "-ntomp", str(layout["ntomp"]), "-pin", "on", "-nb", "gpu", "-pme", "gpu", "-pmefft", "gpu", "-update",
                    "cpu" if npme > 1 else "gpu", "-bonded", "cpu" if npme > 1 else A.SYSTEMS[sysk]["bonded"], "-notunepme", "-maxh", f"{a.chunk / 3600:.5f}"]
            if k:
                args += ["-cpi", "leg.cpt", "-append"]
            cmd = A.stock_mdrun(longer if longer.exists() else inp / f"{ens}.{arm}.tpr", out, rec["name"], layout["graph"] and npme == 1, args)
            if not on_card(rec, cmd, log_name=f"console.{k}.txt"):
                continue
            txt = (out / f"console.{k}.txt").read_text(errors="replace")
            ok = rec.get("rc") == 0
            state["done"] = ok and "Run time exceeded" not in txt
        else:
            # The engine writes its summary, and with it the result of the list audit, only when it reaches its target; stopped by a signal it leaves
            # none. So every chunk gets a target that it reaches in time, and the signal is only a safety net.
            dt = A.ENGINE_ARMS[arm][0]
            goal, last = steps(state["target_ps"], dt), state["chunks"][-1] if k else dict(rc=0, to_step=0)
            rec["to_step"] = last["to_step"] if last["rc"] == 99 else min(goal, last["to_step"] + next_chunk(state["chunks"], a.chunk))
            start = inp / ("start2" if dt == 0.002 else "start4")
            cmd = A.engine_cmd(eng, sysk, out, ROOT / ".work/aa_inputs" / sysk, engine_run_args(sysk, ens, arm, a, rec["to_step"]), a.engine_env, rec["name"], start)
            rec["argv"] = [x for x, before in zip(cmd, ["", *cmd]) if "seed" not in x + before]
            rec["noise"] = None if ens == "nve" else f"built-in + {1 + OWN_NOISE.index((sysk, ens, arm))}"
            if not on_card(rec, cmd, soft=a.chunk, log_name=f"console.{k}.txt"):
                continue
            ok = rec.get("rc") in (0, 99)
            state["done"] = rec.get("rc") == 0 and rec["to_step"] == goal
            js = out / "run_summary.json"
            if js.exists() and json.loads(js.read_text()).get("nsteps") == rec["to_step"]:  # not the one of an earlier chunk
                rec["summary"] = json.loads(js.read_text())
        state["chunks"].append(rec)
        st.write_text(json.dumps(state, indent=1) + "\n")
        print(f"{name} chunk {k} rc={rec.get('rc')} {rec['elapsed_s']:.0f} s{' done' if state['done'] else ''}", flush=True)
        if not ok:
            raise Crash(f"{name} stopped, see {out}/console.{k}.txt")
    return state


def cmd_run(a):
    eng = A.engine_identity(a.engine) if a.engine else None
    layout = json.loads(Path(a.layout).read_text()) if a.layout else dict(ntomp=8, graph=True)
    crashed = []
    for name in a.runs:
        sysk, ens, arm = name.split(".")
        if (sysk, ens) not in NS or arm not in {**STOCK, **A.ENGINE_ARMS} or (arm in ("s2m", "s4m") and ens != "nve"):
            raise SystemExit(f"unknown run {name}")
        if arm in A.ENGINE_ARMS and eng is None:
            raise SystemExit(f"{name} needs --engine")
        try:
            one_run(name, a, eng, layout)
        except Crash as e:
            crashed.append(str(e))
            print(e, flush=True)
    if crashed:
        raise SystemExit("; ".join(crashed))
    return 0


# ------------------------------------------------------------------------------------------------- reading
def unique_steps(c):
    """a resumed run may repeat the frame at the seam"""
    _, i = np.unique(c["Step"], return_index=True)
    return {k: (v[i] if v is not None else None) for k, v in c.items()}


def trr_as_xtc(path, keep=None):
    fr = D.O.read_trr(path)
    x = np.array([f["x"] if keep is None else f["x"][keep] for f in fr], dtype=np.float32)
    return dict(x=x, box=np.array([f["box"] for f in fr], dtype=np.float32), t=np.array([f["time"] for f in fr]), step=np.array([f["step"] for f in fr]), prec=None)


_XTC = D.read_xtc
D.read_xtc = lambda p, keep=None: trr_as_xtc(p, keep) if str(p).endswith(".trr") else _XTC(p, keep)
_SYS = {}


def system(sysk):
    if sysk not in _SYS:
        _SYS[sysk] = D.G.load_system(str(ROOT / ".work/aa_inputs/ddao" / TOP["ddao"]), sysk == "w7018")
    return _SYS[sysk]


def water_diffusion(path, oxygens, t_lo=10.0, t_hi=math.inf):
    """Self-diffusion coefficient of water in 1e-5 cm2/s with its error, from all frames after 10 ps. Reported for the certificate, without a limit.
    Mean squared displacement over 5 to 20 ps; error from ten groups of molecules."""
    xt = D.read_xtc(path, keep=oxygens)
    t = xt["t"] - xt["t"][0]
    i = np.where((t >= t_lo - 1e-6) & (t < t_hi - 1e-6))[0]
    x, L = xt["x"][i].astype(float), np.array([D._rect(xt["box"][k].astype(float)) for k in i])[:, None]
    step = np.diff(x, axis=0)
    step -= L[1:] * np.round(step / L[1:])
    r = np.concatenate([np.zeros((1, *x.shape[1:])), np.cumsum(step, axis=0)])
    r -= r.mean(axis=1, keepdims=True)
    dt = float(np.median(np.diff(t[i])))
    lags = np.arange(round(5 / dt), round(20 / dt) + 1)
    msd = np.array([((r[k:] - r[:-k]) ** 2).sum(-1).mean(0) for k in lags])
    g = [np.polyfit(lags * dt, msd[:, j::10].mean(1), 1)[0] / 6 * 1000 for j in range(10)]  # nm2/ps to 1e-5 cm2/s
    return [float(np.mean(g)), float(np.std(g, ddof=1) / math.sqrt(10))]


def load_run(top, name):
    sysk, ens, arm = name.split(".")
    out = top / "runs" / name
    if not (out / "state.json").exists():
        return None
    st = json.loads((out / "state.json").read_text())
    if not st["done"]:
        return None
    bad, settings = [], []
    if arm in STOCK:
        c, _ = D.edr_series(out / "leg.edr", TERMS)
        txt = (out / "leg.log").read_text(errors="replace")
        if A.B.parse_mdlog(txt)["constraint_warnings"]:
            bad.append("constraint warnings")
        if A.stock_lincs(txt) != A.LINCS[STOCK[arm][0]]:
            bad.append(f"ran with LINCS order and iterations {A.stock_lincs(txt)}")
        solute, traj = out / "leg.xtc", out / "leg.trr"
    else:
        raw = D.read_series(out / "energies.csv")
        c = {n: D.scol(raw, n)[1] for n in ["Step", "Time", *TERMS]}
        for k, ch in enumerate(st["chunks"]):
            s = ch.get("summary") or {}
            if not s:
                bad.append(f"chunk {k} left no summary")
                continue
            need = D.boundary_count(s["meas_steps"], s["nstlist"], s["prune_stride"])
            if s.get("audit_enabled") is not True or not s.get("audit_passes", 0) >= need:  # LYRA's H6: without the audit, "0 missed pairs" says nothing
                bad.append(f"chunk {k}: {s.get('audit_passes')} list audits, {need} needed")
            for key in ("missed_pairs", "overflow_flags", "constraint_warnings"):
                if s.get(key) != 0:
                    bad.append(f"chunk {k}: {key} = {s.get(key)}")
            dt, npme, hmr = A.ENGINE_ARMS[arm]
            if s.get("npme") != npme or bool(s.get("hmr")) != hmr or abs(float(s.get("dt") or 0) - dt) > 1e-8:
                bad.append(f"chunk {k} ran with npme={s.get('npme')} hmr={s.get('hmr')} dt={s.get('dt')}")
            if (s.get("lincs_order"), s.get("lincs_iter")) != A.LINCS[dt]:
                bad.append(f"chunk {k} ran with lincs_order={s.get('lincs_order')} lincs_iter={s.get('lincs_iter')}")
            settings.append({q: s.get(q) for q in A.SETTINGS})
        if any(x != settings[0] for x in settings):
            bad.append("the settings changed between chunks")
        solute, traj = out / "solute.xtc", out / "traj.trr"
    r = dict(name=name, settings=settings[0] if settings else None, engine=(st.get("engine") or {}).get("sha256"), bad=bad, **unique_steps(c))
    if any(r[k] is not None and not np.all(np.isfinite(r[k])) for k in ("Step", "Time", *TERMS)):
        r["bad"].append("non-finite energies")
    target = st.get("target_ps", run_ps(sysk, ens, arm))
    r["short"] = float(np.ptp(r["Time"])) < target - 1.0
    if r["short"]:
        r["bad"].append(f"covers {np.ptp(r['Time']):.0f} of {target:.0f} ps")
    if sysk == "ddao" and ens == "nvt" and solute.exists():
        S, xt = system(sysk), D.read_xtc(solute)
        _, i = np.unique(xt["step"], return_index=True)
        i = i[xt["t"][i] >= xt["t"][0] + DISCARD_PS - 1e-6]
        if len(i):
            ob = D.solute_observables(xt["x"][i].astype(float), xt["box"][i].astype(float), S["mass"][:35], D.bfs_tree(35, D.bond_edges(S, range(35)), [0]))
            r.update(Rg=ob["rg"], trans=ob["trans_frame"], per_dihedral=ob["trans_per_dihedral"], solute_ps=float(np.ptp(xt["t"][i])))
    if ens == "nve" and (traj.exists() or traj.with_suffix(".rdf.json").exists()):
        cache = traj.with_suffix(".rdf.json")  # keep the trajectories all the same: OPUS scores them independently
        key = [st["chunks"][-1]["n"], target]  # an extended run is evaluated again
        if not cache.exists() or json.loads(cache.read_text()).get("key") != key:
            oxy = np.asarray(system(sysk)["settles"])[:, 0]
            g = D.rdf_from_xtc(traj, oxy, t_hi=target)
            cache.write_text(json.dumps(dict(key=key, g=list(map(float, g["g"])), n335=g["n335"], frames=g["frames"], null=g["r1_null_half_split"], water_D=water_diffusion(traj, oxy))))
        r["rdf"] = json.loads(cache.read_text())
    return r


# ------------------------------------------------------------------------------------------------- rows
def row(ok, **kw):
    return dict(status="PASS" if ok else "FAIL", **kw)


def missing(what):
    return dict(status="NOT-RUN", why=f"no finished run {what}")


def mean_row(e, ref, limit):
    """LYRA's equivalence rule on two block-averaged series; the reference carries its own block error."""
    be, br = D.block_se(e), D.block_se(ref)
    r = dict(mean=be["mean"], ref=br["mean"], delta=be["mean"] - br["mean"], limit=limit, n=be["n"])
    if not (be["valid"] and br["valid"]):
        return dict(r, status="INCONCLUSIVE", why="series too short for block errors")
    se = math.hypot(be["se"], br["se"])
    return dict(r, status=D.tost(r["delta"], se, limit), se=se)


def slope(r, q, natoms):
    b, rms = D.ols(r["Time"], r[q])
    return b / natoms, rms


def rows_nve(e, p, natoms, four_fs):
    """N1-N3 against stock at the same time step, masses and PME interval. The engine's drift and noise are those of its whole run. Stock at 2 fs warms by 2 K in
    500 ps, so its first 100 ps set these limits, and the mean temperatures are those of the first 100 ps of both runs. At 4 fs the limits come from the length
    that both runs have. (NEON's ruling of 2026-12-23, 03:52; OPUS's thermo.py has the same windows.)"""
    if p is None:
        return {"N1_drift": missing("of the partner")}

    def cut(r, ps):
        return {k: r[k][r["Time"] - r["Time"][0] <= ps + 1e-6] for k in ("Time", "Total Energy", "Temperature")}
    (de, se), (dp, sp) = (slope(x, "Total Energy", natoms) for x in (e, cut(p, float(np.ptp(e["Time"])) if four_fs else 100.0)))
    lim = min(max(2 * abs(dp), 5e-5), 5e-4)
    te, tp = (float(cut(r, 100.0)["Temperature"].mean()) for r in (e, p))
    return {"N1_drift": row(abs(de) <= lim, engine=de, stock=dp, limit=lim), "N2_sigmaE": row(se <= 1.5 * sp + 0.5, engine=se, stock=sp, limit=1.5 * sp + 0.5),
            "N3_meanT": row(abs(te - tp) <= 1.0, engine=te, stock=tp, limit=1.0)}


def rows_rdf(e, s2):
    if s2 is None or "rdf" not in s2 or "rdf" not in e:
        return {"R1": missing("with its frames")}
    if e["rdf"]["frames"] != 490 or s2["rdf"]["frames"] != 490:
        return {"R1": dict(status="NOT-RUN", why=f"frames {e['rdf']['frames']} and {s2['rdf']['frames']}, 490 needed")}
    c = 0.5 * (D.RDF_EDGES[1:] + D.RDF_EDGES[:-1])
    w = (c >= 0.24 - 1e-9) & (c <= 1.0 + 1e-9)
    ge, gs = np.array(e["rdf"]["g"]), np.array(s2["rdf"]["g"])
    d = float(np.max(np.abs(ge - gs)[w]))
    (re_, he, _), (rs, hs, _) = D.first_peak(ge), D.first_peak(gs)
    dn = abs(e["rdf"]["n335"] - s2["rdf"]["n335"])
    return {"R1": row(d <= 0.05, max_dg=d, limit=0.05, noise=e["rdf"].get("null")), "R2": row(abs(re_ - rs) <= 0.003 and abs(he - hs) <= 0.05, peak_nm=[re_, rs], height=[he, hs]),
            "R3": row(dn <= 0.05, delta=dn, limit=0.05)}


def window(r, q):
    return r[q][r["Time"] >= r["Time"][0] + DISCARD_PS - 1e-6]


def average_row(e, q, limit, arm, s2, same):
    """one average against its reference run; the row names that run"""
    name, ref = (SAME_DT[arm], same) if q in SAME_STEP_ROWS.get(arm, ()) else ("s2", s2)
    if ref is None:
        return missing(name)
    return dict(mean_row(window(e, q), window(ref, q), limit), ref_arm=name)


def rows_nvt(sysk, arm, e, s2, partner, natoms):
    T, q = window(e, "Temperature"), 300.0 * math.sqrt(2.0 / D.EXPECTED[sysk]["ndof"])
    ratio = float(T.std(ddof=1)) / q
    rows = {"T1_meanT": row(abs(float(T.mean()) - 300.0) <= 0.5, mean=float(T.mean()), limit=0.5), "T2_sigmaT": row(0.85 <= ratio <= 1.15, ratio=ratio)}
    if partner is None:
        rows["T3_drift"] = missing("of the partner")
    else:
        (de, _), (dp, _) = (slope(x, "Conserved En.", natoms) for x in (e, partner))
        lim = min(max(2 * abs(dp), 5e-5), 5e-4)
        rows["T3_drift"] = row(abs(de) <= lim, engine=de, stock=dp, limit=lim)
    if s2 is None:
        rows["Potential"] = missing("s2")
        return rows
    for k, v in D.G2_LOG_ROWS.items():
        if sysk == "ddao" or k in ("Potential", "Temperature", "Pressure"):
            rows[k] = average_row(e, k, v["delta"], arm, s2, partner)
    if sysk == "ddao":
        for k, v in D.G2_XTC_ROWS.items():
            if k not in e or k not in s2 or min(e["solute_ps"], s2["solute_ps"]) < 9999.0:
                rows[k] = dict(status="NOT-RUN", why="needs 10 ns of solute frames in both runs")
            else:
                rows[k] = dict(mean_row(e[k], s2[k], v["delta"]), ref_arm="s2")
    return rows


def rows_npt(sysk, e, s2, partner, natoms):
    P, V = window(e, "Pressure"), window(e, "Volume")
    h = len(V) // 2
    dv = abs(float(V[h:].mean() - V[:h].mean())) / float(V.mean())
    T = float(window(e, "Temperature").mean())
    rows = {"T1_meanT": row(abs(T - 300.0) <= 0.5, mean=T, limit=0.5), "P1_meanP": row(abs(float(P.mean()) - 1.0) <= 15.0, mean=float(P.mean()), limit=15.0),
            "P3_volume": row(dv <= 0.005, rel_change=dv, limit=0.005)}
    if partner is None:
        rows["P2_drift"] = missing("of the partner")
    else:
        (de, _), (dp, _) = (slope(x, "Conserved En.", natoms) for x in (e, partner))
        lim = min(max(2 * abs(dp), 1e-4), 1e-3)
        rows["P2_drift"] = row(abs(de) <= lim, engine=de, stock=dp, limit=lim)
    if s2 is None:
        rows["density"] = missing("s2")
    else:
        m = float(np.sum(system(sysk)["mass"])) * D.AMU_KG / 1e-27
        a, b = m / V, m / window(s2, "Volume")
        rows["density"] = dict(mean_row(a, b, 0.004 * float(b.mean())), ref_arm="s2")
    return rows


def score_arm(sysk, arm, get):
    """All rows of one arm. get(name) returns a loaded run or None."""
    natoms = D.EXPECTED[sysk]["natoms"]
    res, engines, settings = {}, set(), []

    def reference(name):  # a damaged or short stock run is no reference
        r = get(name)
        return None if r is None or r["bad"] else r
    for ens in ("nve", "nvt", "npt"):
        e, s2 = get(f"{sysk}.{ens}.{arm}"), reference(f"{sysk}.{ens}.s2")
        if e is None or e.get("short"):
            res[ens] = dict(verdict="NOT-RUN" if e is None else "BLOCKED", blocked=[] if e is None else e["bad"], rows={})
            continue
        same = reference(f"{sysk}.{ens}.{(PARTNER if ens == 'nve' else SAME_DT).get(arm, arm)}")
        rows = {"nve": lambda: {**rows_nve(e, same, natoms, arm in FOUR_FS), **rows_rdf(e, s2)}, "nvt": lambda: rows_nvt(sysk, arm, e, s2, same, natoms),
                "npt": lambda: rows_npt(sysk, e, s2, same, natoms)}[ens]()
        if e.get("engine"):
            engines.add(e["engine"])
        if e.get("settings"):
            settings.append(e["settings"])
        res[ens] = dict(verdict=D.verdict(rows, e["bad"]), blocked=e["bad"], rows=rows)
        if ens == "nve":  # for the certificate: water in 1e-5 cm2/s, [value, error]
            three = (("engine", e), ("stock_same_settings", same), ("stock_2fs", s2))
            res[ens]["water_D"] = {who: (r or {}).get("rdf", {}).get("water_D") for who, r in three}
            res[ens]["mean_T"] = {who: float(r["Temperature"][r["Time"] >= r["Time"][0] + 10.0 - 1e-6].mean()) for who, r in three if r}  # of the frames behind water_D
        if ens == "nvt" and same is not None and same is not s2:  # reported only: engine against stock at the same time step
            if s2 is not None:  # for the certificate: what the 4 fs step does to stock and to the engine, both against stock at 2 fs
                res[ens]["shift_4fs_minus_2fs"] = {k: {who: {q: r.get(q) for q in ("delta", "se")} for who, r in (("stock", mean_row(window(same, k), window(s2, k), v["delta"])), ("engine", mean_row(window(e, k), window(s2, k), v["delta"])))}
                                                   for k, v in D.G2_LOG_ROWS.items() if k == "Potential" or sysk == "ddao" and k in ("Bond", "Angle")}
            res[ens]["same_time_step"] = {k: mean_row(window(e, k), window(same, k), v["delta"]) for k, v in D.G2_LOG_ROWS.items() if sysk == "ddao" or k in ("Potential", "Temperature", "Pressure")}
    v = [r["verdict"] for r in res.values()]
    if any(x != settings[0] for x in settings):  # all three ensembles must test the same list and cutoff settings
        v.append("BLOCKED")
    order = ("BLOCKED", "FAIL", "INCONCLUSIVE", "INCOMPLETE", "NOT-RUN")
    return dict(verdict=next((x for x in order if x in v), "PASS"), engines=sorted(engines), settings=settings, **res)


def certificate_texts(res):
    """The two statements on Mode 3 that the release gate asks for, with the numbers of these runs. None while a run is missing."""
    try:
        w, T = res["w7018/m3a"]["nve"]["water_D"], res["w7018/m3a"]["nve"]["mean_T"]
        slow = {}
        for who in ("engine", "stock_same_settings"):
            (d, e), (d2, e2), dT = w[who], w["stock_2fs"], T["stock_2fs"] - T[who]
            q = d / d2 * math.exp(0.021 * dT)  # constant-energy runs differ by about 1 K; diffusion of water changes by 2.1 +- 0.3 % per kelvin (16 kJ/mol)
            slow[who] = f"{100 * (1 - q):.0f} ± {100 * q * math.hypot(e / d, e2 / d2, 0.003 * dT):.0f} %"
        shifts = []
        for s, name in (("ddao", "DDAO"), ("w7018", "W7018")):
            for q, v in sorted(res[f"{s}/m3a"]["nvt"]["shift_4fs_minus_2fs"].items(), key=lambda x: x[0] != "Potential"):
                shifts.append(f"{name} {q} " + " / ".join(f"{v[x]['delta']:+.1f} ± {v[x]['se']:.1f}" for x in ("stock", "engine")))
    except (KeyError, TypeError, ZeroDivisionError):
        return None
    return {"mode3_water_dynamics": "Mode 3 moves mass from the oxygen to the hydrogens of water, like mass-repartition-factor 3 in stock GROMACS. The equilibrium averages stay within their "
                                    f"limits, but water moves more slowly: at equal temperature, self-diffusion is {slow['engine']} lower than in stock at 2 fs (stock with the same 4 fs settings: "
                                    f"{slow['stock_same_settings']}). Do not use Mode 3 for diffusion, viscosity or other rates.",
            "mode3_bond_angle_shift": "With the 4 fs step some mean energies differ from those at 2 fs, in stock GROMACS as in this engine (kJ/mol, stock / engine, both against stock at 2 fs): "
                                      f"{'; '.join(shifts)}. Compare Potential, Bond and Angle energies only between runs with the same time step."}


def cmd_score(a):
    top = Path(a.out).resolve()
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = load_run(top, name)
        return cache[name]
    res = {f"{s}/{arm}": score_arm(s, arm, get) for s in a.systems for arm in a.arms}
    eng = sorted({x for r in res.values() for x in r["engines"]})
    method = {f"{s}/s4": score_arm(s, "s4", get) for s in a.systems}  # the time-step effect itself, stock against stock
    out = dict(schema=SCHEMA, kind="parity", engine_sha256=eng[0] if len(eng) == 1 else None, engines_seen=eng, configs=res, stock_4fs_against_2fs=method,
               inputs={s: json.loads(p.read_text()) for s in a.systems if (p := top / "inputs" / s / "sha256.json").exists()}, tool_sha256=A.sha256(__file__), scorer_sha256=A.sha256(D.__file__))
    out["complete"] = len(eng) == 1 and all(r["verdict"] == "PASS" for r in res.values())
    out["certificate_texts"] = certificate_texts(res)
    (top / "parity.json").write_text(json.dumps(D.G._jsonable(out), indent=1) + "\n")
    for k, r in {**res, **method}.items():
        print(f"{k:10s} {r['verdict']}")
        for ens in ("nve", "nvt", "npt"):
            for n, x in r[ens]["rows"].items():
                if a.verbose or x["status"] != "PASS":
                    print(f"    {ens} {n:12s} {x['status']:12s} " + " ".join(f"{q}={v:.5g}" if isinstance(v, float) else f"{q}={v}" for q, v in x.items() if q != "status"))
            for b in r[ens].get("blocked", []):
                print(f"    {ens} {b}")
    return 0 if out["complete"] else 1


# ------------------------------------------------------------------------------------------------- self-test
def synth(rng, sysk, ens, ps, shift=None, drift=0.0, e_noise=4.5, natoms=21089):
    """AR(1) series with the archived runs' means and fluctuations, to test the logic; shift = {column: offset}. The real Angle series is
    correlated about twice as long (g 38 instead of 20), so pass rates must not be estimated from these series."""
    from scipy.signal import lfilter
    n = int(round(ps / 0.2)) + 1
    t = np.arange(n) * 0.2

    def ar(mean, sd, g, m=n):
        phi, x = (g - 1) / (g + 1), rng.standard_normal(m)
        c = math.sqrt(1 - phi * phi)
        x[0] /= c
        return mean + sd * lfilter([c], [1.0, -phi], x)
    r = {"Step": np.arange(n) * 100.0, "Time": t, "Potential": ar(-278668, 499, 21), "Temperature": ar(300, 1.4, 3) if ens == "nve" else ar(300, 2.07, 9.5),  # NVE: 100 ps means of five archived runs scatter by 0.11 K
         "Pressure": ar(30 if ens == "nvt" else 1, 141, 1.6),
         "Volume": ar(215.0, 0.75, 40) if ens == "npt" else np.full(n, 215.0), "Bond": ar(16.6, 7.9, 9.5), "Angle": ar(69, 13.2, 20)}
    for q in ("Total Energy", "Conserved En."):
        r[q] = -226000 + drift * natoms * t + e_noise * rng.standard_normal(n)
    m = int(round((ps - DISCARD_PS) / 2.0)) + 1
    if ens == "nvt" and sysk == "ddao" and m > 100:
        r.update(Rg=ar(0.3887, 0.029, 30, m), trans=ar(0.58, 0.16, 30, m), solute_ps=ps - DISCARD_PS)
    if ens == "nve":
        c = 0.5 * (D.RDF_EDGES[1:] + D.RDF_EDGES[:-1])
        g = np.where(c < 0.25, 0, 1.0) + 1.8 * np.exp(-((c - 0.2765) / 0.012) ** 2) + 0.005 * rng.standard_normal(len(c))
        r["rdf"] = dict(g=list(g), n335=4.6, frames=490 if ps == 500 else 90, null=0.01)
    for k, v in (shift or {}).items():
        r[k] = r[k] + v
    return dict(r, name="synthetic", bad=[], engine="e" * 64)


def cmd_selftest(a):
    rng = np.random.default_rng(1)  # fixed, so that the result does not depend on the day
    fails, long, short = [], {"nve": 500.0, "nvt": 20200.0, "npt": 5200.0}, {"nve": 500.0, "nvt": 1200.0, "npt": 1200.0}
    ref = {f"ddao.{e}.{s}": synth(rng, "ddao", e, run_ps("ddao", e, s) if e == "nve" else long[e], drift=2e-5) for e in long for s in ("s2", "s4", "s2m", "s4m") if e == "nve" or not s.endswith("m")}

    def case(tag, want, ens=None, rowname=None, arm="m3a", dur=long, **kw):
        runs = dict(ref)
        for e in long:
            x = dict(kw) if ens in (None, e) else {}
            post = x.pop("post", None)
            runs[f"ddao.{e}.{arm}"] = r = synth(rng, "ddao", e, dur[e], **{"drift": 2e-5, **x})
            if post:
                post(r)
        got = score_arm("ddao", arm, runs.get)
        hit = got["verdict"] == want and (rowname is None or got[ens]["rows"][rowname]["status"] == want)
        if want in ("PASS", "FAIL") and rowname:  # only the planted row may fail
            hit &= all(x["status"] != "FAIL" or (e == ens and n == rowname) for e in long for n, x in got[e]["rows"].items())
        print(f"  {'ok   ' if hit else 'WRONG'} {tag}: {got['verdict']}" + (f", {rowname} {got[ens]['rows'][rowname]['status']}" if rowname in got.get(ens, {}).get("rows", {}) else ""))
        if not hit:
            fails.append(tag)
            print("        ", {(e, n): x for e in long for n, x in got[e]["rows"].items() if x["status"] != "PASS"})

    case("same state", "PASS")
    case("energy shift of 4 fs water with normal masses (-265)", "FAIL", "nvt", "Potential", shift={"Potential": -265.0})
    # the ruling on Potential, Bond and Angle: at 4 fs both stock and the engine move; an engine that moves alone fails, and so does one at the 2 fs values
    four = {"Bond": 3.02, "Angle": 4.65, "Potential": -150.0}  # three times the real shift: planted large, so that these cases test the choice of the reference and not luck
    old4 = ref["ddao.nvt.s4"]
    ref["ddao.nvt.s4"] = synth(rng, "ddao", "nvt", 20200.0, drift=2e-5, shift=four)
    case("4 fs engine and 4 fs stock with the same shift", "PASS", ens="nvt", shift=four)
    for q in four:
        case(f"4 fs engine without the {q} shift of 4 fs stock", "FAIL", "nvt", q, shift={k: v for k, v in four.items() if k != q})
    ref["ddao.nvt.s4"] = old4
    case("4 fs engine alone has the Bond shift", "FAIL", "nvt", "Bond", shift={"Bond": 3.02})
    case("2 fs engine with the 4 fs Bond value", "FAIL", "nvt", "Bond", arm="m1", shift={"Bond": 3.02})
    case("2 fs engine with the 4 fs Potential", "FAIL", "nvt", "Potential", arm="m1", shift={"Potential": -150.0})
    case("density off by 1 %", "FAIL", "npt", "density", shift={"Volume": -2.15})
    case("pressure off by 25 bar", "FAIL", "nvt", "Pressure", shift={"Pressure": 25.0})
    case("temperature off by 0.8 K", "FAIL", "npt", "T1_meanT", shift={"Temperature": 0.8})
    case("too few trans dihedrals", "FAIL", "nvt", "trans", shift={"trans": -0.15})
    case("compact solute", "FAIL", "nvt", "Rg", shift={"Rg": -0.03})
    case("NVE drift", "FAIL", "nve", "N1_drift", drift=1.5e-4)
    case("NVE noise", "FAIL", "nve", "N2_sigmaE", e_noise=12.0)
    case("NVT conserved drift", "FAIL", "nvt", "T3_drift", drift=1.5e-4)

    def flat(r):
        r["Temperature"] = 300 + 0.7 * (r["Temperature"] - 300)
    case("temperature fluctuation too small", "FAIL", "nvt", "T2_sigmaT", post=flat)

    def peak(r):
        r["rdf"]["g"] = list(np.array(r["rdf"]["g"]) * (1 + 0.04 * np.exp(-((0.5 * (D.RDF_EDGES[1:] + D.RDF_EDGES[:-1]) - 0.2765) / 0.01) ** 2)))
    got = dict(ref)
    r = synth(rng, "ddao", "nve", 500.0, drift=2e-5)
    peak(r)
    rr = rows_rdf(r, got["ddao.nve.s2"])
    if rr["R1"]["status"] != "FAIL":
        fails.append("rdf")
    print(f"  {'ok   ' if rr['R1']['status'] == 'FAIL' else 'WRONG'} first RDF peak 4 % too high: R1 {rr['R1']['status']}")
    x = {"stock": dict(delta=1.06, se=0.1), "engine": dict(delta=1.1, se=0.12)}
    made = {"w7018/m3a": {"nve": {"water_D": {"engine": [5.4, 0.03], "stock_same_settings": [5.34, 0.03], "stock_2fs": [6.0, 0.03]}, "mean_T": {"engine": 300.0, "stock_same_settings": 299.0, "stock_2fs": 300.0}}, "nvt": {"shift_4fs_minus_2fs": {"Potential": x}}},
            "ddao/m3a": {"nvt": {"shift_4fs_minus_2fs": {"Bond": x, "Potential": x}}}}
    texts, none = certificate_texts(made), certificate_texts({k: v for k, v in made.items() if k != "ddao/m3a"})
    hit = none is None and "10 ± 1 % lower" in texts["mode3_water_dynamics"] and "settings: 9 ± 1 %" in texts["mode3_water_dynamics"] and "DDAO Potential +1.1 ± 0.1 / +1.1 ± 0.1; DDAO Bond" in texts["mode3_bond_angle_shift"]
    fails += [] if hit else ["texts"]
    print(f"  {'ok   ' if hit else 'WRONG'} certificate texts carry the measured numbers" + ("" if hit else f" {texts}"))
    # windows of the constant-energy rows: 2 fs stock that warms by 2 K and drifts more and more after 100 ps must not fail an engine without drift, nor loosen its limits
    e, p = (synth(rng, "ddao", "nve", 500.0, drift=d) for d in (0.0, 4e-5))
    p["Temperature"] = p["Temperature"] + p["Time"] / 250.0
    first = {k: p[k][:501] for k in ("Time", "Total Energy", "Temperature")}
    p["Total Energy"] = p["Total Energy"] + np.where(p["Time"] > 100.0, 50.0 + 6 * p["Time"], 0.0)
    late = dict(e, **{"Total Energy": e["Total Energy"] + np.where(e["Time"] > 100.0, 5.0 * (e["Time"] - 100.0), 0.0)})  # an engine that goes wrong only after 100 ps
    two, four_long, four_short = rows_nve(e, p, 21089, False), rows_nve(e, p, 21089, True), rows_nve(e, first, 21089, True)
    hit = (two == rows_nve(e, first, 21089, False) == four_short and all(x["status"] == "PASS" for x in two.values()) and four_long["N1_drift"]["limit"] > 3 * two["N1_drift"]["limit"]
           and all(rows_nve(late, x, 21089, y)["N1_drift"]["status"] == "FAIL" for x, y in ((p, False), (first, True))))
    fails += [] if hit else ["windows"]
    print(f"  {'ok   ' if hit else 'WRONG'} windows at constant energy: a warming 2 fs reference changes nothing, an engine that drifts after 100 ps fails" + ("" if hit else f" {two} {four_long} {four_short}"))
    v = lambda s, e, m, n: (lambda x: x[x.index("--ld-seed") + 1] if "--ld-seed" in x else None)(engine_run_args(s, e, m, argparse.Namespace(nstlist=100, prune=5, nstlist4=40, prune4=5, engine_args="", mode_args={}), n))
    own = [v(*k, 25000) for k in OWN_NOISE]
    hit = len(set(own)) == 16 and str(BUILT_IN_SEED) not in own and own == [v(*k, 50000) for k in OWN_NOISE] and v("ddao", "nve", "m1", 25000) is None
    fails += [] if hit else ["noise"]
    print(f"  {'ok   ' if hit else 'WRONG'} each of the 16 runs with random numbers has its own start value, the same in every chunk")
    s = score_arm("ddao", "m3a", {**ref, **{f"ddao.{e}.m3a": synth(rng, "ddao", e, short[e], drift=2e-5) for e in short}}.get)
    if s["verdict"] in ("PASS", "FAIL"):
        fails.append("short")
    print(f"  {'ok   ' if s['verdict'] not in ('PASS', 'FAIL') else 'WRONG'} 1 ns runs decide nothing: {s['verdict']}")
    b = dict(ref)
    for e in long:
        b[f"ddao.{e}.m1"] = synth(rng, "ddao", e, long[e], drift=2e-5)
    b["ddao.nvt.m1"]["bad"] = ["chunk 3: missed_pairs = 1"]
    s = score_arm("ddao", "m1", b.get)
    if s["verdict"] != "BLOCKED":
        fails.append("blocked")
    print(f"  {'ok   ' if s['verdict'] == 'BLOCKED' else 'WRONG'} a missed pair blocks the arm: {s['verdict']}")
    b = {k: dict(v) for k, v in ref.items()}
    b["ddao.nvt.m1"] = dict(synth(rng, "ddao", "nvt", 20.0), short=True, bad=["covers 20 of 20200 ps"])
    b["ddao.nvt.s2"]["bad"] = ["constraint warnings"]
    b["ddao.npt.m1"] = synth(rng, "ddao", "npt", 5200.0, drift=2e-5)
    s = score_arm("ddao", "m1", b.get)
    hit = s["nvt"]["verdict"] == "BLOCKED" and s["npt"]["verdict"] == "PASS"
    if not hit:
        fails.append("short run")
    print(f"  {'ok   ' if hit else 'WRONG'} a run that stopped early blocks its ensemble only: nvt {s['nvt']['verdict']}, npt {s['npt']['verdict']}")
    # run inputs: 4 fs halves every interval, and the seam frame of a resumed run counts once
    m = mdp("ddao", "nvt", "s4")
    if any(x not in m for x in ("nsttcouple = 50", "nstcalcenergy = 50", "nstxout-compressed = 500", "mass-repartition-factor = 3", "dt = 0.004", f"nsteps = {steps(20200, 0.004)}")):
        fails.append("mdp")
    u = unique_steps({"Step": np.array([0, 100, 100, 200.0]), "Time": np.array([0, 0.2, 0.2, 0.4])})
    if len(u["Time"]) != 3:
        fails.append("seam")
    # water diffusion: random walkers of a known coefficient in a periodic box, with a net drift that must not count
    walk = np.cumsum(rng.normal(0.003, math.sqrt(2 * 5.9e-3), (101, 7000, 3)), axis=0) + rng.uniform(0, 6, (7000, 3))
    real_reader, D.read_xtc = D.read_xtc, lambda path, keep=None: dict(x=np.mod(walk, 6.0), box=np.array([np.eye(3) * 6.0] * 101), t=np.arange(101.0))
    try:
        dw, se = water_diffusion("x", None)
    finally:
        D.read_xtc = real_reader
    hit = abs(dw - 5.9) < 4 * se + 0.03 and se < 0.1
    print(f"  {'ok   ' if hit else 'WRONG'} water diffusion: {dw:.3f} +- {se:.3f}, planted 5.9")
    if not hit:
        fails.append("diffusion")

    # the chunk loop with a stand-in for the card: busy twice, stopped by -maxh once, then finished; a crash must end the job
    real, calls, naps = A.run_leg, [], []

    def fake(script):
        def leg(rec, cmd, out, a, soft=None, log_name=""):
            k = len(calls)
            calls.append(" ".join(map(str, cmd)))
            what = script[k]
            if what == "busy":
                raise A.LegError("the card is busy without the lock")
            out.mkdir(parents=True, exist_ok=True)
            (out / log_name).write_text("Run time exceeded 0.013 hours, will terminate" if what == "maxh" else "")
            rec.update(rc={"crash": 1, "stop": 99}.get(what, 0), elapsed_s=0.0 if "--nsteps" not in cmd else 43.0)
            if "--nsteps" in cmd and what == "ok":
                (out / "run_summary.json").write_text(json.dumps(dict(nsteps=int(cmd[cmd.index("--nsteps") + 1]), us_per_step=100.0, wall_s=40.0)))
        return leg
    nap, time.sleep = time.sleep, lambda s: (naps.append(s), (Path(d) / "HOLD").unlink(missing_ok=True))
    try:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "inputs/ddao").mkdir(parents=True)
            for x in ("nve.s2.tpr", "nvt.s2.tpr", "nvt.s4.tpr", "npt.s2.tpr"):
                (Path(d) / "inputs/ddao" / x).touch()

            def go(name, script, more=()):
                calls.clear(), naps.clear()
                A.run_leg = fake(script)
                try:
                    main(["run", "--out", d, name, *more])
                    return "ended"
                except SystemExit as e:
                    return str(e)
            out, sys.stdout = sys.stdout, open(os.devnull, "w")
            try:
                first = go("ddao.nvt.s2", ["busy", "busy", "maxh", "ok"])
                seen = (len(calls), sum("-cpi" in c for c in calls), list(naps))
                again = go("ddao.nvt.s2", [])
                n_again = len(calls)
                crash = go("ddao.npt.s2", ["crash", "ok"], ["ddao.nvt.s4"]) + f" {len(calls)} calls"
                (Path(d) / "HOLD").touch()
                held = go("ddao.nve.s2", ["ok"]) == "ended" and len(calls) == 1 and naps == [5.0]  # goes on once the file is gone
                (Path(d) / "engine").write_text("x")
                eng = ["--engine", f"bin:{d}/engine"]

                def targets():
                    return [int(c.split("--nsteps ")[1].split()[0]) for c in calls]
                go("ddao.nvt.m1", ["ok", "stop"] + ["ok"] * 40, eng)  # 25,000 steps to learn the speed, then 380,000 at a time; a stopped chunk keeps its target
                chunked = targets() == [25000, 405000, 405000, *range(785000, 10100000, 380000), 10100000]
                has = [bool(c.get("summary")) for c in json.loads((Path(d) / "runs/ddao.nvt.m1/state.json").read_text())["chunks"]]
                chunked = chunked and has == [True, False] + [True] * (len(calls) - 2)  # the stopped one must not take over an old summary
                longer = go("ddao.nvt.m1", ["ok"] * 40, [*eng, "--ns", "40.2"])
                longer = chunked and longer == "ended" and targets()[0] == 10480000 and targets()[-1] == 20100000
                go("ddao.nvt.m1", [], [*eng, "--ns", "40.2"])
                longer = longer and not calls and "fixed in its run input" in go("ddao.nvt.s2", [], ["--ns", "40"])
                (Path(d) / "inputs/ddao").mkdir(parents=True, exist_ok=True)
                (Path(d) / "inputs/ddao/nvt.s2.long.tpr").write_text("x")
                longer = longer and go("ddao.nvt.s2", ["ok"], ["--ns", "40.2"]) == "ended" and len(calls) == 1 and "nvt.s2.long.tpr" in calls[0] and "-cpi" in calls[0]
                longer = longer and json.loads((Path(d) / "runs/ddao.nvt.s2/state.json").read_text())["target_ps"] == 40200.0
            finally:
                sys.stdout = out
        hit = first == "ended" and seen == (4, 1, [30.0, 30.0, 5.0]) and again == "ended" and n_again == 0 and "npt.s2 stopped" in crash and "nvt.s4" not in crash and "2 calls" in crash and longer and held
    finally:
        A.run_leg, time.sleep = real, nap
    if not hit:
        fails.append("chunk loop")
    print(f"  {'ok   ' if hit else 'WRONG'} chunk loop: waits for a busy card, resumes after -maxh, skips finished runs, pauses while HOLD exists, gives each engine chunk a target it reaches, extends finished engine and stock runs, reports a crash after the other runs" + ("" if hit else f" {first} {seen} {again} {n_again} {crash} {longer} {held}"))
    print("selftest", "FAIL " + ", ".join(fails) if fails else "PASS (29 checks)")
    return 1 if fails else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def kv(s):
        return dict(x.split("=", 1) for x in s.split(";") if x)

    def lst(s):
        return s.split(",")
    for name in ("inputs", "timing-inputs"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        q.add_argument("--systems", type=lst, default=["ddao", "w7018"])
    q = sub.add_parser("run")
    q.add_argument("runs", nargs="+")
    q.add_argument("--out", required=True)
    q.add_argument("--engine")
    q.add_argument("--layout")
    q.add_argument("--ns", type=float, default=0.0, help="new total length of the named engine runs, to extend an INCONCLUSIVE one")
    q.add_argument("--chunk", type=float, default=48.0, help="seconds of a chunk before the program is asked to stop")
    q.add_argument("--max-hold", type=float, default=58.0)
    q.add_argument("--lock", default=str(A.LOCK))
    q.add_argument("--lock-wait", type=float, default=3600)
    q.add_argument("--pause", type=float, default=5.0, help="seconds between chunks in which other lanes can take the card")
    q.add_argument("--busy-pause", type=float, default=30.0, help="seconds to wait when the card is busy although the lock is free")
    q.add_argument("--retries", type=int, default=60)
    q.set_defaults(started=False)
    A.add_list_options(q)
    q.add_argument("--engine-args", default="")
    q.add_argument("--mode-args", type=kv, default={})
    q.add_argument("--engine-env", type=kv, default={})
    q = sub.add_parser("score")
    q.add_argument("--out", required=True)
    q.add_argument("--systems", type=lst, default=["ddao", "w7018"])
    q.add_argument("--arms", type=lst, default=["m1", "m2", "m3a", "m3b"])
    q.add_argument("--verbose", action="store_true")
    sub.add_parser("selftest")
    a = p.parse_args(argv)
    return {"inputs": cmd_inputs, "timing-inputs": cmd_timing_inputs, "run": cmd_run, "score": cmd_score, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
