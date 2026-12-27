#!/usr/bin/env python3
"""Scores the runs of the drift and parity kit.   score.py OUT [--stock FOLDER] [--only dhfr,popc] [--json FILE] [--all]
OUT: results of run.py, reduced with reduce.py. --stock: stock runs of the same inputs (run_stock.sh). Prints one row per check: value, error, what it is compared with, limit, verdict.
  PASS / FAIL  |difference| + 2 errors <= limit / |difference| - 2 errors > limit         -  shown without a limit
  OPEN         in between, or the run is shorter than 50 correlation times: run.py ... --longer SYSTEM/STAGE doubles its length, once (spec 7.1)
Limits come from docs/aa_verification_spec.md, sections 5 to 7; LIMITS below says where a number is new."""
import argparse, json, math, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_threads
import numpy as np
import gmxfiles, kit, tpr
from stats import KB, PRESFAC, mean, slope, slope_error, verdict

NOISE = os.environ.get("BAROSTAT_NOISE", str(kit.AA / ".work/aa_v3/opus/bin/barostat_noise"))
LIMITS = {
    "drift": 5e-5,              # kJ/mol per ps and atom, constant energy and constant temperature (N1, T3 without the allowance for a stock run that drifts more)
    "rest": 1e-4,               # the same at constant pressure (P2), after the part that stock's bookkeeping of C-rescale leaves behind; new: that part is calculated, the spec had twice stock's drift
    "T": 0.5, "sigma_T": (0.85, 1.15), "P": 15.0, "halves": 5e-3,                                      # T1, T2, P1, P3
    "solute_T": (3.0, 5.0),     # K, solute minus water, new: from the energy file at constant energy, from 30 single frames with thermostat (solutes with more than 4,000 degrees of freedom)
    "constraint_rms": 1e-5, "force": 5e-6, "worst": 2e-4, "energy": (3e-6, 0.05),                       # T4, F1, F2 and E_T of section 5.3
    "box": 3.0,                 # rounding units of the box edge: every step of the barostat against stock's formula and random numbers, new
    "tilt": 4.0,                # rounding units of the longest edge: the box vectors b and c keep the tilt of the input, new
    "com": 0.05,                # kJ/mol in the motion of the whole system (2 % of kT), new
    "g": 0.05, "peak": (0.003, 0.05),                                                                  # R1, R2
    # differences of averages; ("rel", x): share of the reference (7.2, 7.3). Bonded energies of a solute are a thermometer (1 % = 3 K); they get a limit where the reference knows them to a fifth of it
    "nvt": {"Temperature": 0.25, "Potential": ("rel", 3e-4), "Pressure": 15.0},
    "npt": {"Temperature": 0.25, "Potential": ("rel", 3e-4), "Density": ("rel", 4e-3), **{n: ("rel", 1e-2) for n in ("Bond", "Angle", "U-B", "Proper Dih.")}},
    # the bilayer, new: chosen so that 20 ns of a perfect engine nearly always pass (22 pieces of the public run in test_score.py); 0.5 % of the bonded energies = 1.5 K
    "popc": {"Temperature": 0.25, "Potential": ("rel", 6e-4), "Density": ("rel", 4e-3), **{n: ("rel", 5e-3) for n in ("Bond", "U-B", "Proper Dih.", "Improper Dih.", "LJ-14", "Coulomb-14")}, "area": 0.02, "thickness": 0.09, "order": 0.015, "order_max": 0.05, "sigma_volume": 0.10}}
TERMS = ("Temperature", "Potential", "Pressure", "Density", "Bond", "Angle", "U-B", "Proper Dih.", "Improper Dih.", "Per. Imp. Dih.", "CMAP Dih.", "LJ-14", "Coulomb-14", "LJ (SR)", "Coulomb (SR)", "Coul. recip.")          # shown for every run, those without a number above without a limit
STOCK_NVE = {(2, 1): 4.81, (2, 2): 5.49, (4, 1): 8.70, (4, 2): 10.05}      # (fs, PME every): scatter of the total energy in stock's runs of DDAO (21,089 atoms), kJ/mol; grows with the square root of the number of atoms


class Run:
    def __init__(self, d):
        self.d = d; self.info = json.loads((d / "run.json").read_text()); self.t = tpr.read(d / "in.tpr"); s = gmxfiles.edr(d / "md.edr"); k = np.concatenate([[True], np.diff(s["step"]) > 0])
        self.s = {n: (v[k] if n != "units" else v) for n, v in s.items()}; self.N = self.t.natoms; r = d / "reduce.json"; self.r = json.loads(r.read_text()) if r.exists() else None; z = d / "reduce.npz"; self.z = dict(np.load(z)) if z.exists() else {}
        j = d / "judge.json"; self.j = json.loads(j.read_text()) if j.exists() else None; self.real = int((np.concatenate([np.tile(self.t.moltypes[b.type].mass, b.n) for b in self.t.blocks]) > 0).sum())


def npt_drift(s, k, beta, tau, N, semi):
    """Drift of the conserved energy at constant pressure, split up. C-rescale (GROMACS and AA-v3) books the first-order work of every scaling, -2 (mu - 1) Xi. In equilibrium the
    true work is zero on average, but the booked one isn't: mu - 1 depends on the pressure of the same step, so it grows by -(2 beta / 3 tau) cov(P, Xi) per time. That is a
    property of the bookkeeping, not an error of the dynamics, and it can be calculated from the pressures and virials of the run itself. What is left compares with the drift at
    constant temperature. Checked on stock: 1.73e-4 = 1.15e-4 + 0.59e-4 (DDAO, 2 fs; stock's drift at constant temperature is 0.45e-4)."""
    t = s["time"][k]; c = s["Conserved En."][k]; K = float(s["Kinetic En."][k].mean()); L = np.array([s[f"Box-{a}"][k] for a in "XYZ"]); X = np.array([s[f"Vir-{a}{a}"][k] for a in "XYZ"]); P = np.array([s[f"Pres-{a}{a}"][k] for a in "XYZ"])
    c = c + 2 * K / 3 * np.log(L / L[:, :1]).sum(0)                         # kinetic energy that the scaling of the velocities takes, not booked either: only moves with the box
    pairs = [(P[:2].mean(0), X[:2].sum(0)), (P[2], X[2])] if semi else [(P.mean(0), X.sum(0))]; q = [(p - p.mean()) * (x - x.mean()) for p, x in pairs]; f = -2 * beta / (3 * tau); n = len(t)
    from stats import ineff
    want = f * sum(a.mean() for a in q); err = abs(f) * math.sqrt(sum(a.var() * ineff(a) / n for a in q)); have = slope(t, c); se = math.hypot(slope_error(t, c), err)
    return {"total": slope(t, s["Conserved En."][k]) / N, "expected": want / N, "rest": (have - want) / N, "error": se / N}


def replay(run):
    """Every step of the barostat from the pressure in the file and stock's random numbers. Largest and rms deviation of ln(box edge), in units of the edge's rounding."""
    s, r = run.s, run.t.ir; st = s["step"]; d = int(r.nstpcouple); ok = np.diff(st) == d
    if d < 1 or not ok.all() or st[0] % d: return None
    x = np.array(subprocess.run([NOISE, str(int(r.ld_seed)), str(int(st[0])), str(d), str(len(st))], capture_output=True, text=True, check=True).stdout.split(), float).reshape(-1, 2)
    L = np.array([s[f"Box-{a}"] for a in "XYZ"]); V = L.prod(0); kT = KB * float(r.ref_t[0]); f = np.diag(r.compress) * d * r.dt / r.tau_p; ref = np.diag(r.ref_p); P = np.array([s[f"Pres-{a}{a}"] for a in "XYZ"])
    if int(r.epct) == 0: e = np.array([-f[i] * (ref[i] - P.mean(0)) / 3 + np.sqrt(2 * kT * f[i] * PRESFAC / V) * x[:, 0] / 3 for i in range(3)])
    else:
        xy = P[:2].mean(0); e = np.array([-f[i] * (ref[i] - xy) / 3 + np.sqrt(4 * kT * f[i] * PRESFAC / V / 3) / 2 * x[:, 0] for i in (0, 1)] + [-f[2] * (ref[2] - P[2]) / 3 + np.sqrt(2 * kT * f[2] * PRESFAC / V / 3) * x[:, 1]])
    dev = (np.diff(np.log(L), axis=1) - e[:, :-1]) / (np.spacing(np.float32(L[:, :-1])) / L[:, :-1])
    return {"steps": len(st) - 1, "max": float(np.abs(dev).max()), "rms": float(np.sqrt(np.mean(dev ** 2))), "size": float(np.abs(e).mean())}


class Table:
    def __init__(self): self.rows = []

    def add(self, system, stage, what, value, error=0.0, ref=None, limit=None, enough=True, note="", unit="", show=".4g"):
        """difference value - ref against limit"""
        d = value - (ref or 0.0); v = "-" if limit is None else verdict(d, error, limit, enough)
        if limit is not None and not enough and v == "OPEN": note = (note + "; " if note else "") + "blocks shorter than 5 correlation times"
        self.rows.append(dict(system=system, stage=stage, what=what, value=float(value), error=float(error), reference=ref, limit=limit, verdict=v, note=note, unit=unit, show=show)); return v

    def text(self):
        out = []
        for r in self.rows:
            f = lambda x: format(x, r["show"]); s = f"{r['verdict']:4s} {r['system']:8s} {r['stage']:5s} {r['what']:44s} {f(r['value'])}" + (f" +- {f(r['error'])}" if r["error"] else "") + (f" {r['unit']}" if r["unit"] else "")
            if r["reference"] is not None: s += f", compared with {f(r['reference'])}: {r['value'] - r['reference']:+.3g}"
            if r["limit"] is not None: s += f" (limit {r['limit']:.3g})"
            out.append(s + (f" | {r['note']}" if r["note"] else ""))
        return "\n".join(out)


def group_ratio(run):
    """temperature / temperature of the half steps for solute and water, from the single frames"""
    f = [q for q in (run.r or {}).get("frames", []) if "T_water" in q]; return {n: float(np.mean([q["T_" + n] for q in f]) / np.mean([q["Thalf_" + n] for q in f])) for n in ("solute", "water") if f and "T_" + n in f[0]}


def bookkeeping(T, name, stage, run):
    i = run.info; T.add(name, stage, "steps missing at the end", i["steps"] - int(run.s["step"][-1]), limit=0, note=f"{i['steps']} steps of {1000 * i['dt']:.0f} fs, {i['seconds']:.0f} s, {i['ns_per_day'] or 0:.0f} ns/day" + (f"; pair lists rebuilt {i['rebuilds']} times, pruned {i['prunes']} times" if i.get("rebuilds") is not None else "") + (f"; buffers planned anew {i['planned_anew']} times" if i.get("planned_anew") else "")); T.add(name, stage, "LINCS warnings", i["lincs_warnings"], limit=0)
    old = i.get("failed_before") or []; bad = [f for f in old if f["exit"] not in (125, 126, 127)]          # 125 to 127: docker itself couldn't start the program
    if old: T.add(name, stage, "earlier attempts that ended with an error", len(bad), limit=0, note="; ".join(f"{f['finished'][11:16]} exit {f['exit']}: {(f['last'] or '')[:90]}" for f in old))
    if i.get("rebuilds") is not None and i["steps"] >= 10000 and not i["rebuilds"]: T.add(name, stage, "pair lists never rebuilt", 1, limit=0, note="such a run says nothing about the lists")
    if not all(np.isfinite(v).all() for n, v in run.s.items() if n != "units"): T.add(name, stage, "values that aren't numbers", math.nan, limit=0)


def single_frames(T, name, stage, run):
    if run.r is None: T.add(name, stage, "single frames", math.nan, limit=None, note="not reduced"); return
    f = run.r["frames"]; L = np.abs(run.t.box).sum(0).max(); ulp = float(np.spacing(np.float32(L * 0.999)))
    if "constraint_rms" in f[0]: T.add(name, stage, "bond constraints, relative rms error", max(q["constraint_rms"] for q in f), limit=LIMITS["constraint_rms"], note=f"largest of {len(f)} frames; worst bond {max(q['constraint_max'] for q in f):.1e}", show=".1e")
    if "water_max" in f[0]: T.add(name, stage, "water geometry, largest relative error", max(q["water_max"] for q in f), limit=max(1e-5, 3 * ulp / 0.0957), note="limit: 3 rounding units of the coordinates, at least 1e-5", show=".1e")
    if "site_max_nm" in f[0]: T.add(name, stage, "virtual sites, largest error", max(q["site_max_nm"] for q in f), limit=3 * ulp, unit="nm", show=".1e")
    if "tilt_units" in f[0]: T.add(name, stage, "tilt of the box, largest change", max(q["tilt_units"] for q in f), limit=LIMITS["tilt"], unit="rounding units", show=".2f")
    if "com_energy" in f[0]: T.add(name, stage, "motion of the whole system", max(q["com_energy"] for q in f), limit=LIMITS["com"], unit="kJ/mol", show=".1e")
    if run.j:
        T.add(name, stage, "forces against double precision, relative", max(q["relF"] for q in run.j), limit=LIMITS["force"], note=f"{len(run.j)} frames; worst atom {max(q['worst'] / q['rmsF'] for q in run.j):.1e} of the rms force", show=".1e")
        T.add(name, stage, "worst atom, share of the rms force", max(q["worst"] / q["rmsF"] for q in run.j), limit=LIMITS["worst"], show=".1e"); a, b = LIMITS["energy"]
        w = max(((abs(x - y) / (a * abs(y) + b), n, x - y) for q in run.j for n, (x, y) in q["terms"].items())); u = max((q["terms"]["Potential"] for q in run.j), key=lambda p: abs(p[0] - p[1])); odd = sorted({n for q in run.j for n in q["only_engine"] + q["only_stock"]} - {"Disper. corr."})
        T.add(name, stage, "energy terms against double precision", w[0], limit=1.0, note=f"in units of 3e-6 of the term + 0.05 kJ/mol; worst: {w[1]} {w[2]:+.3f}; potential {u[0] - u[1]:+.3f} of {u[1]:.0f} kJ/mol" + (f"; terms in one file only: {odd}" if odd else ""), show=".2f")


def structure(T, name, run, ref):
    """water oxygens against stock (spec 7.4)"""
    if "g" not in run.z or "g" not in ref: return
    r, g, h = run.z["r"][100:], run.z["g"][100:], np.array(ref["g"]); k = r >= 0.24; d = np.abs(g - h)[k]; T.add(name, "nve", "g(O-O), largest difference from 0.24 to 1 nm", d.max(), limit=LIMITS["g"], note=f"at {r[k][d.argmax()]:.3f} nm", show=".3f")
    def peak(y): i = int(y.argmax()); q = np.polyfit(r[i - 3: i + 4] - r[i], y[i - 3: i + 4], 2); x = -q[1] / (2 * q[0]); return r[i] + x, np.polyval(q, x)
    a, b = peak(g), peak(h); T.add(name, "nve", "position of the first peak", a[0], ref=b[0], limit=LIMITS["peak"][0], unit="nm", show=".4f"); T.add(name, "nve", "height of the first peak", a[1], ref=b[1], limit=LIMITS["peak"][1], show=".3f")


def averages(T, name, stage, run, ref, k, limits, note, error=None):
    """error: errors of a 20 ns average that are known from a much longer run; they take the place of the run's own"""
    s = run.s
    for n in TERMS:
        if n not in s or (n == "Pressure" and stage == "npt") or (n == "Density" and stage != "npt"): continue
        m, se, enough = mean(s[n][k]); q = ref.get(n); lim = limits.get(n); show = ".2f" if abs(m) > 1000 else ".3f"
        if error and n in error: se, enough = scaled(error[n], s["time"][k]), True
        if q is None:
            if n in limits: T.add(name, stage, f"average {n}", m, se, note="nothing to compare with yet", unit=s["units"].get(n, ""), show=show)
            continue
        if isinstance(lim, tuple): lim = lim[1] * abs(q[0])
        if n in ("Bond", "Angle", "U-B", "Proper Dih.") and lim is not None and q[1] > lim / 5: lim = None
        T.add(name, stage, f"average {n}", m, math.hypot(se, q[1]), q[0], lim, enough, note, s["units"].get(n, ""), show)


def scaled(e, time): return e * math.sqrt(20000.0 / (time[-1] - time[0])) if len(time) > 1 and time[-1] - time[0] > 1000.0 else math.inf          # below 1 ns nobody knows


def score(runs, reference, T, stock=None):
    for name in sorted({a for a, _ in runs}, key=lambda q: list(kit.SYSTEMS).index(q)):
        R = {b: r for (a, b), r in runs.items() if a == name}; ref = reference.get(name, {}); S = {b: r for (a, b), r in (stock or {}).items() if a == name}; lim = LIMITS["popc"] if name == "popc" else LIMITS["npt"]
        note = {"popc": "public stock run, 450 ns", "opc": "published value", "tip4pew": "published value"}.get(name, "stock"); pool = []
        for stage in kit.STAGES:
            if stage not in R: continue
            run = R[stage]; s, t = run.s, run.t.ir; bookkeeping(T, name, stage, run); time = s["time"]; two = int(t.ngtc) == 2; T0 = np.atleast_1d(t.ref_t); nrdf = np.atleast_1d(t.nrdf); gT = [q for q in s if q.startswith("T-")]
            if stage == "eq": continue
            if stage == "nve":
                E = s["Total Energy"]; D = slope(time, E) / run.N; T.add(name, stage, "drift of the total energy", D, slope_error(time, E) / run.N, limit=LIMITS["drift"], unit="kJ/mol/ps per atom", show=".2e", note=(f"stock {ref['nve']['drift']:.1e}" if "nve" in ref else ""))
                sc = float(np.std(E - np.polyval(np.polyfit(time, E, 1), time))); own = "nve" in ref; base = ref["nve"]["scatter"] if own else STOCK_NVE[(round(1000 * t.dt), run.info["npme"])] * math.sqrt(run.real / 21089)
                T.add(name, stage, "scatter of the total energy", sc, limit=1.5 * base + 0.5 if own else None, unit="kJ/mol", show=".2f", note=f"stock {base:.2f}" + ("" if own else " for DDAO, scaled to this number of atoms"))
                if "nve" in ref: structure(T, name, run, ref["nve"])
                if two and len(gT) == 2 and group_ratio(run):
                    c = group_ratio(run); a, b = (s[gT[i]] * c[n] for i, n in enumerate(("solute", "water"))); k = time >= time[-1] * 0.1; m, se, enough = mean((a - b)[k]); T.add(name, stage, "temperature of solute minus water", m, se, limit=LIMITS["solute_T"][0], enough=enough, unit="K", show=".2f", note="no thermostat; corrected for the half steps")
            if stage in ("nvt", "npt"):
                k = time >= {"nvt": 20.0, "npt": 200.0 if name != "popc" else 2000.0}[stage]
                if k.sum() < 40: k = time >= 0
                for i, col in enumerate(gT if len(gT) == len(T0) else []):
                    m, se, enough = mean(s[col][k]); lab = "temperature" + (f", group {i + 1}" if len(T0) > 1 else ""); T.add(name, stage, lab, m, se, T0[i], LIMITS["T"], enough, unit="K", show=".3f")
                    if stage == "nvt": w = float(s[col][k].std() / (T0[i] * math.sqrt(2 / nrdf[i]))); lo, hi = LIMITS["sigma_T"]; T.add(name, stage, f"fluctuation of the {lab}, share of canonical", w, ref=(lo + hi) / 2, limit=(hi - lo) / 2, show=".3f")
            if stage == "nvt":
                c = s["Conserved En."]; k = time >= 20.0 if time[-1] > 100 else time >= 0; T.add(name, stage, "drift of the conserved energy", slope(time[k], c[k]) / run.N, slope_error(time[k], c[k]) / run.N, limit=LIMITS["drift"], unit="kJ/mol/ps per atom", show=".2e", note=(f"stock {ref['nvt']['drift']:.1e}" if "nvt" in ref else ""))
                if name.startswith("ddao"): averages(T, name, stage, run, ref["nvt"]["averages"] if "nvt" in ref else {}, k, LIMITS["nvt"], note)
            q = replay(run) if stage in ("probe", "npt") else None
            if stage == "probe" and q is None: T.add(name, stage, "barostat steps against stock's formula, largest", math.nan, limit=LIMITS["box"], note="the energies aren't written at every coupling step")
            if q is not None:
                T.add(name, stage, "barostat steps against stock's formula, largest", q["max"], limit=LIMITS["box"], unit="rounding units", show=".2f", note=f"{q['steps']} steps, each with stock's random number; rms {q['rms']:.2f}; mean size of a step {q['size']:.1e}")
            if stage == "npt":
                semi = int(t.epct) == 1; b = float(np.diag(t.compress)[0]); q = npt_drift(s, k, b, float(t.tau_p), run.N, semi); r0 = ref.get("npt", {}).get("rest")
                T.add(name, stage, "drift of the conserved energy, without bookkeeping", q["rest"], q["error"], limit=LIMITS["rest"], unit="kJ/mol/ps per atom", show=".2e", note=f"all {q['total']:.2e}, of that {q['expected']:.2e} expected from C-rescale's bookkeeping" + (f"; stock {r0['rest']:.1e}" if r0 else ""))
                P = np.array([s[f"Pres-{a}{a}"][k] for a in "XYZ"]); p0 = np.diag(t.ref_p)
                for lab, y, z in ([("pressure along x and y", P[:2].mean(0), p0[0]), ("pressure along z", P[2], p0[2])] if semi else [("pressure", P.mean(0), p0[0])]): m, se, enough = mean(y); T.add(name, stage, lab, m, se, float(z), LIMITS["P"], enough, unit="bar", show=".2f")
                V = s["Volume"][k]; h = len(V) // 2; m, se, _ = mean(V); T.add(name, stage, "volume, second half minus first, relative", (V[h:].mean() - V[:h].mean()) / m, limit=LIMITS["halves"], show=".1e"); av = ref.get("npt", {}).get("averages", {}); averages(T, name, stage, run, av, k, {n: v for n, v in lim.items() if n in ("Temperature", "Density")} if name.startswith("ddao") else lim, note, ref.get("npt", {}).get("error_20ns"))
                if name == "popc" and "area" in run.z: bilayer(T, name, run, ref["npt"], lim)
                for q in ("npt",):
                    if q in S: x = S[q]; ks = x.s["time"] >= 200; averages(T, name, stage, run, {n: mean(x.s[n][ks])[:2] for n in x.s if n not in ("units", "time", "step")}, k, lim, "stock run of the same input")
            single_frames(T, name, stage, run)
            if run.r and stage in ("nvt", "probe", "npt"): pool += [q["T_solute"] - q["T_water"] for q in run.r["frames"] if "T_solute" in q and "T_water" in q and q["step"] > 0]
        first = next(iter(R.values())); dof = first.r["dof"] if first.r else {}
        if len(pool) > 5 and dof.get("solute", 0) > 1000: m, se = float(np.mean(pool)), float(np.std(pool, ddof=1) / math.sqrt(len(pool))); T.add(name, "all", "temperature of solute minus water", m, se, limit=LIMITS["solute_T"][1] if dof["solute"] > 4000 else None, unit="K", show=".2f", note=f"{len(pool)} single frames with thermostat, corrected for the half steps")


def bilayer(T, name, run, ref, lim):
    z = run.z; sh = ref["shape"]; s = run.s; k, e = (t >= (2000.0 if t[-1] > 4000.0 else 0.0) for t in (z["shape_time"], s["time"])); a = (s["Box-X"] * s["Box-Y"] / 100)[e]; m, se, enough = mean(a); q = ref["averages"]["area"]
    # a run of 20 ns is too short to tell its own error: the area forgets its value only after about 2 ns. The errors are the scatter of 22 pieces of 20 ns of the public run
    err = {n: scaled(v, z["shape_time"][k]) for n, v in ref["error_20ns"].items()}; T.add(name, "npt", "area per lipid", m, math.hypot(err["area"], q[1]), q[0], lim["area"], True, "public stock run, 450 ns", "nm2")
    T.add(name, "npt", "distance of the phosphorus planes", float(z["thickness"][k].mean()), math.hypot(err["thickness"], sh["thickness"][1]), sh["thickness"][0], lim["thickness"], True, "public stock run, 90 frames", "nm")
    o = z["order"][k]; r = np.array(sh["order"]); T.add(name, "npt", "order parameter, mean of the 32 tail carbons", float(o.mean()), math.hypot(err["order"], float(np.mean(sh["order_se"]))), float(r.mean()), lim["order"], True, "public stock run, 90 frames", "", ".4f")
    d = np.abs(o.mean(0) - r); T.add(name, "npt", "order parameter, largest difference of a carbon", d.max(), limit=lim["order_max"], note=f"at {run.r['order_names'][int(d.argmax())]}", show=".3f"); T.add(name, "npt", "lipids per leaflet", max(abs(u - 100) for u in run.r["upper"]), limit=0, note="lipids that changed the leaflet")
    m = float(s["Volume"][e].std()); T.add(name, "npt", "fluctuation of the volume, share of stock's", m / ref["sigma"]["Volume"], ref=1.0, limit=lim["sigma_volume"], show=".3f")


def collect(out, only=None):
    runs = {}
    for f in sorted(out.glob("*/*/run.json")):
        a, b = f.parent.parent.name, f.parent.name
        if a not in kit.SYSTEMS or b not in kit.STAGES or (only and a not in only): continue
        if json.loads(f.read_text())["exit"] != 0: runs[(a, b)] = None; continue
        runs[(a, b)] = Run(f.parent)
    return runs


def main():
    p = argparse.ArgumentParser(); p.add_argument("out", type=Path); p.add_argument("--stock", type=Path); p.add_argument("--only"); p.add_argument("--json", type=Path); p.add_argument("--all", action="store_true"); a = p.parse_args(); only = a.only.split(",") if a.only else None
    T = Table(); runs = collect(a.out, only); f = Path(__file__).resolve().parent / "reference.json"; reference = json.loads(f.read_text()) if f.exists() else {}
    for (s, b), r in list(runs.items()):
        if r is None: T.add(s, b, "run complete", math.nan, limit=0, note="stopped before its end"); del runs[(s, b)]
    score(runs, reference, T, collect(a.stock, only) if a.stock else None); print(T.text()); n = {v: sum(r["verdict"] == v for r in T.rows) for v in ("PASS", "FAIL", "OPEN", "-")}
    missing = [f"{s}/{b}" for s in (only or kit.SYSTEMS) for b in kit.STAGES if kit.length(s, b) and (s, b) not in runs]; print(f"\n{n['PASS']} PASS, {n['FAIL']} FAIL, {n['OPEN']} OPEN, {n['-']} without a limit" + (f"; not run yet: {' '.join(missing)}" if missing else ""))
    speed = {}
    for (s, b), r in runs.items():
        if r.info.get("ns_per_day") and b in ("nvt", "npt"): speed.setdefault(s, {})[b] = r.info["ns_per_day"]
    old = {s: r.info["ns_per_day"] for (s, b), r in (collect(a.stock, only).items() if a.stock else ()) if r is not None and b == "npt"}
    if speed: print("ns/day: " + "; ".join(f"{s} {kit.SYSTEMS[s]['atoms']:,} atoms " + ", ".join(f"{v:.0f} ({b})" for b, v in q.items()) + (f", stock {old[s]:.0f} (npt)" if old.get(s) else "") for s, q in speed.items()))
    if a.json: a.json.write_text(json.dumps({"rows": T.rows, "counts": n, "missing": missing}, indent=1))
    return bool(n["FAIL"])


if __name__ == "__main__": sys.exit(main())
