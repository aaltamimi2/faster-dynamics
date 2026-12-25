#!/usr/bin/env python3
"""Does score.py pass good runs and fail bad ones? Takes real stock runs in place of engine runs, then plants one error after the other.
  test_score.py VERA_PARITY_FOLDER POPC_EDR POPC_SHAPE_NPZ
Good: the first half of VERA's stock runs of DDAO against the second half; 22 pieces of 20 ns of the public membrane run against the whole run.
Bad: every row of ERRORS changes one thing and names the row of the table that has to say FAIL."""
import copy, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_threads
import numpy as np
import frames, gmxfiles, kit, make_reference, score, stats, tpr

TERMS = make_reference.TERMS
# what single frames of a good run look like (numbers of the engine's program on the CPU, 2026-12-24)
FRAME = {"step": 1000, "constraint_rms": 4.2e-7, "constraint_max": 1.2e-6, "water_max": 2.4e-6, "com_energy": 1e-6, "site_max_nm": 1.2e-7, "finite": True, "Thalf_solute": 300.9, "Tfull_solute": 297.9, "T_solute": 299.9, "Thalf_water": 300.6, "Tfull_water": 299.4, "T_water": 300.2}
JUDGE = {"step": 1000, "relF": 1.1e-6, "worst": 0.01, "rmsF": 989.0, "only_engine": [], "only_stock": ["Disper. corr."], "terms": {"Potential": (-278500.012, -278500.0), "Coulomb (SR)": (-330000.02, -330000.0)}}


def fake(system, stage, s, t, dof):
    r = object.__new__(score.Run); r.d = Path("."); r.t, r.s, r.N = t, s, t.natoms; r.real = r.N; n = int(s["step"][-1])
    r.info = dict(system=system, stage=stage, steps=n, dt=t.ir.dt, seconds=60.0, ns_per_day=2000.0, lincs_warnings=0, npme=kit.SYSTEMS[system]["npme"], exit=0, rebuilds=n // 500, prunes=n // 10, planned_anew=0, failed_before=[])
    rng = np.random.default_rng(5); f = []
    for k in range(20): f.append(dict(FRAME, step=1000 * (k + 1), T_solute=FRAME["T_solute"] + rng.normal(0, 8 if dof["solute"] < 1000 else 2)))
    r.r = {"frames": f, "dof": dof, "upper": [100], "order_names": [f"c{k}" for k in range(32)]}; r.j = [copy.deepcopy(JUDGE)]; r.z = {}; return r


def cut(s, a, b):
    k = (s["time"] >= a) & (s["time"] < b); q = {n: (v[k].copy() if n != "units" else v) for n, v in s.items()}; q["time"] = q["time"] - q["time"][0]; q["step"] = q["step"] - q["step"][0]; return q


def averages(s, k):
    return {n: list(stats.mean(s[n][k])[:2]) for n in TERMS if n in s}


def ddao(vera, system):
    """runs and reference from the two halves of the stock runs"""
    arm = {"ddao": "s2", "ddao4": "s4"}[system]; R, ref = {}, {}
    for stage in ("nve", "nvt", "npt"):
        q = make_reference.clean(gmxfiles.edr(vera / "runs" / f"ddao.{stage}.{arm}{'m' if stage == 'nve' else ''}" / "leg.edr")); t = tpr.read(vera / "inputs/ddao" / {"nve": f"nve.{arm}m.tpr", "nvt": f"nvt.{arm}.long.tpr", "npt": f"npt.{arm}.tpr"}[stage]); c = "Total Energy" if stage == "nve" else "Conserved En."
        end = float(q["time"][-1]); h = end / 2 if stage != "nvt" else 5000; a, b = cut(q, 0, h) if stage == "nvt" else q, cut(q, h, end + 1); r = R[stage] = fake(system, stage, a, t, frames.System(t).dof); k = b["time"] >= 0   # nve, npt: the whole run; its steps have to start at 0 for the random numbers
        e = ref[stage] = {"averages": averages(b, k), "drift": stats.slope(b["time"], b[c]) / r.N}
        if stage == "nve": e["scatter"] = float(np.std(b[c] - np.polyval(np.polyfit(b["time"], b[c], 1), b["time"])))
    g = json.loads((vera / "runs" / f"ddao.nve.{arm}m" / "leg.rdf.json").read_text())["g"]; ref["nve"]["g"] = json.loads((vera / "runs" / f"ddao.nve.{arm}" / "leg.rdf.json").read_text())["g"]; z = np.zeros(500); z[100:] = g
    R["nve"].z = {"r": (np.arange(500) + 0.5) * 0.002, "g": z}; return R, ref


def popc(s, shape, t, reference, a=100000.0, seed=1):
    """20 ns of the public run after 2 ns that the scorer leaves out; its conserved energy belongs to another barostat and is replaced by one that behaves as with C-rescale"""
    q = cut(s, a, a + 22000.0); rng = np.random.default_rng(seed); r = fake("popc", "npt", q, t, frames.System(t).dof); n = len(q["time"]); k = q["time"] >= 0; q["Conserved En."] = np.zeros(n); q["Conserved En."] = score.npt_drift(q, k, 4.5e-5, 5.0, r.N, True)["expected"] * r.N * q["time"] + rng.normal(0, 8, n)
    d = max(1, n // 2200); area = (q["Box-X"] * q["Box-Y"] / 100)[::d]; z = np.load(shape); b = np.polyfit(z["area"], np.c_[z["thickness"], z["order"]], 1)              # thickness and order follow the area; the rest of their scatter is noise
    rest = np.c_[z["thickness"], z["order"]] - (z["area"][:, None] * b[0] + b[1]); y = area[:, None] * b[0] + b[1] + rng.normal(0, 1, (len(area), 33)) * rest.std(0) * 0.5
    r.z = {"shape_time": q["time"][::d], "area": area, "thickness": y[:, 0], "order": y[:, 1:]}; return r


def table(R, name, ref):
    T = score.Table(); score.score({(name, k): r for k, r in R.items()}, {name: ref}, T); return T.rows


def bad(rows): return [r["what"] for r in rows if r["verdict"] == "FAIL"]


def shift(col, d): return lambda r: r.s.__setitem__(col, r.s[col] + d)
def heat(f): return lambda r: [r.s.__setitem__(c, f(r.s[c])) for c in r.s if c == "Temperature" or c.startswith("T-")]
def scale(col, f): return lambda r: r.s.__setitem__(col, r.s[col] * f)
def fluct(col, f): return lambda r: r.s.__setitem__(col, r.s[col].mean() + (r.s[col] - r.s[col].mean()) * f)
def slope(col, d): return lambda r: r.s.__setitem__(col, r.s[col] + d * r.N * r.s["time"])
def frame(key, v): return lambda r: r.r["frames"][7].__setitem__(key, v)
def info(key, v): return lambda r: r.info.__setitem__(key, v)
def zed(key, d): return lambda r: r.z.__setitem__(key, r.z[key] + d)


def hot(d):
    def f(r):
        for q in r.r["frames"]: q["T_solute"] += d
    return f


def pressures(d):
    def f(r):
        for a in ("Pressure", "Pres-XX", "Pres-YY", "Pres-ZZ"): r.s[a] = r.s[a] + d
    return f


def box(what):
    """another box than the one that stock's formula gives: wrong compressibility, time constant, noise or sign, or the pressure of another step"""
    def f(r):
        s, L = r.s, r.s["Box-X"]; e = np.diff(np.log(L))
        if what == "compressibility 1 % off": e = e * 1.01
        if what == "random number of the next step": e = np.roll(e, 1)
        if what == "one step twice as large": e[len(e) // 2] *= 2
        for a in "XYZ": s[f"Box-{a}"] = s[f"Box-{a}"][0] * np.exp(np.concatenate([[0], np.cumsum(e)]))
    return f


def judged(key, v): return lambda r: r.j[0].__setitem__(key, v)
def term(name, d): return lambda r: r.j[0]["terms"].__setitem__(name, (r.j[0]["terms"][name][0] + d, r.j[0]["terms"][name][1]))


ERRORS = {
    "ddao": [
        ("nve", "drift + 1e-4 per atom and ps", slope("Total Energy", 1e-4), "drift of the total energy"), ("nve", "drift - 1e-4 per atom and ps", slope("Total Energy", -1e-4), "drift of the total energy"),
        ("nve", "total energy fluctuates twice as much", fluct("Total Energy", 2.0), "scatter of the total energy"), ("nve", "first water shell 5 pm further out", lambda r: r.z.__setitem__("g", np.interp(r.z["r"] - 0.005, r.z["r"], r.z["g"])), "position of the first peak"),
        ("nvt", "1 K too hot", heat(lambda y: y + 1.0), "temperature"), ("nvt", "temperature fluctuates 25 % too little", heat(lambda y: y.mean() + 0.75 * (y - y.mean())), "fluctuation of the temperature"), ("nvt", "conserved energy + 8e-5 per atom and ps", slope("Conserved En.", 8e-5), "drift of the conserved energy"),
        ("nvt", "potential 0.06 % off", scale("Potential", 1.0006), "average Potential"), ("nvt", "pressure 25 bar off", shift("Pressure", 25.0), "average Pressure"),
        ("npt", "barostat: compressibility 1 % off", box("compressibility 1 % off"), "barostat steps"), ("npt", "barostat: random number of the next step", box("random number of the next step"), "barostat steps"), ("npt", "barostat: one step twice as large", box("one step twice as large"), "barostat steps"),
        ("npt", "conserved energy without the barostat's work", lambda r: slope("Conserved En.", -2.5e-4)(r), "drift of the conserved energy"), ("npt", "pressure 25 bar off", pressures(25.0), "pressure"), ("npt", "density 0.6 % off", scale("Density", 1.006), "average Density"),
        ("npt", "volume runs away", lambda r: r.s.__setitem__("Volume", r.s["Volume"] * (1 + 0.012 * r.s["time"] / r.s["time"][-1])), "volume, second half"),
        ("nvt", "a bond constraint is off", frame("constraint_rms", 3e-5), "bond constraints"), ("nvt", "a water molecule is deformed", frame("water_max", 5e-5), "water geometry"), ("nvt", "the system drifts away", frame("com_energy", 1.0), "motion of the whole system"),
        ("nvt", "forces 1e-5 off", judged("relF", 1e-5), "forces against double precision"), ("nvt", "one atom is wrong", judged("worst", 1.0), "worst atom"), ("nvt", "Coulomb energy 2 kJ/mol off", term("Coulomb (SR)", 2.0), "energy terms"),
        ("nvt", "a LINCS warning", info("lincs_warnings", 1), "LINCS warnings"), ("nvt", "the last 1000 steps are missing", lambda r: info("steps", r.info["steps"] + 1000)(r), "steps missing"), ("nvt", "one value isn't a number", lambda r: r.s["Pres-XY"].__setitem__(5, np.nan), "values that aren't numbers"),
        ("nvt", "an earlier attempt ended with an error", info("failed_before", [{"finished": "2026-12-24 21:00:00", "exit": 1, "last": "atoms moved too far"}]), "earlier attempts"), ("nvt", "the pair lists were never rebuilt", info("rebuilds", 0), "pair lists never rebuilt")],
    "popc": [
        ("npt", "solute 7 K hotter than the water", hot(7.0), "temperature of solute minus water"), ("npt", "area 5 % larger", lambda r: (scale("Box-X", 1.05)(r), scale("Box-Z", 1 / 1.05)(r)), "area per lipid"), ("npt", "bilayer 0.2 nm thicker", zed("thickness", 0.2), "distance of the phosphorus planes"),
        ("npt", "tails less ordered", zed("order", -0.04), "order parameter, mean"), ("npt", "one carbon wrong", lambda r: r.z["order"].__setitem__((slice(None), 5), r.z["order"][:, 5] + 0.08), "order parameter, largest"), ("npt", "a lipid changes the leaflet", lambda r: r.r.__setitem__("upper", [100, 101]), "lipids per leaflet"),
        ("npt", "volume fluctuates 20 % too much", fluct("Volume", 1.2), "fluctuation of the volume"), ("npt", "potential 0.12 % off", scale("Potential", 1.0012), "average Potential"), ("npt", "bonds 1 % too hot", scale("Bond", 1.01), "average Bond"), ("npt", "30 bar more along z", shift("Pres-ZZ", 30.0), "pressure along z"), ("npt", "a virtual site is off", frame("site_max_nm", 1e-4), "virtual sites"),
        ("npt", "conserved energy + 2.5e-4 per atom and ps", slope("Conserved En.", 2.5e-4), "drift of the conserved energy")]}


def main():
    vera, edr, shape = map(Path, sys.argv[1:4]); wrong = 0; reference = json.loads((Path(__file__).resolve().parent / "reference.json").read_text()); base = {}
    for name in ("ddao", "ddao4"):
        R, ref = ddao(vera, name); rows = table(R, name, ref); base[name] = (R, ref); n = {v: sum(r["verdict"] == v for r in rows) for v in ("PASS", "OPEN", "FAIL")}; print(f"good run, stock {name}: {n}", *(f"\n    {r['verdict']} {r['stage']} {r['what']}: {r['value']:.4g} +- {r['error']:.2g}, reference {r['reference']}, limit {r['limit']:.3g}" for r in rows if r["verdict"] in ("OPEN", "FAIL"))); wrong += n["FAIL"]
    R, ref = base["ddao"]; Q = {"nvt": copy.deepcopy(R["nvt"])}; info("failed_before", [{"finished": "2026-12-24 21:00:00", "exit": 125, "last": "docker"}])(Q["nvt"]); n = len(bad(table(Q, "ddao", ref))); wrong += n; print(f"good run after an attempt that docker didn't start: {n} FAIL")
    s = gmxfiles.edr(edr); t = tpr.read(kit.base("popc")); count = {}
    for k in range(22):
        for r in table({"npt": popc(s, shape, t, reference["popc"], 50000 + 20000.0 * k, k)}, "popc", reference["popc"]):
            if r["limit"] is not None: c = count.setdefault(r["what"], {"PASS": 0, "OPEN": 0, "FAIL": 0}); c[r["verdict"]] += 1
    print("good runs, 22 pieces of the public membrane run, PASS/OPEN/FAIL:"); [print(f"    {c['PASS']:2d} {c['OPEN']:2d} {c['FAIL']:2d}  {w}") for w, c in count.items() if c["PASS"] < 22]; wrong += sum(c["FAIL"] for c in count.values())
    base["popc"] = ({"npt": popc(s, shape, t, reference["popc"])}, reference["popc"]); found = 0; total = 0
    for name, errors in ERRORS.items():
        R, ref = base[name]
        for stage, what, change, row in errors:
            Q = {stage: copy.deepcopy(R[stage])}; change(Q[stage]); b = bad(table(Q, name, ref)); hit = any(w.startswith(row) for w in b); total += 1; found += hit; wrong += not hit
            print(f"{'found ' if hit else 'MISSED'} {name} {stage}: {what}" + (f"   also FAIL: {[w for w in b if not w.startswith(row)]}" if len(b) > hit else ""))
    print(f"\n{found} of {total} planted errors found; {'PASS' if not wrong else f'{wrong} PROBLEMS'}"); return bool(wrong)


if __name__ == "__main__": sys.exit(main())
