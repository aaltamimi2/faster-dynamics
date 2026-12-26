#!/usr/bin/env python3
"""CG-V79: the promises of the universal loop (orion_v79_loop_test.py) with KIRA's parts at work: every term, sites, restraints, constraints, pulling.

  kira_v79_loop_test.py PROGRAM OUT [SYSTEM ...]          SYSTEM: one of SYSTEMS, refused, cuts or riders; cuts:NAME and riders:NAME do one system only

PROGRAM as in kira_v79_stock_parity.py, which makes the systems. The start structures are strained, so the time step is 0.004 ps, and 0.002 ps for the network
and the many small molecules: their triangles and stars relax into shapes for which the expansion of LINCS no longer converges, after 170 to 280 steps of 0.004 ps.
Same bits: graphs or every launch by itself; runs that go on and runs that restart, also with the centres of the step before as references of pulling; threads in
random order (CPU). Same results: new plans in the middle of a run; other periods for lists.
cuts: constraints in blocks and patches of other sizes have the same bits, as long as nothing depends on sums over blocks, so without couplings. A patch that knows too
little of its neighbours shows nowhere else, because LINCS repairs small errors by itself.
riders: bonded terms, restraints and virtual sites that ride in the update, some or all of them with launches of their own, and a mixture, again without couplings: same bits.
few: what the planner does by itself, everywhere else it has to let all terms ride that can. As few as here stay together if some can't ride.
The same for the forces of pulling, which ride in the systems named pull-few, and don't if a pulled bead belongs to a network of constraints.
refused: angles from an absolute reference that can't be right. grompp lets them through, because it measures their second vector from the origin, too.
Sums of forces have the same bits in any order as long as every component stays below 2^13 = 8,192 kJ/(mol nm), see onGrid() in orion_v79_state.cuh. In a random
network a torsion may pass a straight angle, where its forces have no limit, so START names a start structure in which that doesn't happen within 300 steps.
"""
import pathlib, re, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import kira_v79_stock_parity as k
import orion_v79_loop_test as l

SMALL = {"dt": "0.004"}
GROUPS = {n: v for n, v in l.RUN.items() if n in ("tc-grps", "tau-t", "ref-t")}
SYSTEMS = {  # name in k.CASES: changes of the settings there
    "everything": {**GROUPS, "nstcalcenergy": "7", "nstenergy": "49", "nsttcouple": "5"},
    "network": {"dt": "0.002"},
    "pull-skewed": {**GROUPS},
    "rings-rahman": {"nstpcouple": "5", "nstcomm": "25"},
    "posres-all": {**GROUPS},
}
START = {"everything": 22, "mixture": 22}  # random numbers of make_system(), otherwise 7. Largest component of a force here: 2,776
CUTS = {"network": (512, 300, 200), "network-2-1": (512, 200, 128), "network-8-2": (512, 400), "rings-8-2": (512, 16)}  # GMX5X_CONSTRAINT_PATCH
RIDE = {"ref": {}, "few": {"GMX5X_TERMS": ""}, "sites": {"GMX5X_SITES": "apart"}, "terms": {"GMX5X_TERMS": "apart"}, "apart": {"GMX5X_SITES": "apart", "GMX5X_TERMS": "apart"}, "mixed": {"GMX5X_CONSTRAINT_PATCH": "16"},
        "restraints": {"GMX5X_RESTRAINTS": "apart"}, "old": {"GMX5X_ROWS": "long", "GMX5X_BUNDLES": "kinds"}, "scatter": {"CUDA_ON_CPU_SCATTER": "3"}}
STILL = {"tcoupl": "no", "pcoupl": "no", "comm-mode": "none", "nstxout": "7", "nstvout": "7", "nstfout": "14"}


def refused(program, root):
    lines, box, usual = [], np.diag(k.BOXES["cube"][0]), k.COORDS
    for name, start, reason in (("start", "yes", "refused: pull-start: pull coordinate 1: start = yes"), ("far", "no", "refused: pull: pull coordinate 1 has no defined value in the start structure: groups 3 and 4 are ")):
        out, k.CASES[name] = root / "refused" / name, ("cube", True, {"pull", "bonds"}, {})
        out.mkdir(parents=True, exist_ok=True)
        l.make_system(out, "cube", True)
        if name == "far":  # one bead on each side of the origin, both within 0.49 of the box from there, but not from each other
            x = np.array([[float(line[20 + 12 * d:32 + 12 * d]) for d in range(3)] for line in (out / "start.gro").read_text().splitlines()[2:-1]])
            r = np.linalg.norm(k.nearest(x - k.ORIGIN, box), axis=1)
            shell = np.flatnonzero((r > 2.0) & (r < 2.6))
            ends = shell[0], next(b for b in shell if np.linalg.norm(k.nearest(x[b] - x[shell[0]], box)) > 2.8)
            text = (out / "index.ndx").read_text()
            for g, b in zip((3, 4), ends):
                text, k.MIDDLE[name][g] = re.sub(rf"(\[ PULL_{g} \]\n)[\d\n]+", rf"\g<1>{b + 1}\n", text), b + 1
            (out / "index.ndx").write_text(text)
        k.COORDS = [("umbrella", "angle", "0 2 3 4", None, None, 20, 0, 60)]
        l.grompp(out, {**l.RUN, "pull-coord1-start": start})
        k.COORDS = usual
        code, text = k.o.run(out, "ours", program, "-s", "md.tpr", "-deffnm", "us", ok=False), (out / "ours.txt").read_text()
        said = re.search("refused: .*", text)
        lines.append((code == 3 and reason in text, f"refused  {name}: exit code {code}, {said.group(0) if said else text.strip()[-200:]}"))
    return lines


def cuts(program, root, only=""):
    for name, sizes in CUTS.items():
        if only not in ("", name):
            continue
        shape, _, _, change = k.CASES[name][:4]
        out, parts = root / "cuts" / name, []
        out.mkdir(parents=True, exist_ok=True)
        l.make_system(out, shape, True)
        l.grompp(out, {**l.RUN, **change, **SMALL, **STILL, "nsteps": "98"})
        for size in sizes:
            _, text = l.go(program, out, f"cut{size}", env={"GMX5X_CONSTRAINT_PATCH": str(size), "GMX5X_TERMS": "ride"})
            parts.append(sum(map(int, re.search(r"(\d+) blocks of molecules and (\d+) patches", text).groups())))
            if len(parts) > 1:
                same = (out / f"cut{sizes[0]}.trr").read_bytes() == (out / f"cut{size}.trr").read_bytes()
                yield same and parts[-1] > parts[-2], f"cuts     {name}: {parts[-1]} parts instead of {parts[0]}: {'same' if same else 'OTHER'} bits"


def riders(program, root, only=""):
    k.CASES["mixture"] = (*k.CASES["everything"][:2], k.CASES["everything"][2] - {"pull"}, *k.CASES["everything"][3:])  # the force of pulling is on no grid, so its bits depend on the order
    for name in ("sites-skewed", "rings-rahman", "mixture", "molecules", "tethers", "tethers-com", "tethers-all", "tethers-two"):
        if only not in ("", name):
            continue
        shape, _, _, change = k.CASES[name][:4]
        out = root / "riders" / name
        out.mkdir(parents=True, exist_ok=True)
        l.make_system(out, shape, True)
        l.grompp(out, {**l.RUN, **change, "dt": "0.002" if name == "molecules" else SMALL["dt"], **STILL, "nstcalcenergy": "10"})
        for run, env in RIDE.items():
            _, text = l.go(program, out, run, env={"GMX5X_CONSTRAINT_PATCH": "512", "GMX5X_TERMS": "ride", **env})
            terms, sites, ride, tied, hung, held = (int((re.findall(p, text) or ["0"])[0]) for p in (r" terms=(\d+)", r" sites=(\d+)", r"(\d+) sites ride", r"(\d+) bonded terms ride", r"(\d+) of them restraints", r"update=(\d+) constraints"))
            if run == "ref":
                most, tethers = tied, hung
            if run == "mixed" and (not held or name in ("molecules", "tethers-com")) or run == "restraints" and not tethers:
                continue  # the switch cuts molecules by their constraints, and here none of them has enough; there are no restraints
            if run == "mixed":
                enough = 0 < ride + tied and (ride < sites or tied < most)
            elif run == "few":
                enough = ride == sites and tied == (most if most == terms else 0)
            elif run == "old":
                enough = ride == sites and tied == most and "in short rows" not in text
            elif run == "restraints":
                enough = ride == sites and hung == 0 and tied == most - tethers
            else:
                enough = ride == (0 if "GMX5X_SITES" in env else sites) and (tied == 0 if "GMX5X_TERMS" in env else (tied > 0) == (terms > 0) or "GMX5X_SITES" in env)
            same = (out / "ref.trr").read_bytes() == (out / f"{run}.trr").read_bytes()
            yield enough and same, f"riders   {name}, {run}: {ride} of {sites} sites and {tied} of {terms} bonded terms ride, {hung} restraints among them" + (", same bits" if same else ", OTHER BITS") * (run != "ref")
    k.CASES["pull-network"] = ("cube", True, {"network", "pull", "few", "loose"}, k.STILL)
    for name in ("pull-few", "pull-few-skewed", "pull-network", "pull-site", "pull-few-tethers"):
        if only not in ("", name):
            continue
        shape, _, _, change = k.CASES[name][:4]
        out = root / "riders" / name
        out.mkdir(parents=True, exist_ok=True)
        l.make_system(out, shape, True)
        l.grompp(out, {**l.RUN, **change, "dt": "0.002" if name == "pull-network" else SMALL["dt"], **STILL, "nstcalcenergy": "10"})
        # The force of pulling isn't on the grid of 2^-11, so the last bit of a sum depends on whether it is added before the bonded terms (they ride) or behind them (apart). few: what the
        # planner chooses, terms apart here. So there are two runs to compare with
        for run, (to, env) in {"ref": ("ref", {}), "pull": ("ref", {"GMX5X_PULL": "apart"}), "scatter": ("ref", {"CUDA_ON_CPU_SCATTER": "3"}), "few": ("few", {"GMX5X_TERMS": ""}),
                               "both": ("few", {"GMX5X_PULL": "apart", "GMX5X_TERMS": ""}), "few scatter": ("few", {"CUDA_ON_CPU_SCATTER": "3", "GMX5X_TERMS": ""}),
                               "restraints": ("restraints", {"GMX5X_RESTRAINTS": "apart"}), "restraints both": ("restraints", {"GMX5X_RESTRAINTS": "apart", "GMX5X_PULL": "apart"})}.items():
            if run.startswith("restraints") and name != "pull-few-tethers":
                continue
            run = run.replace(" ", "_")
            _, text = l.go(program, out, run, env={"GMX5X_CONSTRAINT_PATCH": "512", "GMX5X_TERMS": "ride", **env})
            rides, hung = "pull forces ride" in text, "of them restraints" in text
            files = ("trr", "edr") if run.endswith("scatter") else ("trr",)  # the last bits of the kinetic energy depend on who is in a block, and other beads are if terms or pull forces ride
            same = all((out / f"{to}.{e}").read_bytes() == (out / f"{run}.{e}").read_bytes() for e in files)
            what = "" if run == to else f", same bits as {to}" if same else f", OTHER BITS than {to}"
            yield same and rides == (name not in ("pull-network", "pull-site") and "GMX5X_PULL" not in env) and hung == (name == "pull-few-tethers" and not to.startswith(("few", "restraints"))), f"riders   {name}, {run}: pull forces {'ride' if rides else 'have their own launch'}{what}"


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    l.make_system, l.grompp = (lambda out, shape, charged: k.make_system(out, shape, charged, START.get(out.name, 7))), k.grompp
    bad = total = 0
    for name in sys.argv[3:] or [*SYSTEMS, "refused", "cuts", "riders"]:
        part, _, only = name.partition(":")
        if part in ("cuts", "riders"):
            lines = {"cuts": cuts, "riders": riders}[part](program, root, only)
        elif name == "refused":
            lines = refused(program, root)
        else:
            shape, _, _, change = k.CASES[name][:4]
            l.SYSTEMS[name] = (shape, {**change, **SMALL, **SYSTEMS[name]})
            k.o.ENV["GMX5X_CONSTRAINT_PATCH"] = str(k.PATCH.get(name, 512))
            k.o.ENV.setdefault("GMX5X_TERMS", "ride")
            lines = l.system(program, root, name)
            same = all((root / name / f"ref.{e}").read_bytes() == (root / name / f"scatter.{e}").read_bytes() for e in ("trr", "edr"))
            lines.append((same, f"{name:8s} threads in random order: same bits"))
        for good, line in lines:
            print("ok  " if good else "FAIL", line, flush=True)
            bad, total = bad + (not good), total + 1
    print(f"{'FAIL' if bad else 'PASS'}: {total - bad} of {total}")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
