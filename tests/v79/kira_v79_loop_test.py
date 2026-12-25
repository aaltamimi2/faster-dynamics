#!/usr/bin/env python3
"""CG-V79: the promises of the universal loop (orion_v79_loop_test.py) with KIRA's parts at work: every term, sites, restraints, constraints, pulling.

  kira_v79_loop_test.py PROGRAM OUT [SYSTEM ...]          SYSTEM: one of SYSTEMS, refused or cuts

PROGRAM as in kira_v79_stock_parity.py, which makes the systems. The start structures are strained, so the time step is 0.004 ps, and 0.002 ps for the network: its
triangles relax into shapes for which the expansion of LINCS no longer converges, after some 170 steps of 0.004 ps.
Same bits: graphs or every launch by itself; runs that go on and runs that restart, also with the centres of the step before as references of pulling; threads in
random order (CPU). Same results: new plans in the middle of a run; other periods for lists.
cuts: constraints in blocks and patches of other sizes have the same bits, as long as nothing depends on sums over blocks, so without couplings. A patch that knows too
little of its neighbours shows nowhere else, because LINCS repairs small errors by itself.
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
START = {"everything": 22}  # random numbers of make_system(), otherwise 7. Largest component of a force here: 2,776
CUTS = {"network": (512, 300, 200), "network-2-1": (512, 200, 128), "network-8-2": (512, 400), "rings-8-2": (512, 16)}  # GMX5X_CONSTRAINT_PATCH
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


def cuts(program, root):
    lines = []
    for name, sizes in CUTS.items():
        shape, _, _, change = k.CASES[name][:4]
        out, parts = root / "cuts" / name, []
        out.mkdir(parents=True, exist_ok=True)
        l.make_system(out, shape, True)
        l.grompp(out, {**l.RUN, **change, **SMALL, **STILL, "nsteps": "98"})
        for size in sizes:
            _, text = l.go(program, out, f"cut{size}", env={"GMX5X_CONSTRAINT_PATCH": str(size)})
            parts.append(sum(map(int, re.search(r"constraints in (\d+) blocks and (\d+) patches", text).groups())))
            if len(parts) > 1:
                same = (out / f"cut{sizes[0]}.trr").read_bytes() == (out / f"cut{size}.trr").read_bytes()
                lines.append((same and parts[-1] > parts[-2], f"cuts     {name}: {parts[-1]} parts instead of {parts[0]}: {'same' if same else 'OTHER'} bits"))
    return lines


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    l.make_system, l.grompp = (lambda out, shape, charged: k.make_system(out, shape, charged, START.get(out.name, 7))), k.grompp
    bad = total = 0
    for name in sys.argv[3:] or [*SYSTEMS, "refused", "cuts"]:
        if name in ("refused", "cuts"):
            lines = {"refused": refused, "cuts": cuts}[name](program, root)
        else:
            shape, _, _, change = k.CASES[name][:4]
            l.SYSTEMS[name] = (shape, {**change, **SMALL, **SYSTEMS[name]})
            k.o.ENV["GMX5X_CONSTRAINT_PATCH"] = str(k.PATCH.get(name, 512))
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
