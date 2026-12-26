"""CG-V79: do the lists still find every pair when the box is smaller than the one they were planned for? (KIRA)
   python3 -B kira_v79_shrink_test.py PROGRAM OUT FILE.tpr...

The loop asks for new plans only when a height of the box has fallen by 2 % (0.5 % for lists with a finer order), and the planner keeps room for that. Pressure coupling takes long to get there, so this test does it
in one go: the start of the run input is squeezed along some axes, and the program goes on from there with the plans that it has made for the box of the .tpr (-oldplans). The forces of that step come from lists
made with the old plan in the smaller box. They are worked out again from the same positions over all pairs, without any list. A pair that a list has missed shows up as another force.
A pair whose distance is the cutoff but for rounding may count in one of the two runs only, that is no fault (a box of 36,000 beads has about 5 pairs within 1e-6 nm of it): such a difference has to point exactly at
a bead within EDGE of a cutoff and leave nothing else over.
With an Ewald sum both runs get the cutoff that the planner has chosen, so that they share its mesh too.
RATIOS has to pass. TOO_SMALL is far below what the loop allows: there pairs may be missing, which shows that the test would notice.
PROGRAM: orion_v79_md with all real parts. Environment: RATIOS (0.9802), TOO_SMALL (0.93), AXES (xyz,xy,z), CUTOFFS (1.1), PROCESSES (1); EMU_ARCH, EMU_SM choose the card that the planner sees on the CPU."""
import concurrent.futures, itertools, os, pathlib, re, struct, subprocess, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from orion_v79_stock_parity import read_trr

RATIOS, TOO_SMALL = ([float(a) for a in os.environ.get(k, v).split(",") if a] for k, v in (("RATIOS", "0.9802"), ("TOO_SMALL", "0.93")))
AXES = os.environ.get("AXES", "xyz,xy,z").split(",")
CUTOFFS = [float(a) for a in os.environ.get("CUTOFFS", "1.1").split(",")]
LIMIT = 0.02  # kJ/(mol nm): the grid of the sums is 0.0005, a lost pair at the edge of the cutoff is worth more than 0.1
EDGE = 3e-6  # nm: places in single precision, in boxes of up to 32 nm


def run(program, tpr, name, *more, **env):
    e = {**os.environ, "OMP_NUM_THREADS": "1", **env}
    r = subprocess.run([program, "-s", str(tpr), "-deffnm", str(name), "-nsteps", "0", "-frames", "1", *map(str, more)], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    pathlib.Path(f"{name}.txt").write_text(r.stdout)
    return r.returncode, r.stdout, (r.stdout.strip().splitlines() or [""])[-1][:200]


def squeeze(source, target, axes, ratio):
    """The first frame of a .trr file with places and box multiplied by the ratio along these axes. The shape of a tilted box has to stay, so its tilted axes shrink together"""
    b = bytearray(pathlib.Path(source).read_bytes())
    head = 12 + (struct.unpack_from(">i", b, 8)[0] + 3) // 4 * 4
    h = struct.unpack_from(">13i", b, head)
    assert h[2] == 36 and h[3] == h[4] == 0 and h[7]
    at = head + 52 + 8
    box = np.frombuffer(b, ">f4", 9, at).reshape(3, 3).copy()
    for v in range(3):
        for c in range(v):
            if box[v, c] and ("xyz"[v] in axes) != ("xyz"[c] in axes):
                return False
    x = np.frombuffer(b, ">f4", h[7] // 4, at + 36).reshape(-1, 3).copy()
    for c in axes:
        d = "xyz".index(c)
        box[:, d] *= ratio
        x[:, d] *= ratio
    b[at:at + 36], b[at + 36:at + 36 + h[7]] = box.astype(">f4").tobytes(), x.astype(">f4").tobytes()
    pathlib.Path(target).write_bytes(b[:at + sum(h[2:5]) + sum(h[7:10])])
    return True


def at_the_edge(x, box, bead, difference, cutoffs):
    """The partners of this bead within EDGE of a cutoff, if they explain the difference between its two forces, else None"""
    r = x - x[bead]
    for v in (2, 1, 0):
        r -= np.rint(r[:, v] / box[v, v])[:, None] * box[v]
    best, length = r, np.sqrt((r**2).sum(axis=1))
    for shift in itertools.product((-1, 0, 1), repeat=3) if np.any(box != np.diag(np.diag(box))) else ():
        s = r + np.array(shift) @ box
        l = np.sqrt((s**2).sum(axis=1))
        best, length = np.where((l < length)[:, None], s, best), np.minimum(l, length)
    near = np.nonzero(np.min([np.abs(length - c) for c in cutoffs], axis=0) < EDGE)[0]
    if not len(near) or len(near) > 2:
        return None
    e = (best[near] / length[near, None]).T
    size = np.linalg.lstsq(e, difference, rcond=None)[0]
    return near if np.abs(difference - e @ size).max() < LIMIT else None


def one(program, out, tpr, axes, ratio, same):
    name = pathlib.Path(tpr).stem
    d, tag = pathlib.Path(out) / name, f"{axes}_{ratio}"
    if not squeeze(d / "start.trr", d / f"{tag}.trr", axes, ratio):
        return True, f"{name} {axes} x {ratio}: not for this shape of a box"
    code, lists, last = run(program, tpr, d / f"{tag}_lists", "-t", d / f"{tag}.trr", "-oldplans", **same)
    if code:
        return ratio in TOO_SMALL, f"{name} {axes} x {ratio}: with the old plans exit code {code}: {last}"
    code, everything, last = run(program, tpr, d / f"{tag}_all", "-t", d / f"{tag}.trr", "-oldplans", GMX5X_PAIRS="all", GMX5X_CHARGES="all", **same)
    if code or "bricks=none" not in everything:
        return False, f"{name} {axes} x {ratio}: over all pairs exit code {code}: {last}"
    old = [l for l in lists.splitlines() if l.startswith("the old plans:")][0]
    if " bricks=none" in old:
        return False, f"{name}: this box has no lists, so the test says nothing"
    a, b = read_trr(d / f"{tag}_lists.trr")[0], read_trr(d / f"{tag}_all.trr")[0]
    if not np.array_equal(a["x"], b["x"]):
        return False, f"{name} {axes} x {ratio}: the two runs don't have the same positions"
    delta = np.abs(a["f"] - b["f"]).max(axis=1)
    beads, edge = np.nonzero(delta > LIMIT)[0], []
    if 0 < len(beads) <= 20:
        x, box, f = np.asarray(a["x"], float), np.asarray(a["box"], float).reshape(3, 3), np.asarray(a["f"], float) - np.asarray(b["f"], float)
        edge = [(i, j) for i, j in ((i, at_the_edge(x, box, i, f[i], CUTOFFS + [float(same["GMX5X_EWALD_RC"])] * bool(same))) for i in beads) if j is not None]
    lost, text = len(beads) - len(edge), f"{int((delta > 0).sum())} of {len(delta)} forces differ, by at most {delta.max():.2e} kJ/(mol nm)"
    if edge:
        text += "; " + ", ".join(f"bead {i} (from 0) with {' and '.join(map(str, j))} at the cutoff to within {EDGE:g} nm" for i, j in edge)
    charged = ", charges with lists too" if "chargebricks=" in old and "chargebricks=none" not in old else ""
    if same:
        meshes = [re.search(r"(ewald|mesh)=\S*", [l for l in text.splitlines() if l.startswith("the old plans:")][0])[0].split(",")[0] for text in (lists, everything)]
        if meshes[0] != meshes[1]:
            return False, f"{name} {axes} x {ratio}: the two runs have {meshes[0]} and {meshes[1]}, so their forces can't be compared"
    if ratio in TOO_SMALL:
        return True, f"{name} {axes} x {ratio}, only to see whether the test notices: {'pairs are missing, ' if lost else 'no pair is missing, '}{text}"
    return lost == 0, f"{name} {axes} x {ratio}{charged}: {text}"


def main():
    program, out, files = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3:]
    bad = total = 0
    with concurrent.futures.ThreadPoolExecutor(int(os.environ.get("PROCESSES", 1))) as pool:
        todo = []
        for tpr in files:
            d = pathlib.Path(out) / pathlib.Path(tpr).stem
            d.mkdir(parents=True, exist_ok=True)
            code, text, last = run(program, tpr, d / "start")
            if code:
                sys.exit(f"{tpr}: exit code {code}: {last}")
            rc = re.search(r"ewald=mesh.* rcoulomb=([0-9.]+)", text)
            same = {"GMX5X_EWALD_RC": rc[1], "GMX5X_EWALD": "mesh"} if rc else {}
            todo += [pool.submit(one, program, out, tpr, a, r, same) for a in AXES for r in RATIOS + TOO_SMALL]
        for t in todo:
            good, line = t.result()
            print("ok  " if good else "FAIL", line, flush=True)
            bad, total = bad + (not good), total + 1
    print(f"{'FAIL' if bad else 'PASS'}: {total - bad} of {total}")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
