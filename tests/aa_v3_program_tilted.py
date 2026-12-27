#!/usr/bin/env python3
"""What the program does by itself in tilted boxes (KIRA; the rectangular cases are ORION's aa_v3_program_test.py, whose tools are used here).

aa_v3_program_tilted.py PROGRAM SYSTEMS PARITY OUT [CASE ...]        TESTS=FOLDER: the folder with aa_v3_program_test.py, if it isn't this one

  restart    a dodecahedron in two parts and in one: the same trajectory
  other_tilt a checkpoint is refused when the input has another tilt, and taken when only the last digit of a .gro has changed
  graphs     with and without CUDA graphs: the same bytes
  squeezed   a dodecahedron and a prism that shrink: new lists on the way, the same trajectory as without them
  overflow   lists that overflow in a box that shrinks: the run goes on from its last checkpoint to the end
  crowded    lists with half their room: the program gives them more by itself
  refused    boxes that lean over by more than half an edge, or are too small for the cutoff: a message that names the reason
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("TESTS", str(Path(__file__).resolve().parent)))
import aa_v3_program_test as test  # noqa: E402

parity, oracle, settings = test.parity, test.oracle, test.settings
RARE = dict(nstcomm=10, nstxout=20, nstvout=20, nstfout=0, nstenergy=20, nstcalcenergy=20, nstlog=20, nsttcouple=10, nstpcouple=10)


def box(c, name, change):
    """st.gro with other numbers in its last line."""
    lines = (c.of / "st.gro").read_text().splitlines()
    b = [float(v) for v in lines[-1].split()]
    change(b)
    (c.out / name).write_text("\n".join([*lines[:-1], "".join(f"{v:10.5f}" for v in b)]) + "\n")
    return c.out / name


def last_line(text):
    return text.strip().splitlines()[-1] if text.strip() else ""


def restart(new):
    c, bad = new("dode", "dodecahedron"), []
    mdp = settings(c.of / "text.mdp", c.out / "run.mdp", nstcomm=5, nsttcouple=5, nstpcouple=5)
    codes = [c.run(mdp, "two", "-nsteps", 10)[0], c.run(mdp, "two", "-nsteps", 25, "-cpi", fresh=False)[0], c.run(mdp, "one", "-nsteps", 25)[0]]
    if codes != [0, 0, 0]:
        return [f"exit codes {codes}"]
    if "from a checkpoint" not in c.log("two"):
        bad.append("the second part didn't start from the checkpoint")
    a, b = (oracle.read_trr(c.out / f"{n}.trr") for n in ("one", "two"))
    print(f"  restart: {len(a)} and {len(b)} frames, box {a[0]['box'][0][0]:.5f} to {a[-1]['box'][0][0]:.5f} nm")
    return bad + parity.differences(c.out / "one.trr", c.out / "two.trr", 1e-5, 5e-3, 1e-3)


def other_tilt(new):
    c, bad = new("dode", "dodecahedron"), []
    mdp = c.of / "text.mdp"
    if c.run(mdp, "run", "-nsteps", 3)[0]:
        return ["the first part failed"]
    keep = {e: (c.out / f"run.{e}").read_bytes() for e in ("aacpt", "trr", "edr", "log", "gro")}

    def again(gro):
        for e, data in keep.items():
            (c.out / f"run.{e}").write_bytes(data)
        return c.run(mdp, "run", "-nsteps", 6, "-cpi", "-c", gro, fresh=False)

    for what, change, want in (("the same box", lambda b: None, 0), ("one digit in the last place", lambda b: b.__setitem__(7, b[7] + 1e-5), 0),
                               ("c leans over by 0.1 nm less", lambda b: b.__setitem__(7, b[7] - 0.1), 1), ("no tilt at all", lambda b: b.__setitem__(slice(3, 9), [0.0] * 6), 1)):
        code, text = again(box(c, "other.gro", change))
        print(f"  other_tilt: {what}: exit {code}{', ' + last_line(text)[:150] if code else ''}")
        if code != want:
            bad.append(f"{what}: exit {code}, expected {want}")
    return bad


def graphs(new):
    bad = []
    for system, of in (("dode", "dodecahedron"), ("octa", "octahedron")):
        c = new(system, of)
        mdp = settings(c.of / "text.mdp", c.out / f"{of}.mdp", nstcomm=10, nsttcouple=10, nstpcouple=10, nstxout=20, nstvout=20, nstfout=20, nstenergy=20, nstcalcenergy=20, nstlog=20)
        codes = c.run(mdp, f"{of}_with", "-nsteps", 60)[0], c.run(mdp, f"{of}_without", "-nsteps", 60, "-nograph")[0]
        same = (c.out / f"{of}_with.trr").read_bytes() == (c.out / f"{of}_without.trr").read_bytes()
        print(f"  graphs: {of}: exit {codes}, {'same bytes' if same else 'other bytes'}")
        if codes != (0, 0) or not same:
            bad.append(f"{of}: exit {codes}, same bytes: {same}")
    return bad


def squeezed(new):
    bad = []
    # New lists come when an edge has lost 1 %, seen 40 steps late here; a small box may lose 1.5 % before its bricks no longer fit. So the dodecahedron, whose height is
    # only 3.5 nm, has to shrink slowly: with 5000 bar and 0.25 ps it loses 1.7 % in 40 steps and stops, as a rectangular box does.
    for system, of, steps, change in (("dode", "dodecahedron", 240, dict(ref_p=8000, tau_p=3.0, rcoulomb=0.9, rvdw=0.9, rvdw_switch=0.75)),
                                      ("hexa", "prism-semi", 120, dict(ref_p="6000 3000", tau_p=0.25, rcoulomb=0.9, rvdw=0.9))):
        c = new(system, of)
        mdp, start = settings(c.of / "text.mdp", c.out / f"{of}.mdp", **change, **RARE), ("-r", c.system / "em.gro") if system == "hexa" else ()
        codes = c.run(mdp, f"{of}_follow", "-nsteps", steps, *start)[0], c.run(mdp, f"{of}_keep", "-nsteps", steps, "-keepplan", *start)[0]
        if codes != (0, 0):
            bad.append(f"{of}: exit codes {codes}")
            continue
        first, last = (f["box"] for f in (oracle.read_trr(c.out / f"{of}_follow.trr")[i] for i in (0, -1)))
        plans = c.log(f"{of}_follow").count("new pair lists at step"), c.log(f"{of}_keep").count("new pair lists at step")
        print(f"  squeezed: {of}: edges {first[0][0]:.4f} {first[2][2]:.4f} to {last[0][0]:.4f} {last[2][2]:.4f} nm, new lists {plans[0]} and {plans[1]} times")
        for i, j in ((1, 0), (2, 0), (2, 1)):  # the ratios of the tilt stay
            k = j
            if abs(first[i][j] / first[k][k] - last[i][j] / last[k][k]) > 3e-7:
                bad.append(f"{of}: the tilt changes, {first[i][j] / first[k][k]} to {last[i][j] / last[k][k]}")
        if not (plans[0] >= 1 and plans[1] == 0):
            bad.append(f"{of}: new lists {plans[0]} and {plans[1]} times")
        bad += [f"{of}: {d}" for d in parity.differences(c.out / f"{of}_follow.trr", c.out / f"{of}_keep.trr", 2e-3, 2e-1, 1e9)]
    return bad


def overflow(new):
    c, bad = new("dode", "dodecahedron"), []
    mdp = settings(c.of / "text.mdp", c.out / "overflow.mdp", ref_p=20000, tau_p=0.3, **RARE)
    code, text = c.run(mdp, "over", "-nsteps", 160, "-keepplan", "-cpt", 0.02)
    log = c.log("over")
    again, steps = log.count("Going on from the last checkpoint with new pair lists"), [int(f["step"]) for f in oracle.read_trr(c.out / "over.trr")]
    print(f"  overflow: exit {code}, went on from a checkpoint {again} times; frames {steps}; {last_line(text)[:200] if code else ''}")
    if code != 0 or "Complete." not in log:
        bad.append(f"exit {code}: {last_line(text)}")
    if again < 1:
        bad.append("the lists lasted, so nothing is tested")
    if steps != list(range(0, 161, 20)):
        bad.append(f"frames of the steps {steps}")
    return bad


def crowded(new):
    c, bad = new("octa", "octahedron"), []
    usual, tight = (c.run(c.of / "text.mdp", name, "-nsteps", 12, *more)[0] for name, more in (("usual", ()), ("tight", ("-listroom", 0.4))))
    if (usual, tight) != (0, 0):
        return [f"exit codes {usual} and {tight}"]
    told = re.search(r"a pair list was full right after planning; all of them have ([\d.]+) times", c.log("tight"))
    print(f"  crowded: {told[1] if told else 'no'} times the room of -listroom 0.4 were needed")
    if not told:
        bad.append("no list was full, so nothing is tested")
    return bad + parity.differences(c.out / "usual.trr", c.out / "tight.trr", 2e-6, 1e-3, 2e-4)


def refused(new):
    c, bad = new("dode", "dodecahedron"), []

    def scaled(f):
        def change(b):
            b[:] = [v * f for v in b]
        return change

    for what, change, mdp, words in (("c leans over by 0.55 a", lambda b: b.__setitem__(7, 0.55 * b[0]), {}, r"(?i)half|lean|tilt|skew"), ("an edge of 2.9 nm", scaled(0.82), {}, r"(?i)box|edge|cutoff"),
                                     ("b leaves the xy plane", lambda b: b.__setitem__(6, 0.5), {}, r"(?i)box vector")):
        code, text = c.run(settings(c.of / "text.mdp", c.out / "input.mdp", **mdp), "refused", "-nsteps", 1, "-c", box(c, "input.gro", change))
        print(f"  refused: {what}: exit {code}, {last_line(text)[:260]}")
        if code != 1 or not re.search(words, last_line(text)):
            bad.append(f"{what}: exit {code}, {last_line(text)[:200]}")
    return bad


def main():
    program, systems, results, out = (Path(a).resolve() for a in sys.argv[1:5])
    cases = {f.__name__: f for f in (restart, other_tilt, graphs, squeezed, overflow, crowded, refused)}
    failed = 0
    for name in sys.argv[5:] or cases:
        bad = cases[name](lambda system, of: test.Case(program, systems, results, out / name, system, of))
        failed += bool(bad)
        print(f"{name:10} {'FAIL' if bad else 'PASS'}", *(f"\n      {b}" for b in bad), flush=True)
    print("FAIL" if failed else "PASS")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
