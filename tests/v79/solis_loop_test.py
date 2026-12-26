#!/usr/bin/env python3
"""CG-V79, Ewald electrostatics in the universal loop (SOLIS), with the tools of ORION's two tests. Their own systems have a reaction field.

  solis_loop_test.py PROGRAM OUT [parity] [loop] [tpr] [NAME ...]

PROGRAM   tests/v79/orion_v79_md.cu with -DREAL_MESH, alone or with other real parts, for the CPU or a card
parity    three frames against stock in double precision. Stock's settings are such that its own error doesn't count: order 12, 0.05 nm, ewald-rtol 1e-9
loop      same bits with and without graphs and after a restart, same results after going back, new plans for a box that shrinks
tpr       only makes the run inputs of the loop part, OUT/mesh/NAME/md.tpr, for tests on another computer
NAME      only these systems
Every system runs with the mesh and with the direct sum. PLAIN=1: the program has the plain pairs of the test. They count all of the energy with our beta, so only the
sum of the two Coulomb energies can be compared.
"""
import concurrent.futures as cf, os, pathlib, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orion_v79_loop_test as lt
import orion_v79_stock_parity as sp

PME = {"coulombtype": "PME", "pme-order": "12", "fourierspacing": "0.05", "ewald-rtol": "1e-9"}
CASES = {  # name: (box, net charge, changes of the settings, stock)
    "cube": ("cube", False, {}),
    "cube-net": ("cube", True, {"pcoupl": "Berendsen"}),
    "brick-net": ("brick", True, {**sp.SEMI, **sp.GROUPS}),
    "dodecahedron-net": ("dodecahedron", True, {}),
    "octahedron": ("octahedron", False, {"pcoupl": "Berendsen"}),
    "skewed-net": ("skewed", True, sp.SEMI),
    "hexagonal": ("hexagonal", False, {**sp.SEMI, "nsttcouple": "2", "nstpcouple": "2", "nstcomm": "2", "nstcalcenergy": "2", "nstenergy": "2", "nstlog": "2"}),
    "rahman-net": ("brick", True, {**sp.RAHMAN, "pcoupltype": "anisotropic", "compressibility": "3e-3 2e-3 1e-3 0 0 0", "ref-p": "100 50 20 0 0 0"}, sp.NEW),
}
# Forces of step 0, the worst bead against the rms force. Mesh: the error of the method that solis_mesh_test allows as well; with its usual settings stock is 3e-4 to
# 7e-3 away from the truth (rms). Direct sum: as with a reaction field, see REAL_PAIRS there, and roundings().
F0 = {"mesh": 1e-4, "direct": 1e-5}
NET = {name for name, c in CASES.items() if c[1]} | {"tilted"}
plain_system, plain_xvg = sp.make_system, sp.read_xvg


def make_system(out, shape, charged, seed=7):
    plain_system(out, shape, charged, seed)
    if pathlib.Path(out).name in NET:  # 18 beads get 1.5 e instead of 1 e
        top = out / "topol.top"
        text = top.read_text()
        assert text.count("ION_1 B 1 1.0 ") == 1
        top.write_text(text.replace("ION_1 B 1 1.0 ", "ION_1 B 1 1.5 "))


def roundings(path, folder):
    """What the direct sum may add to the error of step 0. Every block of waves and every share of the pairs rounds its part of a force to 2^-11, and the card decides how many
    there are (virial=BLOCKSx..x.., split=SHARES). Five times the expected error: one bead in 65,000 is worse by chance."""
    blocks, shares = re.search(r"virial=(\d+)x", path), re.search(r"split=(\d+)", path)
    if not blocks:  # the old kernel rounds once, and orion_v79_stock_parity.py allows for that
        return 0.0
    force = sp.read_trr(folder / "st.trr")[0]["f"]
    return 5.0 * np.sqrt((int(blocks[1]) + (int(shares[1]) if shares else 1)) / 12.0) * 2.0 ** -11 / np.sqrt((force ** 2).sum(1).mean())


def read_xvg(path):
    rows = plain_xvg(path)
    for r in rows:
        r["Coulomb"] = r.pop("Coulomb (SR)") + r.pop("Coul. recip.")
    return rows


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    what = [a for a in sys.argv[3:] if a in ("parity", "loop", "tpr")] or ["parity", "loop"]
    names = [a for a in sys.argv[3:] if a not in ("parity", "loop", "tpr")]
    sp.make_system = lt.make_system = make_system
    if os.environ.get("PLAIN"):
        sp.read_xvg = read_xvg
    sp.CASES.clear()
    sp.CASES.update({k: (shape, True, {**PME, **change}, *stock) for k, (shape, _, change, *stock) in CASES.items()})
    sp.LIMIT["f0"] = sp.MIXED["f0"] = F0["mesh"]
    lt.RUN.update({"coulombtype": "PME", "rcoulomb": "1.5", "rlist": "1.7"})  # a third of the mesh points of 1.1 nm, for the emulator
    if "tpr" in what:
        for name, (shape, change) in lt.SYSTEMS.items():
            (root / "mesh" / name).mkdir(parents=True, exist_ok=True)
            make_system(root / "mesh" / name, shape, True)
            sp.grompp(root / "mesh" / name, {**lt.RUN, **change})
    ways = {}
    for method in ("mesh", "direct"):
        ways[method] = root / method / "program.sh"
        ways[method].parent.mkdir(parents=True, exist_ok=True)
        ways[method].write_text(f'#!/bin/sh\nGMX5X_EWALD={method} exec "{program}" "$@"\n')
        ways[method].chmod(0o755)
    bad = total = 0
    with cf.ThreadPoolExecutor(2) as pool:
        if "parity" in what:
            print(f"{'':26s} " + " ".join(f"{t:>9s}" for t in ("x (nm)", "v (nm/ps)", "f0 / rms", "f / rms", "E / Epot", "p (bar)", "box (nm)")))
            for title, limit in (("limit", sp.LIMIT), ("limit, mixed precision", sp.MIXED)):
                print(f"{title:26s} " + " ".join(f"{v:9.0e}" for v in limit.values()))
            jobs = [(m, n, pool.submit(sp.case, p, p.parent, n)) for n in CASES if not names or n in names for m, p in ways.items()]
            for method, name, job in jobs:
                try:
                    worst, wrong = job.result()
                except Exception as e:  # noqa: BLE001: a case that can't run is a failed case
                    worst, wrong = {}, [str(e)]
                said = root / method / name / "ours.txt"
                path = next((w for w in said.read_text().split() if w.startswith("ewald=")), "ewald=none") if said.exists() else ""
                limit = F0[method]
                if method == "direct" and worst:
                    limit += roundings(said.read_text(), said.parent)
                if worst.get("f0", 0.0) > limit:
                    wrong.append(f"f, step 0: {worst['f0']:.1e} (limit {limit:.1e} for this method)")
                if not path.startswith(f"ewald={method}"):
                    wrong.append(f"{path} isn't what this case is for")
                print(f"{name:19s}{method:7s} " + " ".join(f"{worst[k]:9.1e}" if k in worst else " " * 9 for k in sp.LIMIT) + f"  {'FAIL' if wrong else 'ok'}  {path}", flush=True)
                for line in wrong[:8]:
                    print("     ", line)
                bad, total = bad + bool(wrong), total + 1
        if "loop" in what:
            jobs = []
            for method, p in ways.items():  # ENV of the test is shared: one after the other
                for n in lt.SYSTEMS:
                    if not names or n in names:
                        jobs.append((method, lt.system, (p, p.parent, n)))
                if not names or "shrinking" in names:
                    jobs.append((method, lt.shrinking, (p, p.parent)))
            for method, function, args in jobs:
                for good, line in function(*args):
                    print("ok  " if good else "FAIL", f"{method:7s}", line, flush=True)
                    bad, total = bad + (not good), total + 1
    print(f"{'FAIL' if bad else 'PASS'}: {total - bad} of {total}")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
