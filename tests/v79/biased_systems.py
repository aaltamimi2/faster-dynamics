#!/usr/bin/env python3
"""Systems for biased_riders.py (KIRA): biased_systems.py OUT. Terms, sites, constraints, restraints of kira_v79_stock_parity.py in rectangular boxes; steps without energies between two searches."""
import pathlib, sys
sys.path[:0] = ["/home/aaltamimi2/gmx5x-lab/.work/kira/v79/v3", "/home/aaltamimi2/gmx5x-lab/.work/cg_v79_repo/tests/v79"]
import kira_v79_stock_parity as k
import kira_v79_loop_test as t
l = t.l
l.grompp = k.grompp
everything = k.CASES["everything"]
k.CASES["mixture"] = ("brick", True, everything[2] - {"pull"}, everything[3], *everything[4:])
k.CASES["molecules"] = ("brick", *k.CASES["molecules"][1:])
for name, seed, more in (("mixture", 22, {"dt": "0.004"}), ("molecules", 7, {"dt": "0.002", **t.STILL})):
    out = pathlib.Path(sys.argv[1]).resolve() / name
    out.mkdir(parents=True, exist_ok=True)
    k.make_system(out, "brick", True, seed)
    k.grompp(out, {**l.RUN, **k.CASES[name][3], **more, "nstcalcenergy": "10", "nstenergy": "20", "nstxout": "20", "nstvout": "20", "nstfout": "20", "nsteps": "1000"})
    print(name, (out / "md.tpr").stat().st_size)
