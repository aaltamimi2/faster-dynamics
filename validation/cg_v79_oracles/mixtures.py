#!/usr/bin/env python3
"""Random mixtures of molecules, settings, boxes and ensembles that CG-V79 accepts. The same number always gives the same system, named mix_NUMBER.

    GMX_D=... GMX=... python3 -B mixtures.py OUT FIRST-LAST [--text]      writes OUT/mix_NUMBER like systems.py, with about 1,500 beads each; from=FOLDER as there
Then: against_stock.py OUT (is the judge right?), selftest.py OUT perfect, suite.py prepare KIT OUT (is the engine right?)"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import catalog as c  # noqa: E402
from systems import BOXES, System, build, chain_a, chain_b, ring_1, rod_1, sites_1, slab_1  # noqa: E402

CHAIN = ["bonds:1", "angles:1", "angles:2", "angles:5", "angles:10", "dihedrals:1", "dihedrals:2", "dihedrals:3", "dihedrals:4", "dihedrals:5", "dihedrals:9", "dihedrals:11", "pairs:1", "pairs:2"]
SITES = ["2", "2fd", "3", "3fd", "3fad", "3out", "4fdn", "n"]


def mixture(number):
    rng = np.random.default_rng(1000 + number)
    pick = lambda *a: a[rng.integers(len(a))]                                                    # noqa: E731
    odds = lambda p: rng.random() < p                                                            # noqa: E731
    some = lambda a, b: float(f"{rng.uniform(a, b):.4g}")                                        # noqa: E731
    n = pick(4, 12, 12, 31, 32, 33, 64, 255, 257, 600)
    kinds = lambda m: [f"T{k}" for k in rng.integers(0, n, m)]                                   # noqa: E731
    charged, ewald = odds(0.8), odds(0.5)

    # box
    shape = pick("block", "block", "block", "dodecahedron", "octahedron", "prism", "skew")
    if shape == "block":
        H = np.array([some(5.7, 6.6) for _ in range(3)])
        if odds(0.3):
            H[1] = H[0]
        heights = H
    else:
        H = BOXES[shape] * {"dodecahedron": 7.4, "octahedron": 7.2, "prism": 6.8, "skew": 6.9}[shape]
        heights = np.diag(H)
    room = 0.5 * float(min(heights)) - 0.25

    # molecules
    longest = 16 if room >= 2.55 else int(1 + room / 0.36)                                       # the listed pair 1-8 of a stretched chain must stay below half of the box
    parts, m = [], {}
    if odds(0.7):
        terms = "all" if odds(0.4) else set(rng.choice(CHAIN, size=int(rng.integers(3, 10)), replace=False)) | {"bonds:1", "angles:2"}
        parts.append((chain_a(kinds(7), charged and longest >= 10, terms, longest), int(rng.integers(1, 6))))
    if odds(0.25):
        parts.append((chain_b(kinds(5)), int(rng.integers(1, 7))))
    if odds(0.6):
        s = "all" if odds(0.5) else set(rng.choice(SITES, size=int(rng.integers(1, 6)), replace=False))
        parts.append((sites_1(kinds(6), charged, s), int(rng.integers(1, 6))))
    if odds(0.5):
        parts.append((ring_1(kinds(4), charged=charged), int(rng.integers(1, 12))))
    if odds(0.4):
        parts.append((rod_1(kinds(5), int(rng.integers(3, 10))), int(rng.integers(1, 9))))
    if odds(0.2):
        parts.append((c.star(kinds(4), int(rng.integers(3, 7))), int(rng.integers(1, 5))))
    if odds(0.2) and not ewald and longest >= 8:                                                 # grompp: with a mesh no excluded beads beyond the cutoff
        parts.append((c.contacts(kinds(6), min(longest + 2, 14)), int(rng.integers(1, 3))))
    held = odds(0.3)
    if held:
        parts.append((slab_1(kinds(5), (6, 6), flat=None if odds(0.6) else [int(k) for k in rng.integers(1, 9, 3)]), 1))
        m["refcoord-scaling"] = pick("no", "all", "com")
        if odds(0.5) and longest == 16:
            parts.append((c.twisted(kinds(5)), int(rng.integers(1, 4))))
    names = [k.name for k, _ in parts]

    # pairs
    rc = some(0.9, 1.4)
    m |= {"rvdw": rc, "rcoulomb": rc, "vdw-modifier": pick("Potential-shift", "Potential-shift", "None", "Force-switch"), "DispCorr": pick("no", "no", "Ener", "EnerPres"),
          "epsilon-r": pick(15, 15, 10), "lincs-order": pick(4, 4, 6, 8), "lincs-iter": pick(1, 2, 2, 3)}
    if m["vdw-modifier"] == "Force-switch":
        m["rvdw-switch"] = round(rc - some(0.1, 0.4), 3)
    if ewald:
        m |= {"coulombtype": "PME", "rcoulomb": round(rc + pick(0.0, 0.0, some(0.0, 0.4)), 4), "ewald-rtol": pick(1e-5, 1e-5, 1e-4, 1e-6), "pme-order": pick(4, 5, 6),
              "fourierspacing": some(0.12, 0.22), "coulomb-modifier": pick("Potential-shift", "None")}
    else:
        m |= {"coulombtype": "Reaction-Field", "epsilon-rf": pick(0, 0, 78, 20), "coulomb-modifier": "Potential-shift"}
    ions = (0, 0)
    if charged:
        k = int(rng.integers(0, 60))
        ions = (k + pick(0, 0, 0, 5, 23), k + 1)

    # temperature
    groups = {}
    if odds(0.15):
        m["tcoupl"] = "no"
    else:
        own = list(rng.permutation(names))[: int(rng.integers(0, min(4, len(names) + 1)))]
        T = some(280, 320)
        same = m.get("pcoupl") == "C-rescale" or odds(0.5)
        pick(1, 2, 3)                                                                            # was the Berendsen thermostat, which V79 refuses; the draw stays, so that each number keeps its system
        m |= {"tcoupl": "v-rescale", "nsttcouple": pick(1, 2, 5, 10, 10, 7), "tc-grps": " ".join([*own, "Rest"]) if own else "System",
              "tau-t": " ".join(str(some(0.2, 3)) if not odds(0.08) else "-1" for _ in range(len(own) + 1)), "ref-t": " ".join(str(T if same else some(280, 320)) for _ in range(len(own) + 1))}
        if own:
            groups["Rest"] = c.rest(*own)
    # pressure
    free = held and odds(0.15)
    kind = pick("no", "Berendsen", "C-rescale", "C-rescale", "Parrinello-Rahman", "Parrinello-Rahman")
    if kind != "no":
        form = pick("isotropic", "semiisotropic", "semiisotropic", "anisotropic", "surface-tension")
        if (kind == "C-rescale" and form == "anisotropic") or (kind == "Parrinello-Rahman" and shape != "block" and form in ("anisotropic", "surface-tension")):
            form = "semiisotropic"
        if kind == "C-rescale" and "ref-t" in m and m["tcoupl"] != "no":
            m["ref-t"] = " ".join([m["ref-t"].split()[0]] * len(m["ref-t"].split()))
        if kind == "C-rescale" and m["tcoupl"] == "no":
            m |= {"tcoupl": "v-rescale", "tc-grps": "System", "tau-t": 1.0, "ref-t": 300}
        b, p = [some(5e-5, 4e-4) for _ in range(3)], [some(-3, 5) for _ in range(3)]
        m |= {"pcoupl": kind, "pcoupltype": form, "tau-p": some(3, 12), "nstpcouple": pick(1, 5, 10, 10, 20, 3),
              "compressibility": {"isotropic": b[0], "semiisotropic": f"{b[0]} {b[1]}", "anisotropic": f"{b[0]} {b[1]} {b[2]} 0 0 0", "surface-tension": f"{b[0]} {pick(0, b[1])}"}[form],
              "ref-p": {"isotropic": p[0], "semiisotropic": f"{p[0]} {p[1]}", "anisotropic": f"{p[0]} {p[1]} {p[2]} 0 0 0", "surface-tension": f"{some(50, 600)} {p[1]}"}[form]}
    # frozen beads, centre of mass
    if free:
        m |= {"freezegrps": "SLAB_1", "freezedim": pick("Y Y Y", "N N Y", "Y Y N"), "comm-mode": "None"}
    elif held or odds(0.2):
        m["comm-mode"] = "None"
    else:
        m["nstcomm"] = pick(1, 5, 10, 50)
        if names and odds(0.4):
            g = list(rng.permutation(names))[: int(rng.integers(1, min(4, len(names) + 1)))]
            m["comm-grps"] = " ".join(g)                                                         # the rest belongs to no group
    return System(f"mix_{number}", H, parts, c.types(n), fill=kinds(int(rng.integers(1, 4))), matrix=pick("free", "mixed", "mixed") if n < 300 else "free", ions=ions if charged else 0, mdp=m,
                  groups=groups, seed=number, density=some(7.0, 8.6), gen_pairs="no", fudge=(some(0.4, 1.0), some(0.4, 1.0)), comb=pick(1, 2, 3))


def main():
    a, old = [k for k in sys.argv[1:] if not k.startswith(("-", "from="))], next((k[5:] for k in sys.argv[1:] if k.startswith("from=")), None)
    if len(a) < 2:
        raise SystemExit(__doc__)
    first, last = map(int, a[1].split("-")) if "-" in a[1] else (int(a[1]),) * 2
    for k in range(first, last + 1):
        if "--text" in sys.argv:
            s = mixture(k)
            print(s.name, len(s.x), [(p.name, j) for p, j in s.parts], {o: v for o, v in s.mdp.items() if s.BASE.get(o) != v and "seed" not in o})
            continue
        c.CATALOG[f"mix_{k}"] = lambda k=k: mixture(k)
        try:
            print(build(f"mix_{k}", a[0], old, seconds=4.0), flush=True)
        except (SystemExit, Exception) as err:                     # noqa: BLE001
            text = str(err).strip()
            print(f"mix_{k}: not built: {' '.join(text[text.find('ERROR'):].split())[:300] if 'ERROR' in text else text[-200:]}", flush=True)


if __name__ == "__main__":
    main()
