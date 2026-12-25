#!/usr/bin/env python3
"""CG-V79, universal loop against stock GROMACS in double precision (ORION): the same .tpr in both, two steps, everything that ends up in .trr and .edr.

  orion_v79_stock_parity.py PROGRAM OUT [CASE ...]

PROGRAM   tests/v79/orion_v79_md.cu, built for the CPU (tests/cuda_on_cpu/build.sh) or with nvcc
OUT       work folder; the systems (a few hundred beads) are made there
CASE      names of the table below, all of them if none is given; "refusals" checks that inputs outside of the contract stop with the right word
GMX_D     stock in double precision (default: 2021.7). It runs two steps per case on one CPU thread.
GMX_NEW   stock of our own line (05a553da8a) in mixed precision, for what 2021.7 does in another way: with beads outside of all COM groups it blows up by itself,
          and Parrinello-Rahman leaves the box alone in the first step
"""
import concurrent.futures as cf, os, pathlib, re, struct, subprocess, sys
import numpy as np

GMX = pathlib.Path(os.environ.get("GMX_D", pathlib.Path.home() / "gromacs-2021.7-double-local/bin/gmx_d"))
NEW = pathlib.Path(os.environ.get("GMX_NEW", "/tmp/gmx5x-v73-cpu-7Xcp3nM6/v140/build/bin/gmx"))
SHARE = GMX.parent.parent / "share/gromacs"
ENV = {**os.environ, "GMXLIB": str(SHARE / "top"), "GMX_MAXBACKUP": "-1", "OMP_NUM_THREADS": "1", "GMX_NBNXN_EWALD_ANALYTICAL": "1"}

MDP = {"integrator": "md", "dt": "0.02", "nsteps": "2", "cutoff-scheme": "Verlet", "verlet-buffer-tolerance": "-1", "rlist": "1.35", "nstlist": "10", "coulombtype": "reaction-field",
       "rcoulomb": "1.1", "epsilon-r": "15", "epsilon-rf": "0", "rvdw": "1.1", "vdw-modifier": "Potential-shift", "DispCorr": "no", "constraints": "none", "continuation": "no",
       "gen-vel": "yes", "gen-temp": "300", "gen-seed": "4711", "ld-seed": "2026", "comm-mode": "linear", "nstcomm": "1", "nstxout": "1", "nstvout": "1", "nstfout": "1", "nstenergy": "1",
       "nstcalcenergy": "1", "nstlog": "1", "tcoupl": "V-rescale", "nsttcouple": "1", "tc-grps": "System", "tau-t": "0.5", "ref-t": "300", "pcoupl": "C-rescale", "nstpcouple": "1", "tau-p": "2",
       "pcoupltype": "isotropic", "compressibility": "3e-4", "ref-p": "1"}
SEMI = {"pcoupltype": "semiisotropic", "compressibility": "3e-4 2e-4", "ref-p": "1 2"}
GROUPS = {"tc-grps": "NET_1 POLY_1 ION_1 ION_2", "tau-t": "0.5 0.2 1 2", "ref-t": "300 300 300 300"}
FREE = {**GROUPS, "tau-t": "0.5 0.2 1 -1", "ref-t": "300 310 290 0", "pcoupl": "Berendsen"}
RAHMAN = {"pcoupl": "Parrinello-Rahman", "tau-p": "5", "ref-p": "100", "compressibility": "3e-3"}
CASES = {  # name: (box, charged, changes of the settings)
    "bulk": ("cube", False, {}),
    "nve": ("cube", True, {"tcoupl": "no", "pcoupl": "no", "comm-mode": "none"}),
    "mixture": ("cube", True, {**SEMI, **GROUPS}),
    "free-group": ("cube", True, FREE),
    "com-groups": ("cube", True, {"comm-grps": "NET_1 POLY_1", "pcoupl": "Berendsen"}, NEW),
    "frozen": ("cube", True, {"freezegrps": "NET_1 ION_1", "freezedim": "Y N Y N Y N", "comm-mode": "none", "pcoupl": "no"}),
    "frozen-com": ("cube", True, {"freezegrps": "NET_1 ION_1", "freezedim": "Y Y Y N Y N", "comm-grps": "POLY_1"}, NEW),
    "force-switch": ("cube", True, {"vdw-modifier": "Force-switch", "rvdw-switch": "0.9", "epsilon-rf": "80", "rvdw": "1.2", "rcoulomb": "1.2"}),
    "plain-cutoff": ("cube", True, {"vdw-modifier": "None", "rvdw": "1.05", "rcoulomb": "1.05", "epsilon-rf": "15"}),
    "dodecahedron": ("dodecahedron", True, {}),
    "octahedron": ("octahedron", True, {"pcoupl": "Berendsen"}),
    "skewed": ("skewed", True, SEMI),
    "hexagonal": ("hexagonal", True, SEMI),
    "rahman": ("cube", True, RAHMAN, NEW),
    "rahman-semi": ("cube", True, {**RAHMAN, "pcoupltype": "semiisotropic", "compressibility": "3e-3 2e-3", "ref-p": "100 50"}, NEW),
    "rahman-aniso": ("brick", True, {**RAHMAN, "pcoupltype": "anisotropic", "compressibility": "3e-3 2e-3 1e-3 0 0 0", "ref-p": "100 50 20 0 0 0"}, NEW),
    "rahman-tension": ("brick", True, {**RAHMAN, "pcoupltype": "surface-tension", "compressibility": "3e-3 2e-3", "ref-p": "300 100"}, NEW),
    "rahman-tilted": ("dodecahedron", True, RAHMAN, NEW),
    "berendsen-semi": ("cube", True, {**SEMI, "pcoupl": "Berendsen"}),
    "berendsen-aniso": ("brick", True, {"pcoupl": "Berendsen", "pcoupltype": "anisotropic", "compressibility": "3e-4 2e-4 1e-4 0 0 0", "ref-p": "1 2 3 0 0 0"}),
    "tension": ("brick", True, {"pcoupl": "Berendsen", "pcoupltype": "surface-tension", "compressibility": "3e-4 2e-4", "ref-p": "300 1"}),
    "tension-crescale": ("brick", True, {"pcoupl": "C-rescale", "pcoupltype": "surface-tension", "compressibility": "3e-4 2e-4", "ref-p": "300 1"}),
    "rare-coupling": ("cube", True, {"nsttcouple": "2", "nstpcouple": "2", "nstcomm": "2", "nstcalcenergy": "2", "nstenergy": "2", "nstlog": "2"}),
}
# Edges and start positions are multiples of 1/128 nm: exact in 7 decimals and in floats. The ratios of the octahedron aren't.
BOXES = {"cube": ((4.625, 4.625, 4.625), (0, 0, 0)), "brick": ((4.25, 4.625, 5.375), (0, 0, 0)), "dodecahedron": ((5.25, 5.25, 3.703125), (0, 0.5, 0.5)),
         "octahedron": ((5.375, 5.0703125, 4.390625), (1 / 3, -1 / 3, 0.5)), "hexagonal": ((5.0, 4.328125, 4.75), (0.5, 0, 0)), "skewed": ((5.0, 5.25, 4.5), (0.3125, -0.375, 0.25))}
# Largest difference per case. f is a part of the rms force: at step 0 the positions are the same, later they are rounded to floats, 2.4e-7 nm from 4 nm on, and
# close Lennard-Jones pairs have up to 5e4 kJ/(mol nm^2). f0 leaves out what rounding forces to whole steps of 2^-11 does to a component, 2^-12 at most (onGrid).
LIMIT = {"x": 2e-6, "v": 2e-5, "f0": 3e-6, "f": 2e-4, "E": 2e-6, "p": 0.02, "box": 1e-6}
MIXED = {"x": 2e-6, "v": 2e-5, "f0": 2e-5, "f": 2e-4, "E": 1e-5, "p": 0.05, "box": 2e-6}  # stock in mixed precision
REAL_PAIRS = {"f0": 1e-5}  # pair forces in FP32, not the plain ones of the test: stock's own mixed precision is 6.2e-6 away from its double precision
REFUSED = {  # word: changes of the settings
    "tcoupl": {"tcoupl": "berendsen"}, "integrator": {"integrator": "sd"}, "comm-mode": {"comm-mode": "angular"}, "energygrps": {"energygrps": "NET_1 POLY_1"},
    "vdwtype": {"vdwtype": "PME", "coulombtype": "PME", "epsilon-r": "1"}, "vdw-modifier": {"vdw-modifier": "Potential-switch", "rvdw-switch": "0.9"}, "rvdw": {"rvdw": "0.7", "rcoulomb": "0.7"},
    "pbc": {"nwall": "2", "pbc": "xy", "wall-atomtype": "A B", "wall-type": "9-3", "wall-density": "5 5", "pcoupl": "no"}, "deform": {"deform": "0.001 0 0 0 0 0", "pcoupl": "no"},
    "annealing": {"annealing": "single", "annealing-npoints": "2", "annealing-time": "0 1", "annealing-temp": "300 310"}, "electric-field": {"electric-field-x": "0.1 0 0 0"},
    "acceleration": None, "tc-grps": None,
}
BROKEN = {  # numbers that grompp takes, for the first two or three beads; the code is always "topology"
    "FENE bond": "[ bonds ]\n1 2 7 nan 100", "harmonic potential": "[ bonds ]\n1 2 6 0.5 inf", "weight of a site": "[ virtual_sitesn ]\n1 3 2 nan 3 1.0", "angle": "[ angles ]\n1 2 3 2 nan 25",
    "mass": "", "charge": "", "Lennard-Jones": "",
}


REPEATED = "the same steps once more"  # the loop has seen a flag; without a reason for it in the test that is a race in our kernels or a bad card, although the numbers are right again


def run(out, name, *cmd, stdin=b"", ok=True):
    with open(out / f"{name}.txt", "w") as log:
        r = subprocess.run([str(c) for c in cmd], cwd=out, env=ENV, stdout=log, stderr=subprocess.STDOUT, timeout=600, input=stdin)
    if ok and r.returncode:
        raise RuntimeError(f"{name} failed: " + " | ".join((out / f"{name}.txt").read_text().strip().splitlines()[-6:])[:600])
    if ok and REPEATED in (out / f"{name}.txt").read_text(errors="replace"):
        raise RuntimeError(f"{name} had to repeat steps: " + next(line for line in (out / f"{name}.txt").read_text(errors="replace").splitlines() if REPEATED in line)[:300])
    return r.returncode


def make_system(out, shape, charged, seed=7):
    """A mixture of single beads of four kinds on a slightly disturbed grid"""
    rng = np.random.default_rng(seed)
    (a, b, c), (xy, xz, yz) = BOXES[shape]
    box = np.array([[a, 0, 0], [xy * a, b, 0], [xz * a, yz * b, c]])
    n = np.maximum(1, np.rint(np.array([a, b, c]) / 0.5)).astype(int)
    grid = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    s = (grid + 0.5) / n
    x = np.rint((s @ box + rng.uniform(-0.025, 0.025, (len(s), 3))) * 128) / 128
    kinds = np.array(["NET_1"] * len(x), dtype=object)
    order = rng.permutation(len(x))
    kinds[order[: len(x) // 4]] = "POLY_1"
    ions = 2 * (len(x) // 40)
    kinds[order[len(x) // 4: len(x) // 4 + ions // 2]] = "ION_1"
    kinds[order[len(x) // 4 + ions // 2: len(x) // 4 + ions]] = "ION_2"
    names = ["NET_1", "POLY_1", "ION_1", "ION_2"]
    x = np.concatenate([x[kinds == k] for k in names])
    kinds = np.concatenate([kinds[kinds == k] for k in names])
    m = box
    lines = ["bulk", f"{len(x)}"] + [f"{i % 99999 + 1:5d}{k[:5]:5s}{'B':>5s}{i % 99999 + 1:5d}" + "".join(f"{v:12.7f}" for v in p) for i, (k, p) in enumerate(zip(kinds, x))]
    lines.append(" ".join(f"{v:.7f}" for v in (m[0, 0], m[1, 1], m[2, 2], 0, 0, m[1, 0], 0, m[2, 0], m[2, 1])))
    (out / "start.gro").write_text("\n".join(lines) + "\n")
    q = 1.0 if charged else 0.0
    top = ["[ defaults ]", "1 2 no 1.0 1.0", "[ atomtypes ]"] + [f"{t} 72.0 0.0 A 0.0 0.0" for t in "ABCDU"] + ["[ nonbond_params ]"]
    level = {"AA": 4.65, "AB": 3.2, "AC": 4.9, "AD": 4.4, "BB": 3.9, "BC": 2.7, "BD": 2.1, "CC": 3.6, "CD": 4.1, "DD": 3.0}
    top += [f"{k[0]} {k[1]} 1 {0.47 if k != 'CD' else 0.43} {e}" for k, e in level.items()]
    for name, t, charge, mass in (("NET_1", "A", 0.0, 72.0), ("POLY_1", "B", 0.0, 54.0), ("ION_1", "C", q, 54.0), ("ION_2", "D", -q, 36.0)):
        top += ["[ moleculetype ]", f"{name} 1", "[ atoms ]", f"1 {t} 1 {name[:5]} B 1 {charge} {mass}"]
    top += ["[ system ]", "bulk", "[ molecules ]"] + [f"{k} {(kinds == k).sum()}" for k in names]
    (out / "topol.top").write_text("\n".join(top) + "\n")
    index = [f"[ System ]\n" + " ".join(str(i + 1) for i in range(len(x)))] + [f"[ {k} ]\n" + "\n".join(str(i + 1) for i in np.flatnonzero(kinds == k)) for k in names]
    (out / "index.ndx").write_text("\n".join(index) + "\n")


def grompp(out, change, ok=True, stock=GMX):
    (out / "md.mdp").write_text("".join(f"{k} = {v}\n" for k, v in {**MDP, **change}.items()))
    return run(out, "grompp", stock, "-quiet", "-nobackup", "grompp", "-f", "md.mdp", "-c", "start.gro", "-p", "topol.top", "-n", "index.ndx", "-o", "md.tpr", "-po", "out.mdp", "-maxwarn", "9", ok=ok)


def read_trr(path):
    b, at, out = pathlib.Path(path).read_bytes(), 0, []
    while at < len(b):
        n = struct.unpack_from(">i", b, at + 8)[0]
        at += 12 + (n + 3) // 4 * 4
        h = struct.unpack_from(">13i", b, at)
        at += 52
        wide = h[2] == 72
        at += 16 if wide else 8
        frame = {"step": h[11]}
        for key, size in (("box", h[2]), ("vir", h[3]), ("pres", h[4]), ("x", h[7]), ("v", h[8]), ("f", h[9])):
            if size:
                frame[key] = np.frombuffer(b, ">f8" if wide else ">f4", size // (8 if wide else 4), at).reshape(-1, 3).astype(float)
                at += size
        out.append(frame)
    return out


def read_xvg(path):
    names, rows = [], []
    for line in pathlib.Path(path).read_text().splitlines():
        m = re.match(r'@ s\d+ legend "(.*)"', line)
        if m:
            names.append(m.group(1))
        elif line and line[0] not in "#@":
            rows.append([float(v) for v in line.split()])
    return [dict(zip(names, r[1:]), t=r[0]) for r in rows]


def edge_pairs(frames, cutoffs):
    """Pairs that lie so close to a cutoff that the rounding of positions to floats decides whether they count"""
    n = 0
    for f in frames:
        s = f["x"] @ np.linalg.inv(f["box"])
        d = s[:, None] - s[None]
        d -= np.rint(d)
        r = np.sqrt(((d @ f["box"]) ** 2).sum(-1))[np.triu_indices(len(s), 1)]
        n += sum(int((abs(r - c) < 6e-7).sum()) for c in set(cutoffs))
    return n


def case(program, root, name):
    shape, charged, change, stock = (*CASES[name], GMX)[:4]
    limit = MIXED if stock == NEW else LIMIT
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    settings = {**MDP, **change}
    for seed in range(4711, 4720):
        make_system(out, shape, charged, seed)
        grompp(out, {**change, "gen-seed": seed}, stock=stock)
        run(out, "stock", stock, "-quiet", "-nobackup", "mdrun", "-s", "md.tpr", "-deffnm", "st", "-ntmpi", "1", "-ntomp", "1", "-nb", "cpu")
        if not edge_pairs(read_trr(out / "st.trr"), (float(settings["rvdw"]), float(settings["rcoulomb"]))):
            break
    else:
        raise RuntimeError("no start without a pair at the cutoff")
    run(out, "ours", program, "-s", "md.tpr", "-deffnm", "us")
    if "pairs=plain" not in (out / "ours.txt").read_text():
        limit = {k: max(v, REAL_PAIRS.get(k, 0.0)) for k, v in limit.items()}
    for f in ("st", "us"):
        run(out, f"energy_{f}", GMX, "-quiet", "-nobackup", "energy", "-f", f"{f}.edr", "-o", f"{f}.xvg", "-dp", stdin=b" ".join(b"%d" % n for n in range(1, 90)))
    worst, bad = dict.fromkeys(LIMIT, 0.0), []

    def take(kind, value, what):
        worst[kind] = max(worst[kind], float(value))
        if not value <= limit[kind]:
            bad.append(f"{what}: {value:.2e}")

    a, b = read_trr(out / "us.trr"), read_trr(out / "st.trr")
    if [f["step"] for f in a] != [f["step"] for f in b] or len(b) != 3:
        raise RuntimeError(f"frames {[f['step'] for f in a]}, stock has {[f['step'] for f in b]}")
    for f, g in zip(a, b):
        take("box", abs(f["box"] - g["box"]).max(), f"box, step {g['step']}")
        for c in "xvf":
            d = f[c] - g[c]
            if c == "x":  # any image
                for k in (2, 1, 0):
                    d -= np.rint(d[:, k] / g["box"][k, k])[:, None] * g["box"][k]
            rms = np.sqrt((g[c] ** 2).sum(1).mean()) if c == "f" else 1.0
            if c == "f" and g["step"] == 0:
                d = np.maximum(np.abs(d) - 2.0 ** -12, 0.0)
            take("f0" if c == "f" and g["step"] == 0 and shape != "octahedron" else c, np.linalg.norm(d, axis=1).max() / rms, f"{c}, step {g['step']}")
    e, s = read_xvg(out / "us.xvg"), read_xvg(out / "st.xvg")
    if len(e) != len(s):
        bad.append(f"{len(e)} energy frames, stock has {len(s)}")
    volume = abs(np.linalg.det(b[0]["box"]))
    for n, (p, q) in enumerate(zip(e, s)):
        for k, want in q.items():
            if k not in p:
                if n == 0 and not (k == "Constr. rmsd"):
                    bad.append(f"{k} is missing")
                continue
            d = abs(p[k] - want)
            if k.startswith("Vir-"):
                take("p", d * 2 * 16.6054 / volume, f"{k}, frame {n}: {p[k]:.4f} instead of {want:.4f}")
            elif k.startswith(("Pres", "#Surf")):
                take("p", d / (100.0 if k.startswith("#Surf") else 1.0), f"{k}, frame {n}: {p[k]:.4f} instead of {want:.4f}")
            elif k.startswith("Box"):
                take("box", d, f"{k}, frame {n}: {p[k]:.7f} instead of {want:.7f}")
            elif k.startswith("Lamb-"):
                take("E", d, f"{k}, frame {n}: {p[k]:.7f} instead of {want:.7f}")
            else:
                take("E", d / abs(q["Potential"]), f"{k}, frame {n}: {p[k]:.6f} instead of {want:.6f}")
    return worst, bad


def refusals(program, root):
    bad = []
    for word, change in REFUSED.items():
        out = root / "refusals" / word
        out.mkdir(parents=True, exist_ok=True)
        make_system(out, "cube", True)
        if word == "acceleration":
            change = {"acc-grps": "NET_1", "accelerate": "0.1 0 0"}
        elif word == "tc-grps":  # nine groups
            beads = [int(v) for v in (out / "index.ndx").read_text().split("[ NET_1 ]")[1].split("[")[0].split()]
            parts = np.array_split(beads, 6)
            with open(out / "index.ndx", "a") as f:
                f.write("".join(f"[ P{k} ]\n" + "\n".join(map(str, p)) + "\n" for k, p in enumerate(parts)))
            change = {"tc-grps": "P0 P1 P2 P3 P4 P5 POLY_1 ION_1 ION_2", "tau-t": "1 " * 9, "ref-t": "300 " * 9}
        if grompp(out, change, ok=False):
            print(f"      {word}: this grompp doesn't make such a .tpr, not tested")
            continue
        code, text = run(out, "ours", program, "-s", "md.tpr", "-deffnm", "us", ok=False), (out / "ours.txt").read_text()
        said = re.search(r"refused: ([a-z-]+):", text)
        if code != 3 or not said or said.group(1) != word:
            bad.append(f"{word}: exit {code}, {text.strip().splitlines()[-1][:200] if text.strip() else 'no text'}")
        elif (out / "us.trr").exists():
            bad.append(f"{word}: refused, but it had written a file already")
    for name, lines in BROKEN.items():
        out = root / "refusals" / name.replace(" ", "_")
        out.mkdir(parents=True, exist_ok=True)
        make_system(out, "cube", True)
        site, mass, charge = "weight" in name, "inf" if name == "mass" else "72", "nan" if name == "charge" else "0"
        beads = "".join(f"{k} {'U' if site and k == 1 else 'A'} 1 TRIO B 1 {charge} {0 if site and k == 1 else mass}\n" for k in (1, 2, 3))
        top = (out / "topol.top").read_text().replace("[ system ]", f"[ moleculetype ]\nTRIO 1\n[ atoms ]\n{beads}{lines}\n[ system ]")
        head, molecules = top.split("[ molecules ]")
        top = head + "[ molecules ]" + re.sub(r"NET_1 (\d+)", lambda m: f"TRIO 1\nNET_1 {int(m.group(1)) - 3}", molecules)
        if name == "Lennard-Jones":
            top = re.sub(r"\nA A 1 0.47 \S+", "\nA A 1 0.47 nan", top)
        (out / "topol.top").write_text(top)
        if grompp(out, {"pcoupl": "no"}, ok=False):
            print(f"      {name}: this grompp doesn't make such a .tpr, not tested")
            continue
        code, text = run(out, "ours", program, "-s", "md.tpr", "-deffnm", "us", ok=False), (out / "ours.txt").read_text()
        if (code != 3 or "refused: topology:" not in text or "finite number" not in text) and not (code == 1 and "The drift estimate should be a finite value" in text):  # mdrun's own words
            bad.append(f"{name} that is no number: exit {code}, {text.strip().splitlines()[-1][:200] if text.strip() else 'no text'}")
    return bad


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    names, failed = sys.argv[3:] or [*CASES, "refusals"], 0
    print(f"{'case':16s} " + " ".join(f"{t:>9s}" for t in ("x (nm)", "v (nm/ps)", "f0 / rms", "f / rms", "E / Epot", "p (bar)", "box (nm)")))
    for what, limit in (("limit", LIMIT), ("  GMX_NEW", MIXED)):
        print(f"{what:16s} " + " ".join(f"{v:9.0e}" for v in limit.values()))
    with cf.ThreadPoolExecutor(2) as pool:
        for name, job in [(n, pool.submit(refusals, program, root) if n == "refusals" else pool.submit(case, program, root, n)) for n in names]:
            try:
                worst, bad = ({}, job.result()) if name == "refusals" else job.result()
            except Exception as e:  # noqa: BLE001: a case that can't run is a failed case
                worst, bad = {}, [str(e)]
            print(f"{name:16s} " + " ".join(f"{worst[k]:9.1e}" if k in worst else " " * 9 for k in LIMIT) + f"  {'FAIL' if bad else 'PASS'}", flush=True)
            failed += bool(bad)
            for line in bad[:8]:
                print("     ", line)
    print(f"{'FAIL' if failed else 'PASS'}: {len(names) - failed} of {len(names)}")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
