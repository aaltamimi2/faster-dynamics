#!/usr/bin/env python3
"""Audit the locked gmx5x snapshots and compare bench_harness.sh artifacts.

Only a paired run made from *one* stock-prepared TPR is comparable. All checks
are strict about missing data. The individual subcommands are diagnostic gates,
never standalone speedup claims. See notes/astra_harness.md.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
SCHEMA = 1
DT = 0.020  # ps, fixed by the production MDPs
MIN_NS = 5.0
MIN_SECONDS = 30.0
MIN_REPEATS = 3


@dataclass(frozen=True)
class System:
    directory: str
    mdp: str
    gro: str
    manifest_sha256: str
    mdp_sha256: str
    atoms: int
    xtc_atoms: int
    xtc_stride: int
    energy_stride: int
    log_stride: int
    nstlist: int
    nsteps: int
    temperature: float
    groups: tuple[str, ...]


SYSTEMS = {
    "A": System("sc_membrane_1x1_cg", "mdp/05_prod_unrestr.mdp", "prod_unrestr.gro",
                "ece3269f85b4a64f316d466f338730be491d57719cf65350b3fab88de3d402f5",
                "835a997d97a6fccdd3e648fa72a738857ef895b7f2cbe373f75982f53ad96ca4",
                5259, 5259, 25000, 5000, 25000, 25, 25000000, 303.15, ("SC_LIPID", "W")),
    "B": System("sp2_surf1268_rf", "prod.mdp", "prod.gro",
                "10b8f9292d8a188102b303b9fc42e1e837f37ff41b7e2e5b1f72204134c86bd9",
                "cd9a4395a3f0c615b18730b4736b9d59f82ed6b39b5a837c8a11d10e28488bda",
                67566, 2387, 10000, 25000, 50000, 50, 2500000, 300.0, ("System",)),
    "C": System("sp2_surf762_pme", "prod.mdp", "prod.gro",
                "c28e0c07548bde613f2f81ad02d963ea2bf111268ad0cca545ce2f01d3ef96d6",
                "8f6bc5ac68f90911ac55089fe51c11ae67228e8b89e83ab65e2b745862fce1eb",
                90483, 4913, 10000, 25000, 50000, 50, 2500000, 300.0, ("System",)),
}


class Invalid(ValueError):
    """A failed measurement or an incompatible pair of runs."""


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def sha256(path: Path) -> str:
    require(path.is_file() and not path.is_symlink(), f"Expected a regular file: {path}")
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def snapshot(key: str, base: Path = BENCH) -> dict:
    spec = SYSTEMS[key]
    directory = base / spec.directory
    manifest = directory / "SHA256SUMS.txt"
    require(not directory.is_symlink(), f"Unexpected snapshot link: {directory}")
    require(sha256(manifest) == spec.manifest_sha256, f"{key}: SHA256SUMS.txt changed")
    files = {}
    for row in manifest.read_text().splitlines():
        digest, name = row.split("  ./", 1)
        require(not Path(name).is_absolute() and ".." not in Path(name).parts and name not in files,
                f"Unsafe or duplicate manifest path: {name}")
        require(sha256(directory / name) == digest, f"{key}: input changed: {name}")
        files[name] = digest
    require(files[spec.mdp] == spec.mdp_sha256, f"{key}: wrong production MDP")
    observed = set()
    for item in directory.rglob("*"):
        require(not item.is_symlink(), f"Unexpected link in input tree: {item}")
        if not item.is_dir():
            observed.add(item.relative_to(directory).as_posix())
    require(observed == set(files) | {manifest.name}, f"{key}: untracked input or missing file")
    return {"system": key, "manifest_sha256": spec.manifest_sha256,
            "mdp": spec.mdp, "mdp_sha256": files[spec.mdp], "files": files}


def read_json(path):
    with Path(path).open() as f:
        return json.load(f)


def write_json(path, obj):
    with Path(path).open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


def parameters(text: str) -> dict:
    """Normalize the common subset of gmx dump and the mdrun parameter block."""
    out = {}
    for k, v in re.findall(r"(?m)^\s*([\w-]+)\s*=\s*([^\n;]+)", text):
        out.setdefault(k.lower().replace("_", "-"), " ".join(v.lower().split()))
    return out


def check_parameters(key, params):
    sp = SYSTEMS[key]
    fixed = {"nsteps": sp.nsteps, "init-step": 0, "dt": DT, "nstlist": sp.nstlist,
             "nstxout": 0, "nstvout": 0, "nstfout": 0, "nstxout-compressed": sp.xtc_stride,
             "nstenergy": sp.energy_stride, "nstlog": sp.log_stride,
             "nsttcouple": 10, "nstpcouple": 10 if key == "A" else 5, "nstcomm": 100,
             "nstcalcenergy": 100 if key == "A" else 1000, "tau-p": 8 if key == "A" else 4,
             "compressed-x-precision": 1000, "verlet-buffer-pressure-tolerance": .5,
             "rcoulomb": 1.1, "rvdw": 1.1, "epsilon-r": 15, "verlet-buffer-tolerance": .005,
             "lincs-order": 8 if key == "A" else 4, "lincs-iter": 2 if key == "A" else 1}
    if key == "C":
        fixed.update({"ld-seed": 810456, "fourierspacing": 0.12, "pme-order": 4,
                      "ewald-rtol": 1e-5, "epsilon-surface": 0,
                      "fourier-nx": 192, "fourier-ny": 192, "fourier-nz": 192})
        require(params["ewald-geometry"] == "3d", "Unexpected Ewald geometry")
    for k, v in fixed.items():
        require(float(params[k]) == v, f"{key}: unexpected {k}={params[k]}, expected {v}")
    for k, v in {"integrator": "md", "tcoupl": "v-rescale", "pcoupl": "c-rescale",
                 "pcoupltype": "semiisotropic" if key == "A" else "isotropic",
                 "coulombtype": "pme" if key == "C" else "reaction-field", "vdw-modifier": "potential-shift",
                 "epsilon-rf": "inf", "vdw-type": "cut-off", "coulomb-modifier": "potential-shift",
                 "comm-mode": "linear", "constraint-algorithm": "lincs", "pbc": "xyz",
                 "cutoff-scheme": "verlet", "continuation": "true", "free-energy": "no"}.items():
        require(params[k] == v, f"{key}: unexpected {k}={params[k]}")
    require(math.isfinite(float(params["rlist"])) and float(params["rlist"]) >= 1.1,
            "Invalid outer pair-list radius")
    require(int(params["ld-seed"]) != -1, "No shared seed")
    require(key != "B" or int(params["ld-seed"]) == 723370, "Wrong B seed")


def check_coupling(key, text):
    """Validate GROMACS vector and matrix records that do not use key=value."""
    sp = SYSTEMS[key]
    groups = len(sp.groups)
    for field, values in (("ref-t", [sp.temperature] * groups), ("tau-t", [1.] * groups),
                          ("nrdf", [6622.59, 7423.41] if key == "A" else [3.*sp.atoms-3.])):
        match = re.search(r"(?m)^\s*" + field + r":\s*([^\n]+)$", text)
        require(match, f"Missing {field} record")
        numbers = [float(x) for x in match[1].split()]
        require(len(numbers) == groups and np.allclose(numbers, values, rtol=1e-6, atol=1e-7),
                f"Unexpected {field} record")
    for name, expected in (("ref-p", 1.), ("compressibility", .0003)):
        rows = re.findall(r"(?m)^\s*" + name + r"\[\s*(\d)\]=\{([^}]+)\}", text)
        require([n for n, _ in rows] == ["0", "1", "2"], f"Missing {name} matrix rows")
        matrix = np.array([[float(n) for n in row.split(",")] for _, row in rows])
        require(matrix.shape == (3, 3) and np.array_equal(matrix, np.eye(3) * expected),
                f"Changed {name} matrix")


def prepared(directory: Path) -> dict:
    metadata = read_json(directory / "input.json")
    key = metadata["system"]
    require(metadata["schema"] == SCHEMA and metadata["snapshot"] == snapshot(key),
            "Input provenance does not match the immutable snapshot")
    require(sha256(directory / "prod.tpr") == metadata["tpr_sha256"], "TPR hash mismatch")
    for name in ("inputrec.txt", "grompp.log", "mdout.mdp", "stock.version"):
        require(sha256(directory / name) == metadata["sha256"][name], f"Changed input artifact {name}")
    text = (directory / "inputrec.txt").read_text()
    check_coupling(key, text)
    params = parameters(text)
    require(params == metadata["resolved"], "Resolved parameters changed")
    check_parameters(key, params)
    return metadata


def cadence(nsteps, interval, final):
    steps = list(range(0, nsteps + 1, interval))
    if final and steps[-1] != nsteps:
        steps.append(nsteps)
    return steps


def xtc_headers(path: Path, sp: System, nsteps: int) -> np.ndarray:
    """Read XDR frame headers, including *all nine* box components, without decoding coordinates."""
    head = struct.Struct(">iiif9fi")
    packed = struct.Struct(">f8i")
    boxes = []
    end = path.stat().st_size
    with path.open("rb") as xtc:
        for step in cadence(nsteps, sp.xtc_stride, False):
            record = head.unpack(xtc.read(head.size))
            magic, n, actual_step, ps = record[:4]
            require(magic == 1995 and n == record[-1] == sp.xtc_atoms, "Wrong XTC group or format")
            require(actual_step == step and abs(ps - DT * step) < 0.001, "Wrong XTC cadence")
            box = np.array(record[4:-1]).reshape(3, 3)
            require(np.all(np.isfinite(box)) and np.all(np.diag(box) > 0)
                    and np.count_nonzero(box - np.diag(np.diag(box))) == 0,
                    f"Unexpected box at step {step}")
            boxes.append(np.diag(box))
            # Both locked groups have >9 atoms and use xdr3dfcoord compression.
            precision, *_, nbytes = packed.unpack(xtc.read(packed.size))
            require(precision == 1000 and 0 < nbytes <= n * 24, "Invalid compressed coordinate block")
            xtc.seek((nbytes + 3) & ~3, 1)
            require(xtc.tell() <= end, "Truncated XTC")
        require(xtc.tell() == end, "Extra XTC data or unexpected frame count")
    return np.array(boxes)


def series(path: Path, sp: System, nsteps: int, *, start_step: int = 0) -> dict:
    """Use GROMACS energy -dp legends, not positions or rounded human log values."""
    names = []
    rows = []
    for line in path.read_text().splitlines():
        match = re.match(r'^@\s+s(\d+)\s+legend\s+"(.*)"\s*$', line)
        if match:
            require(int(match[1]) == len(names) and match[2] not in names, "Ambiguous XVG legend")
            names.append(match[2])
        elif line.strip() and not line.lstrip().startswith(("@", "#")):
            rows.append([float(s) for s in line.split()])
    data = np.array(rows, dtype=float)
    require(start_step >= 0 and start_step % sp.energy_stride == 0, "Not an energy-boundary checkpoint")
    times = (start_step + np.array(cadence(nsteps, sp.energy_stride, True))) * DT
    require(data.shape == (len(times), len(names) + 1) and np.isfinite(data).all(),
            "Missing or non-finite energy frames")
    require(np.allclose(data[:, 0], times, atol=0.0001, rtol=0), "Wrong EDR cadence")
    required = {"Bond", "Angle", "LJ (SR)", "Coulomb (SR)", "Potential", "Kinetic En.",
                "Total Energy", "Conserved En.", "Temperature", "Pressure", "Volume", "Density",
                "Box-X", "Box-Y", "Box-Z", *("T-" + g for g in sp.groups),
                *("Vir-" + i + j for i in "XYZ" for j in "XYZ"),
                *("Pres-" + i + j for i in "XYZ" for j in "XYZ")}
    if sp == SYSTEMS["A"]:
        required.update(("Improper Dih.", "Constr. rmsd"))
    if sp == SYSTEMS["C"]:
        required.add("Coul. recip.")
    require(required <= set(names), f"Missing EDR terms: {sorted(required - set(names))}")
    out = dict(zip(names, data.T[1:]))
    if sp == SYSTEMS["C"]:
        require(np.all(out["Coulomb (SR)"] != 0) and np.all(out["Coul. recip."] != 0),
                "Missing ionic PME contribution")
    else:
        require(np.all(out["Coulomb (SR)"] == 0), "Nonzero Coulomb term on a neutral-bead topology")
    require(np.allclose(out["Box-X"] * out["Box-Y"] * out["Box-Z"], out["Volume"], rtol=2e-6),
            "Box and volume inconsistent")
    require(np.allclose(out["Potential"] + out["Kinetic En."], out["Total Energy"], rtol=2e-6),
            "Inconsistent total energy")
    return out


def force_array(directory: Path, sp: System) -> np.ndarray:
    """Require every component and independently verify atom ordering and magnitudes."""
    raw = directory / "forces.f32"
    require(raw.stat().st_size == 12 * sp.atoms, "Missing or truncated force vector data")
    force = np.fromfile(raw, dtype="<f4").astype(float).reshape(-1, 3)
    require(np.isfinite(force).all() and np.linalg.norm(force) > 0, "Invalid step-0 forces")
    values = []
    with (directory / "console.txt").open(errors="replace") as log:
        for line in log:
            if line.startswith("step 0 atom"):
                fields = line.split()
                require(int(fields[3]) == len(values) + 1 and fields[-2] == "force",
                        "Missing or out-of-order -pforce diagnostic")
                values.append(float(fields[-1]))
    require(len(values) == sp.atoms, "Incomplete -pforce 0 diagnostic")
    # mdrun prints magnitudes rounded to six significant digits.
    require(np.allclose(np.linalg.norm(force, axis=1), values, rtol=5.3e-6, atol=1e-8),
            "Force vector inconsistent with -pforce 0")
    return force


# GROMACS calcVerletBufferSize receipts from the original TPRs with a 1x1
# geometry (individual distance masks). The rolling radius is conservative
# also for a synchronous prune. These are validation data, never mdrun input.
NATIVE_RADII = {
    "A": (1.411, {1: 1.102, 2: 1.116, 3: 1.134, 4: 1.153, 6: 1.193, 8: 1.224,
                  10: 1.267, 12: 1.300, 16: 1.389}),
    "B": (1.841, {1: 1.104, 2: 1.122, 3: 1.146, 4: 1.170, 6: 1.220, 8: 1.263,
                  10: 1.316, 12: 1.358, 16: 1.468, 20: 1.567}),
    "C": (1.849, {4: 1.158, 5: 1.178, 6: 1.200, 7: 1.212, 8: 1.234, 9: 1.257,
                  10: 1.280, 12: 1.315, 13: 1.336}),
}


# Independent reads of the original main B TPR using stock libgromacs,
# src/astra_budget.cpp and results/astra_list/budget_B.tsv. The input
# pressure tolerance remains 0.5 bar. These are validation data only.
SPLIT_RADII_B = {
    0.99: (1.842, 0.493036032, {
        4: (1.153, 0.00582705392), 5: (1.172, 0.00639711879), 6: (1.192, 0.00624552881),
        7: (1.203, 0.0064323605), 8: (1.223, 0.00660127401), 9: (1.244, 0.00683927257),
        10: (1.266, 0.0065363301), 12: (1.298, 0.0067352592), 13: (1.317, 0.00659853034),
        16: (1.386, 0.0066581117), 17: (1.397, 0.0069558816), 20: (1.462, 0.00680801785),
        25: (1.565, 0.00678371964),
    }),
    0.98: (1.843, 0.486249328, {
        4: (1.150, 0.0117988633), 5: (1.168, 0.0130735412), 6: (1.187, 0.0129102776),
        7: (1.197, 0.0133611234), 8: (1.216, 0.0133139035), 9: (1.237, 0.0127571523),
        10: (1.257, 0.0134745054), 12: (1.288, 0.0134952469), 13: (1.306, 0.0130075933),
        16: (1.372, 0.0132766655), 17: (1.383, 0.0136522679), 20: (1.445, 0.0132609941),
        25: (1.543, 0.0136323627),
    }),
    0.96: (1.844, 0.479537368, {
        4: (1.148, 0.0185583942), 5: (1.166, 0.0184707232), 6: (1.184, 0.0196606647),
        7: (1.194, 0.0190855004), 8: (1.212, 0.0196221676), 9: (1.232, 0.0196238495),
        10: (1.252, 0.0198683683), 12: (1.282, 0.0202341452), 13: (1.299, 0.0198128242),
        16: (1.363, 0.0203953013), 17: (1.375, 0.0198518559), 20: (1.434, 0.0201686341),
        25: (1.530, 0.0203696899),
    }),
    0.50: (1.891, 0.246458098, {
        4: (1.135, 0.252385825), 5: (1.150, 0.221916258), 6: (1.164, 0.243999645),
        7: (1.171, 0.240332678), 8: (1.184, 0.233745351), 9: (1.199, 0.250403881),
        10: (1.216, 0.245500267), 12: (1.241, 0.252273291), 13: (1.254, 0.242202073),
        16: (1.305, 0.249489456), 17: (1.316, 0.245910197), 20: (1.362, 0.251832992),
        25: (1.442, 0.252121449),
    }),
}


# Reproduced from results/astra_sysC/budget_C.tsv on the locked PME TPR.
SPLIT_RADII_C = {
    1.0: (1.849, 0.497482419, {
        4: (1.158, 0.00197194424), 5: (1.178, 0.00244490383), 6: (1.200, 0.00221436098),
        7: (1.212, 0.0024196431), 8: (1.234, 0.00242271111), 9: (1.257, 0.00240824395),
        10: (1.280, 0.00242004986), 12: (1.315, 0.00241746311), 13: (1.336, 0.0023746416),
    }),
    0.98: (1.851, 0.484152496, {
        4: (1.150, 0.0129471114), 5: (1.168, 0.0144436182), 6: (1.187, 0.0143905887),
        7: (1.197, 0.0147887859), 8: (1.216, 0.0146573726), 9: (1.236, 0.0154140349),
        10: (1.257, 0.0150704365), 12: (1.288, 0.0152882338), 13: (1.305, 0.0155867552),
    }),
}


def native_strides(key):
    common = set(NATIVE_RADII[key][1])
    if key == "B":
        for _, _, radii in SPLIT_RADII_B.values():
            common.update(radii)
    return common


def native_metrics(log: str, system: str, nsteps: int, *, start_step: int = 0, restart_budget=None) -> dict:
    """Validate the actual GPU scheduler, including inclusive last step."""
    def fields(prefix, expected):
        hits = [line[len(prefix):] for line in log.splitlines() if line.startswith(prefix)]
        require(len(hits) == 1, f"Missing or repeated {prefix} receipt")
        items = hits[0].split()
        require(all(item.count("=") == 1 for item in items), "Invalid native key/value")
        parsed = dict(item.split("=") for item in items)
        require(len(items) == len(parsed) and set(parsed) == set(expected.split()),
                "Wrong native receipt fields")
        return parsed
    cfg = fields("GMX5X_NATIVE active ",
                 "mode n ci cells full mask geometry nstlist prune outer inner rho p_loss q_all_zero")
    done = fields("GMX5X_NATIVE complete ", "steps epochs graphs replays searches prunes samples frames")
    sp = SYSTEMS[system]
    if start_step:
        require(system == "C" and start_step > 0 and start_step % sp.energy_stride == 0,
                "Only energy-boundary restarts on C are validated")
        resumed = fields("GMX5X_RESTART ", "step ekin append")
        require(resumed == dict(step=str(start_step), ekin="1", append="0"), "Missing checkpoint state")
    else:
        require("GMX5X_RESTART " not in log, "Expected a fresh run")
        require(restart_budget is None, "Fresh runs must use the original TPR pressure reference")
    stride = int(cfg["prune"])
    outer, allowed = NATIVE_RADII[system]
    if "GMX5X_NATIVE budget " in log:
        budget = fields("GMX5X_NATIVE budget ", "fraction tolerance inner_loss lifetime")
        share = float(budget["fraction"])
        split = {"B": SPLIT_RADII_B, "C": SPLIT_RADII_C}.get(system, {})
        require(share in split, "Unexpected pressure-error split")
        outer, outer_loss, estimated = split[share]
        require(stride in estimated, "Missing pressure estimator reference")
        if restart_budget is not None:
            # Use stock calcVerletBufferSize on the checkpoint coordinates.
            # The initial TPR density is not the restart density.
            r = restart_budget
            require(system=="C" and r["n"]==sp.atoms and r["step"]==start_step
                    and r["stride"]==stride and abs(r["fraction"]-share)<1e-6
                    and r["tolerance"]==.5 and abs(r["rho"]-float(cfg["rho"]))<1.e-6
                    and r["outer"]>=r["inner"]>=1.1 and r["outer"]<min(r["box"])/2,
                    "Checkpoint density or recomputed list reference mismatch")
            outer, outer_loss, estimated = r["outer"], r["p_loss"], {stride:(r["inner"],r["inner_loss"])}
        allowed = {stride: estimated[stride][0]}
        tol = float(budget["tolerance"])
        loss = float(cfg["p_loss"])
        inner_loss = float(budget["inner_loss"])
        require(tol == 0.5 and int(budget["lifetime"]) == stride-1 and
                abs(loss-outer_loss) <= 1e-6 and 0 <= loss <= share*tol and
                0 <= inner_loss and loss+inner_loss <= tol and
                abs(inner_loss - estimated[stride][1]) <= 1e-6, "Invalid combined native pressure budget")
        cfg.update(budget)
    if "GMX5X_NATIVE predictor " in log:
        predictor = fields("GMX5X_NATIVE predictor ", "fraction shift_cap dt")
        cap = float(predictor["shift_cap"])
        require(system == "B" and cfg["ci"] == "4" and cfg["full"] == "1"
                and "fraction" in cfg and float(predictor["fraction"]) in (0.25, 0.5)
                and float(predictor["dt"]) == 0.02 and 4 <= stride <= 20
                and 0 < cap and abs(2*cap + 0.002 + 1.1 - float(cfg["inner"])) < 1e-6,
                "Invalid temporal centering or shift cap")
        cfg["predictor"] = predictor
    require(cfg["mode"] in ("direct", "graph") and int(cfg["n"]) == sp.atoms
            and int(cfg["ci"]) in (1, 4, 8) and int(cfg["cells"]) in (1, 2)
            and cfg["full"] in ("0", "1") and cfg["mask"] == "atom"
            and cfg["geometry"] == "1x1" and cfg["q_all_zero"] == ("0" if system == "C" else "1"),
            "Bad native method")
    if system == "C":
        e = fields("GMX5X_EWALD active ", "M excl sumQ2 epsfac beta rc shift")
        expected = dict(M=1156, excl=0, sumQ2=1156, epsfac=9.26236343383789, beta=2.8394665718078613,
                        rc=1.1000000238418579, shift=9.0909061327693053e-06)
        require("fraction" in cfg and cfg["ci"] == "4" and cfg["full"] == "1"
                and all(math.isclose(float(e[k]),v,rel_tol=1e-13) for k,v in expected.items()),
                "Charge table, original PME split or native list mismatch")
        cfg["ewald"] = e
    else:
        require("GMX5X_EWALD active " not in log, "Electrostatics reported for a neutral RF benchmark")
    require(stride in allowed and int(cfg["nstlist"]) == sp.nstlist
            and abs(float(cfg["outer"]) - outer) <= 1e-5
            and abs(float(cfg["inner"]) - allowed[stride]) <= 1e-5
            and 0.0 < float(cfg["rho"]) < 100 and 0 <= float(cfg["p_loss"]) < 0.5,
            "Native buffer radius, pressure budget, or search interval mismatch")
    counters = {k: int(v) for k, v in done.items()}
    ns = sp.nstlist
    periods, remainder = divmod(nsteps, ns)
    calc = 100 if system == "A" else 1000
    required = {"steps": nsteps + 1, "searches": periods + 1,
                "prunes": periods * ((ns + stride - 1) // stride) + remainder // stride + 1,
                "samples": 1 + nsteps // calc + int(nsteps % calc != 0),
                "frames": (start_step+nsteps)//sp.xtc_stride - (start_step-1)//sp.xtc_stride}
    require(all(counters[k] == v for k, v in required.items()), "Incomplete GPU epoch or output schedule")
    require(periods + 1 <= counters["epochs"] <= nsteps + 1
            and 0 <= counters["graphs"] <= counters["replays"] <= counters["epochs"]
            and (counters["graphs"] > 0) == (counters["replays"] > 0), "Invalid GPU graph counts")
    if cfg["mode"] == "direct":
        require(counters["replays"] == 0, "Unexpected graph replay")
    elif nsteps >= 5 * ns:
        require(counters["replays"] > 0, "Native graph path did not replay")
    return {"config": cfg, "counters": counters}


def ewald_plan(console: str, initial_box_nm=21.998029708862305) -> dict:
    """Validate the sparse plan separately from the original stock PME split."""
    prefix = "GMX5X_PLAN "
    lines = [s[len(prefix):] for s in console.splitlines() if s.startswith(prefix)]
    require(len(lines) == 1, "Expected one sparse Ewald plan")
    items = lines[0].split()
    require(all(item.count("=") == 1 for item in items), "Malformed plan entry")
    fields = dict(item.split("=") for item in items)
    fixed = dict(m="1156", nexcl="0", kvalid="1300", k="1309", cols="117", nzmax="8")
    require(len(items) == len(fields) and set(fields) == set(fixed) |
            {"rc", "alpha", "mmax", "margin", "splitj", "rsplit"}
            and all(fields[k] == v for k, v in fixed.items()), "Incorrect sparse k set or charge count")
    require(all(re.fullmatch(r"[0-9]{1,3}([.][0-9]{1,16})?",fields[k])
                for k in ("alpha","rc","mmax","margin")), "Invalid sparse Ewald parameters")
    alpha, rc, mmax = (float(fields[k]) for k in ("alpha", "rc", "mmax"))
    require(alpha > 0 and mmax > 0 and 0 < rc < initial_box_nm/2 and
            math.isclose(rc, .45*initial_box_nm, rel_tol=1e-7) and float(fields["margin"]) == .03 and
            math.isclose(math.erfc(alpha*rc), 1.94e-6, rel_tol=1e-8) and
            math.isclose(math.exp(-(math.pi*mmax/alpha)**2), 2.45e-6, rel_tol=1e-8) and
            all(fields[k] in ("1", "2", "4", "8", "16") for k in ("splitj","rsplit")),
            "Unverified Ewald truncation parameters")
    return fields


def check_native_selection(meta: dict, metrics: dict):
    audit = meta["flags"].get("audit_list", False)
    require(audit == ("GMX5X_LIST_AUDIT" in meta["env"]), "Unrecorded exhaustive contact check")
    if audit:
        require(meta["kind"] == "cycles" and meta["system"] in ("B", "C") and meta["flags"].get("native")
                and meta["env"]["GMX5X_LIST_AUDIT"] == "1", "Contact audit cannot be timed")
    control = meta["flags"].get("stock_outer_control", False)
    require(control == ("GMX_DISABLE_DYNAMICPRUNING" in meta["env"]), "Unrecorded pruning control")
    if control:
        require(meta["kind"] == "thermo" and meta["env"]["GMX_DISABLE_DYNAMICPRUNING"] == "1",
                "Static stock outer list is an untimed diagnostic")
    native = meta["flags"].get("native")
    allowed_charge_split = bool(native) and meta.get("system") == "C"
    require(allowed_charge_split or ("GMX5X_EWALD_SPLITJ" not in meta["env"] and
                                    "splitj" not in (native or {})), "Unexpected charge partition setting")
    require(bool(native) == ("native" in metrics) == ("GMX5X_NATIVE" in meta["env"]),
            "Native execution and command receipt disagree")
    if native:
        config = metrics["native"]["config"]
        if meta.get("system") == "C":
            plan = config["plan"]
            require(("splitj" in native) == ("GMX5X_EWALD_SPLITJ" in meta["env"]) and
                    plan["splitj"] == str(native.get("splitj",4)) == meta["env"].get("GMX5X_EWALD_SPLITJ", "4")
                    and plan["rsplit"] == meta["env"].get("GMX5X_EWALD_RECIP_SPLIT", "4"),
                    "Unexpected Ewald kernel split")
        for field, variable in [("mode", "NATIVE"), ("ci", "CI"), ("cells", "CELLS"),
                                ("prune", "PRUNE"), ("full", "FULL")]:
            require(str(native[field]) == config[field] == meta["env"]["GMX5X_" + variable],
                    f"Native dispatch mismatch in {field}")


def log_metrics(directory: Path, inp: dict, nsteps: int) -> dict:
    sp = SYSTEMS[inp["system"]]
    log = (directory / "md.log").read_text(errors="replace")
    console = (directory / "console.txt").read_text(errors="replace")
    flags = r"(?i)LINCS\s+WARNING|constraint\s+warning|fatal error:|non[- ]finite force|segmentation fault|pressure scaling more than 1%"
    require(not re.search(flags, log + "\n" + console), "LINCS, non-finite force or fatal diagnostic")
    require("Finished mdrun on rank 0" in log, "mdrun did not finish normally")
    require(re.search(r"On\s+1 MPI rank\b", log), "Expected exactly one MPI rank")
    parameter_block = log.split("Input Parameters:", 1)[-1]
    check_coupling(inp["system"], parameter_block)
    reported = parameters(parameter_block)
    for k in ("dt", "init-step", "ld-seed", "nstlist", "nsttcouple", "nstpcouple", "nstcomm",
              "nstcalcenergy", "nstenergy", "nstlog", "nstxout-compressed", "nstxout", "nstvout",
              "nstfout", "tcoupl", "pcoupl", "pcoupltype", "rvdw", "rcoulomb", "lincs-order",
              "lincs-iter", "verlet-buffer-tolerance", "vdw-modifier", "coulombtype", "epsilon-r",
              "epsilon-rf", "vdw-type", "coulomb-modifier", "comm-mode", "constraint-algorithm",
              "tau-p", "pbc", "cutoff-scheme", "continuation", "free-energy", "compressed-x-precision",
              "verlet-buffer-pressure-tolerance", "integrator"):
        require(reported[k] == inp["resolved"][k], f"TPR to runtime parameter drift in {k}")
    # Stock may redetermine the Verlet radius for the chosen pair-list layout.
    if inp["system"] == "C":
        for k in ("fourier-nx", "fourier-ny", "fourier-nz", "fourierspacing", "pme-order",
                  "ewald-rtol", "ewald-geometry", "epsilon-surface"):
            require(reported[k] == inp["resolved"][k], f"TPR to runtime PME parameter drift in {k}")
    # An automatic *interval* change is never silently accepted.
    changes = re.findall(r"Changing nstlist from (\d+) to (\d+), rlist from (\S+) to (\S+)", log)
    require(all(int(a) == int(b) == sp.nstlist for a, b, _, _ in changes),
            "GROMACS changed the prescribed nstlist")
    outer = re.findall(r"outer list: updated every\s+(\d+) steps,.*?rlist\s+([.\d]+)", log)
    require(all(int(s) == sp.nstlist for s, _ in outer), "Outer list cadence changed")
    steps = re.findall(r"(?m)^\s*Step\s+Time\s*\n\s*(\d+)\s+([\d.eE+-]+)", log)
    require([int(s) for s, _ in steps] == cadence(nsteps, sp.log_stride, True)
            and all(abs(float(ps) - int(s) * DT) < .001 for s, ps in steps),
            "Incomplete mdrun or wrong log cadence")
    table = log.partition("R E A L   C Y C L E   A N D   T I M E   A C C O U N T I N G")[2]
    require(table, "Missing GROMACS cycle accounting")
    rows = []
    for line in table.splitlines():
        match = re.match(r"^\s*(.+?)\s+(\d+)\s+(\d+)\s+(\d+)\s+([.\d]+)\s+([.\d]+)\s+([.\d]+)\s*$", line)
        if match:
            name, ranks, threads, calls, wall, cycles, percent = match.groups()
            rows.append(dict(activity=name, ranks=int(ranks), threads=int(threads), calls=int(calls),
                             seconds=float(wall), giga_cycles=float(cycles), percent=float(percent)))
        elif line.lstrip().startswith("Total "):
            break
    require(rows, "No usable cycle counters")
    perf = re.search(r"(?m)^\s*Performance:\s+([\d.]+)", table)
    elapsed = re.search(r"(?m)^\s*Time:\s+[\d.]+\s+([\d.]+)", table)
    require(elapsed and perf, "Missing or unparseable throughput")
    ns_day, wall = float(perf[1]), float(elapsed[1])
    require(ns_day > 0 and math.isfinite(ns_day) and wall >= 0, "Invalid throughput")
    metrics = {"ns_day": ns_day, "us_step": DT * 86_400_000 / ns_day, "seconds": wall, "cycles": rows,
            "nstlist_changes": [list(c) for c in changes], "outer_list": [list(c) for c in outer],
            "log_steps": [int(s) for s, _ in steps],
            "device_log": [line.strip() for line in log.splitlines() if any(t in line for t in
                           ("will use", "GPU task", "GPU for", "on the GPU", "GPU Graph",
                            "CUDA Graph", "GMX_CUDA_GRAPH", "GPU selected", "GPU will"))]}
    if "GMX5X_NATIVE " in log:
        metrics["native"] = native_metrics(log, inp["system"], nsteps)
        if inp["system"] == "C":
            metrics["native"]["config"]["plan"] = ewald_plan(console)
    else:
        require("GMX5X_PLAN " not in console, "Unexpected Ewald plan outside native execution")
    return metrics


def audit_outputs(directory: Path, inp: dict, kind: str, nsteps: int):
    sp = SYSTEMS[inp["system"]]
    metrics = log_metrics(directory, inp, nsteps)
    energy = series(directory / "energy.xvg", sp, nsteps)
    boxes = xtc_headers(directory / "md.xtc", sp, nsteps)
    eboxes = np.column_stack([energy["Box-" + i] for i in "XYZ"])
    esteps = cadence(nsteps, sp.energy_stride, True)
    xsteps = cadence(nsteps, sp.xtc_stride, False)
    _, eidx, xidx = np.intersect1d(esteps, xsteps, return_indices=True)
    require(np.allclose(eboxes[eidx], boxes[xidx], rtol=2e-6, atol=1e-5),
            "XTC and EDR box lengths disagree")
    with (directory / "md.gro").open() as conf:
        conf.readline()
        require(int(conf.readline()) == sp.atoms, "Wrong final atom count")
        for _ in range(sp.atoms):
            line = conf.readline()
            require(len(line) >= 68 and not re.search(r"(?i)nan|inf|\*\*", line[20:]),
                    "Corrupt final coordinates or velocities")
        final_box = np.array(conf.readline().split(), dtype=float)
        require(final_box.shape == (3,) and np.allclose(final_box, eboxes[-1], rtol=2e-6, atol=1e-5),
                "GRO and EDR final box mismatch")
    if kind == "step0":
        require(nsteps == 0, "Invalid step0 run")
        force_array(directory, sp)
    metrics["xtc_frames"] = len(boxes)
    metrics["energy_frames"] = len(esteps)
    return metrics, energy


def artifacts(kind: str, nsteps: int):
    names = ["md.log", "console.txt", "md.gro", "md.edr", "md.xtc", "energy.xvg", "energy.dump", "version.txt", "command.json"]
    if kind == "step0":
        names.append("forces.f32")
    if nsteps > 0:
        names.append("md.cpt")
    return names


@dataclass
class Run:
    path: Path
    meta: dict
    metrics: dict
    energy: dict


def load_run(directory: Path, kind: str) -> Run:
    meta = read_json(directory / "run.json")
    require(meta["schema"] == SCHEMA and meta["kind"] == kind, f"Wrong run type: {directory}")
    receipt = read_json(directory / "command.json")
    require(receipt == {k: meta[k] for k in receipt}, "Run fields changed after launch")
    label = directory.parent.parent if kind == "twin" else directory.parent
    inp = prepared(label.parent / "input")
    require(meta["label"] == label.name and (kind != "twin" or directory.name == str(meta["nsteps"])),
            "Unexpected run label or twin length")
    require(meta["system"] == inp["system"] and meta["tpr_sha256"] == inp["tpr_sha256"]
            and meta["mdp_sha256"] == inp["snapshot"]["mdp_sha256"], "Run input hash mismatch")
    for name in artifacts(kind, meta["nsteps"]):
        require(sha256(directory / name) == meta["sha256"][name], f"Run output changed: {name}")
    metrics, energy = audit_outputs(directory, inp, kind, meta["nsteps"])
    check_native_selection(meta, metrics)
    require(metrics == meta["metrics"], "Metrics do not match mdrun log")
    return Run(directory, meta, metrics, energy)


def static_list_log(log):
    # Stock main supports the 8x4 CUDA layout, while previous release
    # configurations used 8x8. Both omit "outer list:" in the static case.
    return bool(re.search(r"^Using a 8x(?:4|8) pair-list setup:", log, re.M)) and "rolling pruning" not in log


def outer_lists(run: Run):
    if not run.meta["flags"].get("stock_outer_control"):
        return run.metrics["outer_list"]
    # Dynamic logs label both radii as 'outer list', static logs omit
    # that prefix. Compare both the GPU radius and the 1x1 equivalent.
    log = (run.path / "md.log").read_text(errors="replace")
    pairs = re.findall(r"(?m)^\s*updated every\s+(\d+) steps,.*?rlist\s+([.\d]+)", log)
    require(not run.metrics["outer_list"] and static_list_log(log) and len(pairs) == 2
            and all(int(s) == SYSTEMS[run.meta["system"]].nstlist for s, _ in pairs),
            "Unexpected static stock list or cadence")
    return [list(c) for c in pairs]


def compatible(a: Run, b: Run):
    require(a.path.resolve() != b.path.resolve(), "Cannot compare a directory to itself")
    for name in ("system", "kind", "tpr_sha256", "mdp_sha256", "nsteps", "resetstep", "device"):
        require(a.meta[name] == b.meta[name], f"Mismatched {name}")
    require(a.metrics["nstlist_changes"] == b.metrics["nstlist_changes"]
            and outer_lists(a) == outer_lists(b), "Different effective pair-list settings")
    require(a.energy.keys() == b.energy.keys(), "Inconsistent EDR component sets")


def initial(a: Run, b: Run, *, compact_c=False):
    """Force RMS and a per-component guard catch both broad and localized errors."""
    compatible(a, b)
    sp = SYSTEMS[a.meta["system"]]
    x, y = force_array(a.path, sp), force_array(b.path, sp)
    # Sparse Ewald is compared to the continuum solution and to the actual
    # stock mesh. At step zero, even a load-balanced PME run starts on 192^3.
    # Do not mask neutral pairs straddling rc. Keep the original all-force
    # diagnostic (including the discretization error) in the same record.
    dual = sp == SYSTEMS["C"] and bool(b.meta.get("flags", {}).get("native"))
    require(dual or not compact_c, "The public charged reference requires stock vs C03")
    extra = {}
    if dual:
        import astra_c_oracle as oracle
        if compact_c:
            import astra_c_compact_ref
            require(not a.meta["flags"].get("native") and a.meta["kind"] == "step0"
                    and a.meta["mdp_sha256"] == sp.mdp_sha256, "Wrong C03 smoke inputs")
            data = astra_c_compact_ref.read(a.meta["tpr_sha256"])
        else:
            data = oracle.read_reference(sp, require, sha256)
        paired = oracle.evaluate(data, x, y, a.energy, b.energy)
        extra = {"continuum": paired, "ok": paired["ok"], "failures": list(paired["failures"])}
    delta = np.abs(x - y)
    relative = float(np.linalg.norm(delta) / np.linalg.norm(x))
    # The absolute tolerance covers cancellation at small force components.
    bound = 0.01 + 2e-4 * np.abs(x)
    worst = int(np.argmax(delta / bound))
    require(dual or (relative <= 5e-5 and np.all(delta <= bound)),
            f"Force parity failed: relative L2 {relative:.4g}, worst atom {worst // 3 + 1}, "
            f"axis {'xyz'[worst % 3]}, delta {delta.flat[worst]:.6g}, bound {bound.flat[worst]:.6g}")
    atom_err = np.linalg.norm(delta, axis=1)
    atom_rms = float(np.sqrt(np.mean(atom_err ** 2)))
    max_atom = float(atom_err.max())
    max_ref = float(np.linalg.norm(x, axis=1).max())
    if dual:
        extra["raw_mesh_all_force"] = dict(within_original_limits=bool(
            relative <= 5e-5 and np.all(delta <= bound) and atom_rms <= 5e-4 and
            max_atom <= max(5e-3, 1e-3*max_ref)), worst_atom=worst//3+1,
            axis="xyz"[worst%3], above_component_limit=int(np.count_nonzero(delta>bound)))
    require(dual or (atom_rms <= 5e-4 and max_atom <= max(5e-3, 1e-3 * max_ref)),
            f"Per-atom force error RMS {atom_rms:.6g}, max {max_atom:.6g}")
    virial_names = ["Vir-" + i + j for i in "XYZ" for j in "XYZ"]
    virial = np.array([[r.energy[k][0] for k in virial_names] for r in (a, b)]).reshape(2, 3, 3)
    vir_norm = float(np.linalg.norm(virial[0]))
    vir_err = float(np.linalg.norm(virial[1] - virial[0]) / max(vir_norm, 1e-30))
    require(vir_err <= 1e-4, f"Virial error too large: {vir_err}")
    # Stock computes x (outer product) f in FP32 OpenMP partitions after
    # a separate shift correction. The roundoff on small off-diagonals is
    # set by the full tensor scale. See B/virial_controls.json and the
    # independent double reference, and neon_thermo_acceptance_spec.md §1.
    stock_asym, test_asym = (float(np.max(np.abs(v - v.T))) for v in virial)
    roundoff = 2e-5 * vir_norm
    require(test_asym <= roundoff, f"Virial asymmetry too large: {test_asym} > {roundoff}")
    diagnostics = {}
    for k in a.energy:
        ref, test = float(a.energy[k][0]), float(b.energy[k][0])
        # Energy in kJ/mol. Off-diagonal tensor entries may nearly cancel.
        atol, rtol = .005, 2e-5
        if k == "Kinetic En." or k == "Temperature" or k.startswith("T-"):
            atol, rtol = 0, 1e-5
        elif k.startswith("Lamb-"):
            atol, rtol = 1e-6, 0
        elif k.startswith("Vir-"):
            atol, rtol = .1, 5e-5
        elif k.startswith("Pres-") or k == "Pressure":
            atol, rtol = .05, 5e-5
        elif k == "#Surf*SurfTen":
            atol, rtol = 1.0, 1e-4
        elif k == "Constr. rmsd" or (k == "Coulomb (SR)" and sp != SYSTEMS["C"]):
            atol, rtol = 1e-5, 0
        elif k.startswith("Box-"):
            atol, rtol = 1e-6, 0
        strict = limit = atol + rtol * abs(ref)
        if k in virial_names and k[-1] != k[-2]:
            limit = max(strict, roundoff)
        if dual:
            # The reciprocal part and the sum are gated in oracle.evaluate.
            # The stock 192^3 reciprocal bias is independently measured there.
            if k != "Coul. recip." and abs(test-ref)>limit:
                extra["failures"].append("stock_"+k)
                extra["ok"]=False
        else:
            require(abs(test - ref) <= limit, f"Step-0 {k}: {test} vs {ref}, tolerance {limit}")
        diagnostics[k] = {"stock": ref, "candidate": test, "absolute_error": abs(test - ref), "limit": limit}
        if dual:
            diagnostics[k].update(within_stock_limit=abs(test-ref)<=limit,
                                  gated_against_stock=k!="Coul. recip.")
        if k in virial_names:
            diagnostics[k].update(original_limit=strict, within_original_limit=abs(test-ref) <= strict,
                                  signed_error=test-ref)
    return {**extra, "atoms": sp.atoms, "relative_force_l2": relative, "force_max_abs": float(delta.max()),
            "force_rms_component": float(np.sqrt(np.mean(delta ** 2))), "force_rms_atom": atom_rms,
            "force_max_atom": max_atom, "virial_relative_l2": vir_err, "stock_virial_norm": vir_norm,
            "stock_max_asymmetry": stock_asym, "candidate_max_asymmetry": test_asym,
            "virial_asymmetry_limit": roundoff, "energy": diagnostics}


def energy_moments(run: Run):
    """Use all nstcalcenergy samples via per-frame sums and central sum of squares.

    The first frame is the common starting structure. Later scheduled EDR
    frames carry disjoint blocks. gmx dump prints sums to six significant
    figures, so instantaneous step-0 comparisons always use -dp XVG instead.
    """
    key = run.meta["system"]
    sp = SYSTEMS[key]
    calc = int(read_json(run.path.parent.parent / "input/input.json")["resolved"]["nstcalcenergy"])
    per = sp.energy_stride // calc
    require(sp.energy_stride % calc == 0 and per >= 2, "Unsupported energy block cadence")
    dump = (run.path / "energy.dump").read_text()
    blocks = re.split(r"(?m)^\s*time:\s+\S+\s+step:\s+", dump)[1:]
    require(len(blocks) == len(run.energy["Temperature"]), "Wrong number of EDR blocks")
    means = {k: [] for k in run.energy}
    squares = {k: [] for k in run.energy}
    for index, block in enumerate(blocks[1:], 1):
        lines = block.splitlines()
        require(int(lines[0]) == index * sp.energy_stride and int(lines[1].split()[-1]) == sp.energy_stride
                and int(lines[2].split()[-1]) == per, "Missing samples in nstcalcenergy accumulation")
        require(len(lines[4:]) >= len(means), "Missing EDR block components")
        for line, k in zip(lines[4:], means):
            name, instant, m2, total = line.rsplit(None, 3)
            require(name.strip() == k and math.isclose(float(instant), run.energy[k][index],
                    rel_tol=6e-6, abs_tol=1e-8), f"Incorrect EDR block term {k}")
            require(math.isfinite(float(total)) and math.isfinite(float(m2)) and float(m2) >= 0,
                    "Non-finite or negative EDR moment")
            means[k].append(float(total) / per)
            squares[k].append(float(m2))
    means = {k: np.array(v) for k, v in means.items()}
    # Combine disjoint Welford blocks without subtracting large squared energies.
    std = {k: float(np.sqrt((np.sum(squares[k]) + per * np.sum((x - x.mean()) ** 2))
                            / (len(x) * per - 1))) for k, x in means.items()}
    return means, std, per * (len(blocks) - 1)


def standard_error(x):
    """Initial positive pairs of lagged autocovariances at the block scale."""
    x = np.asarray(x, dtype=float)
    require(len(x) >= 10 and np.isfinite(x).all(), "Need >=10 complete finite blocks")
    centered = x - x.mean()
    var = np.dot(centered, centered)
    g = 1.
    if var:
        # Sum adjacent lag pairs until the first nonpositive pair. Never
        # claim more independent observations than the number of blocks.
        for i in range(1, len(x) - 1, 2):
            pair = (np.dot(centered[i:], centered[:-i])
                    + np.dot(centered[i+1:], centered[:-i-1])) / var
            if pair <= 0:
                break
            g += 2 * pair
    return float(x.std(ddof=1) * np.sqrt(g / len(x))), float(len(x) / g)


def mean_check(x, y, floor, cap, relative=False):
    mx, my = float(np.mean(x)), float(np.mean(y))
    sx, nx = standard_error(x)
    sy, ny = standard_error(y)
    scale = abs(mx) if relative else 1.
    se = math.hypot(sx, sy)
    bound = min(cap * scale, max(3 * se, floor * scale))
    return dict(stock=mx, candidate=my, stock_se=sx, candidate_se=sy, neff_stock=nx, neff_candidate=ny,
                abs_delta=abs(my - mx), limit=bound, ok=abs(my - mx) <= bound)


def fluctuation_check(x, y, floor, cap, count, production):
    require(x > 0 and y > 0 and math.isfinite(x + y) and count >= 2, "Invalid fluctuations")
    diff = abs(y / x - 1.)
    bound = min(cap, max(floor, 3 / math.sqrt(count))) if production else (.60 if floor == .15 else .30)
    return dict(stock=x, candidate=y, relative_limit=bound, rel_diff=diff, floor=floor,
                within_floor=diff <= floor, ok=diff <= bound)


def thermo(a: Run, b: Run):
    compatible(a, b)
    key = a.meta["system"]
    sp = SYSTEMS[key]
    duration = a.meta["nsteps"] * DT / 1000
    require(duration >= MIN_NS and a.meta["nsteps"] % sp.energy_stride == 0,
            f"Require at least {MIN_NS:g} ns and a final scheduled EDR sample")
    production = duration >= (25 if key == "A" else 20)
    tables = [energy_moments(run) for run in (a, b)]
    checks = {
        "Temperature": (.15, .5, False), "Pressure": (3., 15., False),
        "Density": (.003, .008, True), "Volume": (.003, .008, True),
        "Box-X": (.003, .008, True), "Box-Y": (.003, .008, True), "Box-Z": (.003, .008, True),
        "Potential": (.001, .005, True), "LJ (SR)": (.001, .005, True),
        "Kinetic En.": (.001, .005, True), "Total Energy": (.001, .005, True),
        "Bond": (.003, .02, True), "Angle": (.003, .02, True),
    }
    for group in sp.groups:
        checks["T-" + group] = (.15, .5, False)
    if key == "A":
        checks.update({"P-lateral": (3., 15., False), "Pres-ZZ": (3., 15., False),
                       "Improper Dih.": (.003, .05, True), "APL": (.004, .008, False)})
    if key == "C":
        checks["Coul_tot"] = (.003, .015, True)
        if all(r.meta["flags"].get("tunepme") is False for r in (a,b)):
            checks["Coulomb (SR)"] = checks["Coul. recip."] = checks["Coul_tot"]
    drift = []
    for run, (means, std, _) in zip((a, b), tables):
        energy = run.energy
        if key == "C":
            means["Coul_tot"] = means["Coulomb (SR)"] + means["Coul. recip."]
        require(np.allclose(energy["Box-X"], energy["Box-Y"], rtol=1e-6), "Broken XY box symmetry")
        if key == "A":
            require(np.max(energy["Constr. rmsd"]) < 1e-4, "Excessive constraint RMSD")
            means["P-lateral"] = (means["Pres-XX"] + means["Pres-YY"]) / 2
            means["APL"] = energy["Box-X"][1:] * energy["Box-Y"][1:] / 144
            std["APL"] = float(np.std(means["APL"], ddof=1))
        else:
            require(np.allclose(energy["Box-X"], energy["Box-Z"], rtol=1e-6), "Broken cubic box symmetry")
        for term in ("Temperature", "Pressure", "Volume", "Density", "Potential", "Kinetic En."):
            require(std[term] > 0, f"Missing fluctuations in {term}")
        require(np.max(abs(energy["Temperature"] - sp.temperature)) < 40,
                "Temperature excursion greater than 40 K")
        require(abs(float(means["Temperature"].mean()) - sp.temperature) <= 2.0,
                "Mean temperature inconsistent with bath")
        require(abs(float(means["Pressure"].mean()) - 1.) <= 15., "Mean pressure inconsistent with bath")
        for k in ("Density", "Box-X", "Box-Y", "Box-Z"):
            require(np.all(abs(energy[k] / energy[k][0] - 1.) < .15), f"Unstable {k}")
        slope = np.polyfit(np.linspace(0, duration, len(energy["Conserved En."])),
                           energy["Conserved En."], 1)[0] / sp.atoms
        drift.append(float(slope))
    (x, xs, count), (y, ys, other_count) = tables
    require(count == other_count, "Mismatched fluctuation sample counts")
    results = {k: mean_check(x[k], y[k], *limits) for k, limits in checks.items()}
    for k in ("Bond", "Angle", "Improper Dih."):
        if k in results:
            results[k]["within_0.3_percent"] = results[k]["abs_delta"] <= .003 * abs(results[k]["stock"])
    if "Improper Dih." in results:
        imp = results["Improper Dih."]
        imp["within_original_2pct_cap"] = imp["abs_delta"] <= .02 * abs(imp["stock"])
    fluctuations = {}
    for k, threshold, cap in (("Temperature", .05, .10), ("Pressure", .05, .10),
                              ("Volume", .10, .15), ("APL", .15, .20)):
        if k not in xs:
            continue
        fluctuations[k] = fluctuation_check(xs[k], ys[k], threshold, cap, count, production)
    # A's stock two-group leap-frog temperature is substantially broader
    # than the canonical formula. Retain this diagnostic for both systems.
    sigma_limit = max(.05, 3 / math.sqrt(2 * count))
    canonical = dict(relative_limit=sigma_limit, gated=key in ("B", "C") and production)
    for label, series, widths in (("stock", x, xs), ("candidate", y, ys)):
        sigma = float(series["Temperature"].mean()) * math.sqrt(2 / (14046 if key == "A" else 3*sp.atoms-3))
        delta = abs(widths["Temperature"] / sigma - 1.)
        canonical[label] = dict(sigma=sigma, rel_diff=delta, ok=delta <= sigma_limit)
    fluctuations["Temperature"]["canonical"] = canonical
    if canonical["gated"]:
        fluctuations["Temperature"]["ok"] &= all(canonical[k]["ok"] for k in ("stock", "candidate"))
    # Compare conserved-integral increments, allowing a finite drift already
    # present in stock. This is a relative test, not a zero-drift hypothesis.
    increments = [np.diff(r.energy["Conserved En."]) / (sp.atoms * sp.energy_stride * DT / 1000)
                  for r in (a, b)]
    drift_scale = abs(drift[0])
    results["conserved_drift_per_bead_ns"] = mean_check(*increments, max(.005, .1 * drift_scale),
                                                         max(.1, .25 * drift_scale))
    failures = [k for k, v in results.items() if not v["ok"]]
    failures += [k + " std" for k, v in fluctuations.items() if not v["ok"]]
    return {"ok": not failures, "failures": failures, "duration_ns": duration, "production_length": production,
            "samples_per_run": count, "blocks": len(x["Pressure"]), "means": results, "std": fluctuations,
            "conserved_drift_kj_mol_ns_bead": {"stock": drift[0], "candidate": drift[1]}}


def short_pair(a: Run, b: Run):
    compatible(a, b)
    n = a.meta["nsteps"]
    require(0 < n <= 25000, "Invalid short-run length")
    terms = ("Temperature", "Potential", "Kinetic En.", "Pressure", "Density", "Box-X", "Box-Y", "Box-Z")
    diff = {k: float(abs(a.energy[k][-1] - b.energy[k][-1])) for k in terms}
    if n <= 10:
        require(diff["Temperature"] < .05 and diff["Potential"] < abs(a.energy["Potential"][-1]) * 1e-4,
                "Early integration deviates from stock")
        require(all(diff[k] < 1e-4 for k in ("Box-X", "Box-Y", "Box-Z")), "Early box scaling mismatch")
    for run in (a, b):
        energy = run.energy
        require(np.all(np.abs(energy["Temperature"] - SYSTEMS[run.meta["system"]].temperature) < 40),
                "Temperature instability on short run")
        require(np.all(np.abs(energy["Density"] / energy["Density"][0] - 1.) < .1),
                "Density instability on short run")
    return {"steps": n, "end_frame_absolute_difference": diff,
            "xtc_frames": a.metrics["xtc_frames"], "energy_frames": a.metrics["energy_frames"]}



def structure(a: Run, b: Run, decoder=None):
    """Run the independently maintained checkpoint and structure checks."""
    import neon_struct_metrics as sm
    compatible(a, b)
    key = a.meta["system"]
    sp = SYSTEMS[key]
    if key == "C":
        import opus_c_metrics as cm
        if a.meta["kind"] == "thermo":
            require(sha256(Path(cm.__file__)) == "263e8356e0627b9c6469c40e34a9c8c7403c93383ee1f365452692b57b52bfcb",
                    "Use the preregistered System C ensemble analysis")
        analyze, compare_struct = cm.analyze_system_c, cm.compare_struct
    else:
        analyze = sm.analyze_system_a if key == "A" else sm.analyze_system_b
        compare_struct = sm.compare_struct
    checkpoint_only = a.meta["kind"] == "outputs"
    if checkpoint_only:
        require(a.meta["nsteps"] == 25000, "Checkpoint gate requires 25,000 steps")
    else:
        require(a.meta["kind"] == "thermo" and a.meta["nsteps"] * DT >= MIN_NS * 1000,
                "Structural ensemble comparisons require a multi-ns trajectory")
    if decoder is None:
        build = read_json(a.path.parent.parent / "input/input.json")["stock"]
        decoder = build["gmx"]
        require(sha256(Path(decoder)) == build["gmx_sha256"]
                and sha256(Path(build["lib"])) == build["lib_sha256"],
                "Stock build unavailable, pass --gmx to use a local analysis binary")
    old_temp = tempfile.tempdir
    records = []
    states = []
    try:
        tempfile.tempdir = str(ROOT / "results")
        for run in (a, b):
            state = sm.analyze_cpt(key, run.path / "md.cpt", str(decoder))
            require(state["step"] == run.meta["nsteps"] and state["natoms"] == sp.atoms
                    and abs(state["time_ps"] - state["step"] * DT) < .001
                    and state["v_cm_norm_nm_ps"] is not None, "Wrong checkpoint step, size or missing velocities")
            require(np.allclose(state["box_nm"], [run.energy["Box-" + k][-1] for k in "XYZ"],
                                rtol=2e-6, atol=1e-5), "Checkpoint and EDR final box mismatch")
            states.append(state)
            data = analyze(run.path / "md.xtc", str(decoder))
            require(data["steps"] == cadence(run.meta["nsteps"], sp.xtc_stride, False),
                    "Trajectory decoder disagrees with XTC headers")
            require(all(np.isfinite(v).all() for v in data["series"].values()),
                    "Nonfinite trajectory observable")
            records.append(data)
    finally:
        tempfile.tempdir = old_temp
    out = compare_struct(key, *records)
    if key == "C":
        require(out["mode"] == ("short" if checkpoint_only else "ensemble"),
                "Structural validation length mismatch")
        require({"xtc_natoms", "xtc_nframes", "xtc_steps", "xtc_finite", "xtc_cadence", "xtc_step0_match"}
                <= set(out["checks"]), "Missing System C trajectory checks")
        if not checkpoint_only:
            require({"N_coord_QCL", "beta_counterion", "rdf_qcl_r2_rel_l2", "rdf_qcl_first_peak_shift_nm",
                     "rdf_com_r2_rel_l2", "rdf_tail_rel_rmse", "n_agg", "N_agg_w", "N_clusters",
                     "R_g_mean_nm", "tail07_N_agg_w", "f_max", "f_monomer"} <= set(out["checks"]),
                    "Incomplete ionic or micelle ensemble checks")
    if key == "B":
        require({"rdf_com_r2_rel_l2", "rdf_com_rge030_rel_rmse", "tail06_N_agg_w", "tail07_N_agg_w"}
                <= set(out["checks"]), "Missing shell-weighted RDF or tail-core metrics")
        ref, cand = [np.asarray(row["rdf"]["g_com_com"]) for row in records]
        rmse = float(np.sqrt(np.mean((ref - cand) ** 2)) / max(np.max(ref), 1.))
        out["diagnostics"]["rdf_com_relative_rmse"] = {"value": rmse, "limit": .05, "ok": rmse <= .05}
    # A 25,000-step output test has just 2 A / 3 B XTC frames. Its purpose
    # is cadence, readability and full-precision checkpoint geometry. Keep
    # short-run ensemble deltas for diagnosis, then gate them on multi-ns data.
    if checkpoint_only:
        out["short_trajectory_diagnostics"] = {"checks": out["checks"], "failures": out["failures"]}
        out["checks"] = {k: v for k, v in out["checks"].items() if k.startswith("xtc_")}
        out["failures"] = [k for k, v in out["checks"].items() if not v["ok"]]
    for name, state in zip(("stock", "candidate"), states):
        if not state["ok"]:
            out["failures"].append(name + "_checkpoint")
    out["checkpoints"] = states
    out["summaries"] = [r["summary"] for r in records]
    out["ok"] = not out["failures"]
    return out


def same_configuration(a: Run, b: Run):
    for key in ("system", "flags", "build", "device", "tpr_sha256", "mdp_sha256"):
        require(a.meta[key] == b.meta[key], f"{a.path} and {b.path} differ in {key}")


def timing(label: Path):
    """Only clean, repeated, same-configuration trials are eligible for a baseline."""
    folders = sorted(f for f in label.glob("time*") if re.fullmatch(r"time\d+", f.name))
    require(len(folders) >= MIN_REPEATS and {f.name for f in folders}
            == {f"time{i:02d}" for i in range(1, len(folders) + 1)}, "Need >=3 consecutive fresh time runs")
    runs = [load_run(f, "time") for f in folders]
    for run in runs:
        meta = run.meta
        same_configuration(runs[0], run)
        if run is not runs[0]:
            compatible(runs[0], run)
        sp = SYSTEMS[meta["system"]]
        require(meta["device"]["kind"] == "gpu" and meta["device"]["uuid"].startswith("GPU-"),
                "CPU smoke tests cannot certify GPU throughput")
        require(meta["command"][:2] == [meta["build"]["gmx"], "mdrun"]
                and not ({"-pforce", "-rerun", "-nstlist", "-multidir", "-noconfout"} & set(meta["command"]))
                and not ({"LD_PRELOAD", "GMX_CYCLE_ALL", "GMX_ENABLE_GPU_TIMING"} & set(meta["env"])),
                "Instrumented or unsupported timing command")
        interval = meta["nsteps"] - meta["resetstep"]
        require(interval >= 2 * max(sp.xtc_stride, sp.energy_stride), "Timing excludes required I/O cycles")
        wall = run.metrics["seconds"]
        require(wall >= MIN_SECONDS and wall <= meta["process_seconds"] + .1,
                "Require at least 30 seconds of measured wall time per trial")
        if meta["resetstep"]:
            reset = f"step {meta['resetstep']}: resetting all time and cycle counters"
            require(reset in (run.path / "md.log").read_text(), "Missing timing reset confirmation")
        expected = (interval + 1) * DT * 86.4 / wall
        require(math.isclose(run.metrics["ns_day"], expected, rel_tol=.001),
                "Throughput inconsistent with step count and clock")
    rates = [r.metrics["ns_day"] for r in runs]
    median = float(np.median(rates))
    return runs, {"repeats": len(rates), "median_ns_day": median, "min_ns_day": min(rates),
                  "max_ns_day": max(rates), "median_us_step": DT * 86_400_000 / median,
                  "ns_day": rates, "seconds": [r.metrics["seconds"] for r in runs]}


def check_outer_reference(tuned, control):
    compatible(tuned, control)
    expected_flags = dict(tuned.meta["flags"], stock_outer_control=True)
    expected_env = dict(tuned.meta["env"], GMX_DISABLE_DYNAMICPRUNING="1")
    require(tuned.meta["system"] in ("A","C") and tuned.meta["kind"] == "thermo"
            and "stock_outer_control" not in tuned.meta["flags"]
            and "GMX_DISABLE_DYNAMICPRUNING" not in tuned.meta["env"]
            and control.meta["flags"] == expected_flags and control.meta["env"] == expected_env
            and control.meta["command"] == tuned.meta["command"]
            and control.meta["build"] == tuned.meta["build"], "Mismatched A stock outer-list control")


def compare(cmd, stock: Path, candidate: Path, decoder=None, *, outer_control=None):
    require(outer_control is None or cmd in ("thermo", "structure", "all"),
            "Static stock controls are only used for A ensemble checks")
    results = {"gate": cmd, "ok": True}
    a0 = b0 = None
    for kind in (["step0", "step1", "step5", "step10", "short", "outputs", "checkpoint",
                  "thermo", "structure", "timing"]
                 if cmd == "all" else [cmd]):
        if kind == "timing":
            ar, astats = timing(stock)
            br, bstats = timing(candidate)
            require(len(ar) == len(br), "Unequal number of timing trials")
            a, b = ar[0], br[0]
            compatible(a, b)
            # A raw pairwise ratio does not establish the fastest stock settings
            # or structural equivalence. Never emit a 5x verdict here.
            result = {"stock": astats, "candidate": bstats,
                      "paired_ratio": bstats["median_ns_day"] / astats["median_ns_day"]}
        elif kind in ("structure", "checkpoint"):
            mode = "thermo" if kind == "structure" else "outputs"
            a, b = load_run(stock / mode, mode), load_run(candidate / mode, mode)
            result = structure(a, b, decoder)
        else:
            a, b = load_run(stock / kind, kind), load_run(candidate / kind, kind)
            result = {"step0": initial, "thermo": thermo}.get(kind, short_pair)(a, b)
        if a0 is None:
            a0, b0 = a, b
            inp = prepared(a.path.parent.parent / "input")
            require(a.meta["build"] == inp["stock"], "Reference must be the same stock build used by grompp")
            results.update(system=a.meta["system"], device=a.meta["device"],
                           mdp_sha256=a.meta["mdp_sha256"], tpr_sha256=a.meta["tpr_sha256"],
                           stock=str(stock), candidate=str(candidate))
        else:
            same_configuration(a0, a)
            same_configuration(b0, b)
        if outer_control is not None and kind in ("thermo", "structure"):
            control = load_run(outer_control / "thermo", "thermo")
            check_outer_reference(a, control)
            results["ensemble_reference"] = str(outer_control)
            results.setdefault("tuned_stock_diagnostics", {})[kind] = result
            result = thermo(control, b) if kind == "thermo" else structure(control, b, decoder)
        results[kind] = result
        results["ok"] &= result.get("ok", True)
    if cmd == "all":
        require(results["thermo"]["production_length"], "Need >=25 ns A or >=20 ns B/C for production")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate", choices=("inputs", "step0", "step1", "step5", "step10", "short",
                                         "outputs", "checkpoint", "thermo", "structure", "timing", "all"))
    parser.add_argument("stock", type=Path, nargs="?", help="stock label directory (e.g. results/run/A/stock)")
    parser.add_argument("candidate", type=Path, nargs="?", help="candidate label directory")
    parser.add_argument("--gmx", type=Path, help="optional stock decoder for archived structure checks")
    parser.add_argument("--stock-outer", type=Path,
                        help="A thermo/structure reference with only dynamic pruning disabled. "
                             "Also report both checks against the original tuned stock")
    parser.add_argument("--json", type=Path, help="save detailed JSON to a new file under results/")
    args = parser.parse_args()
    if args.gate == "inputs":
        require(not args.stock and not args.candidate and not args.stock_outer,
                "inputs checks both immutable snapshots")
        report = {"gate": "inputs", "ok": True, "systems": {k: snapshot(k) for k in SYSTEMS}}
    else:
        require(args.stock and args.candidate, "Pass two separate label directories")
        report = compare(args.gate, args.stock.resolve(), args.candidate.resolve(), args.gmx,
                         outer_control=args.stock_outer.resolve() if args.stock_outer else None)
    if args.json:
        require(ROOT / "results" in args.json.resolve().parents, "Write reports below results/")
        write_json(args.json, report)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error, ArithmeticError, RuntimeError, ImportError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
