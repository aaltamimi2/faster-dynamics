#!/usr/bin/env python3
"""Reconstruct the native02/stock virial controls in a fresh results tree.

Build src/astra_virial_ref.cpp with -ffp-contract=off. Run it with
build/list/B.cgl build/list/force_ref, redirecting stdout to
results/astra_gpu/main/B/virial_reference.tsv. Requires all listed
step0 runs on the original machine and refuses to overwrite reports.
"""

import numpy as np
import csv
from pathlib import Path
import verify_equiv as v

v.require(v.ROOT == Path("/workspace/gmx5x-lab"), "Use complete VM results")
d = v.ROOT / "results/astra_gpu/main/B"
names = ["stock-port"] + [f"stock-vir{t}" for t in [1, 4, 8, 16, 32]] + ["native02"]
rows = []
for label in names:
    r = v.load_run(d / label / "step0", "step0")
    terms = {
        k: float(vv[0])
        for k, vv in r.energy.items()
        if k.startswith("Vir-") or k in ["Pressure", "LJ (SR)"]
    }
    u = np.array([terms["Vir-" + i + j] for i in "XYZ" for j in "XYZ"]).reshape(3, 3)
    if not rows:
        ref = u
    err = np.abs(u - ref)
    rows.append(
        dict(
            label=label,
            ntomp=r.meta["flags"]["ntomp"],
            **terms,
            frob_relative=float(np.linalg.norm(err) / np.linalg.norm(ref)),
            maximum_component_error=float(err.max()),
            max_antisymmetry=float(np.abs(u - u.T).max()),
            original_virial_bounds=bool(np.all(err <= 0.1 + 0.00005 * np.abs(ref))),
        )
    )
    print(
        label,
        *[
            f"{v:.5g}"
            for v in [
                np.linalg.norm(err) / np.linalg.norm(ref),
                err.max(),
                np.abs(u - u.T).max(),
            ]
        ],
        rows[-1]["original_virial_bounds"],
    )
v.write_json(d / "virial_controls.json", rows)
c = v.read_json(d / "virial_controls.json")
reps = list(csv.DictReader((d / "virial_reference.tsv").open(), delimiter="\t"))
result = {}
for row in c[1:]:
    name = row["label"]
    report = v.compare("step0", d / "stock-port", d / name)
    v.write_json(d / f"step0_{name}.json", report)
    print(name, report["ok"], flush=True)
for row in c:
    name = row["label"]
    f = np.fromfile(d / name / "step0/forces.f32", dtype="<f4").astype(float)
    result[name] = {}
    for ref in reps:
        mode = ref["mode"]
        keys = [k for k in ref if k.startswith("Vir-")]
        x, y = ([float(a[k]) for k in keys] for a in (row, ref))
        v = np.array(x) - np.array(y)
        f0 = np.fromfile(f"build/list/force_ref.{mode}", dtype="<f8")
        result[name][mode] = dict(
            relative_force_l2=float(np.linalg.norm(f - f0) / np.linalg.norm(f0)),
            virial_relative_l2=float(np.linalg.norm(v) / np.linalg.norm(y)),
            virial_max_ij=float(max(abs(v[[1, 2, 3, 5, 6, 7]]))),
            virial_delta=dict(zip(keys, map(float, v))),
        )
    print(name, result[name]["double"]["virial_max_ij"])
v.write_json(d / "virial_reference_compare.json", result)
