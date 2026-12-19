"""Recalculate the Dec 19 snapshot. Run from any directory with Python and NumPy."""
import csv
import hashlib
import io
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
PUBLIC = ROOT / "results/public_samples_abc"
DATA = HERE / "data"
FIG = HERE / "figures"
SOURCE = "21cfffab591a0c3b6508ed69698e610e252921a0"
MANIFESTS = {
    "release": "0be6224049cf966609eea88fbb36a43123152a34479fe18157d1951f4b0f2a1c",
    "results/public_4arch_stock_20261219": "f642da73310c45e7de6b2afd82222fb76156cbadc2ee0f7d6da9ea4c5404f70f",
    "results/public_binary2_stock_20261219": "d65e79ae430d98541a93e75babb6a656abdb2cd46b75d27ba6db774b8a66fad5",
    "results/public_val_s2_a_20261219": "aa0f8391cb98cdfc296433957f28df9c6909855c9d4b6eb69a2d34ab389c2e12",
    "results/astra_s2/public/binary2_pilot_20261219": "3030fde617ff8c69e7a4069f1c6c7a388fa553548989455d08585b6df63ecdff",
    "results/astra_s2/public/c04d_pme_20261219": "8ab4259067ff329fc62885058488c26e150b62f746d6ea16c949ef24b6879ea6",
    "results/astra_s2/public/v714_o1_20261219": "6e75b20c074636339d3302df44e60d2b4416e849086888b3d86e776ea21de5bd",
    "results/public_val_s5_20261219": "897f522aed6eba06331647c6b86e2c8a1c1f3f657502b6cb4f4e6577d72d2238",
    "results/public_val_s5_stock_compare_20261219": "7abbf10cba78a4bc8a2eb1afcf208f8f68de8217f0dcbe0fea32217e96e419b1",
    "results/public_samples_abc": "c26dd60c7b3c65b0bff602e3fbeec6ea895e7bda39f3f825f72a296f13408c1b",
}
SYSTEMS = {"A": ("V71.3 P4", 5259, 100), "B": ("V71.3 P10", 67566, 100), "C": ("C04-D", 90483, 21)}
GPU = {"G1": "RTX 3090", "R1": "RTX 4090", "H1": "H100 NVL*", "K1": "RTX 5090"}
ORDER = ("A", "B", "W32768", "M", "Y")


def check(condition, what):
    if not condition:
        raise ValueError(what)


def verify_manifest(folder, name=None):
    """Bind the files used for publication to a reviewed bundle before parsing them."""
    folder = Path(folder)
    name = name or folder.relative_to(ROOT).as_posix()
    index = (folder / "SHA256SUMS.txt").read_bytes()
    check(hashlib.sha256(index).hexdigest() == MANIFESTS[name], f"unreviewed manifest for {name}")
    visited = set()
    for row in index.decode("utf-8").splitlines():
        digest, filename = row.split(maxsplit=1)
        target = folder / filename
        check(
            target.resolve().is_relative_to(folder.resolve()) and target not in visited,
            "unexpected manifest entry",
        )
        check(
            hashlib.sha256(target.read_bytes()).hexdigest() == digest,
            f"altered file in {name}: {filename}",
        )
        visited.add(target)
    return len(visited)


def verify_inputs():
    return {key: verify_manifest(ROOT / key, key) for key in MANIFESTS}


def sample(system, suffix):
    return next(PUBLIC.glob(f"system_{system}_*/system_{system}_{SYSTEMS[system][2]}ns{suffix}"))


def save(name, rows):
    DATA.mkdir(exist_ok=True)
    target = DATA / name
    with io.StringIO(newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        expected = out.getvalue().encode("utf-8")
    if target.exists():
        check(target.read_bytes() == expected, f"{name} differs from evidence. Left file untouched.")
    else:
        with target.open("xb") as stream:
            stream.write(expected)


def edr(path):
    """Read only these mixed-precision GROMACS v5 files. Refuse extra blocks.

    Layout per GROMACS src/gromacs/fileio/enxio.cpp. Read the instantaneous
    energy field, skipping the accumulated variance and sum when present.
    """
    b = path.read_bytes()
    magic, version, n = struct.unpack_from(">iii", b)
    check((magic, version) == (-55555, 5) and 0 < n < 100, "unexpected EDR header")
    pos = 12
    meta = []
    for _ in range(2 * n):
        (size,) = struct.unpack_from(">I", b, pos)
        check(size < 128, "invalid XDR string")
        meta.append(b[pos + 4 : pos + 4 + size].decode("ascii"))
        pos += 4 + ((size + 3) // 4) * 4
    units = dict(zip(meta[::2], meta[1::2]))
    check(len(units) == n and units["Conserved En."] == units["Total Energy"] == "kJ/mol", "units")
    header = struct.Struct(">fiidqiqd6i")
    frames = []
    while pos < len(b):
        mark, magic, ver, t, step, nsum, steps, dt, terms, old, blocks, size, x, y = header.unpack_from(
            b, pos
        )
        check(
            (mark, magic, ver, terms, old, blocks, size, x, y)
            == (-2e10, -7777777, 5, n, 0, 0, 16 * n, 0, 0),
            "unexpected frame",
        )
        check(nsum >= 0 and steps >= 1 and dt == 0.02 and abs(step * dt - t) < 1e-6, "clock")
        pos += header.size
        stride = 3 if nsum else 1
        v = np.frombuffer(b, ">f4", n * stride, pos)[::stride]
        frames.append([t / 1000, *v])
        pos += 4 * n * stride
    check(pos == len(b), "partial EDR")
    a = np.asarray(frames, dtype=float)
    check(np.isfinite(a).all() and np.allclose(np.diff(a[:, 0]), a[1, 0]), "EDR samples")
    return dict(zip(["t", *units], a.T))


def xtc_headers(path, n):
    """Inventory XTC frames without interpreting the compressed coordinates."""
    b, pos, times = path.read_bytes(), 0, []
    while pos < len(b):
        magic, count, step, time = struct.unpack_from(">iiif", b, pos)
        (count2,) = struct.unpack_from(">i", b, pos + 52)
        (size,) = struct.unpack_from(">i", b, pos + 88)
        check(magic == 1995 and count == count2 == n and size > 0, "XTC layout")
        check(abs(time - step * 0.02) < 0.02, "XTC clock")
        times.append(time / 1000)
        pos += 92 + ((size + 3) // 4) * 4
    check(pos == len(b) and np.allclose(np.diff(times), times[1]), "XTC frames")
    return times


def slope(t, y):
    z = t - np.mean(t)
    return (z @ (y - np.mean(y))) / (z @ z)


def energy_rows():
    for line in (PUBLIC / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split()
        check(hashlib.sha256((PUBLIC / name).read_bytes()).hexdigest() == digest, name)
    rows, series, windows = [], [], []
    for s, (label, n, file_label_ns) in SYSTEMS.items():
        full = sample(s, ".gro").read_text().splitlines()
        match = full if s == "A" else sample(s, "_nonwater.gro").read_text().splitlines()
        check(int(full[1]) == len(full) - 3 == n and int(match[1]) == len(match) - 3, "GRO count")
        check(full[2 : 2 + int(match[1])] == match[2:-1], "GRO selection")
        xt = xtc_headers(sample(s, ".xtc"), int(match[1]))
        d = edr(sample(s, ".edr"))
        t = d["t"]
        duration = 20 if s == "C" else file_label_ns  # C filename reads 21 ns.
        check(t[0] == xt[0] == 0 and t[-1] == xt[-1] == duration, "time bounds")
        check(
            np.allclose(
                [d["Box-" + k][-1] for k in "XYZ"],
                np.fromstring(full[-1], sep=" "),
                atol=0.00001,
                rtol=0,
            ),
            "EDR/GRO final box",
        )
        z = d["Conserved En."] / n
        h = d["Total Energy"] / n
        lo, hi = t <= duration / 2, t >= duration / 2
        check(
            np.allclose(d["Potential"] + d["Kinetic En."], d["Total Energy"], rtol=1e-6, atol=0.01),
            "energy components",
        )

        def f(v):
            return f"{v:.9f}"

        row = dict(
            system=s,
            build=label,
            beads=n,
            ns=duration,
            edr_frames=len(t),
            edr_step_ps=round(t[1] * 1000),
            xtc_beads=int(match[1]),
            xtc_frames=len(xt),
            xtc_step_ps=round(xt[1] * 1000),
            conserved_ols_box=f(n * slope(t, z)),
            conserved_ols_per_bead=f(slope(t, z)),
            conserved_endpoint_per_bead=f((z[-1] - z[0]) / duration),
            first_half_ols_per_bead=f(slope(t[lo], z[lo])),
            last_half_ols_per_bead=f(slope(t[hi], z[hi])),
            total_ols_per_bead=f(slope(t, h)),
            conserved_change_per_bead=f(z[-1] - z[0]),
            temperature_K=f(d["Temperature"].mean()),
            pressure_bar=f(d["Pressure"].mean()),
            density_kg_m3=f(d["Density"].mean()),
            volume_nm3=f(d["Volume"].mean()),
        )
        rows.append(row)
        for a, b in zip(
            range(0, duration, duration // 5), range(duration // 5, duration + 1, duration // 5)
        ):
            mask = (t >= a) & (t <= b)
            windows.append(
                dict(
                    system=s,
                    from_ns=a,
                    to_ns=b,
                    frames=int(mask.sum()),
                    conserved_ols_per_bead=f(slope(t[mask], z[mask])),
                    mean_increment_per_bead=f(np.diff(z[mask]).sum() / (b - a)),
                    total_ols_per_bead=f(slope(t[mask], h[mask])),
                )
            )
        for i, ti in enumerate(t):
            series.append(
                dict(
                    system=s,
                    ns=f"{ti:.1f}",
                    conserved_kJ_mol=d["Conserved En."][i],
                    total_kJ_mol=d["Total Energy"][i],
                    temperature_K=d["Temperature"][i],
                    pressure_bar=d["Pressure"][i],
                    density_kg_m3=d["Density"][i],
                )
            )
    save("drift.csv", rows)
    save("energy-samples.csv", series)
    save("drift-windows.csv", windows)
    return rows


def rate_rows():
    with (ROOT / "release/ledger.csv").open() as stream:
        ledger = list(csv.DictReader(stream))
    groups = defaultdict(list)
    valid = [r for r in ledger if r["state"] == "VALID"]
    check((len(ledger), len(valid)) == (510, 179), "ledger changed since " + SOURCE)
    stock = [r for r in valid if r["track"] == "speed" and r["arm"] == "S"]
    check(
        len(stock) == 53
        and all(r["path_actual"] == "stock_gpu" and r["stock_winner_verified"] == "yes" for r in stock),
        "stock rows",
    )
    # Preserve the 108 timing observations and 18 long trajectories in the
    # original CSVs. The controls and pairing audit live in comparisons.py.
    valid = [r for r in valid if r["arm"] != "S"]
    plan = {r["id"]: r for r in json.loads((HERE / "benchmark-matrix.json").read_text())["schedule"]}
    check(len(plan) == len(ledger) and set(plan) == {r["id"] for r in ledger}, "matrix IDs")
    long_runs = []
    for r in valid:
        p = plan[r["id"]]
        check(
            all(str(p[k]) == r[k] for k in ("track", "host", "system", "arm", "block", "within_block")),
            r["id"],
        )
        check(r["path_actual"] == "native_graph" and r["provenance"] == "measured", r["id"])
        if r["track"] != "speed":
            ns = int(r["measured_steps"]) * float(r["dt_fs"]) * 1e-6
            long_runs.append(
                dict(
                    id=r["id"],
                    track=r["track"],
                    planned_ns=p["ns_per_process"],
                    measured_ns=ns,
                    seed_in_plan=p["seed"],
                    tpr_sha256=r["tpr_hash"],
                )
            )
            continue
        rate = int(r["measured_steps"]) * float(r["dt_fs"]) * 0.0864 / float(r["measured_s"])
        check(abs(rate - float(r["ns_per_day"])) < 0.001, r["id"])
        check(r["arm"] == ("P4" if r["system"] == "A" else "P10"), "unexpected arm")
        groups[(r["host"], r["system"])].append((rate, r))
    check(len(groups) == 18 and len(long_runs) == 18, "changed matrix")
    check(
        sum(r["measured_ns"] for r in long_runs) == 1800
        and sum(r["measured_ns"] != r["planned_ns"] for r in long_runs) == 6,
        "duration review",
    )
    save("long-runs.csv", long_runs)
    rows = []
    for host, gpu in GPU.items():
        for s in ORDER:
            g = groups.get((host, s))
            if not g:
                continue
            rates = np.array([rate for rate, _ in g]) / 1000
            check(len(rates) == 6 and len({r["id"] for _, r in g}) == 6, "repeat count")
            for key in (
                "tpr_hash",
                "gpu_uuid_hash",
                "config_sha256",
                "measured_steps",
                "reset_step",
                "dt_fs",
            ):
                check(len({r[key] for _, r in g}) == 1, "within-cell mismatch " + key)
            check(
                all(float(r["measured_s"]) >= 30 and int(r["reset_step"]) >= 5000 for _, r in g),
                "timer",
            )

            def ns(r):
                return int(r["measured_steps"]) * float(r["dt_fs"]) * 1e-6

            joules = np.median([float(r["gpu_J"]) / ns(r) for _, r in g])
            process = np.median([86.4 * ns(r) / float(r["process_s"]) for _, r in g])
            rows.append(
                dict(
                    host=host,
                    device=gpu,
                    system=s,
                    arm=g[0][1]["arm"],
                    n=len(g),
                    min_us_day=f"{rates.min():.6f}",
                    median_us_day=f"{np.median(rates):.6f}",
                    max_us_day=f"{rates.max():.6f}",
                    tpr_sha256=g[0][1]["tpr_hash"],
                    median_gpu_J_per_measured_ns=f"{joules:.5f}",
                    median_measured_us_per_process_day=f"{process:.6f}",
                    median_peak_MiB=np.median([float(r["peak_MiB"]) for _, r in g]),
                )
            )
    save("rates.csv", rows)
    return rows


if __name__ == "__main__":
    energy_rows()
    rate_rows()
    print("Verified public samples, energy components, time axes and 108 timing rows.")
