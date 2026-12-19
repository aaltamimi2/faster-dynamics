#!/usr/bin/env python3
"""Verify the archived C04-D evidence and reproduce the negative results offline.

Run with Python 3.10+ and zstd. No simulation, file extraction or network access.
Exit 0 means the evidence and conclusions were reproduced. Read scientific_pass
for the validation result.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import tarfile

META = "00_local_receipts.tar.zst"
PROOFS = "02_diagnostic_proofs_01.tar.zst"
VOLUMES = {
    META: "11395d85c7720849a8ec56c31ea55ba96e5d9a3949760b0196a795e9befe93c8",
    PROOFS: "3157226133d925668184a64501aa37650f3a7ff77aa891c95d4dfbb28b7d0015",
}
PACKED = "slot22dr/packed.json"
PACKED_SHA = "0c5073c0c969d94c5ef27e91e8ffa18252b5b201417e42e8aa2089c7d55fae35"
MDP = "8f6bc5ac68f90911ac55089fe51c11ae67228e8b89e83ab65e2b745862fce1eb"
TPR = "be7cff486d915a9bab5b3d3ca8605f1c6257900d7665b8f03616d7f2afe6f435"
INDEXES = {
    "01": "5f89466bcad39fc7e7f7274b086dc50d8c2ffd9369cce401d07332adfaf087c8",
    "01s": "21c425f7c5772b2dfc9bb614940fd9425f88824089fabb0a7321ee7c9c930f82",
    "02": "1d123cee5b92c21664ad4c6937ad5967063766044ba377e3d3744cb346fac857",
    "03": "420e10ae733ca16dd0478c2e0462263e102e4b4f0f93dd6de492839b45ecfd28",
    "03r": "1e8d3240a93cfe07c8e1fd7f55b8414044d9d619684515d12655373454e433f3",
}
FRAMES = [25000, 50000, 75000, 100000]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def volume(path, wanted):
    """Authenticate the complete compressed bytes before parsing any member."""
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 32_000_000,
        f"Missing or invalid volume {path.name}",
    )
    raw = path.read_bytes()
    require(digest(raw) == wanted, f"Digest mismatch for {path.name}")
    result = subprocess.run(
        ["zstd", "-qdc"], input=raw, stdout=subprocess.PIPE, check=True, timeout=90
    )
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r:") as tar:
        seen = set()
        for m in tar:
            require(
                m.isfile()
                and m.name not in seen
                and not m.name.startswith("/")
                and ".." not in m.name.split("/"),
                "Invalid archive member",
            )
            seen.add(m.name)
            if (
                m.name == PACKED
                or "/receipts/" in m.name
                or m.name.endswith("/sums.txt")
            ):
                with tar.extractfile(m) as src:
                    yield m.name, src.read()


def archive(root):
    require(
        root.is_dir() and root.resolve() == root.absolute(),
        "Expected an ordinary archive directory",
    )
    meta = dict(volume(root / META, VOLUMES[META]))
    groups = {k: {} for k in INDEXES}
    seen = set()
    for name, data in volume(root / PROOFS, VOLUMES[PROOFS]):
        hit = re.fullmatch(
            r"provenance/d1/c04d(\d+[rs]?)/(sums\.txt|receipts/([^/]+))", name
        )
        if hit is None:
            continue
        key, _, file = hit.groups()
        require(key in INDEXES, "Unrecognized receipt set")
        if file is None:
            require(digest(data) == INDEXES[key], f"Index {key} differs")
            seen.add(key)
        else:
            groups[key][file] = data
    require(seen == set(INDEXES), "Missing receipt indexes")
    return groups, meta[PACKED]


def energies(raw):
    labels = []
    rows = {}
    for line in raw.decode().splitlines():
        match = re.fullmatch(r'@\s+s(\d+)\s+legend\s+"(.*)"\s*', line)
        if match:
            require(
                int(match[1]) == len(labels) and match[2] not in labels,
                "Energy term ordering",
            )
            labels.append(match[2])
        elif line.strip() and not line.startswith(("@", "#")):
            t, *values = map(float, line.split())
            require(
                math.isfinite(t)
                and len(labels) == len(values) == 39
                and all(map(math.isfinite, values)),
                "Invalid energy row",
            )
            step = round(t / 0.02)
            require(
                step >= 0 and abs(step * 0.02 - t) < 1e-4 and step not in rows,
                "Invalid energy time",
            )
            rows[step] = dict(zip(labels, values))
    require(
        "Lamb-System" in labels and list(rows) == sorted(rows) and rows,
        "Missing energy data",
    )
    return rows


def anchors(refs, continued, record):
    """Change only the reference repeat. Never include the continuation in the range."""
    require(
        record["frames"] == FRAMES and len(refs) == 3, "Incorrect restart populations"
    )
    numbers = [0, 0, 0]
    every = any_one = 0
    failed = []
    for step in FRAMES:
        original = record["metrics"][str(step)]
        require(
            len(original) == 39
            and all(t[step].keys() == original.keys() for t in [*refs, continued]),
            "Different restart terms",
        )
        for term, old in sorted(original.items()):
            x = [t[step][term] for t in refs]
            y = continued[step][term]
            width = max(x) - min(x)
            bad = [abs(y - v) > width for v in x]
            require(
                old
                == dict(
                    first=x[0],
                    actual=y,
                    delta=y - x[0],
                    repeat_range=width,
                    ok=not bad[0],
                ),
                "Registered comparison differs",
            )
            if bad[0]:
                failed.append([step, term])
            numbers = [a + b for a, b in zip(numbers, bad)]
            every += all(bad)
            any_one += any(bad)
    require(
        record["total"] == 156
        and failed == record["failed"]
        and record["ok"] is (not failed),
        "Registered decision differs",
    )
    return [*numbers, every, any_one]


def restart(data):
    stats = {}
    for system in ("C", "F2"):

        def read(label):
            return energies(data[f"release__{system}__{label}__readback__energy.xvg"])

        refs = [read(k) for k in ("u1", "u2", "u3")]
        for boundary in ("i7", "ns50", "term"):
            for mode in ("append", "noappend"):
                label = f"{boundary}-{mode}"
                key = f"{system}-floor-{label}"
                stats[key] = anchors(refs, read(label), json.loads(data[key + ".json"]))
    counts = list(map(sum, zip(*stats.values())))
    require(
        counts == [413, 476, 465, 154, 841] and all(r[3] > 0 for r in stats.values()),
        "Unexpected continuation summary",
    )
    short = json.loads(data["C-terms8.json"])["terms"]
    failed = sorted(k for k, v in short.items() if not v["ok"])
    require(
        len(short) == 39 and failed == ["Vir-XY", "Vir-XZ", "Vir-YX", "Vir-ZX"],
        "Short comparison changed",
    )
    return dict(
        frame_terms=1872,
        failed_decisions=12,
        step8_failed=failed,
        columns=["registered", "repeat2", "repeat3", "all_three", "any_one"],
        totals=counts,
        by_continuation=stats,
    )


def timing(data):
    speeds = {"C03": [], "C04D": []}
    bad = {"C03": 0, "C04D": 0}
    for arm, values in speeds.items():
        for i in (1, 2, 3):
            stem = f"trials__{i}-{arm}__"
            cmd = json.loads(data[stem + "run.json"])
            require(
                cmd["rc"] == 0
                and cmd["mdp_sha256"] == MDP
                and cmd["tpr_sha256"] == TPR,
                "Different timing input",
            )
            times = re.findall(rb"(?m)^Performance:\s+([\d.]+)", data[stem + "md.log"])
            require(len(times) == 1 and float(times[0]) > 0, "Invalid performance")
            values.append(float(times[0]))
            rows = energies(data[stem + "readback__energy.xvg"])
            require(
                list(rows) == list(range(0, 1000001, 25000)), "Timing sample schedule"
            )
            bad[arm] += sum(r["Lamb-System"] != 1 for r in rows.values())
    require(
        bad == {"C03": 120, "C04D": 0}
        and not json.loads(data["summary.json"])["valid"],
        "Unexpected timing verdict",
    )
    return dict(
        valid=False,
        nonunit_lambda=bad,
        raw_ns_per_day=speeds,
        raw_clock_ratio=statistics.median(speeds["C04D"])
        / statistics.median(speeds["C03"]),
    )


def verify(groups, packed):
    require(
        set(groups) == set(INDEXES) and digest(packed) == PACKED_SHA,
        "Missing or changed post-run proof",
    )
    counts = {}
    summaries = {}
    for key, expected in INDEXES.items():
        files = groups[key]
        lines = "".join(
            f"{digest(raw)}  {name}\n" for name, raw in sorted(files.items())
        )
        require(digest(lines.encode()) == expected, f"Changed evidence in group {key}")
        counts[key] = len(files)
        summaries[key] = json.loads(files["summary.json"])
        require(summaries[key]["stock_mdrun"] == 0, "Unexpected stock execution")
    require(
        sum(counts.values()) == 658 and not summaries["03"]["outcomes"],
        "Incomplete evidence",
    )
    require(
        summaries["01"]["source_mdp_sha256"] == MDP
        and summaries["01"]["source_tpr_sha256"] == TPR,
        "Original controls changed",
    )
    audit = json.loads(packed)["observer_audit"]
    ns = [v for v in audit["frames"].values() if v["ns"]]
    mismatches = sum(v["compensated"]["different"] for v in ns)
    components = sum(v["compensated"]["n"] for v in ns)
    require(
        (len(ns), components, mismatches) == (10, 1912905, 0), "Position probe mismatch"
    )
    peaks = {k: v["p"]["peak"] for k, v in audit["seams"].items()}
    require(
        peaks == {"C-7": 1258, "C-50": 0, "F2-7": 661, "F2-50": 0}
        and all(v["residual"]["different"] == 0 for v in audit["seams"].values()),
        "Restart position evidence",
    )
    data = groups["02"]
    drifts = {
        f: json.loads(data[f + "-rel-gx1.json"])["checks"]["drift_kj_mol_bead_ns"]
        for f in ("F1", "F2")
    }
    require(
        len(summaries["02"]["fail"]) == 15 and summaries["01s"]["ok"],
        "Unexpected suite verdict",
    )
    return dict(
        evidence_verified=True,
        scientific_pass=False,
        receipts=counts,
        original_unresolved=summaries["01"]["unresolved"],
        supplemental_pass=True,
        drift_kj_mol_bead_ns=drifts,
        restart=restart(data),
        recorded_position_probe=dict(
            ns_components=components,
            ns_mismatches=mismatches,
            checkpoint_peak_ticks=peaks,
        ),
        patched_only_timing=timing(groups["03r"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="directory containing the original 00 and 02 volumes"
    )
    try:
        result = verify(*archive(parser.parse_args().archive))
    except (
        OSError,
        ValueError,
        KeyError,
        tarfile.TarError,
        subprocess.SubprocessError,
    ) as e:
        parser.exit(1, f"Evidence verification failed: {e}\n")
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
