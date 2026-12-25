#!/usr/bin/env python3
"""Puts LYRA's checks B to D of V78's loop into one receipt for the release gate: 26 boxes, the renewal of the lists in a growing box, and boxes with 270,264 beads.

    v78_boxes.py RUNS CARD RELEASE [OLDER]

RUNS is LYRA's folder of one card (v78_oracles/runs/rc4_a100). The receipt is RELEASE/judge/CARD.boxes.json. The engine's checksum in it comes from the build.txt of each part.
"bits" of a box is one checksum over the dumps of positions, velocities and forces and the energy file that the engine wrote. A box without a score (kept in same_bits.json) gets nothing else:
the gate compares the bits with those of the last release, and only if they are the same the verdict of then counts (NEON, 2026-12-25). RUNS without bits.json, as for V78 RC4 on the RTX 4080, have no bits.
OLDER is the folder of an earlier candidate, for boxes that kept their verdict already in the last release. Only the receipt of V78 RC4 needs it: some of its boxes were scored with RC3."""
import hashlib
import json
import pathlib
import re
import sys

FILES = ("replan/score_replan_674.json", "replan/score_replan_dope.json", "large/score_large.json")


def case(score):
    """One score of LYRA with every number and its limit. What is only true or false gets 0 or 1 with the limit 0."""
    checks = {k: {"value": v["value"], "limit": v["limit"]} for k, v in score.get("worst", {}).items()}
    checks.update({k: {"value": int(v is not True), "limit": 0} for k, v in score.get("evidence", {}).items()})
    checks.update({f"unknown kernels at step {k}": {"value": v, "limit": 0} for k, v in score.get("more", {}).items()})
    if "largest_difference_nm" in score:
        checks["largest difference, nm"] = {"value": score["largest_difference_nm"], "limit": 0}
    out = {"verdict": score["verdict"], "checks": checks}
    if "end" in score:
        out["path_end"] = "GMX5X_PATH_END " + " ".join(f"{k}={v}" for k, v in score["end"].items())
    return out


def bits(files):
    """Checksum over what the engine wrote. files: {name: sha256} of one box."""
    mine = sorted(f"{h}  {n}" for n, h in files.items() if "-spot-" in n or n == "ener.edr")
    return hashlib.sha256("\n".join(mine).encode()).hexdigest() if "ener.edr" in files and len(mine) > 1 else None


def main():
    runs, card, release = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
    older = pathlib.Path(sys.argv[4]) if len(sys.argv) > 4 else None
    known = json.loads((runs / "bits.json").read_text())["files"] if (runs / "bits.json").exists() else {}
    kept = json.loads((runs / "same_bits.json").read_text())["keep"] if (runs / "same_bits.json").exists() else []
    cases = {}
    for name in sorted({*kept, *(f.parent.name for f in runs.glob("in/*/score.json"))}):
        c, f = {}, (older if older and name in kept else runs) / f"in/{name}/score.json"
        if older or name not in kept:
            c = case(json.loads(f.read_text())["runs"][name])
        b = bits(known.get(name, {}))
        cases[f"spot:{name}"] = {**c, **({"bits": b} if b else {})}
    for f in FILES:
        if (runs / f).exists():
            cases.update({f"{f.split('/')[0]}:{k}": case(v) for k, v in json.loads((runs / f).read_text()).items()})
    builds = {}
    for part in [".", *sorted({f.split("/")[0] for f in FILES if (runs / f).exists()})]:
        found = set(re.findall(r"(?m)^([0-9a-f]{64}) .*libgromacs", (runs / part / "build.txt").read_text()))
        if len(found) != 1:
            raise SystemExit(f"{runs / part}/build.txt names {len(found)} builds of libgromacs, not one")
        builds[part] = {"libgromacs_sha256": found.pop()}
    (release / "judge").mkdir(parents=True, exist_ok=True)
    (release / f"judge/{card}.boxes.json").write_text(json.dumps({"builds": builds, "cases": cases}, indent=1) + "\n")
    print(f"judge/{card}.boxes.json: {len(cases)} cases, {sum('checks' in c for c in cases.values())} with a score, {sum('bits' in c for c in cases.values())} with bits")


if __name__ == "__main__":
    main()
