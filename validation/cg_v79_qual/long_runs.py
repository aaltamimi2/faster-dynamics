#!/usr/bin/env python3
"""Receipt for the long runs that look for rare faults of the charge lists (long_run in gate_spec.json), from what tests/v79/orion_v79_held.sh leaves behind.

    long_runs.py OUT RELEASE CARD        writes RELEASE/long/CARD.json and RELEASE/census/long_CARD.json; exit code = number of runs that aren't clean

OUT has a folder for each run, BOX.LOOP.NUMBER, with prod.tpr, md.log and a stopN.log for each stop. Runs meant for V78's loop are only named in the receipt.
A run in several parts: copy md.log to beforeN.log ahead of each new start, which cuts off the closing lines of the part before. Without the copy a list that was full in that part is still found, by its
line in the log (full_lists).
If there aren't enough searches yet: start runs with new NUMBERs. A second start with an old one cuts the end off its log, and what it had done before no longer counts.
With GMX5X_SEARCH these runs renew their lists far more often than usual. That hides energy drift, so they are no drift tests.
Clean means: an end, no stop, no repeated steps, no warnings, and no new lists because one was full (new_plans), unless V79.1's lines GMX5X_NEW_PLAN show that beads or charges had crowded together. Those for a box that has changed its size (new_boxes) are harmless.

Environment: IMAGE_SHA256, GMX = stock's gmx, for the census."""
import json
import os
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import census  # noqa: E402
from cg_v79_release_qual_gate import counted_searches, explained  # noqa: E402
from plumed_kit import repeats, uncounted  # noqa: E402


def lines(files, word):
    return [q.strip() for f in files for q in re.findall(rf"^{word} .*$", f.read_text(errors="replace"), re.M)]


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    out, release, card = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
    runs, boxes, others, bad, total = {}, {}, [], 0, 0
    want = json.loads((pathlib.Path(__file__).resolve().parent / "gate_spec.json").read_text())["long_run"]
    for tpr in sorted(out.glob("*/prod.tpr")):
        d = tpr.parent
        if ".classic." in d.name:
            others.append(d.name)
            continue
        stops = sorted(d.glob("stop*.log"))
        logs = [f for f in (*stops, *sorted(d.glob("before*.log")), d / "md.log") if f.exists()]
        c = boxes[f"{d.name}/prod.tpr"] = census.census(tpr)
        end, complete = lines(logs, "GMX5X_PATH_END"), lines(logs, "GMX5X_NATIVE complete")
        if end and (notes := sum(uncounted(f.read_text(errors="replace")) for f in logs)):
            end[-1] += f" uncounted_repeats={notes}"                                          # as in plumed_kit.closing()
        full = sorted({q.split("; back to this step")[0] for q in lines(logs, "GMX5X_V79 step") if "; back to this step with new plans" in q})
        runs[d.name] = {"tpr_sha256": c["sha256"], "stops": len(stops), "path": lines(logs, "GMX5X_PATH"), "path_end": end, "complete": complete, "full_lists": full,
                        "new_plans": sorted({q[len("GMX5X_V79 "):] for q in lines(logs, "GMX5X_V79 GMX5X_NEW_PLAN")})}
        calm = explained(runs[d.name]) or (not full and all(" new_plans=0 " in q for q in end))
        fine = not stops and end and calm and all("flags=0x0 " in q and repeats(q) == 0 for q in end) and len(complete) == len(end) and all(q.endswith(" warnings=0") for q in complete)
        bad, total = bad + (not fine), total + counted_searches(runs[d.name], c, want)
        print(f"{d.name}: {c['charged']} charges, {c['charged_constraints']} constraints between two of them, {sum(int(n) for q in end for n in re.findall(r'searches=([0-9]+)', q))} searches, "
              f"{len(stops)} stops, {len(full)} full lists" + ("" if fine else f", NOT CLEAN: {' '.join([end[-1][:200], *(q.split()[-1] for q in complete[-1:])]) if end else 'no closing line'}"))
    for kind, name, content in (("long", card, {"image_sha256": os.environ["IMAGE_SHA256"], "cases": runs, "not_judged": others}), ("census", f"long_{card}", boxes)):
        (release / kind).mkdir(parents=True, exist_ok=True)
        (release / kind / f"{name}.json").write_text(json.dumps(content, indent=1) + "\n")
    print(f"{len(runs)} runs, {bad} not clean; {total} searches that count, the gate wants {want['searches']} from all cards together" + (f"; for V78's loop and not judged: {', '.join(others)}" if others else ""))
    return min(bad, 99) if runs else 1


if __name__ == "__main__":
    sys.exit(main())
