#!/usr/bin/env python3
"""Tests of the rule with which card runs of one candidate count for the next (gate_spec.json: carry): a sound case has to pass, and every planted error has to be found by the condition that is meant for it.

    selftest_carry.py           less than a minute, no run input and no GPU needed"""
import contextlib
import copy
import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import selftest_gate as base  # noqa: E402
from selftest_gate import ADA, AUTO, CARDS, END, IMAGE, SFF, SPEC, V78S, release  # noqa: E402

RULE = SPEC["carry"]
FIRST, LIB, LIB2, THIRD = RULE["from"], "4" * 64, "5" * 64, "7" * 64            # image of the candidate, its library, the new library (the new image is IMAGE), and somebody else's
RULE["kernels"] = 3
RARE, AGAIN = RULE["never_repeat"], RULE["again"]
BOXES = [*RARE, *(f"spot:s{i}" for i in range(RULE["spot"] - len(RARE)))]
ONLY = END.replace("loop=universal ", "").replace(" card_faults=0", "")          # V78's loop
FILE = "src/gromacs/gmx5x/v79/" + RULE["source"]["file"]
MODEL = {"v100": "Tesla V100-SXM2-32GB", "sff_ada": ADA}                       # LYRA's kit ran on the other Ada card, the old tests and the timing on SFF


def patch(lines, more=""):
    body = "".join(f"+    {q}\n" for q in lines)
    return (f"diff -ruN stock/{FILE} patched/{FILE}\n--- a/{FILE}\n+++ b/{FILE}\n@@ -0,0 +1,{len(lines) + 1} @@\n+first line\n{body}"
            f"diff -ruN stock/src/other.cpp patched/src/other.cpp\n--- a/src/other.cpp\n+++ b/src/other.cpp\n@@ -1,1 +1,2 @@\n one\n+two\n{more}").encode()


RULE["source"]["patch_sha256"] = hashlib.sha256(patch(RULE["source"]["new"])).hexdigest()


def swap(tree, one, two):
    return json.loads(json.dumps(tree).replace(one, two))


def ran(value=2e-6, **more):
    return {"path_end": END, "verdict": "PASS", "checks": {"forces": {"relF": {"value": value, "limit": 1e-5}}}, **more}


def halt(value=0.0):
    return {"verdict": "PASS", "checks": {"stops because a number isn't finite": {"wrong": {"value": value, "limit": 0.0}}}}


def sound():
    """The candidate with all receipts, and the new image with nothing but the evidence and what had to run again. In the candidate these have a trace in the log: case b1 of the judge, which failed; the runs of part g that
    RC1 got wrong, one of them because it stopped in a wrong way; and one that stopped as it has to."""
    old = swap({n: r for n, r in release().items() if f".{AGAIN['part']}.lyra" not in n}, IMAGE, FIRST)
    for c in CARDS:
        for row in old[f"speed/{c}.json"]["rows"]:       # in the same loop as before, and as fast
            for v in row["variants"].values():
                v.update(us_per_step_med=20.4, us_per_step_legs=[20.4])
            row["variants"]["v79"]["leg_metas"][0].update(path_end=ONLY, route_line=V78S)
        old[f"judge/{c}.boxes.json"]["cases"] = {n: {"bits": hashlib.sha256(f"{c}{n}".encode()).hexdigest(), "path_end": ONLY, "checks": {"relF": {"value": 2e-6, "limit": 1e-5}, "box": {"value": 1e-7, "limit": 1e-6}}} for n in BOXES}
    for c in RULE["own_loop"]["cards"]:
        old[f"judge/{c}.{RULE['own_loop']['part']}.lyra.json"] = {"image_sha256": FIRST, "card": f"{MODEL[c]}, 580.1", "cases": {f"h{i}-later": ran() for i in range(3)}}
    for c in AGAIN["cards"]:
        old[f"judge/{c}.g.lyra.json"] = {"image_sha256": FIRST, "card": f"{MODEL[c]}, 580.1", "cases": {"g1-energies": ran(), "cv_56-quiet": ran(), "cv_56-silent": ran(1.0), "stops cv_72-silent": halt(1.0)}, "stopped": {"tug-later": halt()}}
    old["release.json"]["ran_on"].pop("judge/sff_ada.g.lyra", None)
    bad = old["judge/v100.lyra.json"]["cases"]["b1"]
    bad["path_end"] = END.replace("card_faults=0", "card_faults=1")
    names = [n[:-5] for n in old if n.split("/")[0] in RULE["kinds"]]
    noted = {"judge/v100.lyra": {"b1": 1}, **{f"judge/{c}.g.lyra": {"cv_56-silent": 2, "cv_72-silent": 1, "tug-later": 1} for c in AGAIN["cards"]}}
    new = {"release.json": {**old["release.json"], "image_sha256": IMAGE, "libgromacs_sha256": LIB2, "carries": {"image_sha256": FIRST}, "ran_on": {}},
           "compiler/report.json": old["compiler/report.json"],
           "judge/v100.lyra.json": {"image_sha256": IMAGE, "cases": {"b1": {**bad, "path_end": END}}},
           "carry/kernels.json": {side: {"libgromacs_sha256": lib, "kernels": {a: [[f"{a}{i}", 100 + i, f"kernel{i}"] for i in range(3)] for a in SPEC["compiler"]["arches"]}} for side, lib in (("from", LIB), ("to", LIB2))},
           "notes/all.json": {"traces": RULE["traces"], "receipts": dict.fromkeys(names), "raw": [{"from": "raw", "files": 40, "scanned": 40}], "logs": 9000, "starts": 9000, "noted": noted, "unnamed": []}}
    for c in CARDS:
        new[f"proof/{c}.spot.json"] = {"image_sha256": IMAGE, "card": MODEL.get(c, c), "card_before": MODEL.get(c, c), "cases": {n: {**copy.deepcopy(q), "bits": "e" * 64, "verdict": "PASS"} if n in RARE else {"bits": q["bits"]} for n, q in old[f"judge/{c}.boxes.json"]["cases"].items()}}
    for c in RULE["own_loop"]["cards"]:
        new[f"proof/{c}.{RULE['own_loop']['part']}.json"] = {"image_sha256": IMAGE, "before_image_sha256": FIRST, "card": MODEL[c], "card_before": MODEL[c], "cases": {f"h{i}-later": {"bits": f"{i}" * 64, "bits_before": f"{i}" * 64, "path_end": END} for i in range(3)}}
    for c in AGAIN["cards"]:
        new[f"judge/{c}.{AGAIN['part']}.lyra.json"] = {"image_sha256": IMAGE, "card": f"{MODEL[c]}, 580.1", "cases": {n: ran() for n in AGAIN["runs"]}}
        new[f"judge/{c}.g.lyra.json"] = {"image_sha256": IMAGE, "card": f"{MODEL[c]}, 580.1", "cases": {"cv_56-quiet": ran(), "cv_56-silent": ran()}, "stopped": {"cv_72-silent": halt(), "tug-later": halt()}}
    text = {k: "x" for k in RULE["programs"]}
    state = {"old": old, "new": new, "patch": [patch(RULE["source"]["old"]), patch(RULE["source"]["new"])],
             "manifest": [{**text, **{k: f"{k}{i}" for k in RULE["may_differ"]}, "GMX_BIN_SHA256": "3" * 64, "LIBGROMACS_SHA256": lib} for i, lib in enumerate((LIB, LIB2))]}
    return state


def run(s, carried=True, seal=True, touch=None):
    """Writes the three folders, calculates all checksums anew, and starts the gate."""
    s = copy.deepcopy(s)
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        for side, p, m in zip(("old", "new"), s["patch"], s["manifest"]):
            s[side]["release.json"]["patch_sha256"] = m.setdefault("PATCH_SHA256!", hashlib.sha256(p).hexdigest())
            m["PATCH_SHA256"] = m.pop("PATCH_SHA256!")
            s[side]["compiler/report.json"] = {**s[side]["compiler/report.json"], "patch_sha256": hashlib.sha256(p).hexdigest()}
        base.write(d / "first", s["old"], patch=s["patch"][0])
        if touch:                                          # after the list of the candidate's receipts was made
            touch(d / "first")
        carries = s["new"]["release.json"].get("carries")
        if carries and seal:
            carries.setdefault("receipts_sha256", hashlib.sha256((d / "first/SHA256SUMS.txt").read_bytes()).hexdigest())
        for r in (q for n, q in s["new"].items() if n.startswith("notes/")):
            r["receipts"] = {n: h or (hashlib.sha256((d / f"first/{n}.json").read_bytes()).hexdigest() if (d / f"first/{n}.json").is_file() else None) for n, h in r["receipts"].items()}
        base.write(d / "new", s["new"], patch=s["patch"][1])
        for side, m in zip(("first", "new"), s["manifest"]):
            (d / side / "BUILD_MANIFEST.txt").write_text("".join(f"{k}={v}\n" for k, v in m.items()))
        previous = base.last_release()
        base.write(d / "last", {**{n: r for n, r in previous.items() if ".boxes." not in n}, **s.get("last", {})})
        (d / "spec.json").write_text(json.dumps(SPEC))
        args, out = [str(d / "new"), "--previous", str(d / "last"), "--spec", str(d / "spec.json"), "--all"] + (["--carried", str(d / "first")] if carried else []), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = base.program.main(args)
        return code, out.getvalue()


def main():
    bad = done = 0

    def test(name, ok, text=""):
        nonlocal bad, done
        bad, done = bad + (not ok), done + 1
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else "\n" + "\n".join(q[:300] for q in text.splitlines() if not q.startswith("CARRIED    "))[-2500:]))

    good = sound()
    code, text = run(good)
    test("a sound case passes", code == 0 and "RELEASE_QUAL_GATE_PASS" in text, text)
    named = [q for q in text.splitlines() if q.startswith("CARRIED")]
    test("every receipt of the candidate is named, with both checksums", len(named) == 1 + sum(n.split("/")[0] in RULE["kinds"] for n in good["old"]) and all(q[:12] in named[0] for q in (FIRST, IMAGE, LIB, LIB2)), text)
    test("the case that ran again is named", any("judge/v100.lyra, again with this image: b1" in q for q in named), text)
    code, text = run(good, carried=False)
    test("without --carried nothing is carried over", code == 1 and "carry: both folders" in text and "drift/v100: receipt" in text, text)

    def planted(name, want, change, only=True, but=None, **how):
        """only: nothing else may fail, except for what 'but' says."""
        s = copy.deepcopy(good)
        change(s)
        code, text = run(s, **how)
        fails = [q for q in text.splitlines() if q.startswith("FAIL ") and not (but and q.startswith(f"FAIL   {but}"))]
        test(name, code == 1 and any(q.startswith(f"FAIL   {want}") for q in fails) and (not only or len(fails) == 1), text)

    def new(path, value):
        def change(s):
            tree = s["new"]
            for k in path[:-1]:
                tree = tree[k]
            if value is None:
                del tree[path[-1]]
            else:
                tree[path[-1]] = value(tree[path[-1]]) if callable(value) else value
        return change

    def old(path, value):
        return lambda s: new(path, value)({"new": s["old"]})

    # the frame
    planted("release.json doesn't say it", "carry: both folders", new(["release.json", "carries"], None), only=False)
    planted("another candidate than the one of the rule", "carry: allowed for this image", lambda s: s.update(old=swap(s["old"], FIRST, THIRD)), only=False)
    planted("release.json names another candidate", "carry: allowed for this image", new(["release.json", "carries", "image_sha256"], THIRD))
    planted("the candidate has other receipts than on the day of the list", "carry: receipts as they were", new(["release.json", "carries", "receipts_sha256"], "0" * 64))
    planted("nobody has said which receipts the candidate had", "carry: receipts as they were", lambda s: None, seal=False)

    def later(d):
        f = d / "judge/a100.lyra.json"
        f.write_text(f.read_text().replace("2e-06", "1e-06"))
    planted("a receipt of the candidate was changed later", "carry: every receipt of the candidate", lambda s: None, only=False, touch=later)
    planted("a receipt of the candidate has gone", "carry: every receipt of the candidate", lambda s: None, only=False, touch=lambda d: (d / "judge/a100.lyra.json").unlink())
    planted("a receipt of the candidate that nobody listed", "carry: every receipt of the candidate", lambda s: None, only=False, touch=lambda d: (d / "judge/a100.new.json").write_text('{"cases": {}}'))

    # 1: the same kernels
    for a in SPEC["compiler"]["arches"]:
        planted(f"1: one kernel is different on {a}", f"carry: kernels {a}", new(["carry/kernels.json", "to", "kernels", a, 1, 0], "other"))
    planted("1: a kernel with another number of instructions", "carry: kernels sm_70", new(["carry/kernels.json", "to", "kernels", "sm_70", 1, 1], 7))
    planted("1: a kernel is missing", "carry: kernels sm_90", new(["carry/kernels.json", "to", "kernels", "sm_90", 1], None))
    planted("1: a kernel more", "carry: kernels sm_90", new(["carry/kernels.json", "to", "kernels", "sm_90"], lambda q: [*q, ["x", 1, "y"]]))

    def both(change):
        return lambda s: [new(["carry/kernels.json", side, "kernels", "sm_80"], change)(s) for side in ("from", "to")]
    planted("1: an architecture nobody looked at", "carry: kernels sm_80", both(None))
    planted("1: both lists are cut off in the same place", "carry: kernels sm_80", both(lambda q: q[:2]))
    planted("1: kernels of another library", "carry: kernels to: library", new(["carry/kernels.json", "to", "libgromacs_sha256"], "9" * 64))
    planted("1: kernels of another library before", "carry: kernels from: library", new(["carry/kernels.json", "from", "libgromacs_sha256"], "9" * 64))
    planted("1: no list of kernels", "carry: kernels", new(["carry/kernels.json"], None), only=False)

    # 2: the same rest
    def source(*q):
        return lambda s: s["patch"].__setitem__(1, patch(*q))
    lines = RULE["source"]["new"]
    planted("2: another source file differs, too", "carry: source files", source(lines, "+three\n"), only=False)
    planted("2: a new source file", "carry: source files", source(lines, "diff -ruN stock/src/new.cu patched/src/new.cu\n--- a/src/new.cu\n+++ b/src/new.cu\n@@ -0,0 +1 @@\n+one\n"), only=False)
    planted("2: a line more in the right file", "carry: source lines", source([*lines, "forces *= 2;"]), but="carry: source: the patch of the rule")
    planted("2: one of the lines reads differently", "carry: source lines", source([*lines[:-1], lines[-1].replace("= false;", "= true;")]), but="carry: source: the patch of the rule")
    planted("2: a line that was there has gone", "carry: source lines", lambda s: s["patch"].__setitem__(1, patch(lines).replace(b"+first line\n", b"")), but="carry: source: the patch of the rule")
    planted("2: the candidate's patch isn't the one of its release.json", "carry: patch of the candidate", lambda s: None, touch=lambda d: (d / "engine.patch").write_bytes((d / "engine.patch").read_bytes().replace(b"@@ -1,1 +1,2 @@", b"@@ -1 +1,2 @@")))
    planted("2: the right lines in another place", "carry: source: the patch of the rule", lambda s: s["patch"].__setitem__(1, patch(lines).replace(b"+first line\n", b"").replace(b"diff -ruN stock/src/other", b"+first line\ndiff -ruN stock/src/other")), only=False)
    planted("2: ORION's first patch, which mended only one of the three errors", "carry: source lines", source(["else if (!launchEpoch(step_, n)) return tried_ = step_ + n, false;"]), but="carry: source: the patch of the rule")
    planted("2: nothing was changed at all", "carry: source files", source(RULE["source"]["old"]), only=False)
    for k in ("GMX_BIN_SHA256", "AA_V3_BIN_SHA256", "PLUMED_KERNEL_SHA256", "LIBTORCH_VERSION", "LAUNCHER_SHA256", "CUDA_TOOLKIT"):
        planted(f"2: another {k}", "carry: other programs", lambda s: s["manifest"][1].__setitem__(k, "y"), only=k != "GMX_BIN_SHA256")
    planted("2: a program that the manifest doesn't name", "carry: other programs: different: none; not named: AA_V3_BIN_SHA256", lambda s: [m.pop("AA_V3_BIN_SHA256") for m in s["manifest"]])
    planted("2: something new in the manifest", "carry: other programs", lambda s: s["manifest"][1].__setitem__("EXTRA", "1"))
    planted("2: the manifest is of another build", f"carry: manifest of {IMAGE[:12]}", lambda s: s["manifest"][1].__setitem__("LIBGROMACS_SHA256", "8" * 64))

    # 3: runs with the note
    planted("3: a run with the note didn't run again", "carry: judge/v100.lyra/b1: ran again", new(["judge/v100.lyra.json"], None), only=False)
    planted("3: another case ran again instead", "carry: judge/v100.lyra/b1: ran again", new(["judge/v100.lyra.json", "cases"], lambda q: {"b0": q["b1"]}), only=False)
    planted("3: it ran again with the old image", "carry: judge/v100.lyra: image of the runs made again", new(["judge/v100.lyra.json", "image_sha256"], FIRST))
    planted("3: it ran again with a third image", "carry: judge/v100.lyra: image of the runs made again", new(["judge/v100.lyra.json", "image_sha256"], THIRD), only=False)
    planted("3: it fails again", "judge/v100.lyra/b1/checks/forces/relF", new(["judge/v100.lyra.json", "cases", "b1", "checks", "forces", "relF", "value"], 2e-5))
    planted("3: again the message about the card", "judge/v100.lyra/b1: path", new(["judge/v100.lyra.json", "cases", "b1", "path_end"], END.replace("card_faults=0", "card_faults=1")))
    planted("3: nobody has looked for the note", "carry: judge/v100.lyra: logs", new(["notes/all.json"], None), only=False)
    planted("3: one receipt was forgotten", "carry: long/a100: logs", new(["notes/all.json", "receipts", "long/a100"], None))
    planted("3: drift in V79's own loop was forgotten", "carry: drift/v100: logs", new(["notes/all.json", "receipts", "drift/v100"], None))
    planted("3: not all files were read", "carry: notes/all: all logs", new(["notes/all.json", "raw", 0, "scanned"], 39))
    planted("3: no files at all", "carry: notes/all: all logs", new(["notes/all.json", "raw"], []))
    planted("3: somebody looked for another line", "carry: notes/all: all logs", new(["notes/all.json", "traces"], [["the same steps"]]))
    planted("3: somebody looked for the first trace only", "carry: notes/all: all logs", new(["notes/all.json", "traces"], RULE["traces"][:1]))
    planted("3: a log with the note belongs to no case", "carry: notes/all: all logs", new(["notes/all.json", "unnamed"], ["x/run.log"]))
    planted("3: a case with the note that nobody knows", "carry: judge/v100.lyra/b7: known", lambda s: s["new"]["notes/all.json"]["noted"]["judge/v100.lyra"].update(b7=1))
    planted("3: the note in a receipt that isn't in the list", "carry: notes/all: all logs", lambda s: s["new"]["notes/all.json"]["noted"].update({"judge/v9": {"b1": 1}}))
    planted("3: logs of another receipt", "carry: notes/all: judge/v100.lyra", new(["notes/all.json", "receipts", "judge/v100.lyra"], "0" * 64))
    planted("3: fewer starts in the logs than runs in the receipts", "carry: notes/all: as many runs as in the receipts", new(["notes/all.json", "starts"], 60))
    planted("3: two lists about the same receipt", "carry: notes/", lambda s: s["new"].update({"notes/two.json": {**s["new"]["notes/all.json"], "receipts": {"judge/v100.lyra": None}, "noted": {}}}), only=False)
    planted("3: a run that stopped as it has to didn't run again", "carry: judge/v100.g.lyra/tug-later: ran again", new(["judge/v100.g.lyra.json", "stopped", "tug-later"], None))
    planted("3: it stopped again, for another reason", "judge/v100.g.lyra/tug-later/checks/stops because", new(["judge/v100.g.lyra.json", "stopped", "tug-later"], halt(1.0)))
    planted("3: it stops in a wrong way now", "judge/v100.g.lyra/stops tug-later", lambda s: s["new"]["judge/v100.g.lyra.json"]["cases"].update({"stops tug-later": {**s["new"]["judge/v100.g.lyra.json"]["stopped"].pop("tug-later"), "checks": halt(1.0)["checks"]}}), only=False)

    def without_logs(kind, *lost):
        def change(s):
            s["new"]["notes/all.json"]["receipts"].pop(kind)
            s["new"][f"{kind}.json"] = swap(s["old"][f"{kind}.json"], FIRST, IMAGE)
            [s["new"][f"{kind}.json"]["cases"].pop(q) for q in lost]
        return change
    s = copy.deepcopy(good)
    without_logs("taken/v100")(s)
    code, text = run(s)
    test("3: a receipt without logs, and all of it ran again", code == 0 and "CARRIED    taken/v100, without logs, so all of it ran again and both results count" in text, text)
    first = next(iter(good["old"]["taken/v100.json"]["cases"]))
    planted("3: a receipt without logs, and one case didn't run again", "carry: taken/v100: logs", without_logs("taken/v100", first))
    planted("3: a receipt without logs, and what ran again fails", f"taken/v100/{first} (again)", lambda s: (without_logs("taken/v100")(s), s["new"]["taken/v100.json"]["cases"][first]["facts"].update(all_steps=False)), only=False)
    planted("3: a receipt without logs that failed, and was right when it ran again", f"taken/v100/{first}", lambda s: (s["old"]["taken/v100.json"]["cases"][first]["facts"].update(all_steps=False), without_logs("taken/v100")(s), s["new"]["taken/v100.json"]["cases"][first]["facts"].update(all_steps=True)), only=False)
    top = {"image_sha256": FIRST, "x1": ran(1.0), "x2": ran()}                          # a receipt whose cases aren't in a table of their own
    def bare(s):
        s["old"]["judge/v100.bare.json"], s["new"]["judge/v100.bare.json"] = copy.deepcopy(top), {"image_sha256": IMAGE, "x1": ran()}
        s["new"]["notes/all.json"]["receipts"]["judge/v100.bare"], s["new"]["notes/all.json"]["noted"]["judge/v100.bare"] = None, {"x1": 1}
    s = copy.deepcopy(good)
    bare(s)
    code, text = run(s)
    test("3: a case is replaced in a receipt without a table, too", code == 0 and "judge/v100.bare, again with this image: x1" in text, text)

    end_of = {"before": "GMX5X_V79 STOP step=300 failure_flags=0x4", "again": "GMX5X_V79 STOP step=300 failure_flags=0x4", "image_sha256": IMAGE}

    def stopped(log="pull/later/run.log", **q):
        return lambda s: s["new"]["notes/all.json"].update(stops={log: {**end_of, **q}})
    s = copy.deepcopy(good)
    stopped()(s)
    code, text = run(s)
    test("3: a run that has to stop does it again in the same way", code == 0, text)
    s = copy.deepcopy(good)
    stopped(again="GMX5X_V79 STOP step=1850 failure_flags=0x4")(s)
    code, text = run(s)
    test("3: it stops for the same reason in another step, and the verdict names both", code == 0 and "pull/later/run.log: flags 0x4 in step 300, again in step 1850" in text, text)
    planted("3: it could start before, and now it can't", "carry: notes/all: stop of pull/later/run.log", stopped(again="GMX5X_V79 STOP step=0 failure_flags=0x4"))
    planted("3: it couldn't start before, and now it stops later", "carry: notes/all: stop of pull/later/run.log", stopped(before="GMX5X_V79 STOP step=0 failure_flags=0x4", again="GMX5X_V79 STOP step=50 failure_flags=0x4"))
    planted("3: another step and another reason", "carry: notes/all: stop of pull/later/run.log", stopped(again="GMX5X_V79 STOP step=1850 failure_flags=0x5"))
    planted("3: it stops for another reason", "carry: notes/all: stop of pull/later/run.log", stopped(again="GMX5X_V79 STOP step=300 failure_flags=0x8"))
    planted("3: it doesn't stop any more", "carry: notes/all: stop of pull/later/run.log", stopped(again=None))
    planted("3: neither of the two stopped", "carry: notes/all: stop of pull/later/run.log", stopped(before=None, again=None))
    planted("3: a stop without a flag", "carry: notes/all: stop of pull/later/run.log", stopped(before="GMX5X_V79 STOP step=300 failure_flags=0x0", again="GMX5X_V79 STOP step=300 failure_flags=0x0"))
    planted("3: it stopped again with the old image", "carry: notes/all: stop of pull/later/run.log", stopped(image_sha256=FIRST))
    planted("3: a case of the receipts passed off as a stop", "carry: notes/all: stop of b1/run.log", stopped("b1/run.log"))

    planted("3: the same, with the name of its kit before it", "carry: notes/all: stop of part_a/kit/runs/s1/md.log", stopped("part_a/kit/runs/s1/md.log"))

    # 4: a FAIL counts like a PASS
    fail = old(["judge/a100.lyra.json", "cases", "b1", "checks", "forces", "relF", "value"], 2e-5)
    planted("4: a case of the candidate failed", "judge/a100.lyra/b1/checks/forces/relF", fail)

    def hidden(s):
        fail(s)
        s["new"]["judge/a100.lyra.json"] = {"image_sha256": IMAGE, "cases": {"b1": copy.deepcopy(s["new"]["judge/v100.lyra.json"]["cases"]["b1"])}}
    planted("4: it failed, had no note, and was right when it ran again", "judge/a100.lyra/b1/checks/forces/relF", hidden)

    def worse(s):
        hidden(s)
        s["old"]["judge/a100.lyra.json"]["cases"]["b1"]["checks"]["forces"]["relF"]["value"] = 2e-6
        s["new"]["judge/a100.lyra.json"]["cases"]["b1"]["checks"]["forces"]["relF"]["value"] = 2e-5
    planted("4: it was right, ran again without need, and failed", "judge/a100.lyra/b1 (again)/checks/forces/relF", worse)
    planted("4: a second receipt of the new image fails", "judge/a100.more/b1/checks/forces/relF", lambda s: (worse(s), s["new"].update({"judge/a100.more.json": s["new"].pop("judge/a100.lyra.json")})))
    planted("4: a long run stopped", "long/a100/b: stops", old(["long/a100.json", "cases", "b", "stops"], 1))
    planted("4: a card is too slow with the candidate", "speed/a100", lambda s: [q["variants"]["v79"].update(us_per_step_med=22.0) for q in s["old"]["speed/a100.json"]["rows"]], only=False)

    def timed(name):
        def change(s):
            s["new"][name] = swap(s["old"]["speed/a100.json"], FIRST, IMAGE)
        return change
    planted("4: a card was timed a second time", "carry: speed: timed once", timed("speed/a100.json"), only=False)
    planted("4: a card was timed a second time, under another name", "carry: speed: timed once", timed("speed/a100.repeats.json"), only=False)
    planted("4: a timing in V79's own loop without its logs", "carry: speed/a100: logs", lambda s: (s["old"]["speed/a100.json"]["rows"][0]["variants"]["v79"]["leg_metas"][0].update(path_end=END, route_line=AUTO), s["new"]["notes/all.json"]["receipts"].pop("speed/a100")))
    planted("4: a receipt of the candidate names a third image", "judge/a100.lyra: image", old(["judge/a100.lyra.json", "image_sha256"], THIRD))
    s = copy.deepcopy(good)
    s["new"]["notes/all.json"]["receipts"] = {k: v for k, v in s["new"]["notes/all.json"]["receipts"].items() if k.split("/")[0] not in ("speed", "crowd", "refusals")}
    code, text = run(s)
    test("runs in V78's loop and refused inputs need no search for the note", code == 0, text)

    def old_tests(s, bits=None):
        """The old tests ran completely once more, with receipts that only have the bits, as LYRA's judge writes them for a box that is as before."""
        for c in CARDS:
            n = f"judge/{c}.boxes.json"
            s.setdefault("last", {})[n] = swap(s["old"][n], FIRST, THIRD)
            s["new"][n] = {"image_sha256": IMAGE, "cases": {q: {"bits": r["bits"]} for q, r in s["old"][n]["cases"].items()}}
        if bits:
            s["new"]["judge/h100.boxes.json"]["cases"]["spot:s3"]["bits"] = bits
    s = copy.deepcopy(good)
    old_tests(s)
    code, text = run(s)
    test("the old tests ran again completely, with the last release's bits", code == 0, text)
    planted("4: an old test ran again, with other bits", "judge/h100.boxes/spot:s3 (again): bits of the last release", lambda s: old_tests(s, "f" * 64), only=False)

    # 5: the same bits
    for c in CARDS:
        planted(f"5: one box with other bits on {c}", f"carry: proof/{c}.spot: same bits: {RULE['spot'] - len(RARE) - 1} of", new([f"proof/{c}.spot.json", "cases", "spot:s3", "bits"], "f" * 64))
    planted("5: a card without the boxes", "carry: proof/h100.spot", new(["proof/h100.spot.json"], None), only=False)
    planted("5: a box is missing", "carry: proof/h100.spot: same bits", new(["proof/h100.spot.json", "cases", "spot:s3"], None))
    planted("5: a box is missing in both", "carry: proof/h100.spot: same bits", lambda s: (s["new"]["proof/h100.spot.json"]["cases"].pop("spot:s3"), s["old"]["judge/h100.boxes.json"]["cases"].pop("spot:s3")))
    planted("5: a box without bits in both", "carry: proof/h100.spot: same bits", lambda s: (s["new"]["proof/h100.spot.json"]["cases"]["spot:s3"].update(bits=None), s["old"]["judge/h100.boxes.json"]["cases"]["spot:s3"].update(bits=None)))
    for n in RARE:
        where = f"carry: proof/h100.spot/{n}"
        planted(f"5: {n} is wrong with this image", f"{where}/checks/relF", new(["proof/h100.spot.json", "cases", n, "checks", "relF", "value"], 2e-5))
        planted(f"5: {n}, with a wider limit", f"{where}/checks/relF: limit", new(["proof/h100.spot.json", "cases", n, "checks", "relF", "limit"], 1e-4))
        planted(f"5: {n} is missing", "carry: proof/h100.spot", new(["proof/h100.spot.json", "cases", n], None), only=False)
        planted(f"5: {n}, only its bits", f"{where}: judged in full", new(["proof/h100.spot.json", "cases", n], {"bits": "e" * 64, "path_end": ONLY}))
        planted(f"5: {n}, one check less than before", f"{where}: judged in full", new(["proof/h100.spot.json", "cases", n, "checks", "box"], None))
        planted(f"5: {n}, one check without a number", f"{where}: judged in full", new(["proof/h100.spot.json", "cases", n, "checks", "box", "value"], None), only=False)
        planted(f"5: {n} without a verdict", f"{where}: judged in full", new(["proof/h100.spot.json", "cases", n, "verdict"], None))
        planted(f"5: {n} with a flag", f"{where}: path", new(["proof/h100.spot.json", "cases", n, "path_end"], ONLY.replace("flags=0x0", "flags=0x80000")))
    planted("5: a third box has other bits, and is right", "carry: proof/h100.spot: same bits", new(["proof/h100.spot.json", "cases", "spot:s3"], {"bits": "f" * 64, **ran()}))
    planted("5: the boxes ran on another model of the card", "carry: proof/sff_ada.spot: card", new(["proof/sff_ada.spot.json", "card"], SFF))
    planted("5: nobody says on which card the boxes ran", "carry: proof/sff_ada.spot: card", lambda s: s["new"]["proof/sff_ada.spot.json"].update(card=None, card_before=None))
    planted("5: the boxes ran with the candidate again", "carry: proof/h100.spot: image", new(["proof/h100.spot.json", "image_sha256"], FIRST))
    part = RULE["own_loop"]["part"]
    for c in RULE["own_loop"]["cards"]:
        n = f"proof/{c}.{part}"
        planted(f"5: a run in V79's own loop with other bits on {c}", f"carry: {n}: same bits", new([f"{n}.json", "cases", "h1-later", "bits"], "f" * 64))
        planted(f"5: a run in V79's own loop is missing on {c}", f"carry: {n}: same bits", new([f"{n}.json", "cases", "h1-later"], None))
        planted(f"5: no proof for V79's own loop on {c}", f"carry: {n}", new([f"{n}.json"], None), only=False)
        planted(f"5: V79's own loop on another model of the card than before, {c}", f"carry: {n}: card", new([f"{n}.json", "card"], SFF))
        planted(f"5: both on another model than the receipt says, {c}", f"carry: {n}: card", lambda s: s["new"][f"{n}.json"].update(card=SFF, card_before=SFF))
        steep = lambda name=RULE["own_loop"]["outside"][0], n=n, **q: new([f"{n}.json", "cases", name], {"bits": "a" * 64, "bits_before": "b" * 64, "path_end": None, "path_end_before": None, **q})
        s = copy.deepcopy(good)
        steep()(s)
        code, text = run(s)
        test(f"5: a minimisation that GROMACS's own code runs has other bits, and the verdict names it, {c}", code == 0 and f"OUTSIDE    {n}: refused-steep" in text, text)
        planted(f"5: another run outside of V79's own loop with other bits, {c}", f"carry: {n}: same bits: 3 of 4", steep("refused-md"))
        planted(f"5: the minimisation ran in an engine's loop with this image, {c}", f"carry: {n}: same bits: 3 of 4", steep(path_end=END))
        planted(f"5: the minimisation ran in an engine's loop before, {c}", f"carry: {n}: same bits: 3 of 4", steep(path_end_before=END))
        planted(f"5: nobody looked how the minimisation ran before, {c}", f"carry: {n}: same bits: 3 of 4", steep(path_end_before=""))
        planted(f"5: the minimisation wrote nothing with this image, {c}", f"carry: {n}: same bits: 3 of 4", steep(bits=None))

        def in_receipt(s, n=n, c=c, steep=steep):
            steep()(s)
            s["old"][f"judge/{c}.{part}.lyra.json"]["cases"][RULE["own_loop"]["outside"][0]] = ran()
        planted(f"5: the minimisation is in the candidate's receipt, {c}", f"carry: {n}: same bits: 3 of 4", in_receipt)
    planted("5: neither image gave bits", f"carry: {n}: same bits", lambda s: s["new"][f"{n}.json"]["cases"]["h1-later"].update(bits=None, bits_before=None))
    planted("5: the proof ran in V78's loop", f"carry: {n}: same bits", new([f"{n}.json", "cases", "h1-later", "path_end"], ONLY))
    planted("5: the proof compares other images", f"carry: {n}: images", new([f"{n}.json", "before_image_sha256"], THIRD))

    # what the candidate got wrong has to be right with this image
    for c in AGAIN["cards"]:
        i, g, where = f"judge/{c}.{AGAIN['part']}.lyra.json", f"judge/{c}.g.lyra.json", f"carry: again on {c}"
        planted(f"again: part {AGAIN['part']} is missing on {c}", f"{where}: part {AGAIN['part']}", new([i], None), but="judge: part")
        planted(f"again: one run of part {AGAIN['part']} is missing on {c}", f"{where}: part {AGAIN['part']}", new([i, "cases", AGAIN["runs"][2]], None))
        planted(f"again: one run of part {AGAIN['part']} fails on {c}", f"{i[:-5]}/{AGAIN['runs'][2]}/checks/forces/relF", new([i, "cases", AGAIN["runs"][2], "checks", "forces", "relF", "value"], 1.0))
        planted(f"again: one run of part {AGAIN['part']} stopped on {c}", f"{where}: part {AGAIN['part']}", lambda s: s["new"][i].update(stopped={AGAIN["runs"][2]: (s["new"][i]["cases"].pop(AGAIN["runs"][2]), halt())[1]}))
        planted(f"again: an input that RC1 got wrong wasn't completely repeated on {c}", f"{where}: inputs", new([g, "cases", "cv_56-quiet"], None))
        planted(f"again: the same run, but only in another part of the kit, on {c}", f"{where}: inputs: not there with this image: {c}.g.lyra/cv_56-quiet", lambda s: s["new"][i]["cases"].update({"cv_56-quiet": s["new"][g]["cases"].pop("cv_56-quiet")}))
        planted(f"again: cv_56-silent fails on {c}", f"{g[:-5]}/cv_56-silent/checks/forces/relF", new([g, "cases", "cv_56-silent", "checks", "forces", "relF", "value"], 1.0))
        planted(f"again: cv_72-silent is missing on {c}", f"{where}: stops", new([g, "stopped", "cv_72-silent"], None), only=False)
        planted(f"again: cv_72-silent stops in the wrong way again on {c}", f"{where}: stops", lambda s: s["new"][g]["cases"].update({"stops cv_72-silent": (s["new"][g]["stopped"].pop("cv_72-silent"), halt(1.0))[1]}), only=False)
        planted(f"again: cv_72-silent goes through instead of stopping on {c}", f"{where}: stops", lambda s: s["new"][g]["cases"].update({"cv_72-silent": (s["new"][g]["stopped"].pop("cv_72-silent"), ran())[1]}))
    planted("again: part i with the old image", f"judge/v100.{AGAIN['part']}.lyra: image", new([f"judge/v100.{AGAIN['part']}.lyra.json", "image_sha256"], FIRST))
    code, text = run(good)
    test("the verdict names both models of the Ada card", f"CARD       {ADA}: " in text and f"CARD       {SFF}: " in text and f"judge/sff_ada.{AGAIN['part']}.lyra" in text, text)
    planted("the candidate doesn't say on which model a receipt ran", "speed/sff_ada: card", lambda s: s["old"]["release.json"]["ran_on"].pop("speed/sff_ada"))

    # 6, and no way around it
    s = copy.deepcopy(good)
    new(["carry/kernels.json", "to", "kernels", "sm_70", 1, 0], "other")(s)
    s["new"]["release.json"]["rulings"] = [{"check": "carry: kernels sm_70", "by": "NEON", "why": "harmless"}]
    code, text = run(s)
    test("6: none of the conditions can be ruled away", code == 1 and "FAIL   carry: kernels sm_70" in text and "RULED" not in text, text)

    # carry.py
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)

        def tool(*a, **env):
            p = subprocess.run([sys.executable, "-B", "-I", str(HERE / "carry.py"), *map(str, a)], capture_output=True, text=True, env={**os.environ, **env})
            return p.returncode, p.stdout + p.stderr

        def pack(name, files):
            f = d / name
            f.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(f, "w:gz") as tar:
                for n, text in files.items():
                    info = tarfile.TarInfo(n)
                    info.size = len(text)
                    tar.addfile(info, io.BytesIO(text))
            return f

        def listed(folder):
            (d / folder / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(d / folder)}\n" for f in sorted((d / folder).rglob("*")) if f.is_file() and f.name != "SHA256SUMS"))
        note, end = f"GMX5X_V79 step 7: a flag, {RULE['traces'][0][0]}\n".encode(), (END + "\n").encode()
        begin, kept, on_card = RULE["starts"].encode() + b"pairs=table32\n", b"GMX5X_V79 step 9: a new box, and the plans are right for it, too\n", b"GMX5X_V79 PLUMED leaves to the card: 2 centres\n"
        (d / "cand/judge").mkdir(parents=True)
        (d / "cand/judge/v100.a.lyra.json").write_text(json.dumps({"cases": {n: {"path_end": END, "checks": {}} for n in ("one-later", "one-silent", "two-later", "two", "stops six-silent")}, "stopped": {"five-later": {"checks": {}}}}))
        pack("raw/one.tar.gz", {"one/later/run.log": b"x\n" + begin + end, "one/silent/run.log": begin + b"x\n" * 3000000 + note + end, "one/silent/run.trr": note, "one/later/out.txt": begin + note})
        pack("raw/two.tar.gz", {"two/later/run.log": begin + begin, "two/later/run.part0002.log": begin + end})
        listed("raw")
        args = ["notes", "v100_a", d / "cand", d / "rel", d / "raw", "--", "judge/v100.a.lyra"]
        code, text = tool(*args)
        r = json.loads((d / "rel/notes/v100_a.json").read_text())
        test("carry.py notes: finds the one log and its case", code == 0 and r["noted"] == {"judge/v100.a.lyra": {"one-silent": 1}} and (r["logs"], r["starts"], r["unnamed"], r["raw"][0]["files"], r["raw"][0]["scanned"]) == (4, 5, [], 2, 2), text + str(r))
        subprocess.run(["zstd", "-q", "--rm", str(d / "raw/two.tar.gz"), "-o", str(d / "raw/two.gz.zst")], check=True)
        (d / "raw/two.gz.zst").unlink()
        code, text = tool(*args)
        test("carry.py notes: an archive of the list is missing", code != 0 and "listed, but missing: two.tar.gz" in text, text)
        pack("raw/two.tar.gz", {"three/again/run.log": note + end})
        code, text = tool(*args)
        test("carry.py notes: an archive has another checksum", code != 0 and "other checksum" in text, text)
        listed("raw")
        code, text = tool(*args)
        r = json.loads((d / "rel/notes/v100_a.json").read_text())
        test("carry.py notes: a log without a case is named", code == 1 and r["unnamed"] == ["three/again/run.log"], text)
        code, text = tool(*args, "three/again/run.log=judge/v100.a.lyra:two-later")
        r = json.loads((d / "rel/notes/v100_a.json").read_text())
        test("carry.py notes: unless somebody says which case it is", code == 0 and r["noted"]["judge/v100.a.lyra"] == {"one-silent": 1, "two-later": 1}, text)

        def noted_in(name, logs, packed=True, receipts=("judge/v100.a.lyra",)):
            """What carry.py says about these logs."""
            if packed:
                pack(f"{name}/x.tar.gz", logs)
            for n, q in {} if packed else logs.items():
                (d / name / n).parent.mkdir(parents=True, exist_ok=True)
                (d / name / n).write_bytes(q)
            code, text = tool(*args[:4], d / name, "--", *receipts)
            r = json.loads((d / "rel/notes/v100_a.json").read_text())
            return code, r["noted"].get("judge/v100.a.lyra", {}), r, text
        for name, log, want in (("PLUMED, and plans that were kept", begin + on_card + kept, True), ("the same in the other order, in pieces far apart", begin + kept + b"x\n" * 3000000 + on_card, True), ("kept plans without PLUMED", begin + kept, False),
                                ("PLUMED without kept plans", begin + on_card, False), ("PLUMED only in the head that GROMACS writes", b"PLUMED support: enabled\n" + begin + kept, False), ("the words in another line than one of the engine", begin + b"x " + note, False),
                                ("a last line without an end", begin + note[:-1], True)):
            code, noted, r, text = noted_in(f"t{len(name)}", {"one/later/run.log": log})
            test(f"carry.py notes: {name}", code == 0 and noted == ({"one-later": 1} if want else {}) and r["starts"] == 1, text)
        code, noted, r, text = noted_in("loose", {"one/silent/run.log": begin + note, "two/later/again/run.log": begin + note}, packed=False)
        test("carry.py notes: files that nobody has packed", code == 0 and noted == {"one-silent": 1, "two-later": 1}, text)
        pack("loose/one.tar.gz", {"./one/silent/run.log": begin + note, "one/later/run.log": begin})
        code, text = tool(*args[:4], d / "loose", *args[5:])
        r = json.loads((d / "rel/notes/v100_a.json").read_text())
        test("carry.py notes: a log that is there twice counts once", code == 0 and r["noted"]["judge/v100.a.lyra"] == {"one-silent": 1, "two-later": 1} and (r["logs"], r["starts"]) == (3, 3), text)
        code, noted, r, text = noted_in("ends", {"five/later/run.log": begin + note, "six/silent/run.log": begin + note})
        test("carry.py notes: runs that stopped, rightly and wrongly", code == 0 and noted == {"five-later": 1, "six-silent": 1}, text)
        with tarfile.open(d / "raw/three.tar", "w") as tar:
            for n in ("two.log",):
                info = tarfile.TarInfo(f"./two/{n}")
                info.size = len(note)
                tar.addfile(info, io.BytesIO(note))
        subprocess.run(["zstd", "-q", "--rm", str(d / "raw/three.tar")], check=True)
        code, text = tool(*args[:4], d / "raw/three.tar.zst", *args[5:])
        test("carry.py notes: also in .tar.zst, and for a case without a second part", code == 0 and json.loads((d / "rel/notes/v100_a.json").read_text())["noted"] == {"judge/v100.a.lyra": {"two": 1}}, text)
        pack("nest/inner.tar.gz", {"one/silent/run.log": begin + note, "one/later/run.log": begin, "one/later/out.txt": note})
        with tarfile.open(d / "outer.tar", "w") as tar:                       # as refused24.tar.zst: one archive for each input
            tar.add(d / "nest/inner.tar.gz", "refused24/one.tar.gz")
        subprocess.run(["zstd", "-q", "--rm", str(d / "outer.tar")], check=True)
        code, text = tool(*args[:4], d / "outer.tar.zst", *args[5:])
        r = json.loads((d / "rel/notes/v100_a.json").read_text())
        test("carry.py notes: an archive inside an archive", code == 0 and r["noted"] == {"judge/v100.a.lyra": {"one-silent": 1}} and (r["logs"], r["starts"]) == (2, 2), text)
        subprocess.run(["zstd", "-q", str(d / "nest/inner.tar.gz"), "-o", str(d / "nest/inner.tar.zst")], check=True)
        with tarfile.open(d / "outer.tar", "w") as tar:
            tar.add(d / "nest/inner.tar.zst", "refused24/one.tar.zst")
        code, text = tool(*args[:4], d / "outer.tar", *args[5:])
        test("carry.py notes: an inner archive that it can't read isn't passed over", code != 0 and "unpack it first" in text, text)
        (d / "cand/judge/v100.W2B.json").write_text(json.dumps({"body": {"items": [{"id": "W2B:stop27", "checks": {}}, {"id": "W2B:stop2", "checks": {}}]}}))
        pack("raw4/part_a.tar.gz", {"part_a/kit_w2/runs/stop27/md.log": note})
        code, text = tool(*args[:4], d / "raw4", "--", "judge/v100.W2B", "judge/v100.a.lyra")
        test("carry.py notes: a case with the name of its kit before it", code == 0 and json.loads((d / "rel/notes/v100_a.json").read_text())["noted"] == {"judge/v100.W2B": {"W2B:stop27": 1}}, text)
        halted = b"GMX5X_V79 STOP step=300 failure_flags=0x4\n"
        pack("raw2/pull.tar.gz", {"pull/later/run.log": note + halted})
        pack("raw3/pull.tar.gz", {"pull/later/run.log": note + halted.replace(b"300", b"306")})
        more = [*args[:4], d / "raw2", *args[5:]]
        code, text = tool(*more, IMAGE_SHA256=IMAGE)
        test("carry.py notes: a stop in no receipt has to be explained", code == 1 and "no case for pull/later/run.log" in text, text)
        code, text = tool(*more, f"pull/later/run.log=stop:{d / 'raw3'}", IMAGE_SHA256=IMAGE)
        r = json.loads((d / "rel/notes/v100_a.json").read_text())
        test("carry.py notes: both lines of a stop", code == 0 and r["stops"] == {"pull/later/run.log": {**end_of, "again": "GMX5X_V79 STOP step=306 failure_flags=0x4"}} and not r["noted"], text)
        code, text = tool(*args, f"three/again/run.log=stop:{d / 'raw2'}", f"one/silent/run.log=stop:{d / 'raw2'}", IMAGE_SHA256=IMAGE)
        r = json.loads((d / "rel/notes/v100_a.json").read_text())
        test("carry.py notes: a case of the receipts can't be called a stop", list(r["stops"]) == ["three/again/run.log"] and code == 1 and r["unnamed"] == ["one/silent/run.log"], text + str(r))
        for side, h in (("from", "a"), ("to", "a"), ("other", "b")):
            (d / side).mkdir()
            (d / side / "libgromacs.sha256").write_text("4" * 64 + "  libgromacs.so\n")
            for a in SPEC["compiler"]["arches"]:
                (d / side / f"{a}.txt").write_text(f"{h if a == 'sm_90' else 'a'} 16 void kernel<int, 3>(Args)\nc 8 _Zother\n")
        test("carry.py kernels: the same", tool("kernels", d / "from", d / "to", d / "rel")[0] == 0 and json.loads((d / "rel/carry/kernels.json").read_text())["to"]["kernels"]["sm_70"][0] == ["a", 16, "void kernel<int, 3>(Args)"])
        code, text = tool("kernels", d / "from", d / "other", d / "rel")
        test("carry.py kernels: one is different", code == 1 and "sm_90: 2 kernels, 1 different" in text and "sm_70: 2 kernels, 0 different" in text, text)
        for side, x, card in (("h1", b"1", ADA), ("h2", b"1", ADA), ("h3", b"2", ADA), ("h4", b"1", SFF), ("h5", b"1", None)):
            (d / side).mkdir()
            if card:
                (d / side / "program.txt").write_text(f"program {'3' * 64}\ncard {card}, 580.159.04, compared with RC4\n")
            pack(f"{side}/run.tar.gz", {"run/later/run.log": side.encode() + b"\n" + end, "run/later/run.trr": x, "run/later/run.cpt": side.encode()})
        env = {"IMAGE_SHA256": IMAGE, "IMAGE_BEFORE": FIRST}
        code, text = tool("bits", "v100.h", d / "h1", d / "h2", d / "rel", **env)
        r = json.loads((d / "rel/proof/v100.h.json").read_text())
        test("carry.py bits: the same numbers, other logs", code == 0 and list(r["cases"]) == ["run-later"] and r["cases"]["run-later"]["path_end"] == END and (r["image_sha256"], r["before_image_sha256"], r["card"], r["card_before"]) == (IMAGE, FIRST, ADA, ADA), text)
        code, text = tool("bits", "v100.h", d / "h1", d / "h3", d / "rel", **env)
        test("carry.py bits: other numbers", code == 1 and "0 of 1 runs with the same bits, not run-later" in text, text)
        for side, x in (("s1", b"1"), ("s2", b"2")):
            pack(f"{side}/run.tar.gz", {"run/later/run.log": end, "run/later/run.trr": b"same", "refused/steep/run.log": side.encode(), "refused/steep/run.trr": x})
            (d / side / "program.txt").write_bytes((d / "h1/program.txt").read_bytes())
        code, text = tool("bits", "v100.h", d / "s1", d / "s2", d / "rel", **env)
        r = json.loads((d / "rel/proof/v100.h.json").read_text())["cases"]["refused-steep"]
        test("carry.py bits: a run of GROMACS's own code is named, not compared", code == 0 and "1 of 1 runs with the same bits; not compared, because GROMACS's own code ran them: refused-steep" in text and r["bits"] != r["bits_before"] and (r["path_end"], r["path_end_before"]) == (None, None), text)
        pack("s2/run.tar.gz", {"run/later/run.log": end, "run/later/run.trr": b"same", "refused/steep/run.log": end, "refused/steep/run.trr": b"2"})
        code, text = tool("bits", "v100.h", d / "s1", d / "s2", d / "rel", **env)
        test("carry.py bits: the same run, but in V79's own loop", code == 1 and "1 of 2 runs with the same bits, not refused-steep" in text, text)
        code, text = tool("bits", "v100.h", d / "h1", d / "h4", d / "rel", **env)
        test("carry.py bits: another model of the card", code == 1 and f"{ADA} before, {SFF} now" in text, text)
        code, text = tool("bits", "v100.h", d / "h1", d / "h5", d / "rel", **env)
        test("carry.py bits: nobody knows the card", code != 0 and "nobody knows the card" in text, text)
        (d / "h2/SHA256SUMS").write_text("0" * 64 + "  program.txt\n")
        code, text = tool("bits", "v100.h", d / "h1", d / "h2", d / "rel", **env)
        test("carry.py bits: program.txt was changed later", code != 0 and "other checksum" in text, text)
        (d / "boxes.json").write_text(json.dumps({"image_sha256": IMAGE, "cases": {**{n: {"bits": "a", "path_end": ONLY, "checks": {"relF": {"value": 0, "limit": 1}}} for n in BOXES}, "large:1": {"bits": "b"}}}))
        code, text = tool("spot", "sff_ada", d / "boxes.json", d / "h1", d / "h3", d / "rel")
        r = json.loads((d / "rel/proof/sff_ada.spot.json").read_text())
        test("carry.py spot", code == 0 and set(r["cases"]) == set(BOXES) and [n for n, c in r["cases"].items() if "checks" in c] == RARE and (r["image_sha256"], r["card"], r["card_before"]) == (IMAGE, ADA, ADA), text)
        test("carry.py spot: another model of the card", tool("spot", "sff_ada", d / "boxes.json", d / "h1", d / "h4", d / "rel")[0] == 1)
    print(f"{'FAIL' if bad else 'PASS'}: {bad} of {done} tests failed")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
