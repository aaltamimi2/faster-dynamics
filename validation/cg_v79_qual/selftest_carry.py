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
from selftest_gate import AUTO, CARDS, END, IMAGE, SPEC, V78S, release  # noqa: E402

RULE = SPEC["carry"]
FIRST, LIB, LIB2, THIRD = RULE["from"], "4" * 64, "5" * 64, "7" * 64            # image of the candidate, its library, the new library (the new image is IMAGE), and somebody else's
RULE["kernels"] = 3
ONLY = END.replace("loop=universal ", "").replace(" card_faults=0", "")          # V78's loop
FILE = "src/gromacs/gmx5x/v79/" + RULE["source"]["file"]


def patch(lines, more=""):
    body = "".join(f"+    {q}\n" for q in lines)
    return (f"diff -ruN stock/{FILE} patched/{FILE}\n--- a/{FILE}\n+++ b/{FILE}\n@@ -0,0 +1,{len(lines) + 1} @@\n+first line\n{body}"
            f"diff -ruN stock/src/other.cpp patched/src/other.cpp\n--- a/src/other.cpp\n+++ b/src/other.cpp\n@@ -1,1 +1,2 @@\n one\n+two\n{more}").encode()


def swap(tree, one, two):
    return json.loads(json.dumps(tree).replace(one, two))


def sound():
    """The candidate with all receipts, and the new image with nothing but the evidence and one case that ran again. Case b1 of the judge has the note in its log and failed; with the new image it is right."""
    old = swap(release(), IMAGE, FIRST)
    for c in CARDS:
        for row in old[f"speed/{c}.json"]["rows"]:       # in the same loop as before, and as fast
            for v in row["variants"].values():
                v.update(us_per_step_med=20.4, us_per_step_legs=[20.4])
            row["variants"]["v79"]["leg_metas"][0].update(path_end=ONLY, route_line=V78S)
        old[f"judge/{c}.boxes.json"]["cases"] = {f"spot:s{i}": {"bits": hashlib.sha256(f"{c}{i}".encode()).hexdigest(), "path_end": ONLY, "checks": {"relF": {"value": 2e-6, "limit": 1e-5}}} for i in range(RULE["spot"])}
    for c in RULE["own_loop"]["cards"]:
        old[f"judge/{c}.{RULE['own_loop']['part']}.lyra.json"] = {"image_sha256": FIRST, "cases": {f"h{i}-later": {"path_end": END, "checks": {"forces": {"relF": {"value": 2e-6, "limit": 1e-5}}}} for i in range(3)}}
    bad = old["judge/v100.lyra.json"]["cases"]["b1"]
    bad["path_end"] = END.replace("card_faults=0", "card_faults=1")
    names = [n[:-5] for n in old if n.split("/")[0] in RULE["kinds"]]
    new = {"release.json": {**old["release.json"], "image_sha256": IMAGE, "libgromacs_sha256": LIB2, "carries": {"image_sha256": FIRST}},
           "compiler/report.json": old["compiler/report.json"],
           "judge/v100.lyra.json": {"image_sha256": IMAGE, "cases": {"b1": {**bad, "path_end": END}}},
           "carry/kernels.json": {side: {"libgromacs_sha256": lib, "kernels": {a: [[f"{a}{i}", 100 + i, f"kernel{i}"] for i in range(3)] for a in SPEC["compiler"]["arches"]}} for side, lib in (("from", LIB), ("to", LIB2))},
           "notes/all.json": {"note": RULE["note"], "receipts": dict.fromkeys(names), "raw": [{"from": "raw", "files": 40, "scanned": 40}], "logs": 9000, "ends": 9000, "noted": {"judge/v100.lyra": {"b1": 1}}, "unnamed": []}}
    for c in CARDS:
        new[f"proof/{c}.spot.json"] = {"image_sha256": IMAGE, "cases": {n: {"bits": q["bits"]} for n, q in old[f"judge/{c}.boxes.json"]["cases"].items()}}
    for c in RULE["own_loop"]["cards"]:
        new[f"proof/{c}.{RULE['own_loop']['part']}.json"] = {"image_sha256": IMAGE, "before_image_sha256": FIRST, "cases": {f"h{i}-later": {"bits": f"{i}" * 64, "bits_before": f"{i}" * 64, "path_end": END} for i in range(3)}}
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
        base.write(d / "last", {n: r for n, r in previous.items() if ".boxes." not in n})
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

    def planted(name, want, change, only=True, **how):
        s = copy.deepcopy(good)
        change(s)
        code, text = run(s, **how)
        fails = [q for q in text.splitlines() if q.startswith("FAIL ")]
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
    planted("2: a line more in the right file", "carry: source lines", source([*lines, "forces *= 2;"]))
    planted("2: one of the lines reads differently", "carry: source lines", source([*lines[:-1], lines[-1].replace("= 0;", "= 1;")]))
    planted("2: a line that was there has gone", "carry: source lines", lambda s: s["patch"].__setitem__(1, patch(lines).replace(b"+first line\n", b"")))
    planted("2: the candidate's patch isn't the one of its release.json", "carry: patch of the candidate", lambda s: None, touch=lambda d: (d / "engine.patch").write_bytes((d / "engine.patch").read_bytes().replace(b"@@ -1,1 +1,2 @@", b"@@ -1 +1,2 @@")))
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
    planted("3: somebody looked for another line", "carry: notes/all: all logs", new(["notes/all.json", "note"], "the same steps"))
    planted("3: a log with the note belongs to no case", "carry: notes/all: all logs", new(["notes/all.json", "unnamed"], ["x/run.log"]))
    planted("3: a case with the note that nobody knows", "carry: judge/v100.lyra/b7: known", lambda s: s["new"]["notes/all.json"]["noted"]["judge/v100.lyra"].update(b7=1))
    planted("3: the note in a receipt that isn't in the list", "carry: notes/all: all logs", lambda s: s["new"]["notes/all.json"]["noted"].update({"judge/v9": {"b1": 1}}))
    planted("3: logs of another receipt", "carry: notes/all: judge/v100.lyra", new(["notes/all.json", "receipts", "judge/v100.lyra"], "0" * 64))
    planted("3: fewer logs than runs", "carry: notes/all: as many runs as in the receipts", new(["notes/all.json", "ends"], 60))
    planted("3: two lists about the same receipt", "carry: notes/", lambda s: s["new"].update({"notes/two.json": {**s["new"]["notes/all.json"], "receipts": {"judge/v100.lyra": None}, "noted": {}}}), only=False)

    halt = {"before": "GMX5X_V79 STOP step=300 failure_flags=0x4", "again": "GMX5X_V79 STOP step=300 failure_flags=0x4", "image_sha256": IMAGE}

    def stopped(log="pull/later/run.log", **q):
        return new(["notes/all.json", "stops"], {log: {**halt, **q}}) if "stops" in good["new"]["notes/all.json"] else lambda s: s["new"]["notes/all.json"].update(stops={log: {**halt, **q}})
    s = copy.deepcopy(good)
    stopped()(s)
    code, text = run(s)
    test("3: a run that has to stop does it again in the same way", code == 0, text)
    planted("3: it stops in another step", "carry: notes/all: stop of pull/later/run.log", stopped(again="GMX5X_V79 STOP step=306 failure_flags=0x4"))
    planted("3: it stops for another reason", "carry: notes/all: stop of pull/later/run.log", stopped(again="GMX5X_V79 STOP step=300 failure_flags=0x8"))
    planted("3: it doesn't stop any more", "carry: notes/all: stop of pull/later/run.log", stopped(again=None))
    planted("3: neither of the two stopped", "carry: notes/all: stop of pull/later/run.log", stopped(before=None, again=None))
    planted("3: a stop without a flag", "carry: notes/all: stop of pull/later/run.log", stopped(before="GMX5X_V79 STOP step=300 failure_flags=0x0", again="GMX5X_V79 STOP step=300 failure_flags=0x0"))
    planted("3: it stopped again with the old image", "carry: notes/all: stop of pull/later/run.log", stopped(image_sha256=FIRST))
    planted("3: a case of the receipts passed off as a stop", "carry: notes/all: stop of b1/run.log", stopped("b1/run.log"))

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

    # 5: the same bits
    for c in CARDS:
        planted(f"5: one box with other bits on {c}", f"carry: proof/{c}.spot: same bits: {RULE['spot'] - 1} of", new([f"proof/{c}.spot.json", "cases", "spot:s3", "bits"], "f" * 64))
    planted("5: a card without the boxes", "carry: proof/h100.spot", new(["proof/h100.spot.json"], None), only=False)
    planted("5: a box is missing", "carry: proof/h100.spot: same bits", new(["proof/h100.spot.json", "cases", "spot:s3"], None))
    planted("5: a box is missing in both", "carry: proof/h100.spot: same bits", lambda s: (s["new"]["proof/h100.spot.json"]["cases"].pop("spot:s3"), s["old"]["judge/h100.boxes.json"]["cases"].pop("spot:s3")))
    planted("5: a box without bits in both", "carry: proof/h100.spot: same bits", lambda s: (s["new"]["proof/h100.spot.json"]["cases"]["spot:s3"].update(bits=None), s["old"]["judge/h100.boxes.json"]["cases"]["spot:s3"].update(bits=None)))
    planted("5: the boxes ran with the candidate again", "carry: proof/h100.spot: image", new(["proof/h100.spot.json", "image_sha256"], FIRST))
    part = RULE["own_loop"]["part"]
    for c in RULE["own_loop"]["cards"]:
        n = f"proof/{c}.{part}"
        planted(f"5: a run in V79's own loop with other bits on {c}", f"carry: {n}: same bits", new([f"{n}.json", "cases", "h1-later", "bits"], "f" * 64))
        planted(f"5: a run in V79's own loop is missing on {c}", f"carry: {n}: same bits", new([f"{n}.json", "cases", "h1-later"], None))
        planted(f"5: no proof for V79's own loop on {c}", f"carry: {n}", new([f"{n}.json"], None), only=False)
    planted("5: neither image gave bits", f"carry: {n}: same bits", lambda s: s["new"][f"{n}.json"]["cases"]["h1-later"].update(bits=None, bits_before=None))
    planted("5: the proof ran in V78's loop", f"carry: {n}: same bits", new([f"{n}.json", "cases", "h1-later", "path_end"], ONLY))
    planted("5: the proof compares other images", f"carry: {n}: images", new([f"{n}.json", "before_image_sha256"], THIRD))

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
        note, end = f"GMX5X_V79 step 7: a flag, {RULE['note']}\n".encode(), (END + "\n").encode()
        (d / "cand/judge").mkdir(parents=True)
        (d / "cand/judge/v100.a.lyra.json").write_text(json.dumps({"cases": {n: {"path_end": END, "checks": {}} for n in ("one-later", "one-silent", "two-later", "two")}}))
        pack("raw/one.tar.gz", {"one/later/run.log": b"x\n" + end, "one/silent/run.log": b"x\n" * 3000000 + note + end, "one/silent/run.trr": note})
        pack("raw/two.tar.gz", {"two/later/run.log": end, "two/later/run.part0002.log": end})
        listed("raw")
        args = ["notes", "v100_a", d / "cand", d / "rel", d / "raw", "--", "judge/v100.a.lyra"]
        code, text = tool(*args)
        r = json.loads((d / "rel/notes/v100_a.json").read_text())
        test("carry.py notes: finds the one log and its case", code == 0 and r["noted"] == {"judge/v100.a.lyra": {"one-silent": 1}} and (r["ends"], r["unnamed"], r["raw"][0]["files"], r["raw"][0]["scanned"]) == (4, [], 2, 2), text + str(r))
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
        with tarfile.open(d / "raw/three.tar", "w") as tar:
            for n in ("two.txt",):
                info = tarfile.TarInfo(f"./two/{n}")
                info.size = len(note)
                tar.addfile(info, io.BytesIO(note))
        subprocess.run(["zstd", "-q", "--rm", str(d / "raw/three.tar")], check=True)
        code, text = tool(*args[:4], d / "raw/three.tar.zst", *args[5:])
        test("carry.py notes: also in .tar.zst, and for a case without a second part", code == 0 and json.loads((d / "rel/notes/v100_a.json").read_text())["noted"] == {"judge/v100.a.lyra": {"two": 1}}, text)
        halted = b"GMX5X_V79 STOP step=300 failure_flags=0x4\n"
        pack("raw2/pull.tar.gz", {"pull/later/run.log": note + halted})
        pack("raw3/pull.tar.gz", {"pull/later/run.log": note + halted.replace(b"300", b"306")})
        more = [*args[:4], d / "raw2", *args[5:]]
        code, text = tool(*more, IMAGE_SHA256=IMAGE)
        test("carry.py notes: a stop in no receipt has to be explained", code == 1 and "no case for pull/later/run.log" in text, text)
        code, text = tool(*more, f"pull/later/run.log=stop:{d / 'raw3'}", IMAGE_SHA256=IMAGE)
        r = json.loads((d / "rel/notes/v100_a.json").read_text())
        test("carry.py notes: both lines of a stop", code == 0 and r["stops"] == {"pull/later/run.log": {**halt, "again": "GMX5X_V79 STOP step=306 failure_flags=0x4"}} and not r["noted"], text)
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
        for side, x in (("h1", b"1"), ("h2", b"1"), ("h3", b"2")):
            pack(f"{side}/run.tar.gz", {"run/later/run.log": side.encode() + b"\n" + end, "run/later/run.trr": x, "run/later/run.cpt": side.encode()})
        env = {"IMAGE_SHA256": IMAGE, "IMAGE_BEFORE": FIRST}
        code, text = tool("bits", "v100.h", d / "h1", d / "h2", d / "rel", **env)
        r = json.loads((d / "rel/proof/v100.h.json").read_text())
        test("carry.py bits: the same numbers, other logs", code == 0 and list(r["cases"]) == ["run-later"] and r["cases"]["run-later"]["path_end"] == END and (r["image_sha256"], r["before_image_sha256"]) == (IMAGE, FIRST), text)
        code, text = tool("bits", "v100.h", d / "h1", d / "h3", d / "rel", **env)
        test("carry.py bits: other numbers", code == 1 and "0 of 1 runs with the same bits, not run-later" in text, text)
        (d / "boxes.json").write_text(json.dumps({"image_sha256": IMAGE, "cases": {**{f"spot:{i}": {"bits": "a", "checks": {}} for i in range(RULE["spot"])}, "large:1": {"bits": "b"}}}))
        code, text = tool("spot", "v100", d / "boxes.json", d / "rel")
        r = json.loads((d / "rel/proof/v100.spot.json").read_text())
        test("carry.py spot", code == 0 and len(r["cases"]) == RULE["spot"] and r["image_sha256"] == IMAGE, text)
    print(f"{'FAIL' if bad else 'PASS'}: {bad} of {done} tests failed")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
