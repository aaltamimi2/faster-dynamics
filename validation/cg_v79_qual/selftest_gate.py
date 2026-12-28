#!/usr/bin/env python3
"""Tests of the release gate: a small complete release has to pass, and every planted error has to be found by the check that is meant for it.

    selftest_gate.py            a few seconds, no run input and no GPU needed"""
import contextlib
import copy
import hashlib
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import cg_v79_release_qual_gate as program  # noqa: E402
from plumed_kit import uncounted  # noqa: E402

SPEC, SUPPORT = json.loads((HERE / "gate_spec.json").read_text()), json.loads((HERE / "support.json").read_text())
V79, CARDS, ARCHES = SUPPORT["engines"]["v79"], list(SPEC["cards"]), SPEC["compiler"]["arches"]
REFUSE = [*V79["refuse"], *map("+".join, V79["not_together"])]
IMAGE, OTHER = "1" * 64, "2" * 64
END = "GMX5X_PATH_END loop=universal flags=0x0 searches=13 new_plans=0 new_boxes=0 graphs=2 graph_nodes=133 graph_edges=132 all_serial=1 fallbacks=0 card_faults=0 card_MB=62 constraint_warnings=0"
CLASSIC = "GMX5X_PATH_END renewals=5 bricks_max=48 flags=0x0 graph_nodes=133 graph_edges=132 all_serial=1 reimports=0 fallbacks=0"             # V78's loop
I16 = CLASSIC.replace("bricks_max=48", "bricks_max=0").replace("fallbacks=0", "fallbacks=1")                        # with its older lists, as a real run writes it
BRICKS = CLASSIC + " tier=spme mesh=42x42x42 order=6 charge_bricks=48"
STOPPED = BRICKS.replace("flags=0x0", "flags=0x80002")
TAKEN = SPEC["taken"]["features"]
SFF, ADA = SPEC["models"]["sff_ada"]
AUTO, BY_HAND, V78S = "GMX5X_ROUTE asked=auto loop=universal code=charges many", "GMX5X_ROUTE asked=classic loop=classic", "GMX5X_ROUTE asked=auto loop=classic"
HEIGHT = "8.34 nm now and 8.34 nm in the run input; the bricks of V78 need 10.00 nm on a card with 48 SMs, and 2 % more with pressure coupling"
LOW, TOO_LOW = f"GMX5X_ROUTE asked=auto loop=classic code=low-box GMX5X_NB=i16, {HEIGHT}", f"GMX5X_ROUTE asked=auto loop=universal code=box-height {HEIGHT}"
AGAIN, UNCOUNTED, NOTED = END.replace("card_faults=0", "card_faults=1"), END.replace(" card_faults=0", ""), END + " uncounted_repeats=1"
SPEC["workflow"]["archetypes"] = ["CHAIN_1", "SLAB_1"]
PATH = "GMX5X_PATH loop=universal charges=1734,ewald chargebricks=36(4x3),r=5.501 ewald=mesh(48x48x48,planes) terms=none GMX5X_SEARCH=10"
MANY = END.replace("searches=13", f"searches={SPEC['long_run']['searches'] // 4}")                                 # four starts are just enough
DONE = "GMX5X_NATIVE complete steps=50000000 loop=universal warnings=0"


def tpr(n):
    return hashlib.sha256(str(n).encode()).hexdigest()


def old_kit(*names):
    """Receipt of a test kit of the last release: s1 ran, two forms of inputs that it had to refuse."""
    checks = {"s": {"x": {"value": 1e-7, "limit": 1e-6, "pass": True}}, "n": {"exit_nonzero": {"value": 1.0, "limit": None, "pass": True}, "token": {"value": None, "limit": None, "pass": True}},
              "r": {"stopped": {"value": 0.0, "limit": 0.5, "pass": True}, "token_in_log": {"value": 0.0, "limit": 0.5, "pass": True}}}
    return {"body": {"engine": {"binary_sha256": "4" * 64}, "items": [{"id": f"OLD:{n}", "pass": True, **({"kind": "refusal"} if n[0] == "n" else {}), "checks": checks[n[0]]} for n in names]}}


def boxes(**bits):
    """Receipt of v78_boxes.py: box1 judged, box2 with the bits of the last release and nothing else."""
    judged = {"verdict": "PASS", "path_end": CLASSIC, "checks": {"relF": {"value": 2e-6, "limit": 1e-5}, "beads left out": {"value": 0.004, "limit": 0.01}}}
    return {"image_sha256": IMAGE, "cases": {"spot:box1": {**judged, "bits": "a" * 64}, "spot:box2": {**(judged if bits.get("judged") else {}), "bits": "b" * 64}}}


def last_release():
    r = release(parts=(), last=True)
    del r["taken/v100.json"], r["taken/rtx4080.json"], r["crowd/v100.json"], r["crowd/rtx4080.json"]                       # V79.1 had neither, and it refused what V79.2 takes
    r["release.json"]["image_sha256"] = OTHER
    r["refusals/options.json"]["cases"].update({f"old_{f}": {"tpr_sha256": tpr(f"o{i}"), "exit_code": 1, "reason": f, "files_written": 0} for i, f in enumerate([*TAKEN, REFUSE[0], REFUSE[-1]])})
    r["refusals/options.json"]["cases"]["between-two"] = {"exit_code": 1, "reason": "two", "files_written": 0}
    r["census/old.json"] = {f"o{i}.tpr": {"sha256": tpr(f"o{i}"), "features": ["types_32", *f.split("+")]} for i, f in enumerate([*TAKEN, REFUSE[0], REFUSE[-1]])}
    return {**r, **{f"judge/{c}.old.json": old_kit("s1", "no_a", "no_b", "r_c", "r_d") for c in CARDS}, **{f"judge/{c}.boxes.json": boxes(judged=True) for c in CARDS}}


def release(parts=SPEC["judge"]["parts"]["names"], last=False):
    """All receipts of a good release, as {file: content}."""
    r = {"release.json": {"engine": "v79", "previous_engine": "v78", "patch": "engine.patch", "patch_sha256": hashlib.sha256(b"patch").hexdigest(), "image_sha256": IMAGE,
                          "gmx_sha256": "3" * 64, "libgromacs_sha256": "4" * 64, "rulings": []}}
    unit = {"kernels": 9, "spills": 0, "warnings": 0}
    r["compiler/report.json"] = {"patch_sha256": r["release.json"]["patch_sha256"], "fast_math": "OFF", "fuzz0_clean": True, "targets": {"engine.cu": {a: dict(unit) for a in ARCHES}}}
    r["census/kit.json"] = {**{f"a{i}.tpr": {"sha256": tpr(f"a{i}"), "features": V79["accept"][i::4]} for i in range(4)},
                            **{f"r{i}.tpr": {"sha256": tpr(f"r{i}"), "features": ["types_32", *f.split("+")]} for i, f in enumerate(REFUSE)},
                            **{f"{n}.tpr": {"sha256": tpr(n), "features": ["types_32"], "charged": 2049, "charged_constraints": 200} for n in ("long", "long2")},
                            "crowd.tpr": {"sha256": tpr("crowd"), "features": ["pme"], "charged": 1740, "charged_constraints": 0}, **{f"t{i}.tpr": {"sha256": tpr(f"t{i}"), "features": ["types_32", f]} for i, f in enumerate(TAKEN)}}
    for c in CARDS:
        r[f"judge/{c}.json"] = {"engine": {"libgromacs_sha256": "4" * 64}, "cases": {
            f"a{i}": {"tpr_sha256": tpr(f"a{i}"), "pass": True, "path_end": END, "checks": {"relF": {"value": 2e-6, "limit": 1e-5, "pass": True}, "energy": {"value": -0.2, "limit": 0.5, "pass": True}}} for i in range(4)}}
        r[f"judge/{c}.lyra.json"] = {"image_sha256": IMAGE, "cases": {f"b{i}": {"tpr_sha256": tpr(f"a{i}"), "path_end": END, "checks": {"forces": {"relF": {"value": 2e-6, "limit": 1e-5}}}} for i in range(2)}}
        r[f"judge/{c}.kits.json"], r[f"judge/{c}.boxes.json"] = old_kit("s1", "r_d"), boxes()
        r[f"judge/{c}.lyra.json"]["cases"]["no_a-energies"] = {"path_end": END, "checks": {"forces": {"relF": {"value": 2e-6, "limit": 1e-5}}}}
        r[f"refusals/{c}.lyra.json"] = {"image_sha256": IMAGE, "cases": {n: {"exit_code": 1, "reason": n, "files_written": 0} for n in ("no_b", "r_c", "between-two")}}
        r[f"speed/{c}.json"] = {"sifs": {"v79": {"sha256": IMAGE}, "v78": {"sha256": OTHER}}, "rows": [
            {"id": f"R{i:02d}", "variants": {"v79": {"us_per_step_med": 20.0, "leg_metas": [{"round": 0, "leg": "long", "path_end": END, "route_line": AUTO}]}, "v78": {"us_per_step_med": 20.4, "leg_metas": []}}} for i in range(12)]}
    for c in CARDS[-SPEC["judge"]["parts"]["cards"]:]:
        for q in parts:
            r[f"judge/{c}.{q}.lyra.json"] = {"image_sha256": IMAGE, "cases": {f"{q}1-energies": {"path_end": END, "checks": {"forces": {"relF": {"value": 2e-6, "limit": 1e-5}}}}}}
    good = {"loop": {"universal": 9}, "flags": {"0x0": 9}, "fallbacks": {"0": 9}, "card_faults": {"0": 9}}
    for c in SPEC["drift"]["cards"]:
        r[f"drift/{c}.json"] = {"sif_sha256": IMAGE, "rows": {
            "bulk/a": {"verdict": "PASS", "beads": 10000, "nvt_drift": {"mean": 50.0, "limit": 150.0}, "npt_minus_nvt": {"mean": -5.0, "limit": 726.0}, "paths": good},
            "dihedrals/b": {"verdict": "PASS", "beads": 10000, "npt_drift_per_1000_beads": 80.0, "limit": 95.0, "stock_last_log_value": 80.0, "paths": good},
            }}
    r["long/a100.json"] = {"image_sha256": IMAGE, "cases": {"a": {"tpr_sha256": tpr("long"), "stops": 0, "path": [PATH, PATH], "path_end": [MANY.replace("new_boxes=0", "new_boxes=1"), MANY], "complete": [DONE, DONE]},
                                                                "b": {"tpr_sha256": tpr("long2"), "stops": 0, "path": [PATH], "path_end": [MANY], "complete": [DONE]}}}
    r["long/v100.json"] = {"image_sha256": IMAGE, "cases": {"a": {"tpr_sha256": tpr("long"), "stops": 0, "path": [PATH], "path_end": [MANY], "complete": [DONE]}}}
    for c in (q.split("|")[0] for q in SPEC["workflow"]["cards"]):
        r[f"workflow/{c}.json"] = {"image_sha256": IMAGE, "cases": {n: {"stages": [{"name": "run", "exit_code": 0, "facts": {"steps": True, "census": True}, "path_end": END, "steps": 1000}]} for n in SPEC["workflow"]["archetypes"]}}
    for c in (q.split("|")[0] for q in SPEC["taken"]["cards"]):
        r[f"taken/{c}.json"] = {"image_sha256": IMAGE, "cases": {f: {"tpr_sha256": tpr(f"t{i}"), "exit_code": 0, "path_end": END, "route": AUTO, "facts": {"all_steps": True, "says_so": True}} for i, f in enumerate(TAKEN)}}
    for c in ("rtx4080", "v100"):
        r[f"crowd/{c}.json"] = {"image_sha256": IMAGE, "control_image_sha256": IMAGE if last else OTHER, "cases": {f"c{i}": {
            "tpr_sha256": tpr("crowd"), "exit_code": 0, "steps": 2000000, "path_end": BRICKS, "route": BY_HAND, "control": {"exit_code": 1, "steps": 20000 * (i + 1), "path_end": STOPPED}} for i in range(3)}}
    r["refusals/options.json"] = {"image_sha256": IMAGE, "cases": {f: {"tpr_sha256": tpr(f"r{i}"), "exit_code": 1, "reason": f, "files_written": 0} for i, f in enumerate(REFUSE)}}
    r["census/scripts.json"] = {f"s{i}.dat": {"sha256": tpr(f"s{i}"), "features": SPEC["plumed"]["features"][i::len(SPEC["plumed"]["cases"])]} for i in range(len(SPEC["plumed"]["cases"]))}
    for c in (q.split("|")[0] for q in SPEC["plumed"]["cards"]):
        r[f"plumed/{c}.json"] = {"image_sha256": IMAGE, "plumed": {"version": "2.9.0", "libtorch": True}, "cases": {
            n: {"script_sha256": tpr(f"s{i}"), "path_end": [END, END], "checks": {q: {"value": 0, "limit": SPEC["plumed"]["ceilings"].get(q, 1e-3)} for q in checks}} for i, (n, checks) in enumerate(SPEC["plumed"]["cases"].items())}}
    r["mutations/judge.json"] = {"wrong sign": {"detected": True}, "lost pair": {"detected": True}}
    r["release.json"]["ran_on"] = {n[:-5]: SFF for n in r if n.split("/")[-1].split(".")[0] == "sff_ada" and n.split("/")[0] != "refusals"}
    return r


def write(root, files, patch=b"patch", unlisted=(), stale=()):
    sums = ""
    for name, content in files.items():
        f = root / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(content))
        if "/" in name and name not in unlisted:
            sums += f"{('0' * 64) if name in stale else hashlib.sha256(f.read_bytes()).hexdigest()}  {name}\n"
    (root / "SHA256SUMS.txt").write_text(sums)
    (root / "engine.patch").write_bytes(patch)


def gate(files, previous=None, shell=False, **how):
    """Exit code and output of the gate. shell: through the command line, which takes twice as long."""
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        write(d / "new", files, **how)
        write(d / "old", previous or last_release())
        (d / "spec.json").write_text(json.dumps(SPEC))
        args, out = [str(d / "new"), "--previous", str(d / "old"), "--spec", str(d / "spec.json"), "--all"], io.StringIO()
        if shell:
            p = subprocess.run([sys.executable, "-B", "-I", str(HERE / "cg_v79_release_qual_gate.py"), *args], capture_output=True, text=True)
            return p.returncode, p.stdout + p.stderr
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                code = program.main(args)
            except Exception:                              # Python would print it and end with 1
                traceback.print_exc()
                code = 1
        return code, out.getvalue()


def at(tree, path):
    *way, last = path
    for k in way:
        tree = tree[k]
    return tree, last


PLANTED = [      # what is wrong, file, place in it, new value (None = delete), text that the gate has to print
    ("spill on one architecture", "compiler/report.json", ("targets", "engine.cu", "sm_90", "spills"), 4, "compiler: engine.cu sm_90"),
    ("warning", "compiler/report.json", ("targets", "engine.cu", "sm_70", "warnings"), 1, "compiler: engine.cu sm_70"),
    ("architecture missing", "compiler/report.json", ("targets", "engine.cu", "sm_75"), None, "compiler: engine.cu sm_75"),
    ("one kernel less", "compiler/report.json", ("targets", "engine.cu", "sm_86", "kernels"), 8, "compiler: same kernels"),
    ("fast math", "compiler/report.json", ("fast_math",), "ON", "compiler: fast math"),
    ("report of another patch", "compiler/report.json", ("patch_sha256",), OTHER, "compiler: patch"),
    ("no image checksum", "release.json", ("image_sha256",), "latest", "release: image_sha256"),
    ("force error too large, own verdict PASS", "judge/v100.json", ("cases", "a0", "checks", "relF", "value"), 2e-5, "judge/v100/a0/checks/relF"),
    ("limit widened", "judge/v100.json", ("cases", "a0", "checks", "relF", "limit"), 1e-4, "is wider than"),
    ("value is not a number", "judge/v100.json", ("cases", "a0", "checks", "energy", "value"), float("nan"), "judge/v100/a0/checks/energy"),
    ("negative value beyond the limit", "judge/v100.json", ("cases", "a1", "checks", "energy", "value"), -0.6, "judge/v100/a1/checks/energy"),
    ("receipt says FAIL, numbers fine", "judge/v100.json", ("cases", "a1", "pass"), False, "judge/v100/a1: own verdict"),
    ("case without numbers", "judge/v100.json", ("cases", "a1", "checks"), {}, "judge/v100/a1: has numbers"),
    ("case of the last release missing", "judge/v100.json", ("cases", "a3"), None, "judge/v100: all cases of the last release"),
    ("input that the last release refused, neither refused nor judged now", "judge/v100.lyra.json", ("cases", "no_a-energies"), None, "judge/v100.old: all inputs that the last release refused"),
    ("old refusal not tested again", "refusals/v100.lyra.json", ("cases", "no_b"), None, "judge/v100.old: all inputs that the last release refused"),
    ("old refusal without a kind not tested again", "refusals/v100.lyra.json", ("cases", "r_c"), None, "judge/v100.old: all inputs that the last release refused"),
    ("old refusal gone from its receipt", "judge/v100.kits.json", ("body", "items", 1), None, "judge/v100.old: all inputs that the last release refused"),
    ("input that the last release refused runs now, with wrong forces", "judge/v100.lyra.json", ("cases", "no_a-energies", "checks", "forces", "relF", "value"), 2e-5, "judge/v100.lyra/no_a-energies/checks/forces/relF"),
    ("refusal with a number beyond its limit, own verdict PASS", "judge/v100.kits.json", ("body", "items", 1, "checks", "stopped", "value"), 1.0, "judge/v100.kits/OLD:r_d/checks/stopped"),
    ("box with other bits than in the last release, not judged again", "judge/v100.boxes.json", ("cases", "spot:box2", "bits"), "c" * 64, "judge/v100.boxes/spot:box2: bits of the last release"),
    ("box without bits and without numbers", "judge/v100.boxes.json", ("cases", "spot:box2", "bits"), None, "judge/v100.boxes/spot:box2: has numbers"),
    ("box with empty bits", "judge/v100.boxes.json", ("cases", "spot:box2", "bits"), "", "judge/v100.boxes/spot:box2: bits of the last release"),
    ("box with the bits of another box", "judge/v100.boxes.json", ("cases", "spot:box2", "bits"), "a" * 64, "judge/v100.boxes/spot:box2: bits of the last release"),
    ("box with the same bits, but judged wrong now", "judge/v100.boxes.json", ("cases", "spot:box1", "checks", "relF", "value"), 2e-5, "judge/v100.boxes/spot:box1/checks/relF"),
    ("box missing", "judge/v100.boxes.json", ("cases", "spot:box2"), None, "judge/v100.boxes: all cases of the last release"),
    ("another engine was judged", "judge/v100.json", ("engine", "libgromacs_sha256"), OTHER, "judge/v100: image"),
    ("branched graph", "judge/v100.json", ("cases", "a0", "path_end"), END.replace("edges=132", "edges=133"), "judge/v100/a0: path"),
    ("silent fallback", "judge/v100.json", ("cases", "a0", "path_end"), END.replace("fallbacks=0", "fallbacks=1"), "judge/v100/a0: path"),
    ("failure flag", "speed/a100.json", ("rows", 3, "variants", "v79", "leg_metas", 0, "path_end"), END.replace("flags=0x0", "flags=0x700002"), "speed/a100/R03/0-long: path"),
    ("one system slower", "speed/a100.json", ("rows", 3, "variants", "v79", "us_per_step_med"), 21.0, "speed/a100/R03: 0.971 times"),
    ("timed with the loop of the last release set by hand", "speed/a100.json", ("rows", 3, "variants", "v79", "leg_metas", 0, "route_line"), BY_HAND, "speed/a100/R03: GMX5X_LOOP"),
    ("timing doesn't say which loop was asked for", "speed/a100.json", ("rows", 3, "variants", "v79", "leg_metas", 0, "route_line"), None, "speed/a100/R03: GMX5X_LOOP"),
    ("system not measured", "speed/a100.json", ("rows", 3, "variants", "v79"), None, "speed/a100/R03: measured"),
    ("timing of another image", "speed/a100.json", ("sifs", "v79", "sha256"), OTHER, "speed/a100: image"),
    ("drift above its limit", "drift/v100.json", ("rows", "bulk/a", "nvt_drift", "mean"), 151.0, "drift/v100/bulk/a/nvt_drift"),
    ("drift far below zero, own verdict PASS", "drift/v100.json", ("rows", "bulk/a", "nvt_drift", "mean"), -151.0, "drift/v100/bulk/a/nvt_drift"),
    ("drift far below stock, own verdict PASS", "drift/v100.json", ("rows", "dihedrals/b", "npt_drift_per_1000_beads"), -96.0, "drift/v100/dihedrals/b"),
    ("drift limit widened", "drift/v100.json", ("rows", "bulk/a", "nvt_drift", "limit"), 200.0, "nvt_drift: limit"),
    ("more than 15 above stock", "drift/v100.json", ("rows", "dihedrals/b", "npt_drift_per_1000_beads"), 96.0, "drift/v100/dihedrals/b"),
    ("stock run drifts downwards", "drift/v100.json", ("rows", "dihedrals/b", "stock_last_log_value"), -5.0, "drift/v100/dihedrals/b"),
    ("steps repeated, judge", "judge/v100.json", ("cases", "a0", "path_end"), AGAIN, "judge/v100/a0: path"),
    ("steps repeated, timing", "speed/a100.json", ("rows", 3, "variants", "v79", "leg_metas", 0, "path_end"), AGAIN, "speed/a100/R03/0-long: path"),
    ("steps repeated, workflow", "workflow/v100.json", ("cases", "SLAB_1", "stages", 0, "path_end"), AGAIN, "workflow/v100/SLAB_1/run: path"),
    ("steps repeated in the first of two PLUMED starts", "plumed/v100.json", ("cases", "stop_and_resume", "path_end"), [AGAIN, END], "plumed/v100/stop_and_resume: path"),
    ("PLUMED start without a last line", "plumed/v100.json", ("cases", "stop_and_resume", "path_end"), [END, ""], "plumed/v100/stop_and_resume: path"),
    ("steps repeated in a drift run", "drift/v100.json", ("rows", "bulk/a", "paths", "card_faults"), {"0": 8, "1": 1}, "drift/v100/bulk/a: repeated steps"),
    ("engine doesn't count repeated steps", "judge/v100.json", ("cases", "a0", "path_end"), UNCOUNTED, "judge/v100/a0: path"),
    ("drift receipt doesn't count repeated steps", "drift/v100.json", ("rows", "bulk/a", "paths", "card_faults"), None, "drift/v100/bulk/a: repeated steps"),
    ("drift receipt doesn't name the loop", "drift/v100.json", ("rows", "bulk/a", "paths", "loop"), None, "drift/v100/bulk/a: repeated steps"),
    ("run without the engine's last line, as after a silent fallback", "judge/v100.lyra.json", ("cases", "b1", "path_end"), None, "judge/v100.lyra/b1: path"),
    ("run with an empty last line", "judge/v100.lyra.json", ("cases", "b0", "path_end"), "", "judge/v100.lyra/b0: path"),
    ("drift run with a flag", "drift/v100.json", ("rows", "bulk/a", "paths", "flags"), {"0x0": 8, "0x1": 1}, "drift/v100/bulk/a: path"),
    ("one search too few", "long/a100.json", ("cases", "a", "path_end", 1), MANY.replace("searches=1250000", "searches=1249999"), "long runs: searches"),
    ("long run doesn't count its searches", "long/v100.json", ("cases", "a", "path_end", 0), END.replace("searches=13 ", ""), "long runs: searches"),
    ("long run on V78's loop", "long/v100.json", ("cases", "a", "path", 0), PATH.replace("universal", "classic"), "long runs: searches"),
    ("one start of a long run with the direct sum", "long/a100.json", ("cases", "a", "path", 1), PATH.replace("ewald=mesh(48x48x48,planes)", "ewald=direct(columns=900)"), "long runs: searches"),
    ("long run without charge lists", "long/v100.json", ("cases", "a", "path", 0), PATH.replace("chargebricks=36(4x3),r=5.501", "chargebricks=none"), "long runs: searches"),
    ("long run doesn't say how it went", "long/v100.json", ("cases", "a", "path"), None, "long runs: searches"),
    ("long run in a box without charges on a constraint", "census/kit.json", ("long.tpr", "charged_constraints"), 0, "long runs: searches"),
    ("long run in a box with few charges", "census/kit.json", ("long2.tpr", "charged"), 1699, "long runs: searches"),
    ("input of a long run not in the census", "census/kit.json", ("long2.tpr", "sha256"), OTHER, "long runs: searches"),
    ("long run doesn't name its input", "long/v100.json", ("cases", "a", "tpr_sha256"), None, "long runs: searches"),
    ("long run of another image", "long/v100.json", ("image_sha256",), OTHER, "long/v100: image"),
    ("long run stopped", "long/a100.json", ("cases", "a", "path_end", 0), MANY.replace("flags=0x0", "flags=0x80000"), "long/a100/a: path"),
    ("long run stopped without a last word", "long/a100.json", ("cases", "a", "stops"), 1, "long/a100/a: stops"),
    ("long run has no end", "long/a100.json", ("cases", "a", "path_end"), [], "long/a100/a: path"),
    ("flag cured by new lists", "long/a100.json", ("cases", "b", "path_end", 0), MANY.replace("new_plans=0", "new_plans=1"), "long/a100/b: lists"),
    ("flag cured by new lists, and a new box", "long/a100.json", ("cases", "a", "path_end", 0), MANY.replace("new_plans=0 new_boxes=0", "new_plans=1 new_boxes=1"), "long/a100/a: lists"),
    ("excluded charges too far apart in a long run", "long/v100.json", ("cases", "a", "complete", 0), DONE.replace("warnings=0", "warnings=131072"), "long/v100/a: warnings"),
    ("long run doesn't say if there were warnings", "long/v100.json", ("cases", "a", "complete"), None, "long/v100/a: warnings"),
    ("steps with large forces repeated in a long run, only noted in the log", "long/a100.json", ("cases", "b", "path_end", 0), MANY + " uncounted_repeats=1", "long/a100/b: path"),
    ("the same in the second of two PLUMED starts", "plumed/v100.json", ("cases", "stop_and_resume", "path_end"), [END, NOTED], "plumed/v100/stop_and_resume: path"),
    ("steps repeated in a long run", "long/a100.json", ("cases", "b", "path_end", 0), MANY.replace("card_faults=0", "card_faults=1"), "long/a100/b: path"),
    ("only one ensemble", "drift/v100.json", ("rows", "bulk/a", "npt_minus_nvt"), None, "both ensembles"),
    ("workflow stage failed", "workflow/v100.json", ("cases", "SLAB_1", "stages", 0, "exit_code"), 1, "workflow/v100/SLAB_1/run"),
    ("interactions lost at the import", "workflow/v100.json", ("cases", "SLAB_1", "stages", 0, "facts", "census"), False, "workflow/v100/SLAB_1/run"),
    ("archetype missing", "workflow/v100.json", ("cases", "SLAB_1"), None, "workflow/v100: all archetypes"),
    ("old input with a feature that is refused, and nobody has tested that now", "refusals/options.json", ("cases", REFUSE[0]), None, f"refusals/options: all inputs that the last release refused: neither refused nor judged: {REFUSE[0]}, old_{REFUSE[0]}"),
    ("new feature not through the launcher", "taken/v100.json", ("cases", TAKEN[1]), None, "taken/v100: all features"),
    ("GROMACS stops a new feature because of -nb gpu", "taken/v100.json", ("cases", TAKEN[1], "exit_code"), 1, f"taken/v100/{TAKEN[1]}"),
    ("the run doesn't say that it calculates no group energies", "taken/v100.json", ("cases", TAKEN[1], "facts", "says_so"), False, f"taken/v100/{TAKEN[1]}"),
    ("the launcher handed a new feature to GROMACS's own code", "taken/v100.json", ("cases", TAKEN[4], "path_end"), "", f"taken/v100/{TAKEN[4]}: path"),
    ("launcher test on one card only", "taken/v100.json", ("cases",), {}, "taken/v100: all features"),
    ("new feature on one card only", "census/kit.json", ("a0.tpr", "features"), [], "coverage: "),
    ("charge lists too long in the droplet", "crowd/v100.json", ("cases", "c1", "path_end"), STOPPED, "crowd/v100/c1: path"),
    ("droplet run not finished", "crowd/v100.json", ("cases", "c1", "exit_code"), 99, "crowd/v100/c1: end"),
    ("droplet run in V79's own loop", "crowd/v100.json", ("cases", "c1", "path_end"), END, "crowd/v100/c1: loop"),
    ("droplet run with V78's older lists", "crowd/v100.json", ("cases", "c1", "path_end"), BRICKS.replace("bricks_max=48", "bricks_max=0"), "crowd/v100/c1: loop"),
    ("droplet run with the direct sum", "crowd/v100.json", ("cases", "c1", "path_end"), CLASSIC, "crowd/v100/c1: loop"),
    ("the last release gets through, too", "crowd/v100.json", ("cases", "c1", "control"), {"exit_code": 0, "steps": 2000000, "path_end": BRICKS}, "crowd/v100/c1: the last release stops"),
    ("the last release stops for another reason", "crowd/v100.json", ("cases", "c1", "control", "path_end"), BRICKS.replace("flags=0x0", "flags=0x2"), "crowd/v100/c1: the last release stops"),
    ("no control", "crowd/v100.json", ("cases", "c1", "control"), None, "crowd/v100/c1: the last release stops"),
    ("control with another image", "crowd/v100.json", ("control_image_sha256",), IMAGE, "crowd/v100: control"),
    ("droplet run too short for this control", "crowd/v100.json", ("cases", "c1", "control", "steps"), 900000, "crowd/v100: length"),
    ("too few charges in the droplet", "census/kit.json", ("crowd.tpr", "charged"), 1156, "crowd/v100/c0: charges"),
    ("unsupported input accepted", "refusals/options.json", ("cases", V79["refuse"][0], "exit_code"), 0, f"coverage: {V79['refuse'][0]} is refused"),
    ("unsupported combination accepted", "refusals/options.json", ("cases", REFUSE[-1], "exit_code"), 0, f"coverage: {REFUSE[-1]} is refused"),
    ("refused after writing files", "refusals/options.json", ("cases", V79["refuse"][1], "files_written"), 2, f"refusals/options/{V79['refuse'][1]}"),
    ("refused without a reason", "refusals/options.json", ("cases", V79["refuse"][1], "reason"), "", f"refusals/options/{V79['refuse'][1]}"),
    ("PLUMED without libtorch", "plumed/v100.json", ("plumed", "libtorch"), False, "plumed/v100: build"),
    ("PLUMED too old", "plumed/v100.json", ("plumed", "version"), "2.8.3", "plumed/v100: build"),
    ("PLUMED case missing", "plumed/v100.json", ("cases", "opes"), None, "plumed/v100: all cases"),
    ("bias virial not compared", "plumed/v100.json", ("cases", "npt_bias_virial", "checks", "virial"), None, "plumed/v100/npt_bias_virial: complete"),
    ("bias virial wrong", "plumed/v100.json", ("cases", "npt_bias_virial", "checks", "virial", "value"), 0.5, "plumed/v100/npt_bias_virial/checks/virial"),
    ("hills lost at a restart", "plumed/v100.json", ("cases", "stop_and_resume", "checks", "lost_hills", "value"), 1, "plumed/v100/stop_and_resume/checks/lost_hills"),
    ("limit for lost hills opened", "plumed/v100.json", ("cases", "stop_and_resume", "checks", "lost_hills", "limit"), 2, "is wider than"),
    ("PLUMED run falls back to the CPU", "plumed/v100.json", ("cases", "ml_cv_walls", "path_end"), END.replace("fallbacks=0", "fallbacks=1"), "plumed/v100/ml_cv_walls: path"),
    ("PLUMED kept its variables although the card could have them", "plumed/v100.json", ("cases", "metad_2d", "checks", "on_card", "value"), 1, "plumed/v100/metad_2d/checks/on_card"),
    ("nobody has looked who calculated the variables", "plumed/v100.json", ("cases", "opes", "checks", "on_card"), None, "plumed/v100/opes: complete"),
    ("network in LibTorch", "plumed/v100.json", ("cases", "ml_cv_walls", "checks", "network", "value"), 1, "plumed/v100/ml_cv_walls/checks/network"),
    ("no run with all variables on the CPU", "plumed/v100.json", ("cases", "metad_2d.cpu"), None, "plumed/v100: all cases"),
    ("PLUMED action that no script has", "census/scripts.json", ("s0.dat", "features"), [], "coverage: " + SPEC["plumed"]["features"][0]),
    ("judge blind to a planted error", "mutations/judge.json", ("lost pair", "detected"), False, "mutations/judge/lost pair"),
    ("no mutation tests", "mutations/judge.json", ("wrong sign",), None, None),
]


def main():
    bad = 0

    def test(name, ok, text=""):
        nonlocal bad
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"\n{text}"))

    code, text = gate(release(), shell=True)
    test("a complete release passes", code == 0 and "GATE_PASS" in text, text)
    r = copy.deepcopy(release())                                                      # V79 can also take V78's loop, which repeats nothing and says nothing about it
    r["judge/v100.json"]["cases"]["a0"]["path_end"] = r["speed/a100.json"]["rows"][3]["variants"]["v79"]["leg_metas"][0]["path_end"] = CLASSIC
    before, v78s = last_release(), {"loop": {"classic": 9}, "flags": {"0x0": 9}, "fallbacks": {"0": 9}}
    r["drift/v100.json"]["rows"]["bulk/a"]["paths"] = before["drift/v100.json"]["rows"]["bulk/a"]["paths"] = v78s
    code, text = gate(r, previous=before)
    test("runs with V78's loop pass", code == 0 and "GATE_PASS" in text, text)
    for name, file, path, value, need in PLANTED:
        if need is None:
            continue
        r = copy.deepcopy(release())
        node, last = at(r[file], path)
        if value is None:
            del node[last]
        else:
            node[last] = value
        code, text = gate(r)
        test(name, code == 1 and any(line.startswith("FAIL") and need in line for line in text.splitlines()), text)
    for name, drop, need in (("card missing", f"judge/{CARDS[1]}.", f"judge/{CARDS[1]}: receipts"), ("no drift receipt", "drift/v100.json", "drift/v100: receipt"), ("no long runs", "long/", "long runs: searches"), ("no droplet runs", "crowd/", "crowd: steps"), ("droplet runs on one card", "crowd/v100", "crowd: cards"), ("no launcher test", "taken/v100", "taken/v100: receipt"), ("part h of LYRA's kit on one card", "judge/h100.h.", "judge: part h of LYRA's card kit"), ("no timing", "speed/h100.json", "speed/h100: receipt"), ("no PLUMED runs", "plumed/rtx4080.json", "plumed/rtx4080|sff_ada: receipt"),
                             ("no compiler report", "compiler/report.json", "compiler: report"), ("no mutation tests", "mutations/judge.json", "mutations: receipts"), ("no census", "census/kit.json", "coverage: ")):
        r = {k: v for k, v in release().items() if not k.startswith(drop)}
        code, text = gate(r)
        test(name, code == 1 and need in text, text)
    again = lambda drift: {"sif_sha256": IMAGE, "rows": {"bulk/a": {**release()["drift/v100.json"]["rows"]["bulk/a"], "nvt_drift": {"mean": drift, "limit": 150.0}}}}
    for name, own, need in (("drift row of V79's own loop runs in V78's now", None, "drift/v100: all cases of the last release: missing: bulk/a in V79's own loop"), ("the same, and once more in V79's own loop", again(50.0), None),
                            ("the same, and V79's own loop drifts too much", again(151.0), "drift/v100.universal/bulk/a/nvt_drift")):
        r = release()
        r["drift/v100.json"]["rows"]["bulk/a"]["paths"] = v78s
        if own:
            r["drift/v100.universal.json"] = own
        code, text = gate(r)
        lines = [line for line in text.splitlines() if line.startswith("FAIL") and "GATE" not in line]
        test(name, (code == 1 and len(lines) == 1 and need in lines[0]) if need else (code == 0 and not lines), text)
    never = {k: v for k, v in last_release().items() if not k.startswith(("workflow/", "plumed/"))}      # as V78, whose release had no such receipts
    for kind in ("workflow", "plumed"):                                               # one of the two Ada cards is enough, another card doesn't count for them
        for other in ("sff_ada", "a100", None):
            r = release()
            mine = r.pop(f"{kind}/rtx4080.json")
            if other:
                r[f"{kind}/{other}.json"] = {**mine, "card": ADA} if other == "sff_ada" else mine
            code, text = gate(r, previous=None if other == "sff_ada" else never)
            lines = [line for line in text.splitlines() if line.startswith("FAIL")]
            test(f"{kind} receipt of {other or 'no card'} instead of the RTX 4080", (code == 0 and not lines) if other == "sff_ada" else (code == 1 and len(lines) == 1 and f"{kind}/rtx4080|sff_ada: receipt" in lines[0]), text)
    box = "W3_POPG_pme"                                                                # auto takes V79's own loop there. For V79.0 the speed in V78's loop counted instead, for V79.1 nothing does (NEON, 2026-12-26)
    timing = lambda us, end, route=AUTO: {"us_per_step_med": us, "leg_metas": [{"round": 0, "leg": "long", "path_end": end, "route_line": route}]}

    def own_loop_box(us, others=20.0, beside=False):
        """V79's own loop in one box, V78's in all others; time per step, V78 needs 20. beside: with a timing in V78's loop as for V79.0."""
        q, before = release(), last_release()
        for c in CARDS:
            r = q[f"speed/{c}.json"]
            for row in r["rows"]:
                row["variants"] = {"v79": timing(others, CLASSIC), "v78": timing(20.0, CLASSIC)}
            r["rows"][3] = {"id": box, "variants": {"v79": timing(us, END), "v78": timing(20.0, CLASSIC)}}
            before[f"speed/{c}.json"]["rows"][3]["id"] = box
            if beside:
                q[f"speed/{c}.classic.json"] = {"sifs": r["sifs"], "rows": [{"id": box, "variants": {"v79": timing(20.0, CLASSIC, BY_HAND), "v78": timing(20.0, CLASSIC)}}]}
        return gate(q, previous=before)
    for name, need, how in (("V79's own loop is 1.5 % slower in W3_POPG_pme", None, {"us": 20.3}), ("V79's own loop is 2.4 % slower there", f"speed/a100/{box}: 0.976 times", {"us": 20.5}),
                            ("V79's own loop is much slower there, V78's isn't", f"speed/a100/{box}: 0.741 times", {"us": 27.0, "beside": True}), ("a timing in V78's loop beside the one with auto", "speed/a100.classic: name", {"us": 20.0, "beside": True}),
                            ("V79's own loop is 30 % faster there", None, {"us": 15.4}), ("the same hides that all other boxes are 0.8 % slower", "speed/a100: mean: 0.993", {"us": 15.4, "others": 20.16})):
        code, text = own_loop_box(**how)
        lines = [line for line in text.splitlines() if line.startswith("FAIL")]
        test(name, any(need in line for line in lines) and code == 1 if need else code == 0 and not lines and f"{box} {20 / how['us']:.3f}" in text, text)
    def low_box(us, new=I16, route=LOW, old=I16, others=20.0):
        """A box that is too low for V78's bricks: what V79.1 and V78 used there, V78 needs 20 us per step."""
        q, before = release(), last_release()
        for c in CARDS:
            for row in q[f"speed/{c}.json"]["rows"]:
                row["variants"] = {"v79": timing(others, CLASSIC, V78S), "v78": timing(20.0, CLASSIC)}
            q[f"speed/{c}.json"]["rows"][3] = {"id": box, "variants": {"v79": timing(us, new, route), "v78": timing(20.0, old)}}
            before[f"speed/{c}.json"]["rows"][3]["id"] = box
        return gate(q, previous=before)
    here = f"speed/a100/{box}"
    for name, need, how in (("both with V78's older lists, 1.5 % slower", None, {"us": 20.3}), ("both with V78's older lists, 3 % faster: that is noise", f"{here}: noise", {"us": 19.4}), ("both with V78's older lists, 2.4 % slower", f"{here}: 0.976 times", {"us": 20.5}),
                            ("V79.1 with V78's older lists, V78 with bricks, 1.5 % slower", None, {"us": 20.3, "old": CLASSIC}), ("the same, 5 % slower", f"{here}: 0.952 times", {"us": 21.0, "old": CLASSIC}),
                            ("the same, 5 % faster: no noise, other code", None, {"us": 19.0, "old": CLASSIC}), ("the same hides that all other boxes are 0.8 % slower", "speed/a100: mean: 0.993", {"us": 15.4, "old": CLASSIC, "others": 20.16}),
                            ("V78 slowed down by its older lists, V79.1 with bricks", f"{here}: lists of v78", {"us": 20.0, "new": CLASSIC, "route": V78S}), ("V79's own loop against V78's older lists in a low box", None, {"us": 20.0, "new": END, "route": TOO_LOW}),
                            ("V79's own loop, chosen for another reason, against V78's older lists", f"{here}: lists of v78", {"us": 20.0, "new": END, "route": AUTO}),
                            ("older lists without a word about it: a silent fallback", f"{here}/0-long: path", {"us": 20.0, "route": V78S}), ("older lists set by hand", f"{here}: GMX5X_LOOP", {"us": 20.0, "route": BY_HAND}),
                            ("says that it chose the older lists, and had bricks and a fallback", f"{here}/0-long: path", {"us": 20.0, "new": CLASSIC.replace("fallbacks=0", "fallbacks=1")}),
                            ("older lists, chosen, and a flag", f"{here}/0-long: path", {"us": 20.0, "new": I16.replace("0x0", "0x400000")})):
        code, text = low_box(**how)
        lines = [line for line in text.splitlines() if line.startswith("FAIL")]
        test(name, any(need in line for line in lines) and code == 1 if need else code == 0 and not lines, text)
        apart = f"other code than v78, at most 1 in the mean: {box}" in text
        used = [("loop=universal" in line, "bricks_max=0" in line) for line in (how.get("new", I16), how.get("old", I16))]
        test(f"{name}: {'other' if apart else 'same'} code", apart == (used[0] != used[1]), text)
    for name, end, route, need in (("small box with V78's older lists, chosen by auto", I16, LOW, None), ("small box that falls back without a word", I16, V78S, "workflow/v100/SLAB_1/run: path"), ("small box in V79's own loop", END, TOO_LOW, None)):
        r = release()
        r["workflow/v100.json"]["cases"]["SLAB_1"]["stages"][0].update(path_end=end, route=route)
        code, text = gate(r)
        lines = [line for line in text.splitlines() if line.startswith("FAIL") and "GATE" not in line]
        test(name, (code == 1 and len(lines) == 1 and need in lines[0]) if need else (code == 0 and not lines), text)
    for name, faster, rows, end, need in (("one box 3 % faster in the loop of V78: that is noise", 1.03, 1, CLASSIC, "speed/a100/R00: noise"), ("one box 1.9 % faster in the loop of V78", 1.019, 1, CLASSIC, None),
                                          ("one box 3 % faster in V79's own loop", 1.03, 1, END, None), ("all boxes 0.8 % faster in the loop of V78: noise", 1.008, 12, CLASSIC, "speed/a100: mean, noise"),
                                          ("all boxes 0.4 % faster in the loop of V78", 1.004, 12, CLASSIC, None), ("eleven boxes 0.8 % faster in the loop of V78, one runs in V79's own", 1.008, 11, CLASSIC, "speed/a100: mean, noise")):
        r = release()
        for i in range(rows):
            r["speed/a100.json"]["rows"][i]["variants"] = {"v79": timing(20.0, end), "v78": timing(20.0 * faster, CLASSIC)}
        code, text = gate(r)
        lines = [line for line in text.splitlines() if line.startswith("FAIL") and "GATE" not in line]
        test(name, (code == 1 and len(lines) == 1 and need in lines[0]) if need else (code == 0 and not lines), text)
    def noisy_box(new=(20.0, 20.1), end=CLASSIC, image=IMAGE, name="a100.repeats", route=AUTO):
        """R03 was disturbed in one round of V79, 21 instead of 20 us per step, and has been timed again."""
        q = release()
        legs = lambda med, us, end=CLASSIC, route=AUTO: {"us_per_step_med": med, "us_per_step_legs": list(us), "leg_metas": [{"round": 0, "leg": "long", "path_end": end, "route_line": route}]}
        q["speed/a100.json"]["rows"][3]["variants"] = {"v79": legs(21.0, (20.0, 22.0)), "v78": legs(20.0, (20.0, 20.0))}
        if name:
            q[f"speed/{name}.json"] = {"sifs": {"v79": {"sha256": image}}, "rows": [{"id": "R03", "variants": {"v79": legs(20.05, new, end, route), "v78": legs(20.1, (20.1, 20.1))}}]}
        return gate(q)
    code, text = noisy_box()
    test("box with a disturbed round, timed again", code == 0 and "timed again: R03" in text, text)
    for name, need, how in (("the same without the repeat", "speed/a100/R03: 0.952 times", {"name": None}), ("the repeat shows that it's really slower", "speed/a100/R03: 0.9", {"new": (21.0, 21.1)}), ("the repeat ended with a flag", "speed/a100.repeats/R03/0-long: path", {"end": CLASSIC.replace("0x0", "0x4")}),
                            ("repeat of another image", "speed/a100.repeats: image", {"image": OTHER}), ("repeat with the loop set by hand", "speed/a100.repeats/R03: GMX5X_LOOP", {"route": BY_HAND}), ("timing under a name that nothing reads", "speed/a100.second: name", {"name": "a100.second"}),
                            ("repeat of a card without a receipt", "speed/a30.repeats: name", {"name": "a30.repeats"})):
        code, text = noisy_box(**how)
        test(name, code == 1 and any(line.startswith("FAIL") and need in line for line in text.splitlines()), text)
    c = CARDS[-1]
    for name, part, now in (("part of LYRA's kit from one card only", "d", None), ("first part of LYRA's kit from one card only", "a", None), ("part of LYRA's kit without a case", "b_2", (c, {})), ("part of LYRA's kit under a name that is no card", "c_2", (f"kit2_{c}", None)), ("part of LYRA's kit that is new in V79.1, from one card only", "f", None), ("part of LYRA's kit for the third state of V79.1, from one card only", "g", None)):
        r = release()
        old = r.pop(f"judge/{c}.{part}.lyra.json")
        if now:
            r[f"judge/{now[0]}.{part}.lyra.json"] = old if now[1] is None else {**old, "cases": now[1]}
        code, text = gate(r)
        lines = [line for line in text.splitlines() if line.startswith("FAIL") and "GATE" not in line]
        test(name, code == 1 and len(lines) == 1 and f"judge: part {part} of LYRA's card kit: from 1 cards, 2 needed" in lines[0], text)
    def moved(cards, part="c_2", lost=(), by=("rtx4080", "v100")):
        """The last release had this part of LYRA's kit, four cases, on the cards in 'by', this one has it on others. lost: cases that a card doesn't have."""
        q, before = {k: v for k, v in release().items() if f".{part}." not in k}, last_release()
        full = lambda without=(): {"image_sha256": IMAGE, "card": ADA, "cases": {f"{part}{i}-energies": {"path_end": END, "checks": {"forces": {"relF": {"value": 2e-6, "limit": 1e-5}}}} for i in range(4) if i not in without}}
        before.update({f"judge/{c}.{part}.lyra.json": full() for c in by})
        q.update({f"judge/{c}.{part}.lyra.json": full(dict(lost).get(c, ())) for c in cards})
        return gate(q, previous=before)
    line = "judge/{}.{}.lyra: all cases of the last release"
    for name, need, how in (("part of LYRA's kit on the other Ada card", (), {"cards": ("sff_ada", "v100")}), ("the same with one case less", (line.format("rtx4080", "c_2"),), {"cards": ("sff_ada", "v100"), "lost": {"sff_ada": (2,)}}),
                            ("half of the part on each Ada card", (line.format("rtx4080", "c_2"),), {"cards": ("rtx4080", "sff_ada", "v100"), "lost": {"rtx4080": (0, 1), "sff_ada": (2, 3)}}),
                            ("part of LYRA's kit on a card of another architecture", (line.format("rtx4080", "c_2"),), {"cards": ("a100", "v100")}), ("the only card of its architecture is missing", (line.format("v100", "c_2"),), {"cards": ("rtx4080", "a100")}),
                            ("LYRA's old tests on the other Ada card", (line.format("rtx4080", "old24"),), {"cards": ("sff_ada", "v100"), "part": "old24"})):
        code, text = moved(**how)
        lines = [q for q in text.splitlines() if q.startswith("FAIL") and "GATE" not in q]
        test(name, code == bool(need) and len(lines) == len(need) and all(n in q for n, q in zip(need, lines)), text)
    r = release()                                                                     # a feature that only one card has seen
    for c in CARDS[1:]:
        del r[f"judge/{c}.json"]["cases"]["a2"]
    code, text = gate(r, previous=r)
    test("feature judged on one card only", code == 1 and f"coverage: {V79['accept'][2]}" in text, text)
    old, r = last_release(), release()                                                # the last release failed there: the same bits fail again, and the same ruling is needed
    old["judge/v100.boxes.json"]["cases"]["spot:box2"]["checks"]["beads left out"]["value"] = 0.012
    code, text = gate(r, previous=old)
    test("same bits as a box that failed then", code == 1 and "judge/v100.boxes/spot:box2/checks/beads left out" in text, text)
    r["release.json"]["rulings"] = [{"check": "judge/v100.boxes/spot:box2/checks/beads left out", "by": "NEON", "why": "all of them are right with every pair present"}]
    code, text = gate(r, previous=old)
    test("the same with NEON's ruling", code == 0 and "1 accepted by a ruling" in text, text)
    old, r = last_release(), release()
    del old["judge/v100.boxes.json"]["cases"]["spot:box2"]["bits"]
    code, text = gate(r, previous=old)
    test("bits of the last release not known", code == 1 and "judge/v100.boxes/spot:box2: bits of the last release" in text, text)
    old["judge/a100.boxes.json"]["cases"]["spot:box2"]["bits"], old["judge/v100.boxes.json"]["cases"]["spot:box2"]["bits"] = "c" * 64, "d" * 64
    code, text = gate(r, previous=old)
    test("bits of the last release on another card", code == 1 and all(f"judge/{c}.boxes/spot:box2: bits of the last release" in text for c in ("a100", "v100")) and "judge/h100.boxes" not in text, text)
    code, text = gate(release(), previous=release())                                  # nothing to compare with: box2 has no numbers there either
    test("last release without numbers for the same bits", code == 1 and "judge/v100.boxes/spot:box2: has numbers" in text, text)
    r = release()
    r["judge/a100.lyra.json"]["cases"]["no_z-energies"] = r["judge/v100.lyra.json"]["cases"].pop("no_a-energies")
    code, text = gate(r)
    test("input that the last release refused, judged on other cards only", code == 1 and "judge/v100.old: all inputs that the last release refused: neither refused nor judged: no_a" in text, text)
    r = release()                                                                     # a refusal of the last release in a receipt of its own: one card is enough, none is not
    for c in CARDS[1:]:
        del r[f"refusals/{c}.lyra.json"]["cases"]["between-two"]
    code, text = gate(r)
    test("old refusal in a receipt of its own, tested again on one card", code == 0, text)
    del r[f"refusals/{CARDS[0]}.lyra.json"]["cases"]["between-two"]
    code, text = gate(r)
    test("the same, tested on no card", code == 1 and "refusals/options: all inputs that the last release refused: neither refused nor judged: between-two" in text, text)
    r = release()                                                                     # what the last release could run is refused now
    del r["judge/v100.kits.json"]["body"]["items"][0]
    r["refusals/v100.lyra.json"]["cases"]["s1"] = r["refusals/v100.lyra.json"]["cases"]["no_b"]
    code, text = gate(r)
    test("input that the last release could run is refused now", code == 1 and "judge/v100.old: all cases of the last release" in text, text)
    r["judge/v100.kits.json"]["body"]["items"].append({"id": "OLD:s1", "kind": "refusal", "pass": True, "checks": {"token": {"pass": True}}})
    code, text = gate(r)
    test("the same as a refusal in the old receipt", code == 1 and "judge/v100.old: all cases of the last release" in text, text)
    test("receipt changed after it was listed", (lambda q: q[0] == 1 and "changed after it was listed" in q[1])(gate(release(), stale=("judge/v100.json",))))
    test("receipt that nobody listed", (lambda q: q[0] == 1 and "not listed" in q[1])(gate(release(), unlisted=("judge/v100.json",))))
    test("another patch file", (lambda q: q[0] == 1 and "release: patch file" in q[1])(gate(release(), patch=b"other")))
    r = release()
    r["judge/v100.json"]["cases"]["a1"]["checks"]["energy"].update(value=0.51)
    del r["judge/v100.json"]["cases"]["a1"]["pass"], r["judge/v100.json"]["cases"]["a1"]["checks"]["energy"]["pass"]
    rule = {"check": "judge/v100/a1/checks/energy", "by": "NEON", "why": "measured again"}
    r["release.json"]["rulings"] = [rule]
    code, text = gate(r)
    test("a ruling accepts one number and stays visible", code == 0 and "RULED" in text and "1 accepted by a ruling" in text, text)
    r["release.json"]["rulings"] = [{**rule, "by": ""}]
    test("a ruling without a name counts for nothing", gate(r)[0] == 1)
    r = release()
    r["release.json"]["rulings"] = [rule]
    test("a ruling for something that didn't fail", (lambda q: q[0] == 1 and "ruling: judge/v100" in q[1])(gate(r)))
    r["compiler/report.json"]["targets"]["engine.cu"]["sm_90"]["spills"] = 4
    r["release.json"]["rulings"] = [{**rule, "check": "compiler: engine.cu sm_90"}]
    test("spills can't be ruled away", gate(r, shell=True)[0] == 1)
    r = release()                                                                    # charges crowded together and filled a list: one long run made new ones and went on
    b = r["long/a100.json"]["cases"]["b"]
    b["path_end"] = [MANY.replace("new_plans=0", "new_plans=1")]
    crowd = {"check": "long/a100/b: lists", "by": "NEON", "why": "345 partners by the positions alone"}
    r["release.json"]["rulings"] = [crowd]
    code, text = gate(r)
    b["path_end"], b["full_lists"] = [MANY], ["GMX5X_V79 step 7: in step 7 the charge lists are full"]
    code, hidden = gate(r)
    test("a full list in a part whose end was cut off is still seen", "RULED  long/a100/b: lists" in hidden and "in step 7 the charge lists are full" in hidden and "3750000 of" in hidden, hidden)
    del b["full_lists"]
    b["path_end"] = [MANY.replace("new_plans=0", "new_plans=1")]
    test("the searches of a run with new lists don't count", code == 1 and "long runs: searches: 3750000 of" in text and "1 failed, 1 accepted by a ruling" in text, text)
    r["long/v100.json"]["cases"]["a"]["path_end"] = [MANY.replace("searches=1250000", "searches=2500000")]
    code, text = gate(r)
    test("a ruling accepts the new lists of one long run", code == 0 and "RULED  long/a100/b: lists" in text, text)
    for what, name, key, value in (("a stop", "stops", "stops", 1), ("a warning", "warnings", "complete", [DONE.replace("warnings=0", "warnings=131072")]),
                                   ("a card fault", "path", "path_end", [b["path_end"][0].replace("card_faults=0", "card_faults=1")])):
        good, b[key] = b[key], value
        r["release.json"]["rulings"] = [crowd, {**crowd, "check": f"long/a100/b: {name}"}]
        code, text = gate(r)
        test(f"{what} of a long run can't be ruled away", code == 1 and f"FAIL   long/a100/b: {name}" in text, text)
        b[key] = good
    line = "GMX5X_NEW_PLAN step=7 full=charge_rows used=41 old=40 new=48 asks=64 room=1 rc_old=4.500 rc=3.600 radius_old=4.555 partners=347 partners_old=183"      # V79.1 says why a list was full
    r["release.json"]["rulings"] = []
    b["full_lists"] = ["GMX5X_V79 step 7: in step 7 the charge lists are full"]
    for what, lines, good in (("charges that had crowded together", [line], True), ("fewer rows with a shorter cutoff", [line.replace("new=48", "new=32")], True), ("no lists of this kind any more", [line.replace("new=48", "new=none")], True),
                              ("two lists full in the same step", [line, line.replace("charge_rows", "charge_slots").replace("new=48", "new=40")], True), ("no line about it", [], False),
                              ("more room than the positions ask for", [line.replace("room=1", "room=1.5")], False), ("the planner would give no more room today", [line.replace("asks=64", "asks=40")], False),
                              ("nobody knows what the planner would give", [line.replace(" asks=64", "")], False), ("as many partners as before", [line.replace("partners=347", "partners=183")], False),
                              ("nobody knows the partners of before", [line.split(" partners_old")[0]], False), ("no count of the partners of before", [line.replace("partners_old=183", "partners_old=0")], False),
                              ("a list that wasn't full", [line.replace("used=41", "used=40")], False), ("one of two lines is wrong", [line, line.replace("charge_rows", "lj_rows").replace("asks=64", "asks=40")], False),
                              ("a full list in another step without a line", [line, None], False)):
        b["new_plans"], b["full_lists"][1:] = [q for q in lines if q], ["GMX5X_V79 step 9: in step 9 the charge lists are full"] if None in lines else []
        code, text = gate(r)
        test(f"new plans in V79.1: {what}", (code == 0 and "crowded together" in text and "RULED" not in text) if good else (code == 1 and "FAIL   long/a100/b: lists" in text), text)
    b["path_end"], b["full_lists"], b["new_plans"] = [MANY], [], [line]
    test("new plans in V79.1: a line without new plans", gate(r)[0] == 1)
    # runs that stop because they have to: LYRA's receipts keep them apart from the others
    halt = {"tpr_sha256": tpr("a1"), "verdict": "PASS", "checks": {"stops for the reason that it has to": {"wrong": {"value": 0.0, "limit": 0.0}}, "forces": {"relF": {"value": 2e-6, "limit": 1e-5}}}}
    went = {"tpr_sha256": tpr("a1"), "path_end": END, "checks": {"forces": {"relF": {"value": 2e-6, "limit": 1e-5}}}}

    def halted(change=None, cards=("a100", "h100")):
        r, before = release(), last_release()
        for c in cards:
            r[f"judge/{c}.f.lyra.json"]["stopped"] = {"halt-later": json.loads(json.dumps(halt)), "new-later": json.loads(json.dumps(halt))}
        for c in ("a100", "h100"):
            before[f"judge/{c}.f.lyra.json"] = {"image_sha256": OTHER, "cases": {"f1-energies": went, "halt-later": went}}
        if change:
            change(r["judge/h100.f.lyra.json"]["stopped"])
        return gate(r, before)
    code, text = halted()
    test("runs that stopped as they have to are cases, and the verdict names them", code == 0 and "stopped    h100      2 runs, as they have to: halt-later (the last release went through), new-later" in text, text)
    for name, need, change, cards in (
            ("a run of the last release neither ended nor stopped", "judge/h100.f.lyra: all cases of the last release: missing: halt-later", lambda s: s.pop("halt-later"), ("a100", "h100")),
            ("the same, there from one card only", "judge/h100.f.lyra: all cases of the last release: missing: halt-later", None, ("a100",)),
            ("it stopped, and its receipt says FAIL", "judge/h100.f.lyra/halt-later: stopped as it has to", lambda s: s["halt-later"].update(verdict="FAIL"), ("a100", "h100")),
            ("it stopped, and nobody says whether that is right", "judge/h100.f.lyra/halt-later: stopped as it has to", lambda s: s["halt-later"].pop("verdict"), ("a100", "h100")),
            ("it stopped for another reason, own verdict PASS", "judge/h100.f.lyra/halt-later/checks/stops for the reason that it has to/wrong", lambda s: s["halt-later"]["checks"]["stops for the reason that it has to"]["wrong"].update(value=1.0), ("a100", "h100")),
            ("it stopped, and the forces until then are wrong", "judge/h100.f.lyra/halt-later/checks/forces/relF", lambda s: s["halt-later"]["checks"]["forces"]["relF"].update(value=2e-5), ("a100", "h100")),
            ("it stopped, with a wider limit", "judge/h100.f.lyra/halt-later/checks/forces/relF: limit", lambda s: s["halt-later"]["checks"]["forces"]["relF"].update(limit=1e-4), ("a100", "h100")),
            ("nobody has looked at the stop itself", "judge/h100.f.lyra/halt-later: stopped as it has to", lambda s: s["halt-later"]["checks"].pop("stops for the reason that it has to"), ("a100", "h100")),
            ("a stop without any number", "judge/h100.f.lyra/new-later: stopped as it has to", lambda s: s["new-later"].update(checks={}), ("a100", "h100"))):
        code, text = halted(change, cards)
        test(name, code == 1 and f"FAIL   {need}" in text and text.count("\nFAIL ") == 1, text)

    # two models of one card
    r = release()
    r["workflow/sff_ada.json"], r["release.json"]["ran_on"]["workflow/sff_ada"] = r.pop("workflow/rtx4080.json"), ADA
    del r["release.json"]["ran_on"]["judge/sff_ada.lyra"]
    r["judge/sff_ada.lyra.json"]["card"] = f"{ADA}, 580.159.04"
    code, text = gate(r)
    test("the verdict says which model it was", code == 0 and f"CARD       {ADA}: judge/sff_ada.lyra, workflow/sff_ada" in text and f"CARD       {SFF}: judge/sff_ada, " in text, text)
    for name, change in (("nobody says which model it was", lambda r: r["release.json"]["ran_on"].pop("workflow/sff_ada")), ("a model that doesn't count as this card", lambda r: r["release.json"]["ran_on"].update({"workflow/sff_ada": "NVIDIA RTX 5000 Ada Generation"})),
                         ("the receipt names another card", lambda r: r["workflow/sff_ada.json"].update(card="NVIDIA A100-SXM4-40GB, 580.159.04"))):
        other = json.loads(json.dumps(r))
        change(other)
        code, text = gate(other)
        test(name, code == 1 and "FAIL   workflow/sff_ada: card" in text and text.count("\nFAIL ") == 1, text)

    # what the engine only notes in its log
    note = "GMX5X_V79 step 1300: "
    for name, text, n in (("large forces", note + "\"a flag\" didn't come again when the same steps were repeated, but there are forces of 9000", 1), ("separate launches", note + "a flag. The same steps again, and the mesh gets separate launches", 1),
                          ("a step that had to begin again anyway", note + "\"a flag\" didn't come again. It came up when step 1311 had begun in a box that the plans weren't made for. That step begins again now, and this says nothing about the card", 1),
                          ("a repeat that has begun", note + "a flag; the same steps once more, to see whether it comes again", 0), ("a new box", note + "the box has changed, the plans are right for it, too", 0)):
        test(f"repeats that only the log knows: {name}", uncounted(f"x\n{text}\ny\n") == n and uncounted(f"{text}\n" * 2) == 2 * n, text)
    test("the counter knows the words of the patch", any("didn't come again. It came up when step " in q for q in SPEC["carry"]["source"]["new"]))

    r = release()
    del r["judge/v100.json"]["cases"]
    r["judge/v100.json"]["engine"] = 5
    test("a broken receipt never passes", gate(r)[0] != 0 and gate(r, shell=True)[0] != 0)
    print(f"{'FAIL' if bad else 'PASS'}: {bad} tests failed")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
