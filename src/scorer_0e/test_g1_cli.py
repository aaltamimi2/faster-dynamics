#!/usr/bin/env python3
"""The G-1 gate of phase 0E1 through the real command line of score_0e.py, with a real run: the neutral SC13 membrane with rings (job 179525) under the name SURF1149.

usage: test_g1_cli.py ARCHIVE SPRINT WORK CONFIG
  ARCHIVE  folder with runs/g1/MEM_NEUT_SC13/ and sprint/ from the raw archive of the job
  SPRINT   the driver's own compact.py and multiplicity.py (must equal the copies in ARCHIVE)
  WORK     a new folder;  CONFIG  the path file of selftest_0e.py
Exit code 0 = all five cases as expected.
"""
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

X, SPRINT, W, CFG = (Path(a).resolve() for a in sys.argv[1:5])
SC = Path(__file__).resolve().parent
V18 = SC.parent / "scorer_v18"
SHARED = V18 if (V18 / "opus_v73_scorer.py").exists() else SC.parent / "scorer_v15"      # after the commit, or in the working folder
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
for f in ("compact.py", "multiplicity.py"):
    assert sha(SPRINT / f) == sha(X / "sprint" / f), f


def load(p, name):
    s = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


sys.path.insert(0, str(SPRINT))
import compact  # noqa: E402
import multiplicity  # noqa: E402
cfg = json.loads(CFG.read_text())
judge, oracle = load(SHARED / "opus_v73_scorer.py", "opus_v73_scorer"), load(SHARED / "opus_v73_oracle.py", "opus_v73_oracle")
stock = {}
for k in ("g0", "no_dd", "fixtures"):
    d = stock[k] = W / f"stock_{k}"
    d.mkdir(parents=True)
    if (Path(cfg[k]) / "MEM_NEUT_SC13").exists():
        (d / "SURF1149").symlink_to(Path(cfg[k]) / "MEM_NEUT_SC13")
rd = X / "runs/g1/MEM_NEUT_SC13/rf/none"
raw = W / "raw"
raw.mkdir()
for e in json.loads((rd / "encoding.json").read_text()):
    p = rd / f"pairs-{e['step']}.npz"
    assert sha(p) == e["packed_sha256"] and sha(compact.decode(p, raw)) == e["raw_sha256"]
shutil.copyfile(rd / "mdrun.out", raw / "mdrun.out")
src = rd / "traj.trr" if (rd / "traj.trr").exists() else rd / "hits/traj.trr"
shutil.copyfile(src, raw / "traj.trr")
hits = W / "run/SURF1149/rf/none/hits"
hits.parent.mkdir(parents=True)
dump = next(p for p in (stock["g0"] / "SURF1149/rf/probe.dump",) if p.exists())
top = next(p for p in (stock["fixtures"] / "SURF1149/literal.top", stock["fixtures"] / "SURF1149/system.top") if p.exists())
multiplicity.convert(raw, judge.build_sysm(oracle, dump, top), hits, .02, json.loads((rd / "command.json").read_text())["arm"]["steps"], fault=None, compact=True)
print("rebuilt:", sorted(p.name for p in hits.iterdir())[:12], sum(p.stat().st_size for p in hits.rglob("*") if p.is_file()) // 10**6, "MB")
base = {"schema": "opus_v73_scorer_manifest/2", "phase": "0E1", "gpus": ["sm_89"], "engine": {"library_sha256": "selftest"}, "stock": {k: str(v) for k, v in stock.items()}}
arm = {"id": "SURF1149", "mode": "rf", "tier": "none", "gpu": "sm_89", "run": str(hits)}


def case(q):
    name, scorer, m = q
    f = W / f"{name}.json"
    f.write_text(json.dumps(m))
    r = subprocess.run([sys.executable, "-I", "-B", str(scorer), "g1", "--manifest", str(f), "--out", str(W / f"out_{name}"), "--cache", str(W / f"cache_{name}"), "--jobs", "1"], capture_output=True, text=True)
    g = W / f"out_{name}/g1_receipt.json"
    d = json.loads(g.read_text()) if g.exists() else None
    return name, r.returncode, d and d["summary"].get("gate_pass"), d and d["body"]["coverage"]["missing"], d and [(i.get("tag"), i.get("pass"), str(i.get("error") or i.get("exception") or "")[:160]) for i in d["items"]], d and d["summary"].get("phase"), (r.stderr or r.stdout)[-200:] if r.returncode not in (0, 1) else ""


own = SC / "score_0e.py"
cases = [("complete", own, dict(base, g1={"arms": [arm], "controls": [], "largest": ["SURF1149"]})),
         ("no_largest", own, dict(base, g1={"arms": [arm], "controls": []})),
         ("wrong_phase", own, dict(base, phase="0E3", g1={"arms": [arm], "controls": [], "largest": ["SURF1149"]})),
         ("charged_tier", own, dict(base, g1={"arms": [dict(arm, tier="rf")], "controls": [], "largest": ["SURF1149"]})),
         ("v18_alone", V18 / "opus_v73_scorer_v18.py", dict(base, g1={"arms": [arm], "controls": [], "largest": ["SURF1149"]}))]
want = {"complete": (0, True, []), "no_largest": (2, None, None), "wrong_phase": (1, False, [f"G-1 SURF103/{q}@sm_89" for q in ("rf/rf", "pme/direct", "pme/spme")]),
        "charged_tier": (1, False, ["G-1 SURF1149/rf/none@sm_89"]), "v18_alone": (2, None, None)}
bad = 0
with cf.ThreadPoolExecutor(3) as ex:
    for r in ex.map(case, cases):
        ok = r[1:4] == want[r[0]]
        bad += not ok
        print("ok " if ok else "BAD", r[0], f"exit {r[1]}, gate_pass {r[2]}, missing {r[3]}", r[6].strip())
print(f"{bad} wrong")
sys.exit(1 if bad else 0)
