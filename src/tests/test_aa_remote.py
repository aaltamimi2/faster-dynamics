"""Offline tests for src/aa_remote.py (VERA AA lease owner): a stateful fake vastai (exit-0 refusals as in CLI 1.14,
foreign rows present), and fake ssh/scp that map /root/aa onto a sandbox. Run: python3 -m pytest -q src/tests/test_aa_remote.py
"""
import itertools
import json
import math
import re
import threading
import signal
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import aa_remote as ar  # noqa: E402

FOREIGN = [{"id": 55500099, "label": "gmx5x_dev_c", "actual_status": "running"},
           {"id": 55500001, "label": "gmx5x_prod_w2a", "actual_status": "running"}]

FAKE_VAST = r'''#!/usr/bin/env python3
import json, os, re, sys
from pathlib import Path
P = Path(os.environ["FAKE_VAST_STATE"]); st = json.loads(P.read_text())
a = [x for x in sys.argv[1:] if x != "--raw"]
with open(os.environ["FAKE_VAST_LOG"], "a") as f:
    f.write(json.dumps(a) + "\n")
def save(): P.write_text(json.dumps(st))
def row(i):
    return next((r for r in st["instances"] if int(r["id"]) == int(i)), None)
if a[:2] == ["show", "user"]:
    print(json.dumps({"credit": st["credit"]}))
elif a[:2] == ["show", "instances"]:
    print(json.dumps({"instances": st["instances"]}))
elif a[:2] == ["show", "instance"]:
    r = row(a[2])
    if r is None:
        print("instance not found", file=sys.stderr); sys.exit(1)
    print(json.dumps({"instances": r}))
elif a[:2] == ["search", "offers"]:
    m = re.search(r"gpu_name=(\S+)", a[2] if len(a) > 2 else "")  # honor the model filter, as the CLI does
    print(json.dumps([o for o in st["offers"] if not m or o["gpu_name"] == m.group(1).replace("_", " ")]))
elif a[:2] == ["create", "instance"]:
    if st.get("create_refuse"):
        print(json.dumps({"success": False, "error": "no_such_ask"})); sys.exit(0)
    o = next(x for x in st["offers"] if int(x["id"]) == int(a[2]))
    ident = 70000000 + len(st["instances"])
    st["instances"].append({"id": ident, "label": a[a.index("--label") + 1], "actual_status": "running",
                            "intended_status": "running", "gpu_name": o["gpu_name"], "gpu_frac": 1.0, "num_gpus": 1,
                            "dph_total": o["dph_base"] + 0.002, "public_ipaddr": "192.0.2.10",
                            "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40022"}]}})
    save(); print(json.dumps({"success": True, "new_contract": ident}))
elif a[:2] == ["stop", "instance"]:
    if st.get("stop_refuse"):
        print("failed to stop instance %s: try again later" % a[2]); sys.exit(0)
    r = row(a[2]); r["actual_status"] = "exited"; r["intended_status"] = "stopped"; save()
    print("stopping instance %s." % a[2])
elif a[:2] == ["start", "instance"]:
    if st.get("start_refuse"):
        print("failed to start instance %s: Required resources are currently unavailable" % a[2]); sys.exit(0)
    r = row(a[2]); r["actual_status"] = "running"; r["intended_status"] = "running"; save()
    print("starting instance %s." % a[2])
elif a[:2] == ["destroy", "instance"]:
    if st.get("destroy_refuse"):
        print("failed to destroy instance %s" % a[2]); sys.exit(0)
    if not st.get("destroy_linger"):  # linger: accepted, but the row stays listed (gone x2 must catch it)
        st["instances"] = [r for r in st["instances"] if int(r["id"]) != int(a[2])]; save()
    print("destroying instance %s." % a[2])
else:
    print("unknown " + " ".join(a), file=sys.stderr); sys.exit(2)
'''

FAKE_SSH = r'''#!/usr/bin/env python3
import os, sys
from pathlib import Path
argv = sys.argv[1:]
def opt(name):
    for i, a in enumerate(argv[:-1]):
        if a == "-o" and argv[i + 1].startswith(name + "="):
            return argv[i + 1].split("=", 1)[1]
    return None
cpath, cmaster = opt("ControlPath"), opt("ControlMaster")
if "-O" in argv:  # control command to the master socket
    op = argv[argv.index("-O") + 1]
    if op == "exit" and cpath:
        Path(cpath).unlink(missing_ok=True)
    sys.exit(0 if cpath and (op == "exit" or Path(cpath).exists()) else 255)
if cpath and cmaster == "no":  # multiplexed over the master: no new handshake
    if not Path(cpath).exists():
        sys.stderr.write("Control socket connect: No such file or directory\n")
        sys.exit(255)
    dies = os.environ.get("FAKE_SSH_MASTER_DIES_FILE")  # streams left before the master connection drops
    if dies and Path(dies).exists():
        left = int(Path(dies).read_text())
        if left <= 0:
            Path(cpath).unlink(missing_ok=True)
            Path(dies).unlink()
            sys.stderr.write("mux_client_request_session: read from master failed: Broken pipe\n")
            sys.exit(255)
        Path(dies).write_text(str(left - 1))
else:  # a new connection: the live host refused handshakes past some count
    hs = os.environ.get("FAKE_SSH_HANDSHAKES")
    if hs:
        n = (int(Path(hs).read_text() or 0) if Path(hs).exists() else 0) + 1
        Path(hs).write_text(str(n))
        if n > int(os.environ.get("FAKE_SSH_HANDSHAKES_MAX", "1000000")):
            sys.stderr.write("kex_exchange_identification: Connection closed by remote host\n")
            sys.exit(255)
if "-N" in argv:  # the master: authenticated, then backgrounded (-f)
    if cmaster == "yes" and cpath:
        Path(cpath).write_text("master")
    sys.exit(0)
cmd = argv[-1].replace("/root/aa", os.environ["FAKE_REMOTE_ROOT"])
flaky, budget = os.environ.get("FAKE_SSH_FLAKY"), os.environ.get("FAKE_SSH_FLAKY_FILE")
if flaky and budget and flaky in cmd and int(Path(budget).read_text() or 0) > 0:  # live M0: refused mid-pull
    Path(budget).write_text(str(int(Path(budget).read_text()) - 1))
    sys.stderr.write("kex_exchange_identification: Connection closed by remote host\n")
    sys.exit(255)
os.execvp("bash", ["bash", "-c", cmd])
'''

FAKE_SCP = r'''#!/usr/bin/env python3
import os, shutil, sys
src, dst = sys.argv[-2], sys.argv[-1].split(":", 1)[1].replace("/root/aa", os.environ["FAKE_REMOTE_ROOT"])
os.makedirs(os.path.dirname(dst), exist_ok=True)
shutil.copyfile(src, dst)
'''


FAKE_NVSMI = r'''#!/usr/bin/env python3
import os, sys, time
from datetime import datetime, timezone
# the launch's time-zone check only (never a GPU query: no GPU binary runs on this machine)
if not any(a == "--query-gpu=timestamp" for a in sys.argv[1:]):
    print("fake nvidia-smi: --query-gpu=timestamp only", file=sys.stderr); sys.exit(9)
if os.environ.get("FAKE_NVSMI_WARN"):  # some drivers print warnings on stdout before the values
    print("WARNING: infoROM is corrupted at gpu 0000:01:00.0")
t = time.time() + float(os.environ.get("FAKE_NVSMI_SHIFT_S", "0"))  # a driver stamping another zone
print(datetime.fromtimestamp(t, timezone.utc).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3])
'''


def offer(i, gpu="RTX 4090", dph=0.33, **kw):
    o = {"id": i, "gpu_name": gpu, "compute_cap": 890, "num_gpus": 1, "gpu_frac": 1.0, "verification": "verified",
         "rentable": True, "rented": False, "is_bid": False, "public_ipaddr": f"198.51.100.{i % 200}",
         "cpu_name": "AMD EPYC 7B13", "cpu_cores_effective": 16, "cpu_ram": 65536, "disk_space": 200,
         "duration": 30 * 86400, "cuda_max_good": 12.8, "reliability": 0.99, "direct_port_count": 4,
         "inet_up_cost": 0.005, "dph_base": dph, "storage_cost": 0.1, "geolocation": "Somewhere, XX"}
    o.update(kw)
    return o


@pytest.fixture
def env(tmp_path, monkeypatch):
    bins = tmp_path / "bin"
    bins.mkdir()
    for name, body in (("vastai", FAKE_VAST), ("ssh", FAKE_SSH), ("scp", FAKE_SCP)):
        (bins / name).write_text(body)
        (bins / name).chmod(0o755)
    vmbin = tmp_path / "vmbin"  # first on PATH for the fake VM's shell: the host's real nvidia-smi never runs
    vmbin.mkdir()
    (vmbin / "nvidia-smi").write_text(FAKE_NVSMI)
    (vmbin / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", f"{vmbin}{os.pathsep}{os.environ.get('PATH', '')}")
    assert shutil.which("nvidia-smi") == str(vmbin / "nvidia-smi")
    state = {"credit": 14.24, "instances": [dict(r) for r in FOREIGN],
             "offers": [offer(101, dph=0.36), offer(102, gpu="RTX 4080S", dph=0.25), offer(103, dph=0.45)]}
    (tmp_path / "vast.json").write_text(json.dumps(state))
    lease = {"track": "AA-GPU-KERNEL", "owner": "VERA (0.3)", "label_prefix": "gmx5x_aa_", "max_active_gpus": 1,
             "budget_cap_usd": 7.5, "stock_subcap_usd": 0.35, "shared_credit_floor_usd": 3.0,
             "shared_credit_pause_while_w2a_usd": 4.0, "r_quota_gb": 10.0, "active_instance": None, "spent_usd": 0.0,
             "stock_spent_usd": 0.0, "history": []}
    (tmp_path / "lease.json").write_text(json.dumps(lease))
    remote = tmp_path / "remote"
    remote.mkdir()
    gates = tmp_path / "gates"
    gates.mkdir()
    (gates / "p0_gate.md").write_text("AA-P0 passed\n")
    monkeypatch.setenv("FAKE_VAST_STATE", str(tmp_path / "vast.json"))
    monkeypatch.setenv("FAKE_VAST_LOG", str(tmp_path / "vast_calls.jsonl"))
    monkeypatch.setenv("FAKE_REMOTE_ROOT", str(remote))
    for k, v in (("VASTAI", str(bins / "vastai")), ("SSH", str(bins / "ssh")), ("SCP", str(bins / "scp")),
                 ("LEASE_PATH", tmp_path / "lease.json"), ("RUN", tmp_path / "run"), ("R_DEST", tmp_path / "rdest"),
                 ("GATE_DIRS", (gates,)), ("SSH_KEY", tmp_path / "nokey"),
                 ("FOREIGN_IDS", frozenset({55500099})), ("BLACKLIST", frozenset({"198.51.100.103"}))):
        monkeypatch.setattr(ar, k, v)
    (tmp_path / "rdest").mkdir()
    monkeypatch.setattr(ar.time, "sleep", lambda s: None)
    return {"tmp": tmp_path, "state": tmp_path / "vast.json", "remote": remote, "gate": gates / "p0_gate.md"}


def vast_calls(e):
    p = e["tmp"] / "vast_calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def set_state(e, **kw):
    st = json.loads(e["state"].read_text())
    st.update(kw)
    e["state"].write_text(json.dumps(st))


def create(e, *extra):
    return ar.main(["create", "--gate", str(e["gate"]), "--execute", "--stock-session", *extra])


# ------------------------------------------------------------------------------------------------ pure logic
def test_offer_checks_and_ranking(monkeypatch):
    monkeypatch.setattr(ar, "BLACKLIST", frozenset({"198.51.100.103"}))
    offers = [offer(1, dph=0.36), offer(2, gpu="RTX 4080S", dph=0.25), offer(3, dph=0.45), offer(4, gpu_frac=0.5),
              offer(5, public_ipaddr="198.51.100.103"), offer(6, cpu_name="13th Gen Intel(R) Core(TM) i9-13900K"),
              offer(7, verification="unverified"), offer(8, gpu="RTX 3090", compute_cap=860),
              offer(9, cpu_cores_effective=8), offer(10, inet_up_cost=0.2), offer(11, is_bid=True)]
    passing, rejected = ar.rank_offers(offers)
    assert [p[2] for p in passing] == [1, 2]  # 4090 preferred over the cheaper 4080S tier
    assert rejected == {"price": 1, "unshared": 1, "not_blacklisted": 1, "non_hybrid": 1, "verified": 1,
                        "gpu_model": 1, "vcpu": 1, "egress": 1, "on_demand": 1}
    s = ar.sanitize_offer(passing[0][0], passing[0][3])
    assert "public_ipaddr" not in json.dumps(s) and "198.51" not in json.dumps(s)


def test_spend_stock_and_thresholds():
    t0 = 1_800_000_000
    u = ar.fmt_utc
    lease = {"history": [{"cost_usd": 0.5, "stock_usd": 0.1}], "active_instance": {
        "dph_total": 0.40, "storage_dph": 0.01, "network_usd": 0.02,
        "segments": [{"state": "running", "start_utc": u(t0), "end_utc": u(t0 + 3600)},
                     {"state": "stopped", "start_utc": u(t0 + 3600), "end_utc": u(t0 + 3 * 3600)}],
        "stock_windows": [{"start_utc": u(t0), "end_utc": u(t0 + 1800)}]}}
    assert ar.spend_estimate(lease, t0 + 4 * 3600) == pytest.approx(0.5 + 0.40 + 0.02 + 0.02)
    assert ar.stock_spend(lease, t0 + 4 * 3600) == pytest.approx(0.1 + 0.20)
    base = {"shared_credit_floor_usd": 3.0, "shared_credit_pause_while_w2a_usd": 4.0}
    assert ar.credit_thresholds(base) == {"floor": 3.0, "pause": 4.0, "start_min": 4.5}
    assert ar.credit_thresholds(dict(base, w2a_finished_utc="x"))["pause"] == 3.2


def test_worker_deadline_from_stock_subcap():
    now = 1_800_000_000
    lease = {"stock_subcap_usd": 0.35, "budget_cap_usd": 7.5, "history": [], "active_instance": {
        "dph_total": 0.40, "storage_dph": 0.0,
        "segments": [{"state": "running", "start_utc": ar.fmt_utc(now - 600)}],
        "stock_windows": [{"start_utc": ar.fmt_utc(now - 600)}]}}
    d = ar.worker_deadline(lease, now)
    assert d - now == pytest.approx((0.35 - 0.40 / 6 - ar.STOCK_TEARDOWN_USD) / 0.40 * 3600, rel=1e-6)
    lease["active_instance"]["segments"][0]["start_utc"] = ar.fmt_utc(now - 3600)
    lease["active_instance"]["stock_windows"][0]["start_utc"] = ar.fmt_utc(now - 3600)
    with pytest.raises(ar.AaError):
        ar.worker_deadline(lease, now)


def test_search_queries_each_model_and_dedupes(env):
    offers = ar.search_offers()
    assert sorted(int(o["id"]) for o in offers) == [101, 102, 103]  # 4090 x2 + 4080S, each once
    qs = [c[2] for c in vast_calls(env) if c[:2] == ["search", "offers"]]
    assert len(qs) == len(ar.GPU_PRICE_CAPS) and any("gpu_name=RTX_4090" in q for q in qs)
    assert all("--limit" in c for c in vast_calls(env) if c[:2] == ["search", "offers"])


def test_acceptance_lines_are_exact():
    assert ar.accepted("starting instance 7.\n", "starting", 7)
    assert not ar.accepted("failed to start instance 7: unavailable\n", "starting", 7)
    assert not ar.accepted("starting instance 77.\n", "starting", 7)


# ------------------------------------------------------------------------------------------------ lifecycle
def test_create_guards(env):
    outside = env["tmp"] / "elsewhere.md"
    outside.write_text("x")
    assert ar.main(["create", "--gate", str(outside), "--execute"]) == 2
    set_state(env, credit=4.3)
    assert create(env) == 2  # below pause 4.00 + 0.50
    set_state(env, credit=14.24)
    assert ar.main(["create", "--gate", str(env["gate"]), "--label", "gmx5x_prod_x", "--execute"]) == 2
    assert ar.main(["create", "--gate", str(env["gate"])]) == 0  # dry run
    assert not any(c[:2] == ["create", "instance"] for c in vast_calls(env))


def test_create_execute_records_lease_and_refuses_second(env):
    assert create(env) == 0
    lease = json.loads(ar.LEASE_PATH.read_text())
    a = lease["active_instance"]
    assert a["label"] == "gmx5x_aa_g1" and a["gpu_name"] == "RTX 4090" and a["offer_id"] == 101
    assert a["stock_windows"] and a["segments"][0]["state"] == "running" and a["gate"]["sha256"]
    assert create(env) == 2  # lease already active
    calls = vast_calls(env)
    assert [c for c in calls if c[:2] == ["create", "instance"]] and not any(
        str(f["id"]) in c for c in calls for f in FOREIGN)


def test_create_refused_records_nothing(env):
    set_state(env, create_refuse=True)
    assert create(env) == 2
    assert json.loads(ar.LEASE_PATH.read_text())["active_instance"] is None


def test_stop_start_and_exit0_refusal(env):
    assert create(env) == 0
    assert ar.main(["stop", "--reason", "test"]) == 0
    lease = json.loads(ar.LEASE_PATH.read_text())
    segs = lease["active_instance"]["segments"]
    assert [s["state"] for s in segs] == ["running", "stopped"] and segs[0]["end_utc"]
    assert lease["active_instance"]["stock_windows"][0]["end_utc"]  # stop closes the stock window
    set_state(env, stop_refuse=True)  # exit-0 stop refusal on an already-stopped VM: it must not read as accepted
    assert ar.main(["stop", "--reason", "cancel queued start"]) == 2
    assert len(json.loads(ar.LEASE_PATH.read_text())["active_instance"]["segments"]) == 2
    set_state(env, stop_refuse=False)
    set_state(env, start_refuse=True)
    assert ar.main(["start", "--reason", "resume"]) == 2  # exit-0 refusal is a refusal
    assert len(json.loads(ar.LEASE_PATH.read_text())["active_instance"]["segments"]) == 2
    set_state(env, start_refuse=False, credit=4.2)
    assert ar.main(["start", "--reason", "resume"]) == 2  # credit below start minimum
    set_state(env, credit=14.0)
    assert ar.main(["start", "--reason", "resume"]) == 0
    assert json.loads(ar.LEASE_PATH.read_text())["active_instance"]["segments"][-1]["state"] == "running"


STUB_BENCH = r"""import json, os, sys, time
from pathlib import Path
cmd = sys.argv[1]
root = Path(sys.argv[sys.argv.index("--root") + 1])
if cmd == "deadman" and not (root / "state" / "lease_id").is_file():
    sys.exit(0)  # the real deadman disarms (writes deadman.json, exits) without a lease_id naming this container
if cmd in ("worker", "deadman"):  # stay alive the way the real worker and deadman do
    (root / "state" / (cmd + ".stubpid")).write_text(str(os.getpid()))
    time.sleep(30)
    sys.exit(0)
if cmd == "probe":
    dm = root / "state" / "deadman.stubpid"
    try:
        os.kill(int(dm.read_text()), 0)
        dm_alive = True
    except (OSError, ValueError):
        dm_alive = False
    print(json.dumps({"state": "running", "phase": "stub", "alive": True, "deadman_alive": dm_alive}))
    sys.exit(0)
sys.exit(3)
"""


def test_launch_returns_while_worker_runs_after_stock_reopen(env):
    """Live 2026-12-20: (1) a backgrounded `cd && cmd &` list held ssh open until the deadman exited (launch timed
    out after 60 s); (2) stop closes the stock window, so relaunching M0 needs start --stock-session."""
    assert create(env) == 0
    remote = env["remote"]
    (remote / "state").mkdir()
    ident = json.loads(ar.LEASE_PATH.read_text())["active_instance"]["id"]
    (remote / "state" / "lease_id").write_text(f"{ident}\n")  # what the M0 stage writes (the deadman arms on it)
    (remote / "aa_bench.py").write_text(STUB_BENCH)
    assert ar.main(["stop", "--reason", "zero idle"]) == 0
    assert ar.main(["start", "--reason", "plain resume"]) == 0
    assert ar.main(["launch"]) == 2  # M0 launch needs an open stock window
    assert ar.main(["stop", "--reason", "zero idle"]) == 0
    assert ar.main(["start", "--reason", "resume M0", "--stock-session"]) == 0
    wins = json.loads(ar.LEASE_PATH.read_text())["active_instance"]["stock_windows"]
    assert len(wins) == 2 and wins[0]["end_utc"] and not wins[1].get("end_utc")
    pids = [remote / "state" / "worker.stubpid", remote / "state" / "deadman.stubpid"]
    try:
        t0 = time.monotonic()
        assert ar.main(["launch"]) == 0
        assert time.monotonic() - t0 < 20.0  # returned while both stubs still run (they sleep 30 s)
        end = time.monotonic() + 10.0
        while not all(p.exists() for p in pids) and time.monotonic() < end:
            threading.Event().wait(0.1)
        assert all(p.exists() for p in pids)
        launch = json.loads((ar.RUN / "launch.json").read_text())
        assert ar.parse_utc(launch["deadline_utc"]) > time.time()
        assert abs(launch["vm_clock"]["offset_s"]) < 2.0 and re.fullmatch(r"[+-]\d{4}", launch["vm_tz"]["vm_tz"])
        assert abs(ar.parse_utc(launch["deadline_vm_utc"]) - ar.parse_utc(launch["deadline_utc"])) <= 2.0
    finally:
        for p in pids:
            if p.exists():
                try:
                    os.kill(int(p.read_text()), signal.SIGTERM)
                except (ProcessLookupError, ValueError):
                    pass


def test_label_mismatch_refused(env):
    assert create(env) == 0
    st = json.loads(env["state"].read_text())
    for r in st["instances"]:
        if r["label"] == "gmx5x_aa_g1":
            r["label"] = "gmx5x_prod_w2a"
    env["state"].write_text(json.dumps(st))
    assert ar.main(["stop", "--reason", "x"]) == 2
    assert not any(c[:2] == ["stop", "instance"] for c in vast_calls(env))


def test_destroy_requires_readback_then_gone_twice(env):
    assert create(env) == 0
    assert ar.main(["destroy", "--reason", "close", "--confirm-label", "gmx5x_aa_g1"]) == 2  # empty archive
    (ar.R_DEST / "m0").mkdir(parents=True)
    (ar.R_DEST / "m0" / "a.txt").write_text("hello\n")
    ar._r_record("m0/a.txt", 6, ar.sha256_file(ar.R_DEST / "m0" / "a.txt"), ar.sha256_file(ar.R_DEST / "m0" / "a.txt"))
    assert ar.main(["destroy", "--reason", "close", "--confirm-label", "gmx5x_aa_x"]) == 2  # wrong label
    set_state(env, destroy_refuse=True)
    assert ar.main(["destroy", "--reason", "close", "--confirm-label", "gmx5x_aa_g1"]) == 2
    set_state(env, destroy_refuse=False, destroy_linger=True)
    assert ar.main(["destroy", "--reason", "close", "--confirm-label", "gmx5x_aa_g1"]) == 2  # still listed
    lease = json.loads(ar.LEASE_PATH.read_text())
    assert lease["active_instance"] and not any(h.get("destroyed") for h in lease["history"])
    set_state(env, destroy_linger=False)
    assert ar.main(["destroy", "--reason", "close", "--confirm-label", "gmx5x_aa_g1"]) == 0
    lease = json.loads(ar.LEASE_PATH.read_text())
    assert lease["active_instance"] is None and lease["history"][-1]["destroyed"] and lease["history"][-1]["cost_usd"] >= 0
    st = json.loads(env["state"].read_text())
    assert {r["id"] for r in st["instances"]} == {f["id"] for f in FOREIGN}  # foreign rows untouched


# ------------------------------------------------------------------------------------------------ remote / watch
def put_outbox(remote, files):
    ob = remote / "outbox"
    rows = []
    for rel, data in files.items():
        p = ob / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        rows.append(f"{rel}\t{len(data)}\t{ar.sha256_file(p)}")
    (ob / "MANIFEST.tsv").write_text("\n".join(rows) + "\n")


def test_destroy_without_readback_needs_neon_waiver_and_a_down_vm(env):
    """Live 2026-12-20: a stopped VM lost its GPU (start refused) before anything was pulled, so the readback gate can
    never pass; only NEON's written waiver naming the label may destroy it, and never while it runs."""
    assert create(env) == 0
    dz = ["destroy", "--reason", "host lost", "--confirm-label", "gmx5x_aa_g1"]
    assert ar.main(dz) == 2  # running and nothing read back
    gates = env["gate"].parent
    vague = gates / "neon_vague.md"
    vague.write_text("ok to destroy it\n")
    good = gates / "neon_waiver.md"
    good.write_text("NEON: authorize destroy of gmx5x_aa_g1 without R: readback (attempt-1 files only).\n")
    assert ar.main(dz + ["--no-readback-auth", str(good)]) == 2  # still running: pull + readback instead
    assert ar.main(["stop", "--reason", "zero idle"]) == 0
    assert ar.main(dz) == 2  # stopped, but no readback and no waiver
    assert ar.main(dz + ["--no-readback-auth", str(vague)]) == 2  # waiver must name the label + without readback
    outside = env["tmp"] / "not_a_gate.md"
    outside.write_text(good.read_text())
    assert ar.main(dz + ["--no-readback-auth", str(outside)]) == 2  # only gate-dir notes count
    assert ar.main(dz + ["--no-readback-auth", str(good)]) == 0
    lease = json.loads(ar.LEASE_PATH.read_text())
    h = lease["history"][-1]
    assert lease["active_instance"] is None and h["readback_files"] == 0
    assert h["readback_waiver"]["sha256"] == ar.sha256_file(good)
    assert any(c[:2] == ["destroy", "instance"] for c in vast_calls(env))


def test_put_verifies_and_skips_present(env):
    assert create(env) == 0
    src = env["tmp"] / "f.txt"
    src.write_text("payload\n")
    rem = ar.Remote()
    sha = ar.sha256_file(src)
    assert rem.put(src, "/root/aa/in/f.txt", sha) == "uploaded"
    assert (env["remote"] / "in" / "f.txt").read_text() == "payload\n"
    assert rem.put(src, "/root/aa/in/f.txt", sha) == "present"
    with pytest.raises(ar.AaError):
        rem.put(src, "/root/aa/../etc/x", sha)
    with pytest.raises(ar.AaError):
        rem.put(src, "/root/aa/in/g.txt", "0" * 64)


def test_watch_pulls_reads_back_and_stops(env):
    assert create(env) == 0
    remote = env["remote"]
    shutil.copyfile(SRC / "aa_bench.py", remote / "aa_bench.py")
    (remote / "state").mkdir()
    (remote / "state" / "status.json").write_text(json.dumps({"state": "done", "pid": 0, "phase": "finished"}))
    put_outbox(remote, {"results/m0_results.json": b'{"state": "done"}\n', "legs/001/leg.log.gz": b"\x1f\x8b" + b"x" * 50})
    ar.write_json(ar.RUN / "launch.json", {"horizon_utc": ar.fmt_utc(time.time() + 3600)})
    out = ar.watch(0.0, clock=lambda c=itertools.count(time.time(), 1000.0): next(c))
    assert out["reason"].startswith("worker done") and out["pulled"]["files"] == 2 and out["readback_bad"] == []
    assert (ar.R_DEST / "m0" / "results" / "m0_results.json").read_bytes() == b'{"state": "done"}\n'
    assert (ar.RUN / "m0" / "results" / "m0_results.json").exists()  # small result kept locally
    assert not (ar.RUN / "m0" / "legs").exists()
    lease = json.loads(ar.LEASE_PATH.read_text())
    assert lease["active_instance"]["segments"][-1]["state"] == "stopped"
    assert (remote / "state" / ".local_heartbeat").exists()
    assert ar.main(["readback"]) == 0
    assert ar.main(["destroy", "--reason", "close", "--confirm-label", "gmx5x_aa_g1"]) == 0


def test_watch_credit_emergency_stops_without_pull(env):
    assert create(env) == 0
    (env["remote"] / "state").mkdir()
    ar.write_json(ar.RUN / "launch.json", {"horizon_utc": ar.fmt_utc(time.time() + 3600)})
    set_state(env, credit=3.9)
    out = ar.watch(0.0, clock=lambda c=itertools.count(time.time(), 1000.0): next(c))
    assert "credit" in out["reason"] and out["pulled"] is None
    assert json.loads(ar.LEASE_PATH.read_text())["active_instance"]["segments"][-1]["state"] == "stopped"


def test_stream_to_r_rejects_bad_digest(env):
    src = env["tmp"] / "blob"
    src.write_bytes(b"abc")
    with pytest.raises(ar.AaError):
        ar.stream_to_r(["cat", str(src)], "m0/blob", "0" * 64, 3)
    assert not (ar.R_DEST / "m0" / "blob").exists() and not (ar.R_DEST / "m0" / "blob.part").exists()
    sha = ar.sha256_file(src)
    assert ar.stream_to_r(["cat", str(src)], "m0/blob", sha, 3) == "copied"
    assert ar.stream_to_r(["cat", str(src)], "m0/blob", sha, 3) == "present"
    assert ar.readback_all()["bad"] == []



# ------------------------------------------------------------------------------------------------ M1+ suite legs
def suite_vm(env):
    """M0 leftovers on the fake VM (inputs, stock build, start trr.gz) plus a plan_m1.json that pins them."""
    remote = env["remote"]
    vmfiles = {"in/w7018/w7018.gro": b"w7018 gro\n", "outbox/step0/w7018/gpu_a/s0.trr.gz": b"\x1f\x8bstart",
               "stock/bin/gmx": b"#!/bin/sh\n", "stock/lib/libgromacs.so.11.0.0": b"lib"}
    for rel, data in vmfiles.items():
        (remote / rel).parent.mkdir(parents=True, exist_ok=True)
        (remote / rel).write_bytes(data)
    sha = {rel: ar.sha256_file(remote / rel) for rel in vmfiles}
    files = [{"rel": r, "sha256": ar.sha256_file(SRC / r[4:]), "size": (SRC / r[4:]).stat().st_size}
             for r in ("src/aa_trr_io.hpp", "src/aa_run_m1_suite.sh")]
    plan = {"schema": "vera.aa.suite/1", "kind": "suite", "tag": "m1", "files": files,
            "tool_sha256": ar.sha256_file(SRC / "aa_bench.py"),
            "inputs": {"../in/w7018/w7018.gro": sha["in/w7018/w7018.gro"]}, "inputs_dir": "../in/w7018",
            "gro": "w7018.gro", "start": {"rel": "../outbox/step0/w7018/gpu_a/s0.trr.gz",
                                         "m0_rel": "step0/w7018/gpu_a/s0.trr.gz",
                                         "sha256": sha["outbox/step0/w7018/gpu_a/s0.trr.gz"], "size": 7},
            "stock": {"dir": "../stock", "so": "11", "gmx_sha256": sha["stock/bin/gmx"],
                      "lib_sha256": sha["stock/lib/libgromacs.so.11.0.0"]},
            "suite": {"script": "src/aa_run_m1_suite.sh", "timeout_s": 1800.0, "env": {"AA_NVCC_ARCH": "sm_89"}}}
    ar.RUN.mkdir(parents=True, exist_ok=True)
    ar.write_json(ar.RUN / "plan_m1.json", plan)
    return remote


STUB_BENCH_LIVE = r"""import json, os, sys, time
from pathlib import Path
cmd = sys.argv[1]
root = Path(sys.argv[sys.argv.index("--root") + 1])
st = root / "state"
def alive(name):
    try:
        os.kill(int((st / (name + ".stubpid")).read_text()), 0)
        return True
    except (OSError, ValueError):
        return False
if cmd in ("worker", "deadman"):
    (st / (cmd + ".stubpid")).write_text(str(os.getpid()))
    if cmd == "worker":
        (st / "status.json").write_text(json.dumps({"state": "running"}))
    time.sleep(30)
    sys.exit(0)
if cmd == "probe":
    s = json.loads((st / "status.json").read_text()).get("state") if (st / "status.json").exists() else "absent"
    print(json.dumps({"state": s, "phase": "stub", "alive": alive("worker"), "deadman_alive": alive("deadman")}))
    sys.exit(0)
sys.exit(3)
"""


def test_suite_relaunch_needs_fresh_after_an_ended_worker_and_keeps_the_old_run(env):
    """Live M0-S0 2026-12-20 09:55Z: the s0 worker ended in error before its first leg. Relaunching that run root
    moves the old run aside (M0's --fresh), only after it ended and never while its worker or deadman lives."""
    assert create(env) == 0
    remote = suite_vm(env)
    assert ar.main(["stage", "--tag", "m1"]) == 0
    assert ar.main(["stop", "--reason", "M0 done"]) == 0
    assert ar.main(["start", "--reason", "M1 engine suite"]) == 0
    m1 = remote / "m1"
    (m1 / "aa_bench.py").write_text(STUB_BENCH_LIVE)
    for d in ("work", "outbox"):
        (m1 / d).mkdir(exist_ok=True)
        (m1 / d / "old.txt").write_text("old run")
    (m1 / "state" / "status.json").write_text(json.dumps({"state": "error"}))
    assert ar.main(["launch", "--tag", "m1"]) == 2  # an ended run without --fresh: refused
    (m1 / "state" / "status.json").write_text(json.dumps({"state": "running"}))
    assert ar.main(["launch", "--tag", "m1", "--fresh"]) == 2  # 'running' with no live process (VM stopped mid-run)
    (m1 / "state" / "status.json").write_text(json.dumps({"state": "error"}))
    pids = [m1 / "state" / "worker.stubpid", m1 / "state" / "deadman.stubpid"]
    holder = subprocess.Popen(["sleep", "30"])
    try:
        pids[1].write_text(str(holder.pid))  # the old run's deadman still lives
        assert ar.main(["launch", "--tag", "m1", "--fresh"]) == 2
        assert (m1 / "work" / "old.txt").exists()  # nothing moved on a refusal
        holder.kill()
        holder.wait()
        assert ar.main(["launch", "--tag", "m1", "--fresh"]) == 0
        moved = [p.name for p in m1.iterdir()] + [p.name for p in (m1 / "state").iterdir()]
        for stem in ("work", "outbox", "status.json"):
            olds = [n for n in moved if n.startswith(stem + ".old-")]
            assert len(olds) == 1, (stem, moved)
        assert (m1 / [n for n in moved if n.startswith("work.old-")][0] / "old.txt").read_text() == "old run"
        assert not (m1 / "work" / "old.txt").exists()
        assert json.loads((m1 / "state" / "status.json").read_text())["state"] == "running"
        assert ar.main(["launch", "--tag", "m1", "--fresh"]) == 2  # never over a running worker
    finally:
        holder.kill()
        for p in pids:
            if p.exists():
                try:
                    os.kill(int(p.read_text()), signal.SIGTERM)
                except (ProcessLookupError, ValueError):
                    pass


def test_suite_stage_verifies_vm_state_and_launch_is_engine_only(env):
    assert create(env) == 0  # M0 style: stock window open
    remote = suite_vm(env)
    assert ar.main(["stage", "--tag", "m1"]) == 0
    m1 = remote / "m1"
    ident = json.loads(ar.LEASE_PATH.read_text())["active_instance"]["id"]
    assert (m1 / "state" / "lease_id").read_text().strip() == str(ident)  # live M1: else the deadman disarms
    assert (m1 / "aa_bench.py").read_bytes() == (SRC / "aa_bench.py").read_bytes()
    assert (m1 / "in" / "plan_m1.json").exists() and (m1 / "src" / "aa_trr_io.hpp").exists()
    assert ar.main(["launch", "--tag", "m1"]) == 2  # the M0 stock window is still open
    assert ar.main(["stop", "--reason", "M0 done"]) == 0
    assert ar.main(["start", "--reason", "M1 engine suite"]) == 0  # no --stock-session
    (m1 / "aa_bench.py").write_text(STUB_BENCH)
    pids = [m1 / "state" / "worker.stubpid", m1 / "state" / "deadman.stubpid"]
    try:
        t0 = time.monotonic()
        assert ar.main(["launch", "--tag", "m1"]) == 0
        assert time.monotonic() - t0 < 20.0
        end = time.monotonic() + 10.0
        while not all(p.exists() for p in pids) and time.monotonic() < end:
            threading.Event().wait(0.1)
        assert all(p.exists() for p in pids)
        rec = json.loads((ar.RUN / "launch_m1.json").read_text())
        assert rec["tag"] == "m1" and ar.parse_utc(rec["deadline_utc"]) > time.time()
        assert not (ar.RUN / "launch.json").exists()  # the M0 record is never touched
        lease = json.loads(ar.LEASE_PATH.read_text())
        assert len(lease["active_instance"]["stock_windows"]) == 1  # engine legs open no stock window
    finally:
        for p in pids:
            if p.exists():
                try:
                    os.kill(int(p.read_text()), signal.SIGTERM)
                except (ProcessLookupError, ValueError):
                    pass
    (m1 / "state" / "status.json").write_text(json.dumps({"state": "running", "pid": 0}))
    assert ar.main(["launch", "--tag", "m1"]) == 2  # never over a worker that ran here


def test_suite_stage_refuses_changed_vm_state_or_sources(env):
    assert create(env) == 0
    remote = suite_vm(env)
    (remote / "outbox" / "step0" / "w7018" / "gpu_a" / "s0.trr.gz").write_bytes(b"\x1f\x8bother")
    assert ar.main(["stage", "--tag", "m1"]) == 2
    remote = suite_vm(env)
    plan = json.loads((ar.RUN / "plan_m1.json").read_text())
    plan["files"][0]["sha256"] = "0" * 64
    ar.write_json(ar.RUN / "plan_m1.json", plan)
    assert ar.main(["stage", "--tag", "m1"]) == 2
    assert ar.main(["stage", "--tag", "m9"]) == 2


def test_suite_watch_pulls_its_own_root_and_stops(env):
    assert create(env) == 0
    remote = env["remote"]
    m1 = remote / "m1"
    (m1 / "state").mkdir(parents=True)
    shutil.copyfile(SRC / "aa_bench.py", m1 / "aa_bench.py")
    (m1 / "state" / "status.json").write_text(json.dumps({"state": "done", "pid": 0, "phase": "finished"}))
    put_outbox(m1, {"results/m1_results.json": b'{"state": "done", "tag": "m1"}\n', "m1/g1_nve/energy.csv": b"s,t\n"})
    put_outbox(remote, {"results/m0_results.json": b'{"state": "done"}\n'})  # M0's outbox must not be re-pulled
    ar.write_json(ar.RUN / "launch_m1.json", {"horizon_utc": ar.fmt_utc(time.time() + 3600)})
    out = ar.watch(0.0, tag="m1", clock=lambda c=itertools.count(time.time(), 1000.0): next(c))
    assert out["reason"].startswith("worker done") and out["pulled"]["files"] == 2 and out["readback_bad"] == []
    assert (ar.R_DEST / "m1" / "results" / "m1_results.json").exists()
    assert (ar.R_DEST / "m1" / "m1" / "g1_nve" / "energy.csv").read_bytes() == b"s,t\n"
    assert not (ar.R_DEST / "m0").exists() and not (ar.R_DEST / "m1" / "results" / "m0_results.json").exists()
    assert (ar.RUN / "probe_m1.json").exists() and (m1 / "state" / ".local_heartbeat").exists()
    assert json.loads(ar.LEASE_PATH.read_text())["active_instance"]["segments"][-1]["state"] == "stopped"


def test_pull_retries_a_refused_stream_but_not_a_bad_digest(env, monkeypatch):
    assert create(env) == 0
    remote = env["remote"]
    files = {"legs/031/leg.log.gz": b"\x1f\x8b" + b"y" * 40, "results/m0_results.json": b'{"state": "done"}\n'}
    put_outbox(remote, files)
    budget = env["tmp"] / "flaky"
    budget.write_text("2")
    monkeypatch.setenv("FAKE_SSH_FLAKY", "leg.log.gz")
    monkeypatch.setenv("FAKE_SSH_FLAKY_FILE", str(budget))
    naps = []
    out = ar.pull_outbox(ar.Remote(), "m0", sleep=naps.append)
    assert out["copied"] == 2 and budget.read_text() == "0" and naps == [30.0, 60.0]
    assert (ar.R_DEST / "m0" / "legs" / "031" / "leg.log.gz").read_bytes() == files["legs/031/leg.log.gz"]
    assert ar.readback_all()["bad"] == []
    budget.write_text("9")  # a VM that keeps refusing: bounded, then the error surfaces (the watch stops the VM)
    (ar.R_DEST / "m0" / "legs" / "031" / "leg.log.gz").unlink()
    naps.clear()
    with pytest.raises(ar.AaError, match="rc=255"):
        ar.pull_outbox(ar.Remote(), "m0", sleep=naps.append)
    assert len(naps) == ar.PULL_ATTEMPTS - 1
    monkeypatch.delenv("FAKE_SSH_FLAKY")
    man = remote / "outbox" / "MANIFEST.tsv"  # a clean stream with the wrong digest is not retried
    good = ar.sha256_file(remote / "outbox" / "legs" / "031" / "leg.log.gz")
    man.write_text(man.read_text().replace(good, "0" * 64))
    naps.clear()
    with pytest.raises(ar.AaError, match=r"rc=0,"):
        ar.pull_outbox(ar.Remote(), "m0", sleep=naps.append)
    assert naps == []


def test_pull_streams_every_file_over_one_ssh_connection(env, monkeypatch):
    """Live M0/M1 2026-12-20: the host refused new handshakes after ~158/~54 per-file connections. The pull now takes
    two handshakes (manifest, master) for any number of files, and re-establishes a dropped master."""
    assert create(env) == 0
    files = {f"g1_nvt/spot_{k}_list_inner.i32.gz": bytes([k]) * (100 + k) for k in range(30)}
    files["results/m1_results.json"] = b'{"state": "done"}\n'
    put_outbox(env["remote"], files)
    hs = env["tmp"] / "handshakes"
    monkeypatch.setenv("FAKE_SSH_HANDSHAKES", str(hs))
    monkeypatch.setenv("FAKE_SSH_HANDSHAKES_MAX", "3")
    naps = []
    out = ar.pull_outbox(ar.Remote(), "m0", sleep=naps.append)
    assert out["copied"] == 31 and naps == [] and hs.read_text() == "2"
    assert not (ar.RUN / f"cm_{ar.Remote().ident}").exists()  # the master is closed after the pull
    for rel in list(files)[:12]:
        (ar.R_DEST / "m0" / rel).unlink()
    hs.write_text("0")
    dies = env["tmp"] / "dies"
    dies.write_text("5")  # the master connection drops after 5 streams: one backoff, one new handshake
    monkeypatch.setenv("FAKE_SSH_MASTER_DIES_FILE", str(dies))
    out = ar.pull_outbox(ar.Remote(), "m0", sleep=naps.append)
    assert out["copied"] == 12 and out["present"] == 19 and naps == [30.0] and hs.read_text() == "3"
    assert ar.readback_all()["bad"] == []


def test_stage_and_launch_ride_one_ssh_connection_closed_when_the_command_ends(env, monkeypatch):
    """A stage made ~4 ssh/scp connections per file; each command now takes one handshake (its master)."""
    assert create(env) == 0
    suite_vm(env)
    hs = env["tmp"] / "handshakes"
    monkeypatch.setenv("FAKE_SSH_HANDSHAKES", str(hs))
    monkeypatch.setenv("FAKE_SSH_HANDSHAKES_MAX", "1")
    assert ar.main(["stage", "--tag", "m1"]) == 0
    assert hs.read_text() == "1"
    assert not [p for p in ar.RUN.iterdir() if p.name.startswith("cm_")] and not ar._OPEN_MASTERS
    hs.write_text("0")
    assert ar.main(["stage", "--tag", "m1"]) == 0  # re-stage: verified files only, still one handshake
    assert hs.read_text() == "1"
    monkeypatch.setenv("FAKE_SSH_HANDSHAKES_MAX", "0")  # no handshake allowed: the command fails, nothing hangs
    hs.write_text("0")
    assert ar.main(["stage", "--tag", "m1"]) == 2
    assert not [p for p in ar.RUN.iterdir() if p.name.startswith("cm_")] and not ar._OPEN_MASTERS


def _sums_ok(root):
    """sha256sum -c over the whole index, the way NEON checks the archive."""
    r = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS.txt"], cwd=root, capture_output=True, text=True)
    return r.returncode == 0, r.stdout + r.stderr


def test_a_rerun_under_the_same_tag_supersedes_with_one_index_line_per_path(env):
    """Live 2026-12-20: S0 attempt 1 then 2 wrote results/s0_results.json twice; the index kept both lines and
    sha256sum -c failed on the first. Now the old bytes stay beside it (.superseded-<ts>) under their own line."""
    assert create(env) == 0
    remote = env["remote"]
    put_outbox(remote, {"results/s0_results.json": b'{"state": "error"}\n', "legs/a.log": b"same"})
    ar.pull_outbox(ar.Remote(), "m0", sleep=lambda s: None)
    old = ar.sha256_file(ar.R_DEST / "m0" / "results" / "s0_results.json")
    put_outbox(remote, {"results/s0_results.json": b'{"state": "done"}\n', "legs/a.log": b"same"})
    out = ar.pull_outbox(ar.Remote(), "m0", sleep=lambda s: None)
    assert out["copied"] == 1 and out["present"] == 1
    assert "stale_on_r" not in out
    d = ar.R_DEST / "m0" / "results"
    sup = [p for p in d.iterdir() if ".superseded-" in p.name]
    assert len(sup) == 1 and ar.sha256_file(sup[0]) == old
    assert (d / "s0_results.json").read_bytes() == b'{"state": "done"}\n'
    paths = [ln.split("  ", 1)[1] for ln in (ar.R_DEST / "SHA256SUMS.txt").read_text().splitlines()]
    assert len(paths) == len(set(paths)) and f"m0/results/{sup[0].name}" in paths
    ok, why = _sums_ok(ar.R_DEST)
    assert ok, why
    assert ar.readback_all()["bad"] == [] and ar.r_bytes() >= 2 * len(b'{"state": "done"}\n')
    (d / "s0_results.json").write_bytes(b"tampered")  # bytes the index does not vouch for: aside, unindexed
    put_outbox(remote, {"results/s0_results.json": b'{"state": "done"}\n', "legs/a.log": b"same"})
    out = ar.pull_outbox(ar.Remote(), "m0", sleep=lambda s: None)
    assert out["copied"] == 1
    bad = [p for p in d.iterdir() if ".bad-" in p.name]
    assert len(bad) == 1 and bad[0].read_bytes() == b"tampered"
    assert not any(".bad-" in ln for ln in (ar.R_DEST / "SHA256SUMS.txt").read_text().splitlines())
    ok, why = _sums_ok(ar.R_DEST)
    assert ok, why
    put_outbox(remote, {"results/s0_results.json": b'{"state": "done"}\n'})  # a fresh attempt wrote fewer files
    out = ar.pull_outbox(ar.Remote(), "m0", sleep=lambda s: None)
    assert out["stale_on_r"] == 1 and out["stale_examples"] == ["m0/legs/a.log"]
    put_outbox(remote, {"results/s0_results.json": b'{"state": "done"}\n', "legs/a.log": b"same"})
    idx = ar.R_DEST / "SHA256SUMS.txt"  # present bytes but a stale line for them: re-recorded, never a 2nd line
    idx.write_text(idx.read_text().replace(ar.sha256_file(ar.R_DEST / "m0" / "legs" / "a.log"), "0" * 64))
    out = ar.pull_outbox(ar.Remote(), "m0", sleep=lambda s: None)
    assert out["present"] == 2
    paths = [ln.split("  ", 1)[1] for ln in idx.read_text().splitlines()]
    assert len(paths) == len(set(paths)) and "0" * 64 not in idx.read_text()
    ok, why = _sums_ok(ar.R_DEST)
    assert ok, why


def test_a_pull_rides_the_callers_master_and_leaves_it_open(env, monkeypatch):
    assert create(env) == 0
    put_outbox(env["remote"], {f"legs/{k}.log": bytes([k]) * 10 for k in range(6)})
    hs = env["tmp"] / "handshakes"
    monkeypatch.setenv("FAKE_SSH_HANDSHAKES", str(hs))
    rem = ar.Remote().mux()
    assert hs.read_text() == "1"
    out = ar.pull_outbox(rem, "m0", sleep=lambda s: None)
    assert out["copied"] == 6 and hs.read_text() == "1"  # manifest and streams over the caller's master
    assert rem.master is not None and rem.master.up and rem.master.path.exists()
    rem.close()
    assert not rem.master and not ar._OPEN_MASTERS


def test_supersedes_of_one_path_within_one_second_keep_every_copy(env, monkeypatch):
    assert create(env) == 0
    monkeypatch.setattr(ar, "_aside_stamp", lambda: 1797761196)
    for k in range(3):
        put_outbox(env["remote"], {"results/r.json": f"v{k}".encode()})
        ar.pull_outbox(ar.Remote(), "m0", sleep=lambda s: None)
    d = ar.R_DEST / "m0" / "results"
    assert sorted(p.name for p in d.iterdir()) == ["r.json", "r.json.superseded-1797761196",
                                                   "r.json.superseded-1797761196-1"]
    assert sorted(p.read_bytes() for p in d.iterdir()) == [b"v0", b"v1", b"v2"]
    ok, why = _sums_ok(ar.R_DEST)
    assert ok, why


def test_r_dedupe_repairs_the_live_duplicate_and_is_idempotent(env, monkeypatch):
    """The live archive: line A then line B for s0/results/s0_results.json, bytes B at the path, bytes A in
    s0_results.json.bad-<ts>; plus a stale line whose bytes are nowhere."""
    root = ar.R_DEST
    d = root / "s0" / "results"
    d.mkdir(parents=True)
    a, b = b'{"state": "error"}\n', b'{"state": "done"}\n'
    (d / "s0_results.json.bad-1797761196").write_bytes(a)
    (d / "s0_results.json").write_bytes(b)
    (root / "m1").mkdir()
    (root / "m1" / "x.txt").write_bytes(b"x")
    sha = lambda data: __import__("hashlib").sha256(data).hexdigest()
    (root / "SHA256SUMS.txt").write_text(f"{sha(b'x')}  m1/x.txt\n{sha(a)}  s0/results/s0_results.json\n"
                                         f"{sha(b)}  s0/results/s0_results.json\n{sha(b'gone')}  m1/x.txt\n")
    assert not _sums_ok(root)[0]
    monkeypatch.setattr(ar, "_puller_alive", lambda: True)
    assert ar.main(["r-dedupe"]) == 2  # never while a pull or watch may append
    monkeypatch.setattr(ar, "_puller_alive", lambda: False)
    before = (root / "SHA256SUMS.txt").read_text()
    rec = ar.r_dedupe(dry_run=True)
    assert rec["dry_run"] and len(rec["actions"]) == 2 and (root / "SHA256SUMS.txt").read_text() == before
    assert ar.main(["r-dedupe"]) == 0
    lines = (root / "SHA256SUMS.txt").read_text().splitlines()
    assert lines == [f"{sha(b'x')}  m1/x.txt", f"{sha(a)}  s0/results/s0_results.json.superseded-1797761196",
                     f"{sha(b)}  s0/results/s0_results.json"]
    assert (d / "s0_results.json.superseded-1797761196").read_bytes() == a and not list(d.glob("*.bad-*"))
    ok, why = _sums_ok(root)
    assert ok, why
    assert ar.r_dedupe()["actions"] == [] and (root / "SHA256SUMS.txt").read_text().splitlines() == lines


def test_suite_stage_cpt_start_checks_the_m0_tpr_and_checkpoint(env):
    assert create(env) == 0
    remote = suite_vm(env)
    tpr = remote / "outbox" / "tpr" / "w7018" / "nvt.tpr"
    tpr.parent.mkdir(parents=True)
    tpr.write_bytes(b"tpr bytes")
    cpt = remote / "legs" / "004_equil_w7018" / "leg.cpt"
    cpt.parent.mkdir(parents=True)
    cpt.write_bytes(b"CPT state")
    plan = json.loads((ar.RUN / "plan_m1.json").read_text())
    plan["start"] = {"kind": "cpt", "system": "w7018", "cpt": "../legs/004_equil_w7018/leg.cpt",
                     "tpr": "../outbox/tpr/w7018/nvt.tpr", "tpr_m0_rel": "tpr/w7018/nvt.tpr",
                     "tpr_sha256": ar.sha256_file(tpr), "natoms": 21054, "frame_step": 0, "frame_time": 0.0}
    ar.write_json(ar.RUN / "plan_m1.json", plan)
    (remote / "outbox" / "step0" / "w7018" / "gpu_a" / "s0.trr.gz").unlink()  # no step-0 trr needed
    assert ar.main(["stage", "--tag", "m1"]) == 0
    cpt.unlink()
    assert ar.main(["stage", "--tag", "m1"]) == 2  # checkpoint gone
    cpt.write_bytes(b"CPT state")
    tpr.write_bytes(b"other tpr")
    assert ar.main(["stage", "--tag", "m1"]) == 2  # TPR digest differs
    tpr.write_bytes(b"tpr bytes")
    plan["start"]["cpt"] = "../legs/../../etc/leg.cpt"
    ar.write_json(ar.RUN / "plan_m1.json", plan)
    assert ar.main(["stage", "--tag", "m1"]) == 2  # path escape refused


def test_stock_window_opens_and_closes_on_a_running_vm_and_bills_only_its_span(env, monkeypatch):
    """One boot: engine work (no window), then the step-0 stock legs inside a window opened on the running VM."""
    assert create(env) == 0
    assert ar.main(["stop", "--reason", "M0 done"]) == 0
    assert ar.main(["stock-window", "--open", "--reason", "x"]) == 2  # stopped: start --stock-session instead
    assert ar.main(["start", "--reason", "M1 resume pull"]) == 0
    lease = json.loads(ar.LEASE_PATH.read_text())
    base = ar.stock_spend(lease)
    assert ar.main(["stock-window", "--close", "--reason", "x"]) == 2  # none open
    assert ar.main(["stock-window", "--open", "--reason", "M0-S0 refs"]) == 0
    assert ar.main(["stock-window", "--open", "--reason", "again"]) == 2  # already open
    lease = json.loads(ar.LEASE_PATH.read_text())
    wins = lease["active_instance"]["stock_windows"]
    assert len(wins) == 2 and not wins[-1].get("end_utc") and wins[-1]["reason"] == "M0-S0 refs"
    t_open = ar.parse_utc(wins[-1]["start_utc"])
    later = t_open + 600.0
    dph = float(lease["active_instance"]["dph_total"])
    assert abs(ar.stock_spend(lease, later) - base - 600.0 / 3600.0 * dph) < 1e-9  # only the window's span
    assert ar.main(["stock-window", "--close", "--reason", "S0 done"]) == 0
    lease = json.loads(ar.LEASE_PATH.read_text())
    closed = ar.stock_spend(lease, later + 3600.0)
    t_close = ar.parse_utc(lease["active_instance"]["stock_windows"][-1]["end_utc"])
    assert abs(closed - base - (t_close - t_open) / 3600.0 * dph) < 1e-9  # engine time after the close is not stock
    lease["stock_spent_usd"] = 0.0
    a = lease["active_instance"]
    a["stock_windows"].append({"start_utc": ar.fmt_utc(time.time() - 7200), "end_utc": ar.fmt_utc(time.time() - 3600),
                               "reason": "synthetic"})
    a["segments"][-1]["start_utc"] = ar.fmt_utc(time.time() - 7200)
    ar.LEASE_PATH.write_text(json.dumps(lease))
    assert ar.main(["stock-window", "--open", "--reason", "no room"]) == 2  # the sub-cap is spent
    assert ar.main(["stop", "--reason", "done"]) == 0


def test_recheck_tags_get_their_own_root():
    assert ar.root_for("m1b") == f"{ar.REMOTE_ROOT}/m1b" and ar.root_for("s0") == f"{ar.REMOTE_ROOT}/s0"
    assert ar.root_for("m5p") == f"{ar.REMOTE_ROOT}/m5p" and ar.root_for("m5") == f"{ar.REMOTE_ROOT}/m5"  # AA-M5
    for bad in ("m1bb", "m0b", "m1a", "m6", "m6p", "m5pp", "m5a", "m1/b", "m1B"):
        with pytest.raises(ar.AaError, match="bad tag"):
            ar.root_for(bad)


def test_step0_stage_checks_m0_pins_and_launch_needs_the_stock_window(env):
    assert create(env) == 0  # M0 style: the stock window is open
    remote = suite_vm(env)
    tpr = remote / "outbox" / "tpr" / "w7018" / "nvt.tpr"
    tpr.parent.mkdir(parents=True)
    tpr.write_bytes(b"tpr bytes")
    res = remote / "outbox" / "results" / "m0_results.json"
    res.parent.mkdir(parents=True)
    res.write_bytes(b"{}")
    stock = json.loads((ar.RUN / "plan_m1.json").read_text())["stock"]
    plan = {"schema": "vera.aa.step0/1", "kind": "step0", "tag": "s0",
            "tool_sha256": ar.sha256_file(SRC / "aa_bench.py"), "stock": stock, "timeout_s": 600.0,
            "vm_pins": {"../in/w7018/w7018.gro": ar.sha256_file(remote / "in" / "w7018" / "w7018.gro"),
                        "../outbox/tpr/w7018/nvt.tpr": ar.sha256_file(tpr),
                        "../outbox/results/m0_results.json": ar.sha256_file(res)}}
    ar.write_json(ar.RUN / "plan_s0.json", plan)
    assert ar.main(["stage", "--tag", "s0"]) == 0
    s0 = remote / "s0"
    ident = json.loads(ar.LEASE_PATH.read_text())["active_instance"]["id"]
    assert (s0 / "in" / "plan_s0.json").exists() and (s0 / "state" / "lease_id").read_text().strip() == str(ident)
    assert not (s0 / "src").exists() or not any((s0 / "src").iterdir())  # the pinned tool alone
    (s0 / "aa_bench.py").write_text(STUB_BENCH)
    pids = [s0 / "state" / "worker.stubpid", s0 / "state" / "deadman.stubpid"]
    try:
        t0 = time.time()
        assert ar.main(["launch", "--tag", "s0"]) == 0  # stock legs: the stock window must be open
        rec = json.loads((ar.RUN / "launch_s0.json").read_text())
        assert ar.parse_utc(rec["deadline_utc"]) <= t0 + 600.0 + 30.0  # capped by the plan timeout
        end = time.monotonic() + 10.0
        while not all(p.exists() for p in pids) and time.monotonic() < end:
            threading.Event().wait(0.1)
        assert all(p.exists() for p in pids)
    finally:
        for p in pids:
            if p.exists():
                try:
                    os.kill(int(p.read_text()), signal.SIGTERM)
                except (ProcessLookupError, ValueError):
                    pass
    assert ar.main(["stop", "--reason", "s0 done"]) == 0
    assert ar.main(["start", "--reason", "plain"]) == 0
    for p in pids:
        p.unlink(missing_ok=True)
    assert ar.main(["launch", "--tag", "s0"]) == 2  # stock window closed: refused
    tpr.write_bytes(b"other tpr")
    assert ar.main(["stage", "--tag", "s0"]) == 2  # an M0 pin changed: refused
    bad = dict(plan, kind="suite")
    ar.write_json(ar.RUN / "plan_s0.json", bad)
    assert ar.main(["stage", "--tag", "s0"]) == 2  # kind and tag must agree



# ------------------------------------------------------------------------------------------------ M4 paired kind
def test_paired_stock_reservation_counts_until_reconciled_and_must_fit_the_m4_allowance():
    t0 = 1_800_000_000
    u = ar.fmt_utc
    act = {"dph_total": 0.24, "storage_dph": 0.01, "segments": [{"state": "running", "start_utc": u(t0)}],
           "stock_windows": [], "paired_stock": [{"tag": "m4", "reserved_s": 360.0, "dph": 0.24, "seconds": None}]}
    lease = {"history": [{"stock_usd": 0.2857}], "active_instance": act, "stock_subcap_usd": 0.35,
             "stock_m4_allowance_usd": 0.025}
    assert ar.stock_spend(lease, t0 + 600) == pytest.approx(0.2857 + 360 / 3600 * 0.24)  # the whole reservation
    act["paired_stock"][0]["seconds"] = 250.0
    assert ar.stock_spend(lease, t0 + 600) == pytest.approx(0.2857 + 250 / 3600 * 0.24)  # then what was measured
    assert ar.paired_stock_check(lease, {"stock_budget_s": 120.0}) == pytest.approx(120 / 3600 * 0.24)
    with pytest.raises(ar.AaError, match="M4 stock allowance"):  # 250 s used + 200 s > $0.025
        ar.paired_stock_check(lease, {"stock_budget_s": 200.0})
    with pytest.raises(ar.AaError, match="M4 stock allowance"):  # no allowance recorded: no paired stock at all
        ar.paired_stock_check(dict(lease, stock_m4_allowance_usd=None), {"stock_budget_s": 10.0})
    with pytest.raises(ar.AaError, match="M4 stock allowance"):  # a destroyed instance's paired spend still counts
        ar.paired_stock_check(dict(lease, history=[{"stock_usd": 0.2857, "paired_stock": [
            {"tag": "m4", "seconds": 300.0, "dph": 0.24}]}]), {"stock_budget_s": 120.0})
    with pytest.raises(ar.AaError, match="sub-cap"):
        ar.paired_stock_check(dict(lease, history=[{"stock_usd": 0.345}]), {"stock_budget_s": 60.0})


def test_stage_wants_pins_every_paired_start_and_the_replayed_stock_tprs():
    start = {"kind": "cpt", "system": "w7018", "cpt": "../work/w7018/legs/001/leg.cpt", "tpr": "../work/w7018/nvt.tpr",
             "tpr_sha256": "1" * 64}
    suite = {"kind": "suite", "inputs": {"../in/w7018/w7018.gro": "a" * 64}, "start": start}
    want, cpts = ar.stage_wants(suite)
    assert want == {"../in/w7018/w7018.gro": "a" * 64, "../work/w7018/nvt.tpr": "1" * 64} and cpts == [start["cpt"]]
    ddao = dict(start, system="ddao", cpt="../work/ddao/legs/001/leg.cpt", tpr="../work/ddao/nvt.tpr",
                tpr_sha256="2" * 64)
    paired = {"kind": "paired", "inputs": {"../in/ddao/pre_em.gro": "c" * 64}, "starts": {"w7018": start, "ddao": ddao},
              "stock_arms": {"w7018/nvt": {"tpr": "../work/w7018/nvt.tpr", "tpr_sha256": "1" * 64},
                             "ddao/npt": {"tpr": "../work/ddao/npt.tpr", "tpr_sha256": "3" * 64}}}
    want, cpts = ar.stage_wants(paired)
    assert want == {"../in/ddao/pre_em.gro": "c" * 64, "../work/w7018/nvt.tpr": "1" * 64,
                    "../work/ddao/nvt.tpr": "2" * 64, "../work/ddao/npt.tpr": "3" * 64}
    assert sorted(cpts) == sorted([start["cpt"], ddao["cpt"]])
    for bad, why in ((dict(paired, starts={}), "without a start state"),
                     (dict(paired, starts={"w7018": dict(start, cpt="../../etc/leg.cpt")}), "bad checkpoint path"),
                     (dict(suite, start=None), "without a start state")):
        with pytest.raises(ar.AaError, match=why):
            ar.stage_wants(bad)
    s0 = {"kind": "step0", "vm_pins": {"../outbox/x": "e" * 64}, "inputs": {}}
    assert ar.stage_wants(s0) == ({"../outbox/x": "e" * 64}, [])
    assert ar.stage_wants(dict(suite, stock_arms={"x": {"tpr": "../t", "tpr_sha256": "f" * 64}}))[0] == want_suite(start)


def want_suite(start):
    return {"../in/w7018/w7018.gro": "a" * 64, start["tpr"]: start["tpr_sha256"]}  # a suite never pins stock arms


def test_the_watch_reconciles_the_paired_reservation_from_the_r_results(env):
    assert create(env) == 0

    def reserve(d):
        d["active_instance"]["paired_stock"] = [{"tag": "m4", "reserved_s": 370.0, "dph": 0.24, "seconds": None}]
    ar.update_lease(reserve)
    assert ar.reconcile_paired_stock("m4") is None  # no R: results yet: the reservation stays
    assert json.loads(ar.LEASE_PATH.read_text())["active_instance"]["paired_stock"][0]["seconds"] is None
    res = ar.R_DEST / "m4" / "results" / "m4_results.json"
    res.parent.mkdir(parents=True)
    res.write_text(json.dumps({"stock_seconds": "NaN"}))
    assert ar.reconcile_paired_stock("m4") is None  # not a finite measurement: still reserved
    res.write_text(json.dumps({"state": "done", "stock_seconds": 251.734}))
    now = time.time()  # the create() stock window is open: price both sides at one instant
    before = ar.stock_spend(json.loads(ar.LEASE_PATH.read_text()), now)
    assert ar.reconcile_paired_stock("m4") == pytest.approx(251.734)
    lease = json.loads(ar.LEASE_PATH.read_text())
    ps = lease["active_instance"]["paired_stock"][0]
    assert ps["seconds"] == 251.734 and ps["reconciled_utc"]
    assert ar.stock_spend(lease, now) == pytest.approx(before - (370.0 - 251.734) / 3600 * 0.24)
    assert ar.reconcile_paired_stock("m4") is None  # nothing pending: idempotent
    assert ar.reconcile_paired_stock("m4b") is None


def paired_vm(env, budget_s):
    """M0 leftovers for both systems on the fake VM plus a plan_m4.json (kind paired) that pins them."""
    remote = suite_vm(env)
    base = json.loads((ar.RUN / "plan_m1.json").read_text())
    starts, stock_arms = {}, {}
    for sysk in ("w7018", "ddao"):
        tpr = remote / "work" / sysk / "nvt.tpr"
        tpr.parent.mkdir(parents=True, exist_ok=True)
        tpr.write_bytes(f"{sysk} tpr".encode())
        cpt = remote / "work" / sysk / "legs" / "001_equil" / "leg.cpt"
        cpt.parent.mkdir(parents=True, exist_ok=True)
        cpt.write_bytes(b"CPT state")
        starts[sysk] = {"kind": "cpt", "system": sysk, "cpt": f"../work/{sysk}/legs/001_equil/leg.cpt",
                        "tpr": f"../work/{sysk}/nvt.tpr", "tpr_m0_rel": f"tpr/{sysk}/nvt.tpr",
                        "tpr_sha256": ar.sha256_file(tpr), "natoms": 3, "frame_step": 0, "frame_time": 0.0}
        stock_arms[f"{sysk}/nvt"] = {"tpr": f"../work/{sysk}/nvt.tpr", "tpr_sha256": ar.sha256_file(tpr),
                                     "flags": ["-ntomp", "16", "-notunepme", "-noconfout"], "env": {"GMX_CUDA_GRAPH": "1"}}
    gz = ar.RUN / "gated" / "m3x_aa_md_cli.gz"
    gz.parent.mkdir(parents=True, exist_ok=True)
    gz.write_bytes(b"gated gz bytes")
    gated = {c: {"tag": "m3x", "local": "gated/m3x_aa_md_cli.gz", "vm_rel": "gated/m3x_aa_md_cli.gz",
                 "gz_sha256": ar.sha256_file(gz), "elf_sha256": "f" * 64} for c in stock_arms}
    plan = {"schema": "vera.aa.paired/1", "kind": "paired", "tag": "m4", "files": base["files"][:1],
            "tool_sha256": base["tool_sha256"], "inputs": base["inputs"], "starts": starts, "stock": base["stock"],
            "stock_arms": stock_arms, "stock_budget_s": budget_s, "timeout_s": 1800.0, "legs": [], "gated": gated}
    ar.write_json(ar.RUN / "plan_m4.json", plan)
    return remote


def test_paired_stage_pins_both_starts_and_the_stock_tprs_and_launch_reserves_the_budget(env, capsys):
    def refused(argv, why):
        capsys.readouterr()
        assert ar.main(argv) == 2
        err = capsys.readouterr().err
        assert why in err, err
    assert create(env) == 0  # M0 style: a stock window is open
    dph = float(json.loads(ar.LEASE_PATH.read_text())["active_instance"]["dph_total"])
    fits = 0.025 * 3600.0 / dph  # the most stock seconds the M4 allowance buys at this rate
    remote = paired_vm(env, budget_s=round(fits * 1.05, 1))
    assert ar.main(["stage", "--tag", "m4"]) == 0
    m4 = remote / "m4"
    assert (m4 / "in" / "plan_m4.json").exists() and (m4 / "aa_bench.py").exists()
    assert (m4 / "gated" / "m3x_aa_md_cli.gz").read_bytes() == b"gated gz bytes"  # shipped, never rebuilt
    gz = ar.RUN / "gated" / "m3x_aa_md_cli.gz"
    gz.write_bytes(b"other gz bytes")
    refused(["stage", "--tag", "m4"], "gated/m3x_aa_md_cli.gz is not the pinned gated binary")
    gz.write_bytes(b"gated gz bytes")
    pm = json.loads((ar.RUN / "plan_m4.json").read_text())
    for cfg, edit, why in (("ddao/nvt", {"local": "../x.gz", "vm_rel": "../x.gz"}, "bad gated binary path"),
                           ("ddao/nvt", {"vm_rel": "gated/m3y_aa_md_cli.gz"}, "bad gated binary path"),
                           ("ddao/nvt", {"gz_sha256": "0" * 64}, "is not the pinned gated binary"),
                           ("w7018/nvt", {"gz_sha256": "0" * 64}, "pinned twice with different digests")):
        bad = json.loads(json.dumps(pm))  # configs go in sorted order: the second one meets the first's pin
        bad["gated"][cfg].update(edit)
        ar.write_json(ar.RUN / "plan_m4.json", bad)
        refused(["stage", "--tag", "m4"], why)
    ar.write_json(ar.RUN / "plan_m4.json", pm)
    nogated = dict(pm, gated={})
    ar.write_json(ar.RUN / "plan_m4.json", nogated)
    refused(["stage", "--tag", "m4"], "names no gated binaries")
    ar.write_json(ar.RUN / "plan_m4.json", pm)
    (remote / "work" / "ddao" / "nvt.tpr").write_bytes(b"other bytes")
    refused(["stage", "--tag", "m4"], "../work/ddao/nvt.tpr")  # a replayed stock TPR (= the ddao start TPR) differs
    (remote / "work" / "ddao" / "nvt.tpr").write_bytes(b"ddao tpr")
    (remote / "work" / "w7018" / "legs" / "001_equil" / "leg.cpt").unlink()
    refused(["stage", "--tag", "m4"], "checkpoint is not on this VM")  # one start checkpoint gone
    (remote / "work" / "w7018" / "legs" / "001_equil" / "leg.cpt").write_bytes(b"CPT state")
    assert ar.main(["stage", "--tag", "m4"]) == 0
    refused(["launch", "--tag", "m4"], "stock window is open")
    assert ar.main(["stop", "--reason", "M0 done"]) == 0
    assert ar.main(["start", "--reason", "M4 paired"]) == 0
    refused(["launch", "--tag", "m4"], "M4 stock allowance ($0.0000")  # none recorded in the lease
    ar.update_lease(lambda d: d.__setitem__("stock_m4_allowance_usd", 0.025))
    refused(["launch", "--tag", "m4"], "M4 stock allowance ($0.0250")  # 5% over it at this rate
    assert "paired_stock" not in json.loads(ar.LEASE_PATH.read_text())["active_instance"]
    plan = json.loads((ar.RUN / "plan_m4.json").read_text())
    plan["stock_budget_s"] = round(fits * 0.95, 1)
    ar.write_json(ar.RUN / "plan_m4.json", plan)
    (m4 / "aa_bench.py").write_text(STUB_BENCH)
    pids = [m4 / "state" / "worker.stubpid", m4 / "state" / "deadman.stubpid"]
    try:
        assert ar.main(["launch", "--tag", "m4"]) == 0
        lease = json.loads(ar.LEASE_PATH.read_text())
        ps = lease["active_instance"]["paired_stock"]
        assert len(ps) == 1 and ps[0]["tag"] == "m4" and ps[0]["reserved_s"] == plan["stock_budget_s"]
        assert ps[0]["seconds"] is None and ps[0]["dph"] == dph
        assert lease["stock_spent_usd"] >= round(plan["stock_budget_s"] / 3600 * dph, 4) - 1e-4
        assert len(lease["active_instance"]["stock_windows"]) == 1  # no stock window: paired stock is reserved
    finally:
        end = time.monotonic() + 10.0
        while not all(p.exists() for p in pids) and time.monotonic() < end:
            threading.Event().wait(0.1)
        for p in pids:
            if p.exists():
                try:
                    os.kill(int(p.read_text()), signal.SIGTERM)
                except (ProcessLookupError, ValueError):
                    pass



def test_g2_tags_get_their_own_root():
    assert ar.root_for("g2d") == f"{ar.REMOTE_ROOT}/g2d"
    for bad in ("g2", "g3d", "g2dd", "g2D", "g2/d"):
        with pytest.raises(ar.AaError, match="bad tag"):
            ar.root_for(bad)


def g2_stage_plan(env, remote):
    """suite_vm's M0 leftovers plus a g2d plan: the script alone, the gated gz and LYRA's start frame as extras."""
    plan = json.loads((ar.RUN / "plan_m1.json").read_text())
    gz = ar.RUN / "gated" / "m3d_aa_md_cli.gz"
    gz.parent.mkdir(parents=True, exist_ok=True)
    gz.write_bytes(b"\x1f\x8bgated elf")
    ex = ar.RUN / "extra" / "g2d" / "ddao_chtc.trr"
    ex.parent.mkdir(parents=True, exist_ok=True)
    ex.write_bytes(b"chtc start frame")
    plan.update(tag="g2d", files=[f for f in plan["files"] if f["rel"] == "src/aa_run_m1_suite.sh"],
                gated={"tag": "m3d", "elf_sha256": "a" * 64, "gz_sha256": ar.sha256_file(gz),
                       "local": "gated/m3d_aa_md_cli.gz", "vm_rel": "gated/m3d_aa_md_cli.gz"},
                extra_inputs={"AA_G2_START_TRR": {"local": "extra/g2d/ddao_chtc.trr", "vm_rel": "extra/g2d/ddao_chtc.trr",
                                                  "sha256": ar.sha256_file(ex), "size": 16}})
    ar.write_json(ar.RUN / "plan_g2d.json", plan)
    return plan


def test_g2_suite_stage_uploads_the_gated_gz_and_the_pinned_extra_input(env, capsys):
    assert create(env) == 0
    remote = suite_vm(env)
    g2_stage_plan(env, remote)
    assert ar.main(["stage", "--tag", "g2d"]) == 0
    g2 = remote / "g2d"
    assert (g2 / "gated" / "m3d_aa_md_cli.gz").read_bytes() == b"\x1f\x8bgated elf"
    assert (g2 / "extra" / "g2d" / "ddao_chtc.trr").read_bytes() == b"chtc start frame"
    assert (g2 / "src" / "aa_run_m1_suite.sh").exists() and not (g2 / "src" / "aa_trr_io.hpp").exists()
    (ar.RUN / "extra" / "g2d" / "ddao_chtc.trr").write_bytes(b"changed")  # the run copy changed after planning
    capsys.readouterr()
    assert ar.main(["stage", "--tag", "g2d"]) == 2
    assert "is not the pinned extra input" in capsys.readouterr().err
    plan = g2_stage_plan(env, remote)
    plan["extra_inputs"]["AA_G2_START_TRR"].update(local="extra/../../x.trr", vm_rel="extra/../../x.trr")
    ar.write_json(ar.RUN / "plan_g2d.json", plan)
    assert ar.main(["stage", "--tag", "g2d"]) == 2
    assert "bad extra input AA_G2_START_TRR" in capsys.readouterr().err
    plan = g2_stage_plan(env, remote)
    plan["gated"]["gz_sha256"] = "0" * 64
    ar.write_json(ar.RUN / "plan_g2d.json", plan)
    assert ar.main(["stage", "--tag", "g2d"]) == 2
    assert "is not the pinned gated binary" in capsys.readouterr().err


def test_extra_uploads_only_for_suite_plans_and_only_pinned_paths():
    assert ar.extra_uploads({"kind": "paired", "extra_inputs": {"AA_X": {"local": "extra/g2d/x"}}}) == {}
    assert ar.extra_uploads({"kind": "suite"}) == {}
    for bad in ({"AA_X": {"local": "extra/g2d/x", "vm_rel": "extra/g2d/y", "sha256": "a" * 64}},
                {"aa_x": {"local": "extra/g2d/x", "vm_rel": "extra/g2d/x", "sha256": "a" * 64}},
                {"AA_X": {"local": "extra/m1/x", "vm_rel": "extra/m1/x", "sha256": "a" * 64}},
                {"AA_X": {"local": "extra/g2d/missing", "vm_rel": "extra/g2d/missing", "sha256": "a" * 64}}):
        with pytest.raises(ar.AaError):
            ar.extra_uploads({"kind": "suite", "extra_inputs": bad})


def test_restore_m0_puts_the_m0_state_from_r_on_a_fresh_vm(env, monkeypatch):
    """NEON's fresh-host fallback (g2's GPU rented out): no stock MD, only the R: copies of the M0 state that every later
    stage verifies (both equilibration checkpoints, every M0 TPR), the pinned inputs and the stock build."""
    tmp, remote = env["tmp"], env["remote"]
    bins = tmp / "bin"
    (bins / "apt-get").write_text("#!/bin/sh\nexit 0\n")
    (bins / "apt-get").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bins}:{os.environ['PATH']}")
    inputs_root = tmp / "aa_inputs"
    for rel, data in (("ddao/pre_em.gro", b"ddao gro\n"), ("w7018/w7018.gro", b"w gro\n")):
        (inputs_root / rel).parent.mkdir(parents=True, exist_ok=True)
        (inputs_root / rel).write_bytes(data)
    monkeypatch.setattr(ar, "INPUTS_ROOT", inputs_root)
    rdest = ar.R_DEST
    m0 = {"m0/legs/001_equil_ddao_npt_g0/leg.cpt": b"DDAO CPT", "m0/legs/001_equil_w7018_npt_g0/leg.cpt": b"W CPT",
          "m0/tpr/ddao/nvt.tpr": b"ddao nvt", "m0/tpr/ddao/npt.tpr": b"ddao npt", "m0/tpr/w7018/nvt.tpr": b"w nvt",
          "m0/tpr/ddao/npt_eq.tpr": b"ddao npt_eq",
          "m0/tpr/ddao/em.log.gz": b"not a tpr", "m0/legs/002_formal_ddao/leg.cpt": b"not the equilibration"}
    for rel, data in m0.items():
        (rdest / rel).parent.mkdir(parents=True, exist_ok=True)
        (rdest / rel).write_bytes(data)

    def write_index():
        (rdest / "SHA256SUMS.txt").write_text("".join(f"{ar.sha256_file(rdest / r)}  {r}\n" for r in sorted(m0)))
    write_index()
    rlab = tmp / "rlab"
    (rlab / "final").mkdir(parents=True)
    (rlab / "final" / "bin.tar.zst").write_bytes(b"zstd bin")
    (rlab / "final" / "up.tar.zst").write_bytes(b"zstd up")
    monkeypatch.setattr(ar, "R_LAB", rlab)
    for rel, data in (("build/v/bin/gmx", b"#!/bin/sh\n"), ("build/v/lib/libgromacs.so.11.0.0", b"lib"),
                      ("build/v/share/gromacs/top/residuetypes.dat", b"top")):  # extracted already: no zstd needed
        (remote / rel).parent.mkdir(parents=True, exist_ok=True)
        (remote / rel).write_bytes(data)
    plan = {"inputs": {"in/ddao/pre_em.gro": ar.sha256_file(inputs_root / "ddao/pre_em.gro"),
                       "in/w7018/w7018.gro": ar.sha256_file(inputs_root / "w7018/w7018.gro")},
            "apt": ["zstd"],
            "stock": {"archive": ["final/bin.tar.zst", ar.sha256_file(rlab / "final/bin.tar.zst"), 8],
                      "data": ["final/up.tar.zst", ar.sha256_file(rlab / "final/up.tar.zst"), 7, "upstream/share/top"],
                      "dir": "build/v", "parts": ["bin", "lib"], "so": "11",
                      "gmx_sha256": ar.sha256_file(remote / "build/v/bin/gmx"),
                      "lib_sha256": ar.sha256_file(remote / "build/v/lib/libgromacs.so.11.0.0")}}
    ar.RUN.mkdir(parents=True, exist_ok=True)
    ar.write_json(ar.RUN / "plan_m0.json", plan)
    assert ar.main(["restore-m0"]) == 2  # no running instance
    assert create(env) == 0
    assert ar.main(["restore-m0"]) == 0
    assert (remote / "work/ddao/legs/001_equil_ddao_npt_g0/leg.cpt").read_bytes() == b"DDAO CPT"
    assert (remote / "work/w7018/legs/001_equil_w7018_npt_g0/leg.cpt").read_bytes() == b"W CPT"
    assert (remote / "outbox/tpr/ddao/nvt.tpr").read_bytes() == b"ddao nvt"
    assert (remote / "outbox/tpr/ddao/npt.tpr").read_bytes() == b"ddao npt"
    assert (remote / "outbox/tpr/w7018/nvt.tpr").read_bytes() == b"w nvt"
    assert (remote / "work/ddao/nvt.tpr").read_bytes() == b"ddao nvt"  # where the M0 worker kept them (paired pins)
    assert (remote / "work/ddao/npt_eq.tpr").read_bytes() == b"ddao npt_eq"
    assert (remote / "work/w7018/nvt.tpr").read_bytes() == b"w nvt" and not (remote / "work/ddao/npt.tpr").exists()
    assert not (remote / "outbox/tpr/ddao/em.log.gz").exists() and not list(remote.glob("work/*/legs/002_*"))
    assert (remote / "in/ddao/pre_em.gro").read_bytes() == b"ddao gro\n"
    assert (remote / "in/w7018/w7018.gro").read_bytes() == b"w gro\n"
    assert (remote / "incoming/bin.tar.zst").read_bytes() == b"zstd bin"
    assert (remote / "state/lease_id").read_text().strip().isdigit()
    assert ar.main(["restore-m0"]) == 0  # idempotent: every file already present with its digest
    (rdest / "m0/tpr/ddao/nvt.tpr").write_bytes(b"corrupt")
    assert ar.main(["restore-m0"]) == 2  # the R: copy differs from its index
    (rdest / "m0/tpr/ddao/nvt.tpr").write_bytes(b"ddao nvt")
    del m0["m0/legs/001_equil_w7018_npt_g0/leg.cpt"]
    write_index()
    assert ar.main(["restore-m0"]) == 2  # the index lists no W7018 checkpoint
    m0["m0/legs/001_equil_w7018_npt_g0/leg.cpt"] = b"W CPT"
    write_index()
    (inputs_root / "ddao/pre_em.gro").write_bytes(b"edited")
    assert ar.main(["restore-m0"]) == 2  # a local input is no longer the pinned file
    (inputs_root / "ddao/pre_em.gro").write_bytes(b"ddao gro\n")
    (remote / "build/v/bin/gmx").write_bytes(b"another build")
    assert ar.main(["restore-m0"]) == 2  # stock build identity
    (remote / "build/v/bin/gmx").write_bytes(b"#!/bin/sh\n")
    assert ar.main(["restore-m0"]) == 0


def test_create_min_duration_waiver_is_targeted_and_recorded(env):
    """NEON 2026-12-20: a 1.3-day offer may be booked only by id, with a written waiver, never under one day."""
    set_state(env, offers=[offer(201, duration=1.3 * 86400), offer(202, duration=0.5 * 86400)])
    assert create(env) == 2  # the 2-day minimum rejects both
    assert create(env, "--offer", "201", "--min-duration-days", "1.0") == 2  # no written waiver
    assert create(env, "--min-duration-days", "1.0", "--duration-waiver", "x") == 2  # not targeted (no --offer)
    assert create(env, "--offer", "202", "--min-duration-days", "0.4", "--duration-waiver", "x") == 2  # under a day
    assert create(env, "--offer", "202", "--min-duration-days", "1.0", "--duration-waiver", "x") == 2  # 0.5 d < 1 d
    assert not json.loads(ar.LEASE_PATH.read_text())["active_instance"]
    assert create(env, "--offer", "201", "--min-duration-days", "1.0", "--duration-waiver", "NEON relay: (c) approved") == 0
    act = json.loads(ar.LEASE_PATH.read_text())["active_instance"]
    assert act["offer_id"] == 201 and act["duration_waiver"]["min_days"] == 1.0
    assert act["duration_waiver"]["offer_days"] == 1.3 and "NEON" in act["duration_waiver"]["reason"]


def test_paired_stage_accepts_m5_tags_like_m4(env):
    """AA-M5-3 stages a paired plan under m5 (aa_bench PAIRED_TAG_RE m[45][b-z]?); other tags stay refused."""
    assert create(env) == 0
    paired_vm(env, budget_s=60.0)
    pm = json.loads((ar.RUN / "plan_m4.json").read_text())
    for tag in ("m5", "m5b"):
        ar.write_json(ar.RUN / f"plan_{tag}.json", dict(pm, tag=tag))
        assert ar.main(["stage", "--tag", tag]) == 0
        assert (env["remote"] / tag / "in" / f"plan_{tag}.json").exists()
    for tag in ("m3", "m1b"):  # a paired plan under a suite tag is refused before any upload
        ar.write_json(ar.RUN / f"plan_{tag}.json", dict(pm, tag=tag))
        assert ar.main(["stage", "--tag", tag]) == 2
        assert not (env["remote"] / tag).exists()


def test_paired_stock_allowance_is_per_milestone():
    """NEON 2026-12-20: M5-3 pays from stock_m5_allowance_usd ($0.040) and counts only m5* paired spend; the M4
    allowance and its spend stay as they were; both stay inside the stock sub-cap."""
    t0 = 1_800_000_000
    act = {"dph_total": 0.2006, "storage_dph": 0.01, "segments": [{"state": "running", "start_utc": ar.fmt_utc(t0)}],
           "stock_windows": [], "paired_stock": []}
    lease = {"history": [{"stock_usd": 0.3023, "paired_stock": [{"tag": "m4", "seconds": 370.0, "dph": 0.238},
                                                               {"tag": "m4b", "seconds": 60.0, "dph": 0.238}]}],
             "active_instance": act, "stock_subcap_usd": 0.35, "stock_m4_allowance_usd": 0.025,
             "stock_m5_allowance_usd": 0.040}
    with pytest.raises(ar.AaError, match="M4 stock allowance"):  # M4's allowance is spent
        ar.paired_stock_check(lease, {"tag": "m4c", "stock_budget_s": 60.0})
    assert ar.paired_stock_check(lease, {"tag": "m5", "stock_budget_s": 460.0}) == pytest.approx(460 / 3600 * 0.2006)
    with pytest.raises(ar.AaError, match="M5 stock allowance"):  # 0.040 buys ~718 s at this rate
        ar.paired_stock_check(lease, {"tag": "m5", "stock_budget_s": 720.0})
    act["paired_stock"].append({"tag": "m5", "seconds": 500.0, "dph": 0.2006})  # an earlier M5-3 attempt counts
    with pytest.raises(ar.AaError, match="M5 stock allowance"):
        ar.paired_stock_check(lease, {"tag": "m5b", "stock_budget_s": 300.0})
    with pytest.raises(ar.AaError, match="M5 stock allowance"):  # no allowance recorded: no M5 paired stock
        ar.paired_stock_check(dict(lease, stock_m5_allowance_usd=None), {"tag": "m5", "stock_budget_s": 10.0})
    with pytest.raises(ar.AaError, match="no paired stock allowance"):
        ar.paired_stock_check(lease, {"tag": "m3", "stock_budget_s": 10.0})


# ------------------------------------------------------------------------------------------------ VM clock
STUB_BENCH_ARGV = r"""import json, os, sys, time
from pathlib import Path
cmd = sys.argv[1]
root = Path(sys.argv[sys.argv.index("--root") + 1])
if cmd in ("worker", "deadman"):  # record the argv the VM got, then stay alive the way the real jobs do
    (root / "state" / (cmd + ".argv.json")).write_text(json.dumps(sys.argv[1:]))
    (root / "state" / (cmd + ".stubpid")).write_text(str(os.getpid()))
    time.sleep(30)
    sys.exit(0)
if cmd == "probe":
    print(json.dumps({"state": "running", "phase": "stub", "alive": True, "deadman_alive": True}))
    sys.exit(0)
sys.exit(3)
"""

STUB_BENCH_CLOCK = r"""import json, sys
from datetime import datetime, timezone
from pathlib import Path
st = Path(sys.argv[sys.argv.index("--root") + 1]) / "state"
s = json.loads((st / "status.json").read_text()).get("state")
(st / ".local_heartbeat").touch()
print(json.dumps({"state": s, "phase": "stub", "alive": s == "running", "deadman_alive": True,
                  "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}))
"""


def _vm_clock_cmd(skew):
    return f"python3 -c 'import time; print(repr(time.time() + {skew!r}))'"


def _suite_launch_ready(env):
    assert create(env) == 0
    remote = suite_vm(env)
    assert ar.main(["stage", "--tag", "m1"]) == 0
    assert ar.main(["stop", "--reason", "M0 done"]) == 0
    assert ar.main(["start", "--reason", "M1 engine suite"]) == 0
    m1 = remote / "m1"
    (m1 / "aa_bench.py").write_text(STUB_BENCH_ARGV)
    return m1


def _kill_stubs(m1):
    for p in (m1 / "state").glob("*.stubpid"):
        try:
            os.kill(int(p.read_text()), signal.SIGTERM)
        except (ProcessLookupError, ValueError):
            pass


def _wait_for(paths, s=10.0):
    end = time.monotonic() + s
    while not all(p.exists() for p in paths) and time.monotonic() < end:
        threading.Event().wait(0.1)
    return all(p.exists() for p in paths)


@pytest.mark.parametrize("skew", [-1116.0, 3600.0])
def test_launch_passes_the_deadline_and_horizon_on_the_vm_clock(env, monkeypatch, skew):
    """Live g4 2026-12-20: the VM clock read ~1115 s behind ours, so the worker would have started legs up to ~18.6 min
    past the deadline the watch keeps (its horizon is only 15 min later); a VM clock T + 30 min ahead fires the deadman
    at launch. Launch now measures the offset and passes both times on the VM's clock (VERA 1406, NEON GO)."""
    m1 = _suite_launch_ready(env)
    monkeypatch.setattr(ar, "VM_CLOCK_CMD", _vm_clock_cmd(skew))
    try:
        t0 = time.time()
        assert ar.main(["launch", "--tag", "m1"]) == 0
        argv = {c: m1 / "state" / f"{c}.argv.json" for c in ("worker", "deadman")}
        assert _wait_for(argv.values())
        rec, P = json.loads((ar.RUN / "launch_m1.json").read_text()), ar.parse_utc
        assert abs(rec["vm_clock"]["offset_s"] - skew) < 2.0 and 0.0 <= rec["vm_clock"]["rtt_s"] <= ar.VM_CLOCK_MAX_RTT_S
        # the watch keeps the local times: suite timeout 1800 s + 900 s slack, horizon 15 min later
        assert abs(P(rec["deadline_utc"]) - (t0 + 1800.0 + ar.SUITE_SLACK_S)) < 30.0
        assert P(rec["horizon_utc"]) - P(rec["deadline_utc"]) == 900.0
        # the worker and the deadman get them on the VM's clock
        assert abs(P(rec["deadline_vm_utc"]) - P(rec["deadline_utc"]) - skew) < 2.0
        assert abs(P(rec["horizon_vm_utc"]) - P(rec["horizon_utc"]) - skew) < 2.0
        w, d = (json.loads(argv[c].read_text()) for c in ("worker", "deadman"))
        assert w[w.index("--deadline-utc") + 1] == rec["deadline_vm_utc"]
        assert d[d.index("--horizon-utc") + 1] == rec["horizon_vm_utc"]
        tz = rec["vm_tz"]
        assert abs(tz["nvsmi_minus_vm_utc_s"]) <= ar.VM_TZ_TOL_S and re.fullmatch(r"[+-]\d{4}", tz["vm_tz"])
        ev = [json.loads(x) for x in (ar.RUN / "events.jsonl").read_text().splitlines()]
        assert any(e["event"] == "launched" and abs(e["vm_clock_offset_s"] - skew) < 2.0 for e in ev)
    finally:
        _kill_stubs(m1)


def test_launch_refuses_a_non_utc_telemetry_clock_or_an_unmeasurable_vm_clock(env, monkeypatch, capsys):
    """LYRA 1408 sec 2.1 / NEON: one nvidia-smi stamp, taken as the telemetry sampler takes it (TZ=UTC), must read
    within 2 s of the VM's UTC epoch, or nothing starts; an unreadable or too slow VM clock reply refuses too."""
    m1 = _suite_launch_ready(env)
    try:
        for shift in ("-21600", "2.5"):  # a driver stamping CST despite TZ=UTC; a stamp 2.5 s off
            monkeypatch.setenv("FAKE_NVSMI_SHIFT_S", shift)
            assert ar.main(["launch", "--tag", "m1"]) == 2
            assert "LYRA 1408 sec 2.1" in capsys.readouterr().err
        monkeypatch.delenv("FAKE_NVSMI_SHIFT_S")
        monkeypatch.setattr(ar, "VM_CLOCK_CMD", "echo not-a-clock")
        assert ar.main(["launch", "--tag", "m1"]) == 2
        assert "unreadable VM clock" in capsys.readouterr().err
        monkeypatch.setattr(ar, "VM_CLOCK_CMD", "date +%s.%N")
        monkeypatch.setattr(ar, "VM_CLOCK_MAX_RTT_S", -1.0)  # every round trip too slow to place the clock
        assert ar.main(["launch", "--tag", "m1"]) == 2
        assert "not measurable" in capsys.readouterr().err
        assert not list((m1 / "state").glob("*.argv.json"))
        assert not (ar.RUN / "launch_m1.json").exists()  # nothing started, nothing recorded
        monkeypatch.setattr(ar, "VM_CLOCK_MAX_RTT_S", 10.0)
        monkeypatch.setenv("FAKE_NVSMI_SHIFT_S", "1.0")  # inside the 2 s tolerance: it launches, and a driver
        monkeypatch.setenv("FAKE_NVSMI_WARN", "1")  # warning line ahead of the stamp is skipped, not a refusal
        assert ar.main(["launch", "--tag", "m1"]) == 0
        assert _wait_for([m1 / "state" / "worker.argv.json", m1 / "state" / "deadman.argv.json"])
        tz = json.loads((ar.RUN / "launch_m1.json").read_text())["vm_tz"]
        assert 0.5 < tz["nvsmi_minus_vm_utc_s"] <= 1.0 and ar.NVSMI_STAMP_RE.fullmatch(tz["nvsmi_stamp"])
    finally:
        _kill_stubs(m1)


@pytest.mark.parametrize("shift,steps", [(0.0, 0), (3.0, 0), (20.0, 1), (-20.0, 1)])
def test_watch_records_vm_clock_steps_and_the_legs_they_touch(env, shift, steps):
    """NEON-ratified LYRA 1408 sec 2.2: a > 5 s clock step during a run (forward or backward) is recorded with its
    VM-clock window, and the timed legs whose windows meet it are listed (re-run, not scored); 3 s is not a step. The
    record goes to R: (indexed, read back) beside, not inside, the run's tree."""
    assert create(env) == 0
    m1 = env["remote"] / "m1"
    (m1 / "state").mkdir(parents=True)
    (m1 / "aa_bench.py").write_text(STUB_BENCH_CLOCK)
    (m1 / "state" / "status.json").write_text(json.dumps({"state": "running"}))
    now = time.time()
    iso = lambda x: datetime.fromtimestamp(x, timezone.utc).isoformat(timespec="microseconds")  # noqa: E731
    legs = [{"id": "near", "t0_utc": iso(now - 30), "t1_utc": iso(now + 600)},
            {"id": "far", "t0_utc": iso(now - 7200), "t1_utc": iso(now - 7000)},
            {"id": "skipped", "verdict": "NOT_RUN_BUDGET"}]
    put_outbox(m1, {"results/m1_results.json": json.dumps({"state": "done", "tag": "m1", "legs": legs}).encode()})
    ar.write_json(ar.RUN / "launch_m1.json", {"horizon_utc": ar.fmt_utc(now + 3600), "vm_clock": {
        "offset_s": 0.0, "rtt_s": 0.01, "vm_epoch": now, "local_epoch": now}})
    n = [0]

    def nap(_):
        n[0] += 1
        if n[0] == 4:
            (m1 / "state" / "status.json").write_text(json.dumps({"state": "done"}))

    out = ar.watch(0.0, tag="m1", sleep=nap, wall=lambda: time.time() + (shift if n[0] >= 2 else 0.0))
    vmc = out["vm_clock"]
    assert out["reason"].startswith("worker done") and out["readback_bad"] == [] and out["pulled"]["files"] == 1
    assert vmc["samples"] == 5 and vmc["steps"] == steps and vmc["base_source"] == "launch"
    assert abs(vmc["max_dev_s"] + shift) < 1.0  # the local clock moved by shift: the VM reads shift s behind it
    st = [json.loads(x) for x in (ar.RUN / "events.jsonl").read_text().splitlines()]
    st = [e for e in st if e["event"] == "vm_clock_step"]
    assert len(st) == steps
    rec = json.loads((ar.R_DEST / "vm_clock" / "m1_vm_clock.json").read_text())
    assert vmc["r_rel"] == "vm_clock/m1_vm_clock.json" and vmc["r_rel"] in ar.r_index()
    assert ar._r_stale("m1", {"results/m1_results.json": 0}) == []  # beside m1/, so a re-pull never flags it
    assert rec["rule"] == ar.VM_CLOCK_RULE and len(rec["probes"]) == 5 and rec["steps"] == [
        {k: v for k, v in e.items() if k not in ("event", "tag", "utc")} for e in st]
    if steps:
        assert abs(st[0]["dev_s"] + shift) < 1.0
        lo, hi = (ar.parse_utc(x) for x in st[0]["vm_window_utc"])
        assert lo <= now - 10.0 and hi >= now + 20.0 and hi - lo >= 2 * abs(shift)
        assert rec["legs_in_step_windows"] == vmc["legs_in_step_windows"] == ["near"]
    else:
        assert rec["legs_in_step_windows"] == vmc["legs_in_step_windows"] == []


def test_vm_clock_track_threshold_rebase_and_windows(tmp_path, monkeypatch):
    """Exact arithmetic: whole-second VM stamps (+0.5 s centre), the step threshold (5 s + both uncertainties), the
    rebase after a step, and each step's VM-clock window (previous to current probe, widened by |dev| + 1 s)."""
    monkeypatch.setattr(ar, "RUN", tmp_path / "run")
    monkeypatch.setattr(ar, "R_DEST", tmp_path / "rdest")
    t0 = 1_800_000_000.0
    tr = ar.VmClockTrack({"offset_s": -1115.0, "rtt_s": 0.2, "vm_epoch": t0 - 1115.0, "local_epoch": t0})

    def probe(k, off):  # a 0.2 s local bracket centred on t0 + 60 k; the VM stamp truncated to its second
        mid = t0 + 60.0 * k
        return tr.probe(ar.fmt_utc(math.floor(mid + off)), mid - 0.1, mid + 0.1, "m5")

    assert probe(1, -1115.0) == pytest.approx(-1114.5)
    assert tr.probe(None, t0, t0, "m5") is None and len(tr.samples) == 1  # a probe without utc is no sample
    probe(2, -1110.2)  # 4.5 s from the base: below 5 + 0.6 + 0.1 s
    assert tr.steps == []
    probe(3, -1100.0)  # +15.5 s: a forward step, then the base moves there
    probe(4, -1099.0)  # 1 s from the new base
    probe(5, -1130.0)  # -30 s from the new base: a backward step
    assert [s["dev_s"] for s in tr.steps] == [15.5, -30.0]
    assert [s["from_offset_s"] for s in tr.steps] == [-1115.0, -1099.5]
    assert tr.steps[0]["vm_window_utc"] == [ar.fmt_utc(t0 - 1007.0), ar.fmt_utc(t0 - 903.0)]
    assert tr.steps[1]["vm_window_utc"] == [ar.fmt_utc(t0 - 890.0), ar.fmt_utc(t0 - 798.0)]
    assert tr.summary() == {"base_source": "launch", "base_offset_s": -1115.0, "last_offset_s": -1129.5,
                            "max_dev_s": 16.5, "samples": 5, "steps": 2}
    iso = lambda x: datetime.fromtimestamp(x, timezone.utc).isoformat(timespec="microseconds")  # noqa: E731
    legs = [{"id": "a", "t0_utc": iso(t0 - 1100.0), "t1_utc": iso(t0 - 1008.0)},  # ends 1 s before window 1
            {"id": "b", "t0_utc": iso(t0 - 1100.0), "t1_utc": iso(t0 - 1006.0)},  # reaches into window 1
            {"id": "c", "t0_utc": iso(t0 - 850.0), "t1_utc": iso(t0 - 840.0)},  # inside window 2
            {"id": "d", "verdict": "NOT_RUN"}]
    assert ar.legs_in_step_windows("m5", tr.steps) is None  # no pulled results: the rule is applied on R:
    ar.write_json(ar.R_DEST / "m5" / "results" / "m5_results.json", {"legs": legs})
    assert ar.legs_in_step_windows("m5", tr.steps) == ["b", "c"]
    assert ar.legs_in_step_windows("m5", []) == []


class _WatchDied(Exception):
    pass


def _clock_run(env):
    """A suite worker stub whose probe reports the real UTC; results with a near, a far and a skipped leg; the launch
    record of a measured clock (offset 0)."""
    assert create(env) == 0
    m1 = env["remote"] / "m1"
    (m1 / "state").mkdir(parents=True)
    (m1 / "aa_bench.py").write_text(STUB_BENCH_CLOCK)
    (m1 / "state" / "status.json").write_text(json.dumps({"state": "running"}))
    now = time.time()
    iso = lambda x: datetime.fromtimestamp(x, timezone.utc).isoformat(timespec="microseconds")  # noqa: E731
    legs = [{"id": "near", "t0_utc": iso(now - 30), "t1_utc": iso(now + 600)},
            {"id": "far", "t0_utc": iso(now - 7200), "t1_utc": iso(now - 7000)},
            {"id": "skipped", "verdict": "NOT_RUN_BUDGET"}]
    put_outbox(m1, {"results/m1_results.json": json.dumps({"state": "done", "tag": "m1", "legs": legs}).encode()})
    ar.write_json(ar.RUN / "launch_m1.json", {
        "horizon_utc": ar.fmt_utc(now + 3600), "deadline_utc": ar.fmt_utc(now + 2700),
        "vm_clock": {"offset_s": 0.0, "rtt_s": 0.01, "vm_epoch": now, "local_epoch": now}})
    return m1


def _naps(m1, done_at=None, die_at=None):
    n = [0]

    def nap(_):
        n[0] += 1
        if n[0] == die_at:
            raise _WatchDied("the watch process died")
        if n[0] == done_at:
            (m1 / "state" / "status.json").write_text(json.dumps({"state": "done"}))
    return n, nap


@pytest.mark.parametrize("fail", ["pull", "stop"])
def test_the_vm_clock_record_survives_a_failed_pull_or_stop(env, monkeypatch, capsys, fail):
    """LYRA 1428 sec 2.1 (NEON-ratified): a run without its R: clock record is not of record. A watch whose pull fails
    still leaves RUN/vm_clock_<tag>.json and the manual pull that follows archives it, step legs included; a stop that
    fails after a good pull still archives it. A later pull keeps the archived record as it is."""
    m1 = _clock_run(env)
    n, nap = _naps(m1, done_at=4)
    wall = lambda: time.time() + (20.0 if n[0] >= 2 else 0.0)  # noqa: E731  (+20 s step: the near leg is in it)
    if fail == "pull":
        flaky = env["tmp"] / "flaky"
        flaky.write_text("99")
        monkeypatch.setenv("FAKE_SSH_FLAKY", "m1_results.json")
        monkeypatch.setenv("FAKE_SSH_FLAKY_FILE", str(flaky))
        monkeypatch.setattr(ar, "PULL_ATTEMPTS", 1)
        with pytest.raises(ar.AaError, match="rc=255"):
            ar.watch(0.0, tag="m1", sleep=nap, wall=wall)
    else:
        real_stop = ar.stop_instance

        def stop_then_fail(why):
            real_stop(why)
            raise ar.AaError("vastai stop: exit 1")
        monkeypatch.setattr(ar, "stop_instance", stop_then_fail)
        with pytest.raises(ar.AaError, match="stop: exit 1"):
            ar.watch(0.0, tag="m1", sleep=nap, wall=wall)
        monkeypatch.setattr(ar, "stop_instance", real_stop)
    assert json.loads(ar.LEASE_PATH.read_text())["active_instance"]["segments"][-1]["state"] == "stopped"
    local = json.loads((ar.RUN / "vm_clock_m1.json").read_text())
    assert local["schema"] == "vera.aa.vm_clock/1" and local["tag"] == "m1"
    assert local["samples"] == len(local["probes"]) == 5 and len(local["steps"]) == 1
    rel = "vm_clock/m1_vm_clock.json"
    assert (rel in ar.r_index()) == (fail == "stop")
    assert ar.main(["start", "--reason", "re-pull"]) == 0
    capsys.readouterr()
    if fail == "pull":
        monkeypatch.delenv("FAKE_SSH_FLAKY")
        assert ar.main(["pull", "--tag", "m1"]) == 0
        assert json.loads(capsys.readouterr().out)["vm_clock"] == {"r_rel": rel, "legs_in_step_windows": ["near"]}
    rec = json.loads((ar.R_DEST / rel).read_text())
    assert rel in ar.r_index() and ar.readback_all()["bad"] == []
    assert rec["legs_in_step_windows"] == ["near"] and rec["steps"] == local["steps"] and len(rec["probes"]) == 5
    assert ar.main(["pull", "--tag", "m1"]) == 0
    assert json.loads(capsys.readouterr().out)["vm_clock"]["r_rel"] == rel
    assert ar.sha256_file(ar.R_DEST / rel) == ar.r_index()[rel] and not list((ar.R_DEST / "vm_clock").glob("*.sup*"))
    _ = n


def test_a_restarted_watch_continues_the_vm_clock_record_of_its_launch(env):
    """A watch that dies mid-run leaves its probes on disk; the watch restarted for the same launch continues them, so
    a step during the gap is caught with a window reaching back to the last probe before it, and the R: record
    covers the whole run."""
    m1 = _clock_run(env)
    _, nap = _naps(m1, die_at=2)
    with pytest.raises(_WatchDied):
        ar.watch(0.0, tag="m1", sleep=nap)
    first = json.loads((ar.RUN / "vm_clock_m1.json").read_text())
    assert first["samples"] == 2 and first["steps"] == [] and first["track_state"]["resumed"] == 0
    last_vm = ar.parse_utc(first["probes"][-1]["vm_utc"])
    _, nap = _naps(m1, done_at=2)
    out = ar.watch(0.0, tag="m1", sleep=nap, wall=lambda: time.time() + 20.0)  # the clock stepped during the gap
    vmc = out["vm_clock"]
    assert vmc["samples"] == 5 and vmc["steps"] == 1 and vmc["r_rel"] == "vm_clock/m1_vm_clock.json"
    rec = json.loads((ar.R_DEST / vmc["r_rel"]).read_text())
    assert rec["track_state"]["resumed"] == 1 and rec["probes"][:2] == first["probes"]
    assert abs(rec["steps"][0]["dev_s"] + 20.0) < 1.0 and rec["steps"][0]["local_from_utc"] is not None
    assert ar.parse_utc(rec["steps"][0]["vm_window_utc"][0]) <= last_vm - 20.0
    assert rec["legs_in_step_windows"] == vmc["legs_in_step_windows"] == ["near"]
    ev = [json.loads(x)["event"] for x in (ar.RUN / "events.jsonl").read_text().splitlines()]
    assert ev.count("vm_clock_resumed") == 1 and ev.count("vm_clock_step") == 1


def test_vm_clock_resume_and_archive_belong_to_one_launch(tmp_path, monkeypatch):
    """Exact state round trip through the record; another launch's record (or an unreadable one) is set aside, never
    continued, and never archived as this launch's."""
    monkeypatch.setattr(ar, "RUN", tmp_path / "run")
    monkeypatch.setattr(ar, "R_DEST", tmp_path / "rdest")
    t0 = 1_800_000_000.0
    la = {"deadline_utc": ar.fmt_utc(t0 + 2700),
          "vm_clock": {"offset_s": -1115.0, "rtt_s": 0.2, "vm_epoch": t0 - 1115.0, "local_epoch": t0}}
    lb = dict(la, vm_clock=dict(la["vm_clock"], local_epoch=t0 + 5.0))
    ta = ar.VmClockTrack.resume("m5", la)
    assert ta.samples == [] and ta.resumed == 0 and ta.base == -1115.0
    for k, off in ((1, -1115.0), (2, -1100.0)):
        mid = t0 + 60.0 * k
        ta.probe(ar.fmt_utc(math.floor(mid + off)), mid - 0.1, mid + 0.1, "m5")
        ar.vm_clock_save("m5", la, ta)
    assert [s["dev_s"] for s in ta.steps] == [15.5]
    tb = ar.VmClockTrack.resume("m5", la)
    assert tb.state() == dict(ta.state(), resumed=1) and tb.samples == ta.samples and tb.steps == ta.steps
    mid = t0 + 180.0
    tb.probe(ar.fmt_utc(math.floor(mid - 1099.0)), mid - 0.1, mid + 0.1, "m5")  # 1 s from the continued level
    assert tb.steps == ta.steps and tb.summary()["samples"] == 3
    tc = ar.VmClockTrack.resume("m5", lb)  # another launch: a fresh track, the old record set aside
    assert tc.samples == [] and tc.resumed == 0 and not (ar.RUN / "vm_clock_m5.json").exists()
    aside = list(ar.RUN.glob("vm_clock_m5.superseded-*.json"))
    assert len(aside) == 1 and json.loads(aside[0].read_text())["samples"] == 2
    ar.vm_clock_save("m5", la, ta)
    with pytest.raises(ar.AaError, match="another launch"):
        ar.vm_clock_archive("m5", lb)
    assert not (ar.R_DEST / "vm_clock").exists()
    rel, legs = ar.vm_clock_archive("m5", la)
    assert rel == "vm_clock/m5_vm_clock.json" and legs is None  # steps, but no pulled results to place them in
    assert ar.r_index()[rel] == ar.sha256_file(ar.R_DEST / rel)
    (ar.RUN / "vm_clock_m5.json").write_text("{not json")
    assert ar.VmClockTrack.resume("m5", la).samples == []  # unreadable: set aside too, never continued
    assert len(list(ar.RUN.glob("vm_clock_m5.superseded-*.json"))) == 2
