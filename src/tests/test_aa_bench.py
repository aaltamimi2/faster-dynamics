"""Offline tests for src/aa_bench.py (VERA AA-M0 harness): parsers on real GROMACS text, input builders, and the
VM worker end to end against a fake gmx / nsys (no GPU, no network). Run: python3 -m pytest -q src/tests/test_aa_bench.py
"""
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
FIX = Path(__file__).resolve().parent / "fixtures_aa"
sys.path.insert(0, str(SRC))
import aa_bench as ab  # noqa: E402

INPUTS = ROOT / ".work" / "aa_inputs"
PLAN = ROOT / ".work" / "aa_run" / "plan_m0.json"
need_inputs = pytest.mark.skipif(not (INPUTS / "ddao" / "pre_em.gro").is_file() or not PLAN.is_file(),
                                 reason="run `aa_bench.py inputs` and `aa_bench.py plan` first")


# ------------------------------------------------------------------------------------------------ parsers
def test_mdlog_2026_footer_and_tuning_lines():
    p = ab.parse_mdlog((FIX / "mdlog2026_excerpt.txt").read_text())
    assert p["ns_day"] == 4153.320 and p["hour_ns"] == 0.006 and p["ms_step"] == 0.416
    assert p["wall_s"] == 37.445 and p["core_s"] == 598.934
    assert p["finished"] and p["pme_tune_timed"] == 4 and p["pme_tune_last_step"] == 8900
    assert p["pme_tune_optimal"] == [["128", "128", "128", "1.575"]]
    assert p["reset_lines"] and "20000" in p["reset_lines"][0]
    assert p["pairlist_setup"].startswith("Using a dual 8x4 pair-list setup")
    assert [x["which"] for x in p["lists"]][:2] == ["outer", "inner"] and p["lists"][0]["every"] == 50
    assert not p["fatal"] and p["constraint_warnings"] == 0 and not p["graph_env_seen"]
    assert ab.pme_tuning_changed(p, rc=1.2, grid=(52, 52, 52))
    assert not ab.pme_tuning_changed({"pme_tune_optimal": [["52", "52", "52", "1.200"]]})


def test_pme_final_row_and_graph_line():
    text = ("GMX_CUDA_GRAPH environment variable is detected. The experimental CUDA Graphs feature will be used if "
            "run conditions allow.\n PP/PME load balancing changed the cut-off and PME settings:\n"
            "   initial  1.200 nm  1.202 nm      52  52  52   0.115 nm  0.384 nm\n"
            "   final    1.287 nm  1.289 nm      48  48  48   0.125 nm  0.412 nm\n")
    p = ab.parse_mdlog(text)
    assert p["graph_env_seen"] and p["pme_tune_final"][0][2:5] == ["48", "48", "48"]
    assert ab.pme_tuning_changed(p)


def test_fatal_regex_is_specific():
    assert not ab.FATAL_RE.findall("lincs-warnangle = 30\nGPU error checking: enabled?\nthe fatal error was avoided\n")
    assert ab.FATAL_RE.findall("Fatal error:\nThere is no domain decomposition\n")
    assert ab.FATAL_RE.findall("CUDA error: an illegal memory access was encountered")


def test_tpr_dump_parse_on_real_2021_dump():
    f = ab.parse_tpr_dump((FIX / "dump2021_ddao_npt.txt").read_text())
    exp = dict(ab.TPR_EXPECT["common"])
    exp.update(ab.TPR_EXPECT["npt"])
    assert ab.tpr_problems(f, exp) == []
    assert f["ref-t"] == "300" and f["tau-t"] == "1" and float(f["compressibility[0][0]"]) == pytest.approx(4.5e-5)
    assert f["vdw-type"] == "Cut-off" and f["pcoupl"] == "C-rescale"
    bad = dict(exp, **{"rcoulomb": 1.0, "fourier-nx": 48})
    assert sorted(ab.tpr_problems(f, bad)) == ["fourier-nx=52 != 48", "rcoulomb=1.2 != 1.0"]
    s0 = ab.parse_tpr_dump((FIX / "dump2021_ddao_nvt_step0.txt").read_text())
    assert s0["nsteps"] == "0" and s0["nstfout"] == "1" and s0["continuation"] == "true"
    exp = dict(ab.TPR_EXPECT["common"])
    exp.update(ab.TPR_EXPECT["nvt"])
    assert ab.tpr_problems(s0, exp) == []


def test_grompp_messages_join_wrapped_blocks():
    text = textwrap.dedent("""\
        NOTE 1 [file npt.mdp]:
          nstcomm < nstcalcenergy defeats the purpose of nstcalcenergy, consider
          setting nstcomm equal to nstcalcenergy for less overhead

        WARNING 1 [file topol.top, line 12]:
          The bond in molecule-type SUR between atoms 1 and 2 has an estimated
          oscillational period of 1.0e-02 ps

        """)
    m = ab.grompp_messages(text)
    assert [x["kind"] for x in m] == ["NOTE", "WARNING"]
    assert "consider setting nstcomm" in m[0]["text"] and "oscillational period" in m[1]["text"]


# ------------------------------------------------------------------------------------------------ mdp / gro builders
def test_mdp_variant_refuses_physics_and_keeps_order():
    base = "integrator = md\nnstxout-compressed = 1000\ncompressed-x-grps = DT2_SOLUTE\nrcoulomb = 1.2\n"
    v = ab.mdp_output_variant(base, {"nstxout-compressed": "0"}, drop=("compressed-x-grps",))
    assert v == "integrator = md\nnstxout-compressed = 0\nrcoulomb = 1.2\n"
    assert ab.physics_equal(base, v)[0]
    with pytest.raises(ab.BenchError):
        ab.mdp_output_variant(base, {"rcoulomb": "1.0"})
    assert not ab.physics_equal(base, base.replace("1.2", "1.0"))[0]
    s0 = ab.mdp_output_variant(base, {"nsteps": "0", "nstfout": "1"})
    assert "nsteps = 0" in s0 and "nstfout = 1" in s0 and ab.physics_equal(base, s0)[0]


def test_gro_without_first_renumbers():
    gro = ("t\n    5\n    1SUR      C    1   0.100   0.200   0.300\n    1SUR      O    2   0.100   0.200   0.300\n"
           "    2SOL     OW    3   1.000   1.000   1.000\n    2SOL    HW1    4   1.100   1.000   1.000\n"
           "    2SOL    HW2    5   0.900   1.000   1.000\n   3.00000   3.00000   3.00000\n")
    out, nres = ab.gro_without_first(gro, 2)
    lines = out.splitlines()
    assert nres == 1 and lines[1].strip() == "3" and lines[2] == "    1SOL     OW    1   1.000   1.000   1.000"
    assert lines[-1] == "   3.00000   3.00000   3.00000"


@need_inputs
def test_staged_inputs_match_manifest_and_w7018_shape():
    man = json.loads((INPUTS / "inputs_manifest.json").read_text())["files"]
    for rel, sha in man.items():
        assert ab.sha256_file(INPUTS / rel) == sha, rel
    gro = (INPUTS / "w7018" / "w7018.gro").read_text().splitlines()
    assert int(gro[1]) == 21054 and len(gro) == 21054 + 3
    ddao = (INPUTS / "ddao" / "pre_em.gro").read_text().splitlines()
    assert gro[2][20:] == ddao[2 + 35][20:] and gro[-2][20:] == ddao[-2][20:] and gro[-1] == ddao[-1]
    for name in ("npt.mdp", "md.mdp"):
        same, diff = ab.physics_equal((INPUTS / "ddao" / name).read_text(), (INPUTS / "w7018" / name).read_text())
        assert same, diff
    plan = json.loads(PLAN.read_text())
    done = PLAN.parent / "m0" / "results" / "m0_results.json"
    if done.exists():  # M0 ran: its plan is the frozen record of that run (tool pinned in git e7c201e), never re-planned
        assert json.loads(done.read_text())["plan_sha256"] == ab.sha256_file(PLAN), "M0 plan altered after the run"
    else:
        assert plan["tool_sha256"] == ab.sha256_file(SRC / "aa_bench.py"), "plan is stale: rerun aa_bench.py plan"


# ------------------------------------------------------------------------------------------------ sizing / summaries
def test_resets_by_wall_time_and_counted_windows():
    plan = {"nsteps_round": 1000, "reset_s": 20.0, "count_target_s": 40.0, "min_nsteps": 150000,
            "max_nsteps": 2000000, "probe": {"count_s": 10.0}}
    for rate in (5120.0, 8700.0, 11000.0, 20000.0):
        n, reset = ab.formal_steps(plan, rate)
        # past the 5 s tuning delay + scan at any rate (v1's fixed 30000 was 5.9 s at the live 4080S 5.1k steps/s)
        assert reset / rate >= 20.0 and reset % 1000 == 0
        # one nsteps for all formal legs at the DDAO rate: W7018 (~1.2x faster) still counts >= 30 s (charter M4)
        assert (n - reset) / rate >= 40.0 and (n - reset) / (rate * 1.2) >= 30.0
        pn, preset = ab.probe_steps(plan, rate)
        assert preset == reset and (pn - preset) / rate >= 10.0
    assert ab.formal_steps(plan, 60000.0)[0] == 2000000


def test_nt_trigger_fires_on_any_trial_off_the_tpr_setup():
    """LYRA 0119 / spec 9.2: a leg whose tuning timed 48^3/1.287 and settled back on 52^3/1.200 still ran steps off the
    TPR Hamiltonian, so it is no physics reference and the -notunepme arm must run."""
    t52 = "step  800: timed with pme grid 52 52 52, coulomb cutoff 1.200: 50.0 M-cycles"
    t48 = "step 30000: timed with pme grid 48 48 48, coulomb cutoff 1.287: 48.5 M-cycles"
    opt52 = "              optimal pme grid 52 52 52, coulomb cutoff 1.200"
    back = ab.parse_mdlog("\n".join([t52, t48, opt52]) + "\n")
    assert back["pme_tune_timed"] == 2 and back["pme_tune_timed_setups"] == [[800, 52, 52, 52, 1.2],
                                                                              [30000, 48, 48, 48, 1.287]]
    assert ab.pme_tuning_changed(back)  # v1 (optimal/final only) said False here
    assert not ab.pme_tuning_changed(ab.parse_mdlog("\n".join([t52, opt52]) + "\n"))
    assert not ab.pme_tuning_changed(ab.parse_mdlog("no tuning lines at all\n"))
    assert ab.pme_tuning_changed(ab.parse_mdlog("\n".join([t52, "     optimal pme grid 48 48 48, coulomb cutoff 1.287"])))


def test_gpu_trace_summary_union_and_categories():
    rows = [(0, 100, "nbnxn_kernel_ElecEw_VdwLJFsw_F_cuda"), (50, 150, "pme_spline_and_spread_kernel"),
            (300, 400, "settle_kernel"), (400, 500, "lincs_kernel"), (600, 700, "vkfft_r2c")]
    s = ab.gpu_trace_summary(rows, (0.0, 1.0))
    assert s["kernels"] == 5 and s["window_ns"] == 700 and s["busy_frac"] == pytest.approx(450 / 700, abs=1e-4)
    assert s["cat_ns"] == {"nonbonded": 100, "pme_spread": 100, "update_constraints": 200, "pme_fft": 100}


def test_deadman_rules():
    t = 1000.0
    assert ab.deadman_should_stop(now=t, horizon=t - 1, hb_age=0, grace_s=60, worker_alive=True, state="running")[0]
    assert not ab.deadman_should_stop(now=t, horizon=t + 9, hb_age=999, grace_s=60, worker_alive=True,
                                      state="running")[0]
    assert ab.deadman_should_stop(now=t, horizon=t + 9, hb_age=999, grace_s=60, worker_alive=False,
                                  state="running")[0]
    assert not ab.deadman_should_stop(now=t, horizon=t + 9, hb_age=10, grace_s=60, worker_alive=False,
                                      state="done")[0]


def test_deadman_refuses_without_matching_lease(tmp_path, monkeypatch):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "lease_id").write_text("123\n")
    monkeypatch.setattr(ab, "container_env", lambda n: {"CONTAINER_API_KEY": "k", "CONTAINER_ID": "999"}[n])
    calls = []
    assert ab.worker_deadman(tmp_path, 1, "2099-01-01T00:00:00Z", interval=0,
                             api=lambda *a, **k: calls.append(a) or {}) == 0
    assert not calls and json.loads((tmp_path / "state" / "deadman.json").read_text())["available"] is False


def test_deadman_label_check_before_stop(tmp_path, monkeypatch):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "lease_id").write_text("77\n")
    monkeypatch.setattr(ab, "container_env", lambda n: {"CONTAINER_API_KEY": "k", "CONTAINER_ID": "77"}[n])
    puts = []

    def api(method, ident, key, body=None):
        if method == "PUT":
            puts.append(body)
        return {"id": 77, "label": "gmx5x_aa_g1"}
    rc = ab.worker_deadman(tmp_path, 0.0, "2000-01-01T00:00:00Z", interval=0, api=api)
    assert rc == 0 and puts == [{"state": "stopped"}]
    puts.clear()
    rc = ab.worker_deadman(tmp_path, 0.0, "2000-01-01T00:00:00Z", interval=0,
                           api=lambda m, i, k, b=None: (puts.append(b) if m == "PUT" else None) or
                           {"id": 77, "label": "gmx5x_prod_w2a"})
    assert rc == 0 and puts == []  # api_ok false at start: never armed for a foreign label


# ------------------------------------------------------------------------------------------------ worker end to end
FAKE_GMX = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
a = sys.argv[1:]
quiet = bool(a) and a[0] == "-quiet"  # gmx global option: no startup header, no closing quote
a = a[1:] if quiet else a
log = Path(os.environ["FAKE_LOG"])
with open(log, "a") as f:
    f.write(json.dumps({"argv": a, "quiet": quiet, "graph": os.environ.get("GMX_CUDA_GRAPH"), "cwd": os.getcwd()}) + "\n")
def opt(k, d=None):
    return a[a.index(k) + 1] if k in a else d
def mdp(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.split(";")[0]
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip().lower().replace("_", "-")] = v.strip()
    return out
if a[0] == "--version":
    print("GROMACS version:     2026.4-dev-20261002-6c69f72-unknown\nPrecision:           mixed\nGPU support:         CUDA")
    sys.exit(0)
if a[0] == "grompp":
    m = mdp(opt("-f"))
    if m.get("compressed-x-grps", "System") not in ("", "System") and "-n" not in a:
        print("Fatal error:\nGroup DT2_SOLUTE referenced in the .mdp file was not found in the index file.")
        sys.exit(1)
    gro = Path(opt("-c")).read_text().splitlines()
    tpr = {"mdp": m, "natoms": int(gro[1]), "cpt": opt("-t"), "gro": str(Path(opt("-c")).resolve())}
    Path(opt("-o")).write_text(json.dumps(tpr))
    Path(opt("-po")).write_text("; processed\n")
    print("NOTE 1 [file x.mdp]:\n  nstcomm < nstcalcenergy defeats the purpose of nstcalcenergy, consider\n  setting it\n")
    sys.exit(0)
if a[0] == "dump":
    q = ['"Big Data is like teenage sex" (Dan Ariely)', '"It\'s almost like LINPACK" (Jeff Hammond)',
         '"Everything Must Go" (Manic Street Preachers)'][os.urandom(1)[0] % 3]
    def emit(text):
        # live 2026.4 (LYRA 0310): the closing quote goes to unbuffered stderr at exit, before the last block of the
        # block-buffered stdout is flushed, so a merged capture tears a line near the end; -quiet prints no quote
        k = len(text) if quiet else max(1, len(text) - 9)
        sys.stdout.write(text[:k]); sys.stdout.flush()
        if not quiet:
            sys.stderr.write("\nGROMACS reminds you: %s\n\n" % q); sys.stderr.flush()
        sys.stdout.write(text[k:]); sys.stdout.flush()
    if not quiet:  # stderr startup header with the cwd and the command line
        sys.stderr.write("                      :-) GROMACS - gmx dump, 2026.4-dev-20261002-6c69f72-unknown (-:\n\n"
                         "Executable:   /opt/gmx/bin/gmx\nData prefix:  /opt/gmx\nWorking dir:  %s\nCommand line:\n"
                         "  gmx dump %s %s\n\n" % (os.getcwd(), a[1], a[2]))
        sys.stderr.flush()
    if a[1] != "-s":
        emit("frame 0 dump of " + Path(a[2]).name + "\n")
        sys.exit(0)
    for _ in range(2):
        sys.stderr.write("Reading file %s, VERSION 2026.4-dev-20261002-6c69f72-unknown (single precision)\n" % a[2])
    sys.stderr.flush()
    L = []
    L.append("%s:" % a[2])
    t = json.loads(Path(a[2]).read_text()); m = t["mdp"]
    npt = m.get("pcoupl", "no").lower() == "c-rescale"
    em = m.get("integrator") == "steep"
    rows = {"integrator": m.get("integrator"), "dt": m.get("dt", "0.001"), "nsteps": m.get("nsteps", "0"),
            "comm-mode": "Linear", "nstcomm": "100", "ld-seed": "-12345", "nstcalcenergy": m.get("nstcalcenergy", "100"),
            "cutoff-scheme": "Verlet", "nstlist": "20", "verlet-buffer-tolerance": "0.005", "rlist": "1.224",
            "coulombtype": "PME", "rcoulomb": "1.2", "epsilon-r": "1", "vdw-type": "Cut-off",
            "vdw-modifier": "Force-switch", "rvdw-switch": "1", "rvdw": "1.2", "DispCorr": "No", "fourier-nx": "52",
            "fourier-ny": "52", "fourier-nz": "52", "pme-order": "4", "ewald-rtol": "1e-05",
            "tcoupl": "No" if em or m.get("tcoupl", "").lower() == "no" else "V-rescale", "nsttcouple": "100",
            "pcoupl": "C-rescale" if npt else "No",
            "pcoupltype": "Isotropic", "nstpcouple": "100" if npt else "-1", "tau-p": "5" if npt else "1",
            "constraint-algorithm": "Lincs", "continuation": "true" if m.get("continuation") == "yes" else "false"}
    L.append("header:\n   natoms = %d\ninputrec:" % t["natoms"])
    for k, v in rows.items():
        L.append("   %-30s = %s" % (k, v))
    c = "4.50000e-05" if npt else "0.00000e+00"
    L.append("   compressibility (3x3):\n      compressibility[    0]={ %s,  0.00000e+00,  0.00000e+00}" % c)
    L.append("   ref-p (3x3):\n      ref-p[    0]={ %s,  0.00000e+00,  0.00000e+00}" % ("1.00000e+00" if npt else "0.00000e+00"))
    L.append("grpopts:\n   nrdf:       42188\n   ref-t:         300\n   tau-t:           1")
    # a real dump ends with the topology and the x, v arrays: the live tear lands in a v[...] line (LYRA 0310)
    L.append("x (2x3):\n   x[    0]={ 1.00000e+00,  2.00000e+00,  3.00000e+00}\n   x[    1]={ 1.10000e+00,  2.10000e+00,  3.10000e+00}")
    L.append("v (2x3):\n   v[    0]={ 6.57553e-02, -1.25000e-01,  3.00000e-01}\n   v[    1]={-2.00000e-02,  4.50000e-01, -6.25000e-02}")
    emit("\n".join(L) + "\n")
    sys.exit(0)
if a[0] == "trjconv":  # live 2026.4: prompts for the output group on stdin; a .cpt is read as one frame
    import struct
    if sys.stdin.read().strip() != "0":
        print("Fatal error:\nno output group selected")
        sys.exit(1)
    if not Path(opt("-f")).read_bytes().startswith(b"CPT"):
        print("Fatal error:\nnot a checkpoint")
        sys.exit(1)
    n = json.loads(Path(opt("-s")).read_text())["natoms"]
    hdr = struct.pack(">iii", 1993, 13, 12) + b"GMX_trn_file" + struct.pack(
        ">13i", 0, 0, 36, 0, 0, 0, 0, 12 * n, 12 * n, 0, n, 50000, 0) + struct.pack(">ff", 100.0, 0.0)
    body = struct.pack(">9f", 3.0, 0, 0, 0, 3.0, 0, 0, 0, 3.0) + struct.pack(
        ">%df" % (6 * n), *([0.1 + 0.1 * i for i in range(3 * n)] + [0.01 * (i - 4) for i in range(3 * n)]))
    Path(opt("-o")).write_bytes(hdr + body)
    print("Select a group: Selected 0: 'System'\nLast frame          0 time  100.000")
    sys.exit(0)
if a[0] == "mdrun":
    t = json.loads(Path(opt("-s")).read_text()); m = t["mdp"]
    if os.environ.get("FAKE_GMX_TOUCH_TPR"):
        Path(opt("-s")).write_text(json.dumps({**t, "touched": t.get("touched", 0) + 1}))
    d = opt("-deffnm"); n = int(opt("-nsteps", m.get("nsteps", "0")))
    fail = os.environ.get("FAKE_FAIL", "")
    graph = os.environ.get("GMX_CUDA_GRAPH") == "1"
    if opt("-bonded") == "gpu" and t["natoms"] == 21054:
        print("Fatal error:\nBonded interactions can not be computed on a GPU: None of the bonded types are implemented on the GPU.")
        sys.exit(1)
    if fail and fail == ("%s_%d_%s" % ("g1" if graph else "g0", n, t["natoms"])):
        print("Fatal error:\ninjected failure")
        sys.exit(1)
    if m.get("integrator") == "steep":
        Path(d + ".log").write_text("Steepest Descents converged to Fmax < 1000 in 321 steps\n")
        Path(d + ".gro").write_text(Path(t["gro"]).read_text())
        Path(d + ".edr").write_bytes(b"edr")
        sys.exit(0)
    L = ["GROMACS version:     2026.4-dev-20261002-6c69f72-unknown", "Input Parameters:"]
    cen = os.environ.get("FAKE_CENSUS", "")  # R1 (LYRA 1127): "PU" or "PU:OSLIMIT:RECOMMENDED"
    if cen:
        pu, _, lim = cen.partition(":")
        L.insert(1, "Running on 1 node with total %d cores, %s processing units, 1 compatible GPU" % (int(pu) // 2, pu))
        if lim:
            L.insert(2, "    CPU limit set by OS: %s   Recommended max number of threads: %s" % tuple(lim.split(":")))
    L += ["   %-30s = %s" % (k, m[k]) for k in ("dt", "nstcomm", "nstlog", "nstcalcenergy", "nstenergy",
                                               "nstxout-compressed", "nsttcouple") if k in m]
    if graph:
        L.append("GMX_CUDA_GRAPH environment variable is detected. The experimental CUDA Graphs feature will be used if run conditions allow.")
    L += ["Changing nstlist from 20 to 100, rlist from 1.224 to 1.316",
          "Using a dual 8x8 pair-list setup updated with dynamic pruning:",
          "  outer list: updated every 100 steps, buffer 0.116 nm, rlist 1.316 nm",
          "  inner list: updated every  14 steps, buffer 0.002 nm, rlist 1.202 nm"]
    if n >= 20000 and "-notunepme" not in a:
        L += ["step 3000: timed with pme grid 52 52 52, coulomb cutoff 1.200: 50.0 M-cycles",
              "step 3200: timed with pme grid 48 48 48, coulomb cutoff 1.287: 48.0 M-cycles",
              "              optimal pme grid 48 48 48, coulomb cutoff 1.287"]
    r = opt("-resetstep")
    nsd = 1600.0 * (1.03 if graph else 1.0) * (0.97 if "-notunepme" in a else 1.0)
    rates = json.loads(os.environ.get("FAKE_RATE_BY_NTOMP") or "{}")  # R1: a rate per -ntomp, Wall t to match
    nsd *= float(rates.get(opt("-ntomp"), 1.0))
    wall = (n - int(r)) * float(m.get("dt", "0.002")) * 86400.0 / (nsd * 1000.0) if rates and r else 30.0
    # stock 2026 (pme_load_balancing.cpp, resethandler.cpp): tuning starts after 5 s wall, the scan takes ~3 s more,
    # and a counter reset while it is active is fatal (live 2026-12-20, fixed 30000-step reset on a 4080S)
    if r and n >= 20000 and "-notunepme" not in a and int(r) / (nsd / 86400.0 * 1000.0 / 0.002) < 8.0:
        L += ["", "Fatal error:", "PME tuning was still active when attempting to reset mdrun counters at step",
              "%s. Try resetting counters later in the run, e.g. with gmx mdrun -resetstep." % r]
        Path(d + ".log").write_text("\n".join(L) + "\n")
        sys.stderr.write("Fatal error:\nPME tuning was still active when attempting to reset mdrun counters\n")
        sys.exit(1)
    if r:
        L.append("step %s: resetting all time and cycle counters" % r)
    L += ["", "               Core t (s)   Wall t (s)        (%)", "       Time:      %.3f       %.3f     1000.0" % (10 * wall, wall),
          "                 (ns/day)    (hour/ns)    (ms/step)  (Matom*steps/s) ",
          "Performance:     %.3f        0.015        0.108          195.000 " % nsd,
          "Finished mdrun on rank 0 Sat Dec 20 01:00:00 2026"]
    Path(d + ".log").write_text("\n".join(L) + "\n")
    Path(d + ".edr").write_bytes(b"edr")
    Path(d + ".cpt").write_bytes(b"CPT" + b"\0" * 61)
    if "-noconfout" not in a:
        Path(d + ".gro").write_text(Path(t["gro"]).read_text())
    if m.get("nstfout") == "1":
        Path(d + ".trr").write_bytes(b"trr")
    if int(m.get("nstxout-compressed", "0") or 0) > 0:
        txt = ("xtc every %s of %s\n" % (m["nstxout-compressed"], m.get("compressed-x-grps", "System"))).encode()
        head = b"".join(int(v).to_bytes(4, "big") for v in (1995, m["fake-xtc-natoms"], 0)) if "fake-xtc-natoms" in m else b""
        Path(d + ".xtc").write_bytes(head + txt)
    sys.exit(0)
sys.exit(3)
'''

FAKE_NSYS = r'''#!/usr/bin/env python3
import subprocess, sys
from pathlib import Path
a = sys.argv[1:]
if a[0] == "--version":
    print("NVIDIA Nsight Systems version 2025.1.1.65-251135427971v0"); sys.exit(0)
if a[0] == "profile":
    i = a.index("-o"); out = a[i + 1]; rest = a[i + 2:]
    assert "--capture-range=cudaProfilerApi" in a and "--cuda-graph-trace=node" in a
    rc = subprocess.call(rest)
    Path(out + ".nsys-rep").write_bytes(b"rep")
    sys.exit(rc)
if a[0] == "stats":
    base = a[a.index("--output") + 1]
    rows = ['"Start (ns)","Duration (ns)","CorrId","Name"', '1000,400,1,"nbnxn_kernel_ElecEw_VdwLJFsw_F_cuda"',
            '1500,200,2,"pme_spline_and_spread_kernel"', '1800,100,3,"[CUDA memcpy Device-to-Host]"',
            '2000,300,4,"settle_kernel"']
    Path(base + "_cuda_gpu_trace.csv").write_text("\n".join(rows) + "\n"); sys.exit(0)
sys.exit(3)
'''


def make_root(tmp_path, plan_edit=None):
    root = tmp_path / "aa"
    (root / "in").mkdir(parents=True)
    plan = json.loads(PLAN.read_text())
    if plan_edit:
        plan_edit(plan)
    (root / "in" / "plan_m0.json").write_text(json.dumps(plan))
    for sysk in ("ddao", "w7018"):
        shutil.copytree(INPUTS / sysk, root / "in" / sysk)
    bins = tmp_path / "bin"
    bins.mkdir()
    for name, body in (("gmx", FAKE_GMX), ("nsys", FAKE_NSYS)):
        (bins / name).write_text(body)
        (bins / name).chmod(0o755)
    return root, bins


def run_worker(tmp_path, monkeypatch, *, deadline_s=7200, fail="", plan_edit=None):
    root, bins = make_root(tmp_path, plan_edit)
    log = tmp_path / "gmx_calls.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.setenv("FAKE_FAIL", fail)
    monkeypatch.setattr(ab, "effective_cpus", lambda: 16.0)
    monkeypatch.setattr(ab.Worker, "verify_stock", lambda self: {"ok": True, "stubbed": True})
    w = ab.Worker(root, ab.utc_now()[:0] + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + deadline_s)),
                  16, gmx_override=str(bins / "gmx"), nsys_override=str(bins / "nsys"))
    rc = w.main()
    calls = [json.loads(x) for x in log.read_text().splitlines()]
    res = json.loads((root / "outbox" / "results" / "m0_results.json").read_text())
    return rc, w, res, calls, root


@need_inputs
def test_worker_end_to_end(tmp_path, monkeypatch):
    rc, w, res, calls, root = run_worker(tmp_path, monkeypatch)
    assert rc == 0 and res["state"] == "done", w.status["problems"]
    legs = res["legs"]
    formal = [l for l in legs if l["kind"] == "formal" and l["arm"] in ("g0", "g1")]
    assert len(formal) == 16 and all(l["verdict"] == "OK" for l in formal)
    nt = [l for l in legs if l["arm"] == "nt"]
    assert len(nt) == 6 and all(l["verdict"] == "OK" and "-notunepme" in l["argv"] for l in nt)  # fake tuning moved
    fs, ps = res["formal_sizing"], res["probe_sizing"]
    assert {l["nsteps"] for l in formal} == {fs["nsteps"]} and {l["resetstep"] for l in formal} == {fs["resetstep"]}
    assert fs["resetstep"] / fs["probe_steps_per_s"] >= 20.0 and ps["resetstep"] / ps["equil_steps_per_s"] >= 20.0
    assert all(l["resetstep"] == ps["resetstep"] for l in legs if l["kind"] == "probe")
    assert all(n["resetstep"] == fs["resetstep"] and n["nsteps"] == fs["resetstep"] + 10000 for n in res["nsys"])
    for l in legs:
        if l.get("argv"):
            b = l["argv"][l["argv"].index("-bonded") + 1]
            assert b == ("cpu" if l["system"] == "w7018" else "gpu"), l["id"]
            assert ("GMX_CUDA_GRAPH" in l["env"]) == bool(l.get("graph_env_seen")), l["id"]
            assert ("-noconfout" in l["argv"]) == (l["kind"] != "equil")
            assert ("-notunepme" in l["argv"]) == (l["arm"] == "nt" or l["kind"] == "nve"), l["id"]  # LYRA 0034
    g1 = [l for l in formal if l["arm"] == "g1"]
    assert all(l["env"] == {"GMX_CUDA_GRAPH": "1"} for l in g1)
    lay = res["layout"]
    assert lay["candidates"] == [c for c in (6, 8, 12, 16) if c <= w.vcpu]
    assert len([l for l in legs if l["kind"] == "probe"]) == len(lay["candidates"])
    assert lay["chosen_ntomp"] == min(lay["candidates"])  # fake: equal speed, so the tie rule takes the fewest threads
    s0r = res["step0"]
    assert len(s0r) == 8 and all(r["verdict"] == "OK" for r in s0r), s0r
    for r in s0r:
        a = r["argv"]
        assert a[a.index("-nsteps") + 1] == "1" and not any(k == "GMX_CUDA_GRAPH" for k in r["gmx_env"])
        if r["run"].startswith("cpu"):
            assert a[a.index("-nb") + 1] == "cpu" and a[a.index("-update") + 1] == "cpu"
        else:
            assert a[a.index("-bonded") + 1] == ("cpu" if r["system"] == "w7018" else "gpu")
        assert set(r["dump_diff_keys"]) <= ab.OUTPUT_KEYS and r["tpr_sha256"] != r["base_tpr_sha256"]
    for sysk in ("ddao", "w7018"):  # LYRA 0112: the output-only TPR's dump sits beside the step-0 runs, in MANIFEST
        assert (root / "outbox" / "step0" / sysk / "nvt_step0_dump.txt.gz").exists()
        assert f"step0/{sysk}/nvt_step0_dump.txt.gz" in (root / "outbox" / "MANIFEST.tsv").read_text()
    by = {(r["system"], r["run"]): r["ntomp"] for r in s0r}
    assert by[("ddao", "cpu_a")] != by[("ddao", "cpu_b")]
    nve = res["nve"]
    assert len(nve) == 2 and all(l["verdict"] == "OK" and l["kind"] == "nve" and l["argv"][3].endswith("nve.tpr")
                                 for l in nve)
    assert all(n["verdict"] == "OK" and n["summary"]["kernels"] == 3 and n["summary"]["steps_in_window"] == 10000
               for n in res["nsys"])
    s0 = [c for c in calls if c["argv"][0] == "grompp" and "nvt_step0" in c["argv"][c["argv"].index("-o") + 1]]
    assert len(s0) == 2 and all("-t" in c["argv"] for c in s0)  # exact NVT start state (LYRA 0016)
    # -notunepme legs (physics references when tuning moved) run after the timing block and before nsys
    nt_idx = [int(l["id"][:3]) for l in legs if l["arm"] == "nt"]
    timing_idx = [int(l["id"][:3]) for l in formal]
    nsys_idx = [int(n["id"][:3]) for n in res["nsys"]]
    assert max(timing_idx) < min(nt_idx) and max(nt_idx) < min(nsys_idx)
    # fake tuning moves in every tuned leg, so the TPR-Hamiltonian pointers are the first nt legs
    refs = res["tpr_hamiltonian_refs"]
    first_nt = {}
    for l in legs:
        if l["arm"] == "nt":
            first_nt.setdefault(f"{l['system']}/{l['ens']}", l["id"])
    assert refs == first_nt and set(refs) == {"ddao/npt", "ddao/nvt", "w7018/nvt"}
    eq_tprs = [c for c in calls if c["argv"][0] == "grompp" and c["argv"][c["argv"].index("-o") + 1].endswith(
        ("npt_eq.tpr", "/nvt.tpr"))]
    assert len(eq_tprs) == 4 and all("-t" in c["argv"] for c in eq_tprs)
    assert all("-maxwarn" in c["argv"] and c["argv"][c["argv"].index("-maxwarn") + 1] == "0"
               for c in calls if c["argv"][0] == "grompp")
    man = (root / "outbox" / "MANIFEST.tsv").read_text().splitlines()
    for line in man:
        rel, size, sha = line.split("\t")
        assert ab.sha256_file(root / "outbox" / rel) == sha and int(size) == (root / "outbox" / rel).stat().st_size
    rels = {x.split("\t")[0] for x in man}
    assert {"step0/ddao/cpu_a/trr_dump.txt.gz", "step0/w7018/gpu_b/s0.trr.gz", "step0/ddao/tpr_dump_diff.txt"} <= rels
    # LYRA 0027: NVE legs carry full-system frames every 1 ps; formal + NVE legs keep EDR and its dump -e text
    for l in nve:
        assert l["xtc"] == f"legs/{l['id']}/leg.xtc" and l["xtc"] in rels
        assert (root / "outbox" / l["xtc"]).read_text() == "xtc every 500 of System\n"
        assert {f"legs/{l['id']}/leg.edr", f"legs/{l['id']}/edr_dump.txt.gz"} <= rels
    for l in formal:
        assert {f"legs/{l['id']}/leg.edr", f"legs/{l['id']}/edr_dump.txt.gz"} <= rels
    nve_mdp = [c for c in calls if c["argv"][0] == "grompp" and c["argv"][c["argv"].index("-o") + 1].endswith("nve.tpr")]
    assert len(nve_mdp) == 2
    for c in nve_mdp:
        text = Path(c["argv"][c["argv"].index("-f") + 1]).read_text()
        d = ab.mdp_dict(text)
        assert (d["nstxout-compressed"], d["compressed-x-grps"], d["compressed-x-precision"]) == ("500", "System", "1000")
        assert d["tcoupl"] == "no" and d["nstcalcenergy"] == d["nstenergy"] == "100"
    fastest = res["summary"]["fastest_stock"]
    assert fastest["ddao/npt"] == "ddao/npt/g1"  # fake: g1 3% faster than g0, nt 3% slower


@need_inputs
def test_worker_smoke_failure_blocks_formal_arm(tmp_path, monkeypatch):
    rc, w, res, calls, root = run_worker(tmp_path, monkeypatch, fail="g1_500_21089")
    g1 = [l for l in res["legs"] if l["kind"] == "formal" and l["arm"] == "g1" and l["system"] == "ddao"]
    assert g1 and all(l["verdict"] == "NOT_RUN" and "smoke" in l["why"] for l in g1)
    assert all(l["verdict"] == "OK" for l in res["legs"] if l["kind"] == "formal" and l["arm"] == "g0")


@need_inputs
def test_reset_inside_pme_tuning_is_fatal_like_stock(tmp_path, monkeypatch):
    """Live 2026-12-20 regression: resets that land inside stock PME tuning kill every probe leg (and the worker)."""
    rc, w, res, calls, root = run_worker(tmp_path, monkeypatch, plan_edit=lambda p: p.update(reset_s=3.0))
    assert rc != 0 and res["state"] == "error"
    assert any("layout probe: no candidate completed" in x for x in w.status["problems"])
    probes = [l for l in res["legs"] if l["kind"] == "probe"]
    assert probes and all(l["verdict"] == "HARD_FAIL" for l in probes)


@need_inputs
def test_worker_deadline_skips_instead_of_overrunning(tmp_path, monkeypatch):
    def long_formal(plan):  # formal legs (and only they) no longer fit the stock deadline
        plan.update(count_target_s=3000.0, max_nsteps=5_000_000)
    rc, w, res, calls, root = run_worker(tmp_path, monkeypatch, deadline_s=420, plan_edit=long_formal)
    assert res["state"] == "done" and all(r["verdict"] == "OK" for r in res["step0"])
    formal = [l for l in res["legs"] if l["kind"] == "formal"]
    assert formal and all(l["verdict"] in ("NOT_RUN", "SKIPPED") for l in formal)
    assert any("stock deadline" in (l.get("why") or "") for l in formal)



# ------------------------------------------------------------------------------------------------ M1+ suite leg
STUB_SUITE = r"""#!/usr/bin/env bash
set -u
IN="$1"; START="$2"; OUT="$3"; GRO="$4"
mkdir -p "$OUT/g0" "$OUT/bench_r1"
test -f "$IN/$GRO" || { echo "no gro"; exit 7; }
head -c 4 "$START" | od -An -tx1 > "$OUT/g0/start_magic.txt"
echo "arch=$AA_NVCC_ARCH gmx=$GMX_BIN" > "$OUT/env.txt"
head -c 3000 /dev/zero > "$OUT/g0/forces.f64"
head -c 2000000 /dev/zero > "$OUT/g1.trr"
printf '#!/bin/sh\necho engine\n' > "$OUT/aa_md_cli"; chmod +x "$OUT/aa_md_cli"
echo '{"steps": [{"step": "g0", "rc": 0}]}' > "$OUT/suite_summary.json"
echo "host 10.1.2.3 done" > "$OUT/g0.log"
echo "suite stdout line"
if [ -n "${SUITE_V10:-}" ]; then  # aa_run_v10_probe.sh layout: logs/<step>.log + suite_summary.tsv
  mkdir -p "$OUT/logs"
  printf 'step\trc\twall_s\tnotes\n' > "$OUT/suite_summary.tsv"
  echo "RUN COMPLETE (bench): meas_steps=20000 wall=2.000 s | 100.00 us/step | 1728.00 ns/day | missed=0 dup=0 coreV=0 cwarn=0 ovf=0 audits=4 dMaxOut=0.0100 dMaxIn=0.0100 nm" > "$OUT/logs/ok.log"
  printf 'ok\t0\t3\tx\n' >> "$OUT/suite_summary.tsv"
  echo "RUN COMPLETE (bench): meas_steps=20000 wall=2.000 s | 90.00 us/step | 1920.00 ns/day | missed=0 dup=0 coreV=0 cwarn=7 ovf=2 audits=4 dMaxOut=0.0100 dMaxIn=0.0100 nm" > "$OUT/logs/nan.log"
  printf 'nan\t0\t3\tx\n' >> "$OUT/suite_summary.tsv"
  echo "RUN FAILED (bench, fail-closed VOID): wall=1.000 s | missed=0 dup=0 coreV=0 cwarn=0 ovf=2 audits=4 dMaxOut=0.0100 dMaxIn=0.0100 nm" > "$OUT/logs/failed.log"
  printf 'failed\t3\t2\tx\n' >> "$OUT/suite_summary.tsv"
fi
if [ -n "${SUITE_SLEEP:-}" ]; then sleep "$SUITE_SLEEP"; fi
exit "${SUITE_RC:-0}"
"""


def suite_root(tmp_path, *, timeout_s=600.0, env_extra=None, start_sha=None):
    vm = tmp_path / "vm"
    root = vm / "m1"
    (vm / "in" / "w7018").mkdir(parents=True)
    gro = vm / "in" / "w7018" / "w7018.gro"
    gro.write_text("w7018\n    3\n    1SOL     OW    1   1.000   1.000   1.000\n   3.0   3.0   3.0\n")
    start = vm / "outbox" / "step0" / "w7018" / "gpu_a" / "s0.trr.gz"
    start.parent.mkdir(parents=True)
    raw = bytes([0, 0, 7, 0xC9]) + b"trr-frame-bytes"
    with gzip.open(start, "wb") as g:
        g.write(raw)
    (root / "src").mkdir(parents=True)
    (root / "in").mkdir()
    (root / "src" / "aa_run_m1_suite.sh").write_text(STUB_SUITE)
    (root / "src" / "aa_x.cuh").write_text("// engine header\n")
    files = [{"rel": r, "sha256": ab.sha256_file(root / r), "size": (root / r).stat().st_size}
             for r in ("src/aa_run_m1_suite.sh", "src/aa_x.cuh")]
    plan = {"schema": ab.SUITE_SCHEMA, "kind": "suite", "tag": "m1", "files": files,
            "inputs": {"../in/w7018/w7018.gro": ab.sha256_file(gro)}, "inputs_dir": "../in/w7018", "gro": "w7018.gro",
            "start": {"rel": "../outbox/step0/w7018/gpu_a/s0.trr.gz", "m0_rel": "step0/w7018/gpu_a/s0.trr.gz",
                      "sha256": start_sha or ab.sha256_file(start), "size": start.stat().st_size},
            "stock": {"dir": "../stock"}, "version_require": [],
            "suite": {"script": "src/aa_run_m1_suite.sh", "timeout_s": timeout_s,
                      "env": {"AA_NVCC_ARCH": "sm_89", **(env_extra or {})}},
            "reserve_s": 1.0, "compress_min_bytes": 1 << 20, "outbox_max_bytes": 3 << 30}
    (root / "in" / "plan_m1.json").write_text(json.dumps(plan))
    return root, raw


FAKE_NVSMI = r"""#!/usr/bin/env python3
import os, signal, sys, time
args = sys.argv[1:]
fields = next(a.split("=", 1)[1] for a in args if a.startswith("--query-gpu=")).split(",")
loop = int(args[args.index("-lms") + 1]) if "-lms" in args else None
units = "nounits" not in next((a for a in args if a.startswith("--format=")), "")
if os.environ.get("FAKE_NVSMI_FAIL"):
    print("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.", file=sys.stderr)
    sys.exit(9)
known = os.environ.get("FAKE_NVSMI_KNOWN")
for f in fields:
    if known and f not in known.split(","):
        print(f'Field "{f}" is not a valid field to query.', file=sys.stderr)
        sys.exit(2)
limits = [float(x) for x in os.environ.get("FAKE_NVSMI_LIMITS", "220").split(",")]
if loop is not None and os.environ.get("FAKE_NVSMI_PIDFILE"):
    with open(os.environ["FAKE_NVSMI_PIDFILE"], "a") as pf:
        pf.write(f"{os.getpid()}\n")
die_after = int(os.environ.get("FAKE_NVSMI_DIE_AFTER", "0"))
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))


def row(i):
    now = time.time()
    busy = loop is None or i > 0  # the first loop row is an idle sample
    lim = f"{limits[min(i, len(limits) - 1)]:.2f}"
    v = {"timestamp": time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(now)) + f".{int(now * 1000) % 1000:03d}",
         "power.draw": "177.50" if busy else "21.30", "power.limit": lim, "enforced.power.limit": lim,
         "power.default_limit": "285.00", "power.min_limit": "100.00", "power.max_limit": "320.00",
         "clocks.sm": "2865" if busy else "210", "clocks.gr": "2865" if busy else "210",
         "clocks.mem": "10251" if busy else "405", "clocks.max.sm": "3135", "clocks.max.mem": "10501",
         "temperature.gpu": "52", "utilization.gpu": "100" if busy else "0", "pstate": "P2" if busy else "P8",
         "clocks_throttle_reasons.active": "0x0000000000000004" if busy and i % 3 == 2 else
         ("0x0000000000000000" if busy else "0x0000000000000001"),
         "name": "NVIDIA GeForce RTX 4070 Ti SUPER", "driver_version": "570.00", "memory.total": "16376",
         "pcie.link.gen.max": "4", "pcie.link.width.max": "16"}
    if units:
        for k in ("power.draw", "power.limit", "power.default_limit", "power.min_limit", "power.max_limit"):
            v[k] += " W"
    return ", ".join(v[f] for f in fields)


i = 0
while True:
    print(row(i), flush=True)
    i += 1
    if loop is None or (die_after and i >= die_after):
        break
    time.sleep(loop / 1000.0)
"""


@pytest.fixture(autouse=True)
def fake_nvsmi(tmp_path_factory, monkeypatch):
    """No test here queries the real GPU: the worker's NVSMI is a deterministic fake (220 W cap, idle first row)."""
    exe = tmp_path_factory.getbasetemp() / "fake_nvsmi" / "nvidia-smi"
    if not exe.exists():
        exe.parent.mkdir(exist_ok=True)
        exe.write_text(FAKE_NVSMI)
        exe.chmod(0o755)
    monkeypatch.setattr(ab, "NVSMI", str(exe))
    for k in ("FAKE_NVSMI_FAIL", "FAKE_NVSMI_KNOWN", "FAKE_NVSMI_LIMITS", "FAKE_NVSMI_PIDFILE", "FAKE_NVSMI_DIE_AFTER"):
        monkeypatch.delenv(k, raising=False)
    return exe


def run_suite_worker(root, monkeypatch, deadline_s=3600):
    monkeypatch.setattr(ab, "effective_cpus", lambda: 8.0)
    monkeypatch.setattr(ab.Worker, "verify_stock", lambda self: {"ok": True, "stubbed": True})
    deadline = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + deadline_s))
    rc = ab.main(["worker", "--root", str(root), "--plan-name", "plan_m1.json", "--deadline-utc", deadline,
                  "--vcpu", "4"])
    status = json.loads((root / "state" / "status.json").read_text())
    man = {}
    for line in (root / "outbox" / "MANIFEST.tsv").read_text().splitlines():
        rel, size, sha = line.split("\t")
        man[rel] = (int(size), sha)
    res = json.loads((root / "outbox" / "results" / "m1_results.json").read_text())
    return rc, status, man, res


def test_suite_worker_runs_pinned_suite_and_collects_everything(tmp_path, monkeypatch):
    root, raw = suite_root(tmp_path)
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert rc == 0 and status["state"] == "done" and res["state"] == "done"
    assert res["suite"]["rc"] == 0 and not res["suite"]["timed_out"]
    assert res["inputs"]["start_trr_sha256"] == hashlib.sha256(raw).hexdigest()
    for rel in ("m1/g0/start_magic.txt", "m1/env.txt", "m1/g0/forces.f64", "m1/g1.trr.gz", "m1/aa_md_cli",
                "m1/suite_summary.json", "m1/g0.log", "m1/suite.log", "results/m1_results.json"):
        assert rel in man, rel
    for rel, (size, sha) in man.items():
        p = root / "outbox" / rel
        assert p.stat().st_size == size and ab.sha256_file(p) == sha, rel
    assert "m1/g1.trr" not in man  # >= 1 MiB and not already compressed -> gzip
    with gzip.open(root / "outbox" / "m1" / "g1.trr.gz", "rb") as g:
        assert g.read() == b"\0" * 2000000
    ob = root / "outbox" / "m1"
    assert (ob / "g0" / "start_magic.txt").read_text().split() == ["00", "00", "07", "c9"]
    env_txt = (ob / "env.txt").read_text()
    assert "arch=sm_89" in env_txt and env_txt.strip().endswith("/stock/bin/gmx")
    assert "10.1.2.3" not in (ob / "g0.log").read_text()  # text receipts pass the privacy filter
    assert "suite stdout line" in (ob / "suite.log").read_text()
    assert res["collected"]["binaries"] == {"aa_md_cli": ab.sha256_file(root / "work" / "suite_out" / "aa_md_cli")}
    assert res["collected"]["suite_summary"] == {"steps": [{"step": "g0", "rc": 0}]}
    vs = res["void_scan"]  # LYRA 1617 sec 5.6: scanned even when there is nothing to void
    assert vs["files_scanned"] == 3 and vs["rows"] == 0 and vs["void"] == 0 and vs["steps"] is None
    assert vs["failed_steps"] == {} and vs["rule"] == ab.VOID_RULE and status["problems"] == []


def test_suite_worker_voids_flagged_rows_and_failed_steps_and_withholds_their_throughput(tmp_path, monkeypatch):
    """LYRA 1617 sec 5.6 / NEON 2026-12-20: a nonzero counter or a RUN FAILED row is VOID with its throughput withheld
    from the results (the raw log travels unchanged), each is a problem, and a nonzero step rc is a problem too."""
    root, _ = suite_root(tmp_path)
    monkeypatch.setenv("SUITE_V10", "1")
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert rc == 0 and status["state"] == "done" and res["state"] == "done"  # the harness finished; the rows are VOID
    vs = res["void_scan"]
    assert vs["rows"] == 3 and vs["void"] == 2 and vs["steps"] == 3 and vs["failed_steps"] == {"failed": 3}
    by = {r["file"]: r for r in vs["runs"]}
    assert by["logs/ok.log"]["verdict"] == "OK" and by["logs/ok.log"]["ns_day"] == 1728.0
    assert by["logs/ok.log"]["us_step"] == 100.0 and by["logs/ok.log"]["meas_steps"] == 20000
    nan, failed = by["logs/nan.log"], by["logs/failed.log"]
    assert nan["verdict"] == "VOID" and nan["throughput_withheld"] and "ns_day" not in nan and "us_step" not in nan
    assert nan["why"] == "cwarn=7, ovf=2" and nan["counters"]["ovf"] == 2 and nan["counters"]["cwarn"] == 7
    assert failed["verdict"] == "VOID" and failed["kind"] == "run_failed" and failed["mode"] == "bench"
    assert "RUN FAILED (fail-closed VOID)" in failed["why"] and "suite step failed exited rc=3" in failed["why"]
    assert "1920" not in json.dumps(vs) and "90.0" not in json.dumps(vs)  # withheld from the results file
    assert not any("1920" in p for p in status["problems"])
    assert "1920.00 ns/day" in (root / "outbox" / "m1" / "logs" / "nan.log").read_text()  # raw log unchanged
    probs = status["problems"]
    assert probs == res["problems"] and len(probs) == 3
    assert probs[0] == "VOID logs/failed.log:1 run_failed bench: RUN FAILED (fail-closed VOID); ovf=2; suite step failed exited rc=3"
    assert probs[1] == "VOID logs/nan.log:1 run_complete bench: cwarn=7, ovf=2"
    assert probs[2] == "STEP-RC: 1 suite steps exited nonzero: failed=3"
    ev = [json.loads(x) for x in (root / "state" / "events.jsonl").read_text().splitlines()]
    assert [(e["rows"], e["void"], e["failed_steps"]) for e in ev if e["event"] == "void_scan"] == [(3, 2, 1)]


def test_void_rows_read_every_completion_format_and_fail_closed():
    ok_tail = "missed=0 dup=0 coreV=0 cwarn=0 ovf=0 audits=0 dMaxOut=0.0000 dMaxIn=0.0000 nm"
    text = "\n".join([
        "banner",
        f"RUN COMPLETE (g1-nve): meas_steps=500 wall=0.100 s | 200.00 us/step | 864.00 ns/day | {ok_tail}",
        "RUN COMPLETE (bench): meas_steps=2000 wall=0.2 s | 105.00 us/step | 1645.71 ns/day | missed=0 dup=0 "
        "coreV=0 cwarn=839170334 ovf=9 audits=0 dMaxOut=0.0000 dMaxIn=0.0000 nm",
        f"RUN COMPLETE (bench): meas_steps=2000 wall=0.2 s | 105.00 us/step | nan ns/day | {ok_tail}",
        "RUN COMPLETE (bench): meas_steps=2000 wall=0.2 s | 105.00 us/step | 1645.71 ns/day | missed=0 coreV=0 "
        "cwarn=0 ovf=0",
        "G0 STEP0 COMPLETE: Potential=-278630.035840  T=300.1 K  P=1.0 bar  Density=997.0  rmsd=1.0e-06  missed=0  "
        "dup=0  coreV=0  cwarn=0  ovf=0",
        "G0 STEP0 COMPLETE: Potential=-1.0  T=300.1 K  P=1.0 bar  Density=997.0  rmsd=1.0e-06  missed=0  dup=0  "
        "coreV=0  cwarn=0  ovf=2",
        "RUN FAILED (g1-nve, fail-closed VOID): wall=0.1 s | missed=3 dup=0 coreV=0 cwarn=0 ovf=0 audits=1 nm",
    ])
    rows = ab.void_rows_in_text(text, "a.log")
    assert [(r["line"], r["kind"], r["mode"], r["verdict"]) for r in rows] == [
        (2, "run_complete", "g1-nve", "OK"), (3, "run_complete", "bench", "VOID"), (4, "run_complete", "bench", "VOID"),
        (5, "run_complete", "bench", "VOID"), (6, "g0", "g0", "OK"), (7, "g0", "g0", "VOID"),
        (8, "run_failed", "g1-nve", "VOID")]
    assert rows[0]["ns_day"] == 864.0 and rows[0]["counters"] == dict.fromkeys(ab.VOID_KEYS, 0)
    assert rows[1]["why"] == "cwarn=839170334, ovf=9" and "ns_day" not in rows[1]
    assert rows[2]["why"] == "ns_day unreadable" and "us_step" not in rows[2]
    assert rows[3]["why"] == "dup unreadable" and rows[3]["counters"]["dup"] is None
    assert "ns_day" not in rows[4] and rows[5]["why"] == "ovf=2"
    assert rows[6]["why"] == "RUN FAILED (fail-closed VOID); missed=3"
    bench = "\n".join([
        "STEP0 AUDIT: missed_pairs=0 overflowFlags=0",
        "=== Full Captured CUDA-Graph Epoch (80 epochs x 25 steps = 2000 steps) ===",
        "  Wall time/step : 100.75 us/step", "  Throughput     : 1715.2 ns/day (dt=0.002 ps)",
        "  Overflow flags : 0 | Amortized K1=18.14 us, Isolated sum=232.23 us",
        "  Wall time/step : 104.97 us/step", "  Throughput     : 1646.2 ns/day (dt=0.002 ps)",
        "  Overflow flags : 9 | Amortized K1=18.14 us, Isolated sum=232.23 us",
        "  Wall time/step : 99.00 us/step", "  Throughput     : 1745.5 ns/day (dt=0.002 ps)"])  # no flags line follows
    rows = ab.void_rows_in_text(bench, "p.log")
    assert [(r["line"], r["kind"], r["verdict"]) for r in rows] == [
        (1, "bench_step0_audit", "OK"), (5, "bench_epoch", "OK"), (8, "bench_epoch", "VOID"), (9, "bench_epoch", "VOID")]
    assert rows[1]["ns_day"] == 1715.2 and rows[1]["us_step"] == 100.75 and rows[2]["why"] == "ovf=9"
    assert rows[3]["why"] == "ovf unreadable" and "ns_day" not in rows[3]
    bad_audit = bench.replace("missed_pairs=0 overflowFlags=0", "missed_pairs=5 overflowFlags=0")
    rows = ab.void_rows_in_text(bad_audit, "p.log")
    assert [r["verdict"] for r in rows] == ["VOID"] * 4 and rows[0]["why"] == "missed=5"
    assert rows[1]["why"] == "STEP0 AUDIT VOID at line 1" and "ns_day" not in rows[1]
    assert ab.void_rows_in_text("[M5U] x rc=0 | RUN COMPLETE (bench): meas_steps=1", "s.log") == []  # anchored rows


def test_void_scan_dir_links_step_rcs_and_refuses_to_skip_unread_tails(tmp_path, monkeypatch):
    outd = tmp_path / "suite_out"
    (outd / "logs").mkdir(parents=True)
    ok = "RUN COMPLETE (bench): meas_steps=10 wall=1 s | 1.00 us/step | 2.00 ns/day | missed=0 dup=0 coreV=0 cwarn=0 ovf=0"
    for name in ("a", "b", "c"):
        (outd / "logs" / f"{name}.log").write_text(ok + "\n")
    (outd / "x.json").write_text(json.dumps({"line": ok}))  # only *.log / *.txt / *.out are scanned
    (outd / ab.SUITE_STEPS_TSV).write_text("step\trc\twall_s\tnotes\na\t0\t1\tn\nb\t134\t1\tn\nc\tx\t1\tn\n")
    vs = ab.void_scan_dir(outd)
    assert vs["files_scanned"] == 3 and vs["steps"] == 3 and vs["failed_steps"] == {"b": 134, "c": None}
    by = {r["file"]: r for r in vs["runs"]}
    assert by["logs/a.log"]["verdict"] == "OK" and by["logs/a.log"]["ns_day"] == 2.0
    assert by["logs/b.log"]["verdict"] == "VOID" and by["logs/b.log"]["why"] == "suite step b exited rc=134"
    assert by["logs/c.log"]["why"] == "suite step c exited rc=None" and "ns_day" not in by["logs/c.log"]
    assert vs["void"] == 2
    monkeypatch.setattr(ab, "VOID_SCAN_MAX_BYTES", 40)  # a log too large to read whole is VOID, never skipped
    (outd / "logs" / "a.log").write_text("x" * 100 + "\n" + ok + "\n")
    vs = ab.void_scan_dir(outd)
    big = [r for r in vs["runs"] if r["file"] == "logs/a.log"]
    assert [(r["kind"], r["verdict"]) for r in big] == [("unscanned", "VOID")]
    assert ab.void_scan_dir(tmp_path / "missing") == {"rule": ab.VOID_RULE, "files_scanned": 0, "rows": 0, "void": 0,
                                                      "steps": None, "failed_steps": {}, "runs": []}


def test_suite_worker_timeout_keeps_receipts(tmp_path, monkeypatch):
    root, _ = suite_root(tmp_path, timeout_s=2.0)
    monkeypatch.setattr(ab, "SUITE_MIN_TIMEOUT_S", 1.0)
    monkeypatch.setenv("SUITE_SLEEP", "30")
    t0 = time.monotonic()
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert time.monotonic() - t0 < 25.0
    assert status["state"] == "done" and res["suite"]["rc"] != 0 and res["suite"]["timed_out"]
    assert "m1/g0/forces.f64" in man and "m1/suite.log" in man  # written before the hang: kept as receipts


def test_suite_worker_refuses_wrong_start_and_foreign_env(tmp_path, monkeypatch):
    root, _ = suite_root(tmp_path / "a", start_sha="0" * 64)
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert rc == 1 and status["state"] == "error" and "start trr.gz" in " ".join(res["problems"])
    assert "suite" not in res and not (root / "work" / "suite.log").exists()
    root2, _ = suite_root(tmp_path / "b", env_extra={"LD_PRELOAD": "/x.so"})
    rc, status, man, res = run_suite_worker(root2, monkeypatch)
    assert rc == 1 and "suite env LD_PRELOAD refused" in " ".join(res["problems"])
    root3, _ = suite_root(tmp_path / "c")
    (root3 / "src" / "aa_x.cuh").write_text("// edited after the plan\n")
    rc, status, man, res = run_suite_worker(root3, monkeypatch)
    assert rc == 1 and "staged files differ" in " ".join(res["problems"])


def test_plan_suite_pins_include_closure_start_and_stock(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "m0").mkdir(parents=True)
    m0 = {"inputs": {"in/w7018/w7018.gro": "a" * 64, "in/w7018/md.mdp": "b" * 64, "in/ddao/pre_em.gro": "c" * 64},
          "stock": {"dir": "gmx-2026.4", "so": "11", "gmx_sha256": "d" * 64, "lib_sha256": "e" * 64},
          "version_require": ["CUDA"]}
    (run / "plan_m0.json").write_text(json.dumps(m0))
    start = "step0/w7018/gpu_a/s0.trr.gz"
    (run / "m0" / "MANIFEST.tsv").write_text(f"{start}\t123\t{'f' * 64}\nstep0/ddao/gpu_a/s0.trr.gz\t9\t{'1' * 64}\n")
    monkeypatch.setattr(ab, "LOCAL_RUN", run)
    monkeypatch.setattr(ab, "PLAN_PATH", run / "plan_m0.json")
    assert ab.main(["plan-suite", "--start-rel", start, "--timeout-s", "1800"]) == 0
    plan = json.loads((run / "plan_m1.json").read_text())
    rels = {f["rel"] for f in plan["files"]}
    assert {"src/aa_md_cli.cu", "src/aa_standalone_bench.cu", "src/aa_run_m1_suite.sh", "src/aa_md_gpu.hpp",
            "src/aa_integrator.cuh", "src/aa_trr_io.hpp", "src/neon_coupling_kernels.cuh"} <= rels
    for f in plan["files"]:
        assert f["sha256"] == ab.sha256_file(ab.ROOT / f["rel"])
    assert plan["inputs"] == {"../in/w7018/w7018.gro": "a" * 64, "../in/w7018/md.mdp": "b" * 64}
    assert plan["start"] == {"rel": "../outbox/" + start, "m0_rel": start, "sha256": "f" * 64, "size": 123}
    assert plan["stock"]["dir"] == "../gmx-2026.4" and plan["suite"]["timeout_s"] == 1800.0
    assert plan["tool_sha256"] == ab.sha256_file(SRC / "aa_bench.py")
    for bad in ("step0/ddao/gpu_a/s0.trr.gz", "step0/w7018/gpu_b/s0.trr.gz"):
        with pytest.raises(ab.BenchError):
            ab.main(["plan-suite", "--start-rel", bad])


LIVE_DUMP_HEAD = """                      :-) GROMACS - gmx dump, 2026.4-dev-20261002-6c69f72-unknown (-:

Executable:   /opt/gmx/bin/gmx
Data prefix:  /opt/gmx
Working dir:  {wd}
Command line:
  gmx dump -s {tpr}

Reading file {tpr}, VERSION 2026.4-dev-20261002-6c69f72-unknown (single precision)
Reading file {tpr}, VERSION 2026.4-dev-20261002-6c69f72-unknown (single precision)
{tpr}:
header:
   natoms = 21054
inputrec:
   integrator                     = md
   nsteps                         = {nsteps}
   nstxout                        = {nstx}
   rcoulomb                       = {rc}
grpopts:
   nrdf:       42105
x (21054x3):
   x[    0]={{ 1.00000e+00,  2.00000e+00,  3.00000e+00}}
   x[    1]={{ 1.10000e+00,  2.10000e+00,  3.10000e+00}}
"""


def _live_dump(path, *, wd, tpr, nsteps="5000000", nstx="0", rc="1.2", quote='"Big Data" (Dan Ariely)', split=None):
    text = LIVE_DUMP_HEAD.format(wd=wd, tpr=tpr, nsteps=nsteps, nstx=nstx, rc=rc)
    if split is not None:  # a stderr quote landing inside a block-buffered stdout body (fail-closed case)
        text = text[:split] + f"\nGROMACS reminds you: {quote}\n\n" + text[split:]
    else:
        text += f"\nGROMACS reminds you: {quote}\n\n"
    path.write_text(text)
    return path


def test_dump_diff_ignores_live_capture_noise_but_not_the_tpr(tmp_path):
    base = _live_dump(tmp_path / "a.txt", wd="/root/aa/work/w7018", tpr="/root/aa/work/w7018/nvt.tpr")
    same = _live_dump(tmp_path / "b.txt", wd="/root/aa/work/w7018/nvt_step0",
                      tpr="/root/aa/work/w7018/nvt_step0/nvt_step0.tpr", quote='"LINPACK" (Jeff Hammond)')
    d = ab.dump_diff(base, same)
    assert d["aligned"] and d["keys"] == [], d  # live M0: these lines alone made both step-0 legs NOT_RUN
    out = _live_dump(tmp_path / "c.txt", wd="/x", tpr="/x/s0.tpr", nsteps="1", nstx="1")
    d = ab.dump_diff(base, out)
    assert d["aligned"] and sorted(d["keys"]) == ["nsteps", "nstxout"] and set(d["keys"]) <= ab.OUTPUT_KEYS
    phys = _live_dump(tmp_path / "d.txt", wd="/x", tpr="/x/s0.tpr", nsteps="1", rc="1.1")
    assert "rcoulomb" in ab.dump_diff(base, phys)["keys"]  # negative control: physics still flagged
    body = LIVE_DUMP_HEAD.format(wd="/x", tpr="/x/s0.tpr", nsteps="5000000", nstx="0", rc="1.2")
    torn = _live_dump(tmp_path / "e.txt", wd="/x", tpr="/x/s0.tpr", split=body.index("   rcoulomb") + 9)
    d = ab.dump_diff(base, torn)
    assert not d["aligned"] or set(d["keys"]) - ab.OUTPUT_KEYS, d  # a torn body line fails closed
    old = ab.dump_body(base)
    assert old[0] == "                      :-) GROMACS - gmx dump, 2026.4-dev-20261002-6c69f72-unknown (-:"
    assert not any(ln.startswith(("Working dir", "Reading file", "GROMACS reminds")) for ln in old)


def _fake_trr_body(n):
    import struct
    return struct.pack(">9f", 3.0, 0, 0, 0, 3.0, 0, 0, 0, 3.0) + struct.pack(
        ">%df" % (6 * n), *([0.1 + 0.1 * i for i in range(3 * n)] + [0.01 * (i - 4) for i in range(3 * n)]))


def cpt_suite_root(tmp_path, *, tpr_sha=None, natoms_plan=3, drop_cpt=False):
    root, _ = suite_root(tmp_path)
    vm = root.parent
    tpr = vm / "outbox" / "tpr" / "w7018" / "nvt.tpr"
    tpr.parent.mkdir(parents=True)
    tpr.write_text(json.dumps({"mdp": {}, "natoms": 3, "cpt": None, "gro": "w7018.gro"}))
    cpt = vm / "legs" / "004_equil_w7018" / "leg.cpt"
    cpt.parent.mkdir(parents=True)
    if not drop_cpt:
        cpt.write_bytes(b"CPT" + b"\0" * 61)
    gmx = vm / "stock" / "bin" / "gmx"
    gmx.parent.mkdir(parents=True)
    gmx.write_text(FAKE_GMX)
    gmx.chmod(0o755)
    plan_p = root / "in" / "plan_m1.json"
    plan = json.loads(plan_p.read_text())
    plan["start"] = {"kind": "cpt", "system": "w7018", "cpt": "../legs/004_equil_w7018/leg.cpt",
                     "tpr": "../outbox/tpr/w7018/nvt.tpr", "tpr_m0_rel": "tpr/w7018/nvt.tpr",
                     "tpr_sha256": tpr_sha or ab.sha256_file(tpr), "natoms": natoms_plan, "frame_step": 0,
                     "frame_time": 0.0}
    plan_p.write_text(json.dumps(plan))
    return root


def test_suite_worker_starts_from_the_m0_checkpoint_without_stock_md(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "gmx_calls.jsonl"))
    root = cpt_suite_root(tmp_path)
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert rc == 0 and status["state"] == "done", res.get("problems")
    inp = res["inputs"]
    assert inp["start_kind"] == "cpt" and inp["start_frame"]["cpt_step"] == 50000
    assert inp["start_frame"]["cpt_time"] == 100.0 and inp["start_frame"]["natoms"] == 3
    assert inp["start_frame"]["step"] == 0 and inp["start_frame"]["time"] == 0.0
    start = root / "work" / "start.trr"
    info = ab.trr_frame0_info(start)
    assert info["step"] == 0 and info["time"] == 0.0 and info["frames"] == 1 and info["box"][0] == 3.0
    assert start.read_bytes()[84:] == _fake_trr_body(3)  # x, v, box bytes untouched by the clock reset
    calls = [json.loads(ln)["argv"] for ln in (tmp_path / "gmx_calls.jsonl").read_text().splitlines()]
    assert [c[0] for c in calls] == ["trjconv"]  # no stock MD: one format conversion only
    with gzip.open(root / "outbox" / "m1" / "start" / "start.trr.gz", "rb") as g:
        assert g.read() == start.read_bytes()
    assert "m1/start/trjconv.txt" in man
    assert inp["start_trr_sha256"] == ab.sha256_file(start) != inp["start_trjconv_trr_sha256"]
    assert (root / "outbox" / "m1" / "g0" / "start_magic.txt").read_text().split() == ["00", "00", "07", "c9"]


def test_suite_worker_cpt_start_refuses_wrong_tpr_missing_cpt_and_atom_count(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "gmx_calls.jsonl"))
    for sub, kw, needle in (("a", {"tpr_sha": "0" * 64}, "start TPR is not the pinned M0 file"),
                            ("b", {"drop_cpt": True}, "checkpoint is gone"),
                            ("c", {"natoms_plan": 4}, "not one x+v frame of 4 atoms")):
        root = cpt_suite_root(tmp_path / sub, **kw)
        rc, status, man, res = run_suite_worker(root, monkeypatch)
        assert rc == 1 and status["state"] == "error", sub
        assert needle in " ".join(res["problems"]), (sub, res["problems"])
        assert "suite" not in res and not (root / "work" / "suite.log").exists()


def test_plan_suite_m2_ddao_takes_its_inputs_start_script_and_extra_sources(tmp_path, monkeypatch):
    """M2: the DDAO suite starts from the DDAO M0 checkpoint, stages only in/ddao inputs (gro from the M0 plan),
    and an extra source (the VM-only device LINCS test) is staged with its include closure."""
    run = tmp_path / "run"
    (run / "m0" / "results").mkdir(parents=True)
    m0 = {"inputs": {"in/w7018/w7018.gro": "a" * 64, "in/ddao/pre_em.gro": "b" * 64, "in/ddao/md.mdp": "c" * 64,
                     "in/ddao/npt.mdp": "9" * 64},
          "systems": {"ddao": {"gro": "pre_em.gro"}, "w7018": {"gro": "w7018.gro"}},
          "stock": {"dir": "gmx-2026.4", "so": "11", "gmx_sha256": "d" * 64, "lib_sha256": "e" * 64},
          "version_require": ["CUDA"]}
    (run / "plan_m0.json").write_text(json.dumps(m0))
    (run / "m0" / "MANIFEST.tsv").write_text(f"tpr/ddao/nvt.tpr\t510000\t{'6' * 64}\n")
    res = {"systems": {"ddao": {"equil": {"dir": "/root/aa/work/ddao/legs/001_equil_ddao_npt_g0"},
                                "tprs": {"nvt": {"sha256": "6" * 64, "natoms": "21089"}}}}}
    (run / "m0" / "results" / "m0_results.json").write_text(json.dumps(res))
    monkeypatch.setattr(ab, "LOCAL_RUN", run)
    monkeypatch.setattr(ab, "PLAN_PATH", run / "plan_m0.json")
    assert ab.main(["plan-suite", "--tag", "m2", "--start-cpt", "ddao", "--script", "src/aa_run_m1_suite.sh",
                    "--extra", "src/tests/aa_lincs_device_test.cu"]) == 0
    plan = json.loads((run / "plan_m2.json").read_text())
    assert plan["tag"] == "m2" and plan["system"] == "ddao" and plan["inputs_dir"] == "../in/ddao"
    assert plan["gro"] == "pre_em.gro" and sorted(plan["inputs"]) == ["../in/ddao/md.mdp", "../in/ddao/npt.mdp",
                                                                      "../in/ddao/pre_em.gro"]
    assert plan["start"]["system"] == "ddao" and plan["start"]["natoms"] == 21089
    assert plan["start"]["cpt"] == "../work/ddao/legs/001_equil_ddao_npt_g0/leg.cpt"
    rels = {f["rel"] for f in plan["files"]}
    assert {"src/tests/aa_lincs_device_test.cu", "src/aa_lincs.cuh", "src/aa_integrator.cuh",
            "src/aa_run_m1_suite.sh"} <= rels
    assert plan["suite"]["env"] == {"AA_NVCC_ARCH": "sm_89"}
    assert ab.main(["plan-suite", "--tag", "m1b", "--start-cpt", "ddao", "--env", "AA_SUITE_MODE=probe",
                    "--env", "AA_BENCH_NSTEPS=20000"]) == 0  # a re-check tag plans beside m1, with pinned knobs
    pb = json.loads((run / "plan_m1b.json").read_text())
    assert pb["tag"] == "m1b" and pb["suite"]["env"] == {"AA_NVCC_ARCH": "sm_89", "AA_SUITE_MODE": "probe",
                                                         "AA_BENCH_NSTEPS": "20000"}
    for bad in ("PATH=/x", "AA_X", "AA_X=a b", "AA_X=$(id)", "AA_NVCC_ARCH=sm_80", "aa_x=1"):
        with pytest.raises(ab.BenchError, match="refused"):
            ab.main(["plan-suite", "--tag", "m1b", "--start-cpt", "ddao", "--env", bad])
    with pytest.raises(ab.BenchError, match="twice"):
        ab.main(["plan-suite", "--tag", "m1b", "--start-cpt", "ddao", "--env", "AA_X=1", "--env", "AA_X=2"])
    with pytest.raises(ab.BenchError, match="tag must be"):
        ab.main(["plan-suite", "--tag", "m1bb", "--start-cpt", "ddao"])
    assert ab.main(["plan-suite", "--tag", "m1c", "--start-cpt", "ddao", "--script", "src/aa_run_v2_probe.sh"]) == 0
    assert json.loads((run / "plan_m1c.json").read_text())["suite"]["script"] == "src/aa_run_v2_probe.sh"
    assert "src/aa_run_v2_probe.sh" in {f["rel"] for f in json.loads((run / "plan_m1c.json").read_text())["files"]}
    assert ab.main(["plan-suite", "--tag", "m1d", "--start-cpt", "ddao", "--script", "src/aa_run_v3_w7018.sh"]) == 0
    assert json.loads((run / "plan_m1d.json").read_text())["suite"]["script"] == "src/aa_run_v3_w7018.sh"
    for tag, script in (("m3w", "src/aa_run_m3_w7018.sh"), ("m3d", "src/aa_run_m3_ddao.sh")):  # NOVA's M3 suites
        assert ab.main(["plan-suite", "--tag", tag, "--start-cpt", "ddao", "--script", script]) == 0
        pm = json.loads((run / f"plan_{tag}.json").read_text())
        assert pm["suite"]["script"] == script and pm["telemetry"] == {"period_ms": 1000, "required": True}
        assert "expect_power_limit_w" not in pm and "power_limit_refuse" not in pm
    # AA-M5 (NEON M5 approval): m5 tags plan beside m1..m4; NOVA's M5-1 probe stages both device tests with their closures
    assert ab.main(["plan-suite", "--tag", "m5p", "--start-cpt", "ddao", "--script", "src/aa_run_v5_probe.sh",
                    "--extra", "src/tests/aa_ewald_device_test.cu",
                    "--extra", "src/tests/aa_plain_step_device_test.cu"]) == 0
    p5 = json.loads((run / "plan_m5p.json").read_text())
    assert p5["tag"] == "m5p" and p5["suite"]["script"] == "src/aa_run_v5_probe.sh"
    assert {"src/aa_run_v5_probe.sh", "src/tests/aa_ewald_device_test.cu", "src/tests/aa_plain_step_device_test.cu",
            "src/aa_md_cli.cu", "src/aa_standalone_bench.cu", "src/aa_md_gpu.hpp", "src/aa_lincs.cuh",
            "src/aa_integrator.cuh"} <= {f["rel"] for f in p5["files"]}
    for bad in ("m6", "m6p", "m5pp", "m5a", "m0"):
        with pytest.raises(ab.BenchError, match="tag must be"):
            ab.main(["plan-suite", "--tag", bad, "--start-cpt", "ddao"])
    # AA-M5-2 gate suites may be named aa_run_m5_<sys>.sh (the regex alone; no stub files in the worktree)
    for good in ("src/aa_run_m5_ddao.sh", "src/aa_run_m5_w7018.sh", "src/aa_run_m1_suite.sh", "src/aa_run_v5_probe.sh",
                 "src/aa_run_g2_ddao.sh", "src/aa_run_v10_probe.sh", "src/aa_run_v99_w7018.sh"):
        assert ab.SUITE_SCRIPT_RE.fullmatch(good), good
    for bad in ("src/aa_run_m6_ddao.sh", "src/aa_run_m5_gate.sh", "src/aa_run_m0_ddao.sh", "src/aa_run_v0_probe.sh",
                "src/x/aa_run_m5_ddao.sh", "src/aa_run_m5_ddao.sh.bak", "src/aa_run_v01_probe.sh",
                "src/aa_run_v100_probe.sh", "src/aa_run_v10_suite.sh"):
        assert not ab.SUITE_SCRIPT_RE.fullmatch(bad), bad
    # AA-m5u (NOVA 1638): the two-digit v10 probe plans with both device tests and their closures
    assert ab.main(["plan-suite", "--tag", "m5u", "--start-cpt", "ddao", "--script", "src/aa_run_v10_probe.sh",
                    "--extra", "src/tests/aa_ewald_device_test.cu",
                    "--extra", "src/tests/aa_plain_step_device_test.cu"]) == 0
    pu = json.loads((run / "plan_m5u.json").read_text())
    assert pu["suite"]["script"] == "src/aa_run_v10_probe.sh" and {"src/aa_run_v10_probe.sh", "src/aa_list_audit.cuh",
                                                                    "src/aa_integrator.cuh"} <= {f["rel"] for f in pu["files"]}
    assert ab.main(["plan-suite", "--tag", "m3x", "--start-cpt", "ddao", "--telemetry-ms", "500", "--telemetry-optional",
                    "--expect-power-w", "220", "--power-refuse"]) == 0
    px = json.loads((run / "plan_m3x.json").read_text())
    assert px["telemetry"] == {"period_ms": 500, "required": False}
    assert px["expect_power_limit_w"] == 220.0 and px["power_limit_refuse"] is True
    for bad, why in ((["--telemetry-ms", "50"], "telemetry-ms"), (["--telemetry-ms", "70000"], "telemetry-ms"),
                     (["--expect-power-w", "5"], "expect-power-w"), (["--power-refuse"], "needs --expect-power-w")):
        with pytest.raises(ab.BenchError, match=why):
            ab.main(["plan-suite", "--tag", "m3x", "--start-cpt", "ddao", *bad])
    for bad, why in ((["--script", "src/../x.sh"], "not an existing"), (["--script", "src/aa_run_v2_probe.py"], "not an"),
                     (["--script", "src/aa_run_vx_probe.sh"], "not an existing"), (["--script", "src/aa_bench.py"], "not an existing"),
                     (["--script", "src/aa_run_v3_bogus.sh"], "not an existing"),
                     (["--script", "src/aa_run_v9_ddao.sh"], "not an existing"),
                     (["--script", "src/aa_run_m3_bogus.sh"], "not an existing"),
                     (["--script", "src/aa_run_m5_ddao.sh"], "not an existing"),
                     (["--script", "src/aa_run_m9_w7018.sh"], "not an existing"),
                     (["--extra", "src/../../etc/passwd.cu"], "not a source file"), (["--extra", "src/nope.cu"], "not a source")):
        with pytest.raises(ab.BenchError, match=why):
            ab.main(["plan-suite", "--tag", "m2", "--start-cpt", "ddao", *bad])


def test_plan_suite_cpt_start_pins_the_m0_tpr(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "m0" / "results").mkdir(parents=True)
    m0 = {"inputs": {"in/w7018/w7018.gro": "a" * 64, "in/w7018/md.mdp": "b" * 64},
          "stock": {"dir": "gmx-2026.4", "so": "11", "gmx_sha256": "d" * 64, "lib_sha256": "e" * 64},
          "version_require": ["CUDA"]}
    (run / "plan_m0.json").write_text(json.dumps(m0))
    (run / "m0" / "MANIFEST.tsv").write_text(f"tpr/w7018/nvt.tpr\t509420\t{'7' * 64}\n")
    res = {"systems": {"w7018": {"equil": {"dir": "/root/aa/legs/004_equil_w7018"},
                                 "tprs": {"nvt": {"sha256": "7" * 64, "natoms": "21054"}}}}}
    rp = run / "m0" / "results" / "m0_results.json"
    rp.write_text(json.dumps(res))
    monkeypatch.setattr(ab, "LOCAL_RUN", run)
    monkeypatch.setattr(ab, "PLAN_PATH", run / "plan_m0.json")
    assert ab.main(["plan-suite", "--start-cpt", "w7018"]) == 0
    plan = json.loads((run / "plan_m1.json").read_text())
    assert plan["start"] == {"kind": "cpt", "system": "w7018", "cpt": "../legs/004_equil_w7018/leg.cpt",
                             "tpr": "../outbox/tpr/w7018/nvt.tpr", "tpr_m0_rel": "tpr/w7018/nvt.tpr",
                             "tpr_sha256": "7" * 64, "natoms": 21054, "frame_step": 0, "frame_time": 0.0}
    with pytest.raises(ab.BenchError, match="exactly one"):
        ab.main(["plan-suite", "--start-cpt", "w7018", "--start-rel", "step0/w7018/gpu_a/s0.trr.gz"])
    with pytest.raises(ab.BenchError, match="w7018 \\(water-only\\) or ddao"):
        ab.main(["plan-suite", "--start-cpt", "solvent"])
    res["systems"]["w7018"]["tprs"]["nvt"]["sha256"] = "8" * 64
    rp.write_text(json.dumps(res))
    with pytest.raises(ab.BenchError, match="disagree"):
        ab.main(["plan-suite", "--start-cpt", "w7018"])
    res["systems"]["w7018"]["tprs"]["nvt"]["sha256"] = "7" * 64
    res["systems"]["w7018"]["equil"]["dir"] = "/root/aa/../etc"
    rp.write_text(json.dumps(res))
    with pytest.raises(ab.BenchError, match="not under"):
        ab.main(["plan-suite", "--start-cpt", "w7018"])


def _live_m0_dump_diff(a_path, b_path, max_lines=60):
    """The parser M0 ran live (first line skipped only): header noise -> both step-0 phases NOT_RUN."""
    a = Path(a_path).read_text(errors="replace").splitlines()[1:]
    b = Path(b_path).read_text(errors="replace").splitlines()[1:]
    out = {"aligned": len(a) == len(b), "keys": [], "lines": []}
    for x, y in zip(a, b):
        if x != y:
            m = ab.DUMP_FIELD_RE.match(x) or ab.DUMP_GRPOPT_RE.match(x)
            out["keys"].append(m.group(1) if m else "<non-field line>")
    return out


def _legacy_gmx_dump(self, flag, src, out, cwd, timeout=300):
    """The dump M0 ran live: not -quiet, stdout+stderr merged into one capture."""
    return self.run([self.gmx, "dump", flag, str(src)], cwd, out,
                    env=ab.clean_env(os.environ) | {"CUDA_VISIBLE_DEVICES": ""}, timeout=timeout)


def test_verify_stock_accepts_a_build_reached_through_dotdot_and_refuses_another_lib(tmp_path, monkeypatch):
    """Live M0-S0 2026-12-20 09:55Z: the s0 root reaches the stock build as ../gmx-2026.4 and ldd prints the loader's
    $ORIGIN/../lib path; the (unstubbed) identity check compared a real path with a '..' path and refused."""
    aa = tmp_path / "aa"
    build = aa / "gmx-2026.4"
    top = build / "share" / "gromacs" / "top"
    for d in (build / "bin", build / "lib", top, aa / "s0", tmp_path / "state", tmp_path / "fakebin"):
        d.mkdir(parents=True, exist_ok=True)
    exe = build / "bin" / "gmx"
    exe.write_text("#!/bin/sh\nprintf 'GROMACS version:    2026.4\\nGPU support:        CUDA\\n'\n")
    exe.chmod(0o755)
    lib = build / "lib" / "libgromacs.so.11.0.0"
    lib.write_bytes(b"lib")
    (build / "lib" / "libgromacs.so.11").symlink_to("libgromacs.so.11.0.0")
    (top / "residuetypes.dat").write_text("x")
    (top / "a.itp").write_text("y")
    ldd = tmp_path / "fakebin" / "ldd"
    ldd.write_text(f"#!/bin/sh\nprintf '\\tlinux-vdso.so.1 (0x0)\\n\\tlibgromacs.so.11 => {build}/bin/../lib/"
                   f"libgromacs.so.11 (0x0)\\n'\n")
    ldd.chmod(0o755)
    monkeypatch.setenv("PATH", f"{ldd.parent}{os.pathsep}{os.environ['PATH']}")
    w = ab.Worker.__new__(ab.Worker)
    w.root, w.state, w.outbox = aa / "s0", tmp_path / "state", lambda *a, **k: None
    w.plan = {"stock": {"dir": "../gmx-2026.4", "so": "11", "gmx_sha256": ab.sha256_file(exe),
                        "lib_sha256": ab.sha256_file(lib), "version_line": "2026.4", "min_data_files": 2},
              "version_require": ["CUDA"]}
    for b in (w.root / "../gmx-2026.4", (w.root / "../gmx-2026.4").resolve()):
        w.build = b
        assert w.verify_stock()["ok"] is True
    ldd.write_text("#!/bin/sh\nprintf '\\tlibgromacs.so.11 => /elsewhere/lib/libgromacs.so.11 (0x0)\\n'\n")
    with pytest.raises(ab.BenchError, match="libgromacs resolution"):
        w.verify_stock()


def _s0_after_live_m0(tmp_path, monkeypatch):
    real, real_dump = ab.dump_diff, ab.Worker.gmx_dump
    monkeypatch.setattr(ab, "dump_diff", _live_m0_dump_diff)
    monkeypatch.setattr(ab.Worker, "gmx_dump", _legacy_gmx_dump)
    rc, w, res, calls, root = run_worker(tmp_path, monkeypatch)
    monkeypatch.setattr(ab, "dump_diff", real)
    monkeypatch.setattr(ab.Worker, "gmx_dump", real_dump)
    monkeypatch.setattr(ab, "M0_ROOT", str(root))  # the M0 worker's root stands in for /root/aa
    assert rc == 0 and [s["verdict"] for s in res["step0"]] == ["NOT_RUN", "NOT_RUN"]  # the live M0 outcome
    rows = {}
    for line in (root / "outbox" / "MANIFEST.tsv").read_text().splitlines():
        rel, size, sha = line.split("\t")
        rows[rel] = (int(size), sha)
    plan = ab.build_step0_plan(json.loads((root / "in" / "plan_m0.json").read_text()), rows, res, "f" * 64)
    s0 = root / "s0"
    (s0 / "in").mkdir(parents=True)
    (s0 / "in" / "plan_s0.json").write_text(json.dumps(plan))
    return root, s0, res, plan


def _run_s0(tmp_path, s0):
    deadline = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3600))
    w0 = ab.make_worker(s0, deadline, 16, plan_name="plan_s0.json", gmx_override=str(tmp_path / "bin" / "gmx"))
    assert isinstance(w0, ab.Step0Worker) and w0.build == w0.build.resolve() and ".." not in w0.build.parts
    rc = w0.main()
    return rc, json.loads((s0 / "outbox" / "results" / "s0_results.json").read_text())


@need_inputs
def test_step0_worker_completes_the_m0_refs_without_touching_m0(tmp_path, monkeypatch):
    root, s0, res, plan = _s0_after_live_m0(tmp_path, monkeypatch)
    m0_manifest = ab.sha256_file(root / "outbox" / "MANIFEST.tsv")
    m0_status = (root / "state" / "status.json").read_text()
    n0 = len((tmp_path / "gmx_calls.jsonl").read_text().splitlines())
    rc, out = _run_s0(tmp_path, s0)
    assert rc == 0 and out["state"] == "done", out["problems"]
    assert len(out["step0"]) == 8 and all(r["verdict"] == "OK" for r in out["step0"]), out["step0"]
    assert all(set(r["dump_diff_keys"]) <= ab.OUTPUT_KEYS and r["nsteps"] == 1 for r in out["step0"])
    by = {(r["system"], r["run"]): r["ntomp"] for r in out["step0"]}
    assert by[("w7018", "gpu_a")] == by[("ddao", "gpu_b")] == res["layout"]["chosen_ntomp"]  # M0's GPU layout
    assert by[("ddao", "cpu_a")] != by[("ddao", "cpu_b")]
    assert out["tpr_identity"]["w7018"]["identical"] and out["tpr_identity"]["ddao"]["identical"]
    calls = [json.loads(x)["argv"] for x in (tmp_path / "gmx_calls.jsonl").read_text().splitlines()[n0:]]
    md = [c for c in calls if c[0] == "mdrun"]
    assert len(md) == 8 and all(c[c.index("-nsteps") + 1] == "1" for c in md)  # stock: the 1-step legs only
    assert {c[0] for c in calls} <= {"grompp", "dump", "mdrun", "trjconv"}
    logged = [json.loads(x) for x in (tmp_path / "gmx_calls.jsonl").read_text().splitlines()[n0:]]
    assert all(c["quiet"] for c in logged if c["argv"][0] == "dump")  # LYRA 0310: no quote in any S0 dump
    man = (s0 / "outbox" / "MANIFEST.tsv").read_text()
    for sysk in ("ddao", "w7018"):
        d = s0 / "work" / sysk / "nvt_step0"
        for run in ("gpu_a", "gpu_b", "cpu_a", "cpu_b"):
            assert f"step0/{sysk}/{run}/s0.trr.gz" in man and f"step0/{sysk}/{run}/edr_dump.txt.gz" in man
            assert (d / run / "trr_dump.txt").read_text() == "frame 0 dump of s0.trr\n"  # no torn line
            assert (d / run / "edr_dump.txt").read_text() == "frame 0 dump of s0.edr\n"
        assert f"step0/{sysk}/tpr_dump_diff.txt" in man and f"step0/{sysk}/nvt_step0_dump.txt.gz" in man
        for dump in (d / "nvt_step0_dump.txt", s0 / "work" / sysk / "nvt_dump.txt"):
            text = dump.read_text()
            assert "GROMACS reminds" not in text and "Working dir" not in text and "Reading file" not in text
            assert "Reading file" in Path(f"{dump}.stderr").read_text()  # stderr kept apart, not merged
            assert text.endswith("   v[    1]={-2.00000e-02,  4.50000e-01, -6.25000e-02}\n")
        st = out["starts"][sysk]  # LYRA 0304: a start frame per system, as M1 made for W7018
        assert st["verdict"] == "OK" and st["start_frame"]["step"] == 0 and st["start_frame"]["time"] == 0.0
        assert st["start_frame"]["cpt_step"] == 50000 and st["start_frame"]["natoms"] == plan["starts"][sysk]["natoms"]
        assert st["start_tpr_sha256"] == plan["starts"][sysk]["tpr_sha256"]
        assert f"start/{sysk}/start.trr.gz" in man and f"start/{sysk}/trjconv.txt" in man
        assert ab.trr_frame0_info(s0 / "work" / "start" / sysk / "start.trr")["step"] == 0
    tj = [c for c in calls if c[0] == "trjconv"]
    assert len(tj) == 2 and sorted(Path(c[c.index("-s") + 1]).parent.name for c in tj) == ["ddao", "w7018"]
    assert "results/s0_results.json" in man
    assert ab.sha256_file(root / "outbox" / "MANIFEST.tsv") == m0_manifest  # nothing of M0 is written
    assert (root / "state" / "status.json").read_text() == m0_status
    assert (s0 / "in" / "w7018").is_symlink() and (s0 / "in" / "w7018").resolve() == (root / "in" / "w7018")


@need_inputs
def test_step0_worker_refuses_changed_m0_state(tmp_path, monkeypatch):
    root, s0, res, plan = _s0_after_live_m0(tmp_path, monkeypatch)
    (root / "outbox" / "tpr" / "w7018" / "nvt.tpr").write_text("tampered")
    n0 = len((tmp_path / "gmx_calls.jsonl").read_text().splitlines())
    rc, out = _run_s0(tmp_path, s0)
    assert rc == 1 and out["state"] == "error" and "M0 state differs" in " ".join(out["problems"])
    assert out["step0"] == [] and len((tmp_path / "gmx_calls.jsonl").read_text().splitlines()) == n0


@need_inputs
def test_plan_step0_pins_the_m0_manifest_and_plan(tmp_path, monkeypatch):
    root, s0, res, plan = _s0_after_live_m0(tmp_path, monkeypatch)
    run = tmp_path / "run"
    (run / "m0" / "results").mkdir(parents=True)
    shutil.copyfile(root / "outbox" / "MANIFEST.tsv", run / "m0" / "MANIFEST.tsv")
    shutil.copyfile(root / "outbox" / "results" / "m0_results.json", run / "m0" / "results" / "m0_results.json")
    shutil.copyfile(root / "in" / "plan_m0.json", run / "plan_m0.json")
    monkeypatch.setattr(ab, "LOCAL_RUN", run)
    monkeypatch.setattr(ab, "PLAN_PATH", run / "plan_m0.json")
    assert ab.main(["plan-step0", "--timeout-s", "600"]) == 0
    p = json.loads((run / "plan_s0.json").read_text())
    assert p["kind"] == "step0" and p["tag"] == "s0" and p["tool_sha256"] == ab.sha256_file(SRC / "aa_bench.py")
    rows = dict(ln.split("\t", 1) for ln in (run / "m0" / "MANIFEST.tsv").read_text().splitlines())
    for sysk in ("ddao", "w7018"):
        assert p["vm_pins"][f"../outbox/tpr/{sysk}/nvt.tpr"] == rows[f"tpr/{sysk}/nvt.tpr"].split("\t")[1]
    assert p["vm_pins"]["../outbox/results/m0_results.json"] == ab.sha256_file(run / "m0" / "results" / "m0_results.json")
    assert all(k.startswith("../in/") for k in p["vm_pins"] if "outbox" not in k)
    assert p["stock"]["dir"].startswith("../") and p["step0"] == json.loads((run / "plan_m0.json").read_text())["step0"]
    for sysk in ("ddao", "w7018"):
        st = p["starts"][sysk]
        assert st["kind"] == "cpt" and st["cpt"].startswith("../work/") and st["cpt"].endswith("/leg.cpt")
        assert st["tpr"] == f"../outbox/tpr/{sysk}/nvt.tpr" and p["vm_pins"][st["tpr"]] == st["tpr_sha256"]
    (run / "plan_m0.json").write_text((run / "plan_m0.json").read_text().replace('"', '"', 1) + " ")
    with pytest.raises(ab.BenchError, match="not the plan M0 ran"):
        ab.main(["plan-step0"])


# ================================================================================ GPU telemetry (boot D power cap)
def telemetry_plan(root, **extra):
    pp = root / "in" / "plan_m1.json"
    plan = json.loads(pp.read_text())
    plan["telemetry"] = {"period_ms": 100, "required": True}
    plan.update(extra)
    pp.write_text(json.dumps(plan))


def sampler_pids(path):
    return [int(x) for x in path.read_text().split()] if path.exists() else []


def assert_dead(pids):
    assert pids, "the fake sampler never started"
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_suite_worker_samples_the_gpu_into_telemetry_gpu_csv_in_utc(tmp_path, monkeypatch):
    root, _ = suite_root(tmp_path)
    telemetry_plan(root)
    monkeypatch.setenv("SUITE_SLEEP", "1.5")
    monkeypatch.setenv("TZ", "Asia/Kolkata")  # +05:30: the sampler must still stamp UTC
    monkeypatch.setenv("FAKE_NVSMI_PIDFILE", str(tmp_path / "pids"))
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert rc == 0 and res["state"] == "done" and res["problems"] == []
    assert "telemetry/gpu.csv" in man and "telemetry/gpu_stderr.txt" not in man
    lines = (root / "outbox" / "telemetry" / "gpu.csv").read_text().splitlines()
    assert lines[0] == ",".join(ab.TELEMETRY_FIELDS) and len(lines) >= 11
    tel = res["telemetry"]
    assert tel["fields"] == list(ab.TELEMETRY_FIELDS) and tel["fallback_from"] is None and tel["error"] is None
    assert tel["samples"] == len(lines) - 1 and tel["bad_rows"] == 0 and not tel["died_early"]
    assert tel["samples"] >= 0.8 * tel["expected_samples"] - 2 and tel["expected_samples"] >= 12
    assert tel["power_limit_w"] == [220.0] and tel["enforced_power_limit_w"] == [220.0]
    assert tel["busy_samples"] == tel["samples"] - 1 and tel["pstates"] == ["P2", "P8"]
    assert tel["busy"]["clocks_sm_mhz"]["min"] == 2865.0 and tel["busy"]["power_draw_w"]["max"] == 177.5
    assert tel["throttle_counts"]["gpu_idle"] == 1 and "gpu_idle" not in tel["busy"]["throttle_counts"]
    assert tel["busy"]["throttle_counts"]["sw_power_cap"] >= 3 and tel["throttle_union"] == "0x5"
    started = ab.parse_utc(status["started_utc"])
    first = ab.nvsmi_epoch(lines[1].split(",")[0])
    assert abs(first - started) < 60.0, "sampler rows are not stamped in UTC"
    assert tel["max_gap_s"] < 1.0
    gp = res["host"]["gpu_power"]
    assert gp == {"limit_w": 220.0, "enforced_w": 220.0, "default_w": 285.0, "min_w": 100.0, "max_w": 320.0,
                  "max_sm_mhz": 3135.0, "max_mem_mhz": 10501.0, "pstate": "P2"}
    assert_dead(sampler_pids(tmp_path / "pids"))
    ev = [json.loads(x) for x in (root / "outbox" / "results" / "m1_events.jsonl").read_text().splitlines()]
    assert [e["event"] for e in ev if e["event"].startswith("telemetry")] == ["telemetry_start", "telemetry_end"]


def test_a_power_cap_change_or_mismatch_is_a_problem_and_a_pinned_cap_can_refuse(tmp_path, monkeypatch):
    root, _ = suite_root(tmp_path / "a")
    telemetry_plan(root)
    monkeypatch.setenv("SUITE_SLEEP", "1.0")
    monkeypatch.setenv("FAKE_NVSMI_LIMITS", "220,220,220,285")
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert res["state"] == "done" and res["telemetry"]["power_limit_w"] == [220.0, 285.0]
    assert "GPU power cap changed during the run: [220.0, 285.0] W" in res["problems"]
    monkeypatch.delenv("FAKE_NVSMI_LIMITS")
    root, _ = suite_root(tmp_path / "b")  # pinned 285 W, refuse: nothing runs on a 220 W board
    telemetry_plan(root, expect_power_limit_w=285.0, power_limit_refuse=True)
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert rc == 1 and res["state"] == "error" and "suite" not in res and "telemetry" not in res
    assert len(res["problems"]) == 1 and "220.0 W is not the plan's 285 W: refused before any leg" in res["problems"][0]
    assert not any(r.startswith("m1/") for r in man)
    root, _ = suite_root(tmp_path / "c")  # pinned 285 W, flag only: the suite runs, both checks say so
    telemetry_plan(root, expect_power_limit_w=285.0, power_limit_refuse=False)
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert res["state"] == "done" and res["suite"]["rc"] == 0 and "m1/env.txt" in man
    assert res["problems"] == ["GPU power cap 220.0 W is not the plan's 285 W",
                               "GPU power cap [220.0] W during the run is not the plan's 285 W"]
    root, _ = suite_root(tmp_path / "d")  # pinned 220 W on a 220 W board: clean
    telemetry_plan(root, expect_power_limit_w=220.0, power_limit_refuse=True)
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert rc == 0 and res["state"] == "done" and res["problems"] == []


def test_required_telemetry_refuses_without_a_sampler_and_optional_runs_on(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_NVSMI_FAIL", "1")
    root, _ = suite_root(tmp_path / "a")
    telemetry_plan(root)
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert rc == 1 and res["state"] == "error" and "suite" not in res
    assert any("GPU telemetry is required by the plan but unavailable" in x for x in res["problems"])
    assert "couldn't communicate" in res["telemetry"]["error"] and "telemetry/gpu.csv" not in man
    assert res["host"]["gpu_power"]["error"].startswith("rc=9")
    root, _ = suite_root(tmp_path / "b")
    telemetry_plan(root, telemetry={"period_ms": 100, "required": False})
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert rc == 0 and res["state"] == "done" and res["problems"] == [] and res["suite"]["rc"] == 0
    assert res["telemetry"]["error"] and "telemetry/gpu.csv" not in man


def test_the_sampler_falls_back_to_core_fields_and_stops_when_the_worker_errs(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_NVSMI_KNOWN", ",".join(ab.TELEMETRY_CORE_FIELDS))
    monkeypatch.setenv("FAKE_NVSMI_PIDFILE", str(tmp_path / "pids"))
    root, _ = suite_root(tmp_path, start_sha="0" * 64)  # inputs fail after the sampler started
    telemetry_plan(root)
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert rc == 1 and res["state"] == "error"
    assert any("start trr.gz is not the pinned" in x for x in res["problems"])
    tel = res["telemetry"]
    assert tel["fields"] == list(ab.TELEMETRY_CORE_FIELDS) and "not a valid field" in tel["fallback_from"]
    assert "telemetry/gpu.csv" in man
    head = (root / "outbox" / "telemetry" / "gpu.csv").read_text().splitlines()[0]
    assert head == ",".join(ab.TELEMETRY_CORE_FIELDS) and tel["enforced_power_limit_w"] == []
    assert tel["sampler_rc"] is not None  # reaped by stop(), however early it was signalled
    for pid in sampler_pids(tmp_path / "pids"):  # it may be stopped before it wrote its pid
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_a_sampler_that_dies_early_makes_required_telemetry_incomplete(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_NVSMI_DIE_AFTER", "2")
    monkeypatch.setenv("SUITE_SLEEP", "1.5")
    root, _ = suite_root(tmp_path)
    telemetry_plan(root)
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    tel = res["telemetry"]
    assert res["state"] == "done" and tel["died_early"] and tel["samples"] == 2
    assert any(x.startswith("GPU telemetry incomplete: 2 of ~") and "exited early" in x for x in res["problems"])


def test_plans_without_telemetry_run_no_sampler(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_NVSMI_PIDFILE", str(tmp_path / "pids"))
    root, _ = suite_root(tmp_path)
    rc, status, man, res = run_suite_worker(root, monkeypatch)
    assert rc == 0 and res["problems"] == [] and "telemetry" not in res and "telemetry/gpu.csv" not in man
    assert not (tmp_path / "pids").exists() and res["host"]["gpu_power"]["enforced_w"] == 220.0


def test_telemetry_summary_windows_busy_rows_and_bad_lines(tmp_path):
    f = tmp_path / "gpu.csv"
    f.write_text(",".join(ab.TELEMETRY_FIELDS) + "\n"
                 "2026/12/20 11:00:00.000, 20.0, 220.00, 220.00, 210, 210, 405, 40, 0x0000000000000001, 0, P8\n"
                 "2026/12/20 11:00:01.000, 177.5, 220.00, 220.00, 2865, 2865, 10251, 51, 0x0000000000000000, 100, P2\n"
                 "2026/12/20 11:00:02.000, 219.9, 220.00, 220.00, 2790, 2790, 10251, 55, 0x0000000000000004, 100, P2\n"
                 "2026/12/20 11:00:03.000, [N/A], 220.00, 220.00, 2865, 2865, 10251, 52, 0x0000000000000000, 100, P2\n"
                 "garbage line\n"
                 "2026/12/20 11:00:09.000, 177.5, 285.00, 285.00, 3105, 3105, 10501, 56, 0x0000000000000000, 100, P2\n")
    s = ab.telemetry_summary(f)
    assert s["samples"] == 5 and s["bad_rows"] == 1 and s["busy_samples"] == 4 and s["max_gap_s"] == 6.0
    assert s["power_limit_w"] == [220.0, 285.0] and s["enforced_power_limit_w"] == [220.0, 285.0]
    assert s["first_utc"] == "2026-12-20T11:00:00.000Z" and s["last_utc"] == "2026-12-20T11:00:09.000Z"
    assert s["throttle_union"] == "0x5" and s["throttle_counts"] == {"gpu_idle": 1, "sw_power_cap": 1}
    b = s["busy"]
    assert b["power_draw_w"] == {"min": 177.5, "median": 177.5, "max": 219.9}  # [N/A] dropped, not read as 0
    assert b["clocks_sm_mhz"]["min"] == 2790.0 and b["clocks_sm_mhz"]["max"] == 3105.0
    assert b["throttle_counts"] == {"sw_power_cap": 1} and b["throttle_union"] == "0x4"
    t0 = ab.nvsmi_epoch("2026/12/20 11:00:00.500")
    w = ab.telemetry_summary(f, window=(t0, t0 + 3.0))  # one arm's leg window
    assert w["samples"] == 3 and w["power_limit_w"] == [220.0] and w["busy_samples"] == 3
    assert w["first_utc"] == "2026-12-20T11:00:01.000Z" and w["throttle_counts"] == {"sw_power_cap": 1}
    assert ab.telemetry_problems(s, {"required": False}) == ["GPU power cap changed during the run: [220.0, 285.0] W"]
    assert ab.telemetry_problems(w, {"required": False}, 220.0) == []
    req = {"required": True}  # a sampler that exits by itself is flagged even with a full sample count
    assert ab.telemetry_problems({"samples": 10, "expected_samples": 10, "died_early": True}, req) == \
        ["GPU telemetry incomplete: 10 of ~10 samples (sampler exited early)"]
    assert ab.telemetry_problems({"samples": 10, "expected_samples": 10}, req) == []
    assert ab.telemetry_problems({"samples": 6, "expected_samples": 10}, req) == []  # threshold int(0.8*10)-2 = 6
    assert ab.telemetry_problems({"samples": 5, "expected_samples": 10}, req) == \
        ["GPU telemetry incomplete: 5 of ~10 samples (sampler gap)"]
    assert ab.telemetry_problems({"samples": 0, "expected_samples": 0, "died_early": True}, {"required": False}) == []


# ================================================================================ M4 paired timing (NEON ruling b)
FAKE_MD = r"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out-dir") + 1])
start = Path(a[a.index("--trr") + 1])
assert start.is_file(), start
with open(os.environ["FAKE_MD_LOG"], "a") as f:
    f.write(json.dumps({"argv": a, "env": {k: v for k, v in os.environ.items() if k.startswith("GMX5X_AA_")}}) + "\n")
if os.environ.get("FAKE_MD_FAIL"):
    print("engine: injected failure"); sys.exit(1)
nsd = 3000.0 if "--water-only" in a else 2400.0
wall = float(os.environ.get("FAKE_MD_WALL", "31.0"))
out.mkdir(parents=True, exist_ok=True)
(out / "run_summary.json").write_text(json.dumps({"mode": "bench", "pme_mode": "fft52", "ewald_mode": "lut1536",
                                                   "plain_step": 1, "nstlist": 25, "prune_stride": 5,
                                                   "rlist_outer": 1.46, "rlist_inner": 1.255, "rlist_outer_sw": 1.56,
                                                   "natoms": 3, "ndof": 3,
                                                   "ns_per_day": nsd, "wall_s": wall, "us_per_step": 57.6, "dt": 0.002,
                                                   "meas_steps": int(round(nsd * wall / (0.002 * 86.4))),
                                                   "water_mode": os.environ.get("FAKE_MD_WATER_MODE", "half"),
                                                   "overflow_flags": int(os.environ.get("FAKE_MD_OVF", "0")),
                                                   "missed_pairs": int(os.environ.get("FAKE_MD_MISSED", "0"))}))
if "--solute-xtc-every" in a and int(a[a.index("--solute-xtc-every") + 1]) > 0:
    n = int(os.environ.get("FAKE_MD_XTC_NATOMS", "35"))
    (out / "solute.xtc").write_bytes(b"".join(v.to_bytes(4, "big") for v in (1995, n, 0)) + b"\0" * 40)
print("RUN COMPLETE (bench)")
"""

FAKE_STOCK_DT = "%.10f" % (1600.0 * 1.03 * 0.97 * 30.0 / (20000 * 86.4))
CADENCE_MDP = {"nstcalcenergy": "1000", "nstenergy": "5000", "nstlog": "50000", "nsttcouple": "100", "nstcomm": "100"}
CADENCE = {"w7018/nvt": {"nstcalcenergy": 1000, "nstenergy": 5000, "nstlog": 50000, "nsttcouple": 100, "nstcomm": 100,
                         "xtc_group": "none", "xtc_every": 0},
           "ddao/nvt": {"nstcalcenergy": 1000, "nstenergy": 5000, "nstlog": 50000, "nsttcouple": 100, "nstcomm": 100,
                        "xtc_group": "DT2_SOLUTE", "xtc_every": 1000}}
NT_FLAGS = ["-ntomp", "16", "-ntmpi", "1", "-pin", "on", "-nb", "gpu", "-pme", "gpu", "-pmefft", "gpu", "-update", "gpu"]


def paired_root(tmp_path, *, budget_s=600.0, est_s=30.0, reps=3, slow_gmx=None):
    vm = tmp_path / "vm"
    root = vm / "m4"
    (root / "in").mkdir(parents=True)
    (root / "src").mkdir()
    md_src = root / "src" / "fake_md.py"
    md_src.write_text(FAKE_MD)
    md_src.chmod(0o755)
    gmx = vm / "stock" / "bin" / "gmx"
    gmx.parent.mkdir(parents=True)
    gmx.write_text(FAKE_GMX)
    gmx.chmod(0o755)
    if slow_gmx:  # a stock leg that outlives what is left of the budget
        real = vm / "stock" / "bin" / "gmx_real"
        gmx.rename(real)
        gmx.write_text(f"#!/bin/sh\nif [ \"$1\" = mdrun ]; then sleep {slow_gmx}; fi\nexec {real} \"$@\"\n")
        gmx.chmod(0o755)
    inputs, starts, stock_arms, engine_arms, gros = {}, {}, {}, {}, {}
    for sysk, gro in (("w7018", "w7018.gro"), ("ddao", "pre_em.gro")):
        g = vm / "in" / sysk / gro
        g.parent.mkdir(parents=True)
        g.write_text(f"{sysk}\n    3\n    1SOL     OW    1   1.000   1.000   1.000\n   3.0   3.0   3.0\n")
        inputs[f"../in/{sysk}/{gro}"] = ab.sha256_file(g)
        gros[sysk] = gro
        tpr = vm / "work" / sysk / "nvt.tpr"
        tpr.parent.mkdir(parents=True)
        tpr.write_text(json.dumps({"mdp": {"nsteps": "5000000", "dt": FAKE_STOCK_DT, **CADENCE_MDP, "fake-xtc-natoms": "35",
                                           "nstxout-compressed": "1000" if sysk == "ddao" else "0"},
                                   "natoms": 3, "cpt": None, "gro": str(g)}))
        cpt = vm / "work" / sysk / "legs" / "001_equil" / "leg.cpt"
        cpt.parent.mkdir(parents=True)
        cpt.write_bytes(b"CPT" + b"\0" * 61)
        starts[sysk] = {"kind": "cpt", "system": sysk, "cpt": f"../work/{sysk}/legs/001_equil/leg.cpt",
                        "tpr": f"../work/{sysk}/nvt.tpr", "tpr_m0_rel": f"tpr/{sysk}/nvt.tpr",
                        "tpr_sha256": ab.sha256_file(tpr), "natoms": 3, "frame_step": 0, "frame_time": 0.0}
        c = f"{sysk}/nvt"
        stock_arms[c] = {"tpr": f"../work/{sysk}/nvt.tpr", "tpr_sha256": ab.sha256_file(tpr),
                         "flags": NT_FLAGS + ["-bonded", "cpu" if sysk == "w7018" else "gpu", "-notunepme",
                                              "-noconfout"], "env": {"GMX_CUDA_GRAPH": "1"},
                         "m0_leg": f"03x_formal_{sysk}_nvt_nt_r1", "m0_ns_day": 1082.7,
                         "xtc_group": "DT2_SOLUTE" if sysk == "ddao" else "none"}
        engine_arms[c] = {"argv": ["{MD}", "--mode", "bench", "--water-only" if sysk == "w7018" else "--full-ddao",
                                   "--dir", "{INDIR}", "--gro", "{GRO}", "--trr", "{START}", "--nsteps", "750000",
                                   "--out-dir", "{OUT}", "--nstcalcenergy", "1000", "--nstenergy", "5000", "--nstlog", "50000", "--nsttcouple", "100", "--nstcomm", "100"] + (["--solute-xtc-every", "1000"]
                                   if sysk == "ddao" else []),
                           "env": {"GMX5X_AA_WATER_MODE": "half"}, "timeout_s": 60.0, "xtc_group": "DT2_SOLUTE"}
    legs = []
    for c in ("w7018/nvt", "ddao/nvt"):  # config-blocked ABBA (NEON + LYRA 0702)
        for r in range(1, reps + 1):
            for arm in (("stock", "engine") if r % 2 else ("engine", "stock")):
                k = len(legs) + 1
                legs.append({"order_index": k, "id": f"{k:03d}_{c.replace('/', '_')}_{arm}_r{r}", "config": c,
                             "arm": arm, "rep": r})
    files = [{"rel": "src/fake_md.py", "sha256": ab.sha256_file(md_src), "size": md_src.stat().st_size}]
    plan = {"schema": ab.PAIRED_SCHEMA, "kind": "paired", "tag": "m4", "files": files, "inputs": inputs,
            "starts": starts, "gros": gros, "stock": {"dir": "../stock"}, "version_require": [], "arch": "sm_89",
            "engine": {"spec": "src/aa_m4_arms.json", "arms": engine_arms},
            "stock_arms": stock_arms, "stock_nsteps": 30000, "stock_resetstep": 10000, "stock_budget_s": budget_s,
            "stock_est_s": est_s, "legs": legs, "timeout_s": 600.0, "reserve_s": 1.0,
            "telemetry": {"period_ms": 100, "required": True}, "compress_min_bytes": 1 << 20,
            "outbox_max_bytes": 3 << 30}
    gz = root / "gated" / "m3x_aa_md_cli.gz"
    gz.parent.mkdir()
    with open(gz, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as g:
        g.write(FAKE_MD.encode())
    plan.update(order="blocked", v4_per_30s=0, gated={
        c: {"tag": "m3x", "elf_sha256": hashlib.sha256(FAKE_MD.encode()).hexdigest(), "gz_sha256": ab.sha256_file(gz),
            "local": "gated/m3x_aa_md_cli.gz", "vm_rel": "gated/m3x_aa_md_cli.gz", "physics": {"water_mode": "half"}}
        for c in ("w7018/nvt", "ddao/nvt")})
    (root / "in" / "plan_m4.json").write_text(json.dumps(plan))
    return root


def run_paired_worker(root, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "gmx_calls.jsonl"))
    monkeypatch.setenv("FAKE_MD_LOG", str(tmp_path / "md_calls.jsonl"))
    monkeypatch.setattr(ab, "effective_cpus", lambda: 16.0)
    monkeypatch.setattr(ab.Worker, "verify_stock", lambda self: {"ok": True, "stubbed": True})
    deadline = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3600))
    rc = ab.main(["worker", "--root", str(root), "--plan-name", "plan_m4.json", "--deadline-utc", deadline, "--vcpu", "16"])
    status = json.loads((root / "state" / "status.json").read_text())
    man = {}
    for line in (root / "outbox" / "MANIFEST.tsv").read_text().splitlines():
        rel, size, sha = line.split("\t")
        man[rel] = (int(size), sha)
    res = json.loads((root / "outbox" / "results" / "m4_results.json").read_text())
    return rc, status, man, res


def test_paired_worker_interleaves_stock_replays_and_engine_legs_under_one_telemetry(tmp_path, monkeypatch):
    root = paired_root(tmp_path)
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path)
    assert rc == 0 and res["state"] == "done" and res["problems"] == [], res["problems"]
    legs = res["legs"]
    assert [x["arm"] for x in legs] == ["stock", "engine", "engine", "stock", "stock", "engine"] * 2  # ABBA by rep, config-blocked
    assert [x["order_index"] for x in legs] == list(range(1, 13)) and [x["config"] for x in legs[:6]] == ["w7018/nvt"] * 6
    assert all(x["verdict"] == "OK" for x in legs)
    gmx = [json.loads(x)["argv"] for x in (tmp_path / "gmx_calls.jsonl").read_text().splitlines()]
    runs = [g for g in gmx if g[0] == "mdrun"]
    assert [g[0] for g in gmx].count("trjconv") == 2 and len(runs) == 6  # two start frames, six stock legs, no other MD
    for g in runs:
        assert g[g.index("-nsteps") + 1] == "30000" and g[g.index("-resetstep") + 1] == "10000"
        assert "-notunepme" in g and "-noconfout" in g and g[g.index("-ntomp") + 1] == "16"
    graph = [json.loads(x)["graph"] for x in (tmp_path / "gmx_calls.jsonl").read_text().splitlines()
             if json.loads(x)["argv"][0] == "mdrun"]
    assert graph == ["1"] * 6
    md = [json.loads(x) for x in (tmp_path / "md_calls.jsonl").read_text().splitlines()]
    assert len(md) == 6 and all(m["env"] == {"GMX5X_AA_WATER_MODE": "half"} for m in md)
    for m in md:
        a = m["argv"]
        sysk = "w7018" if "--water-only" in a else "ddao"
        assert a[a.index("--trr") + 1] == str(root / "work" / f"start_{sysk}" / "start.trr")
        assert a[a.index("--dir") + 1] == str((root / f"../in/{sysk}").resolve())
        assert Path(a[a.index("--out-dir") + 1]).parent == root / "work" / "legs"
    stock = [x for x in legs if x["arm"] == "stock"]
    assert abs(res["stock_seconds"] - sum(x["wall_s"] for x in stock)) < 1e-2
    assert all(x["ns_day"] == round(1600.0 * 1.03 * 0.97, 3) for x in stock)
    for x in stock:  # LYRA 0657 s6 stock fields
        assert x["tpr_sha256"] and x["resetstep"] == 10000 and x["measured_steps"] == 20000 and x["mdlog_sha256"]
        assert x["measured_wall_s"] == 30.0 and x["pme_tuning_lines"] == [] and x["dt"] == float(FAKE_STOCK_DT)
    for x in [y for y in legs if y["arm"] == "engine"]:  # engine fields + recomputed ns/day
        g = res["gated"][x["config"]]
        assert x["elf_sha256"] == g["elf_sha256"] == hashlib.sha256(FAKE_MD.encode()).hexdigest()
        assert x["gz_sha256"] == g["gz_sha256"] == ab.sha256_file(root / "gated" / "m3x_aa_md_cli.gz")
        assert x["run_summary_sha256"] and x["run_summary"]["water_mode"] == "half" and x["v6_physics_ok"] is True
        assert x["ns_day_recomputed"] == pytest.approx(x["ns_day"], rel=1e-4) and x["ns_day_rel_diff"] < 1e-4
    for x in legs:
        assert x["nvml_before"]["enforced.power.limit"] == 220.0 and x["nvml_after"]["power.draw"] == 177.5
    assert {c: (g["tag"], g["match"]) for c, g in res["gated"].items()} == {c: ("m3x", True)
                                                                           for c in ("w7018/nvt", "ddao/nvt")}
    assert man["m4/bin/m3x_aa_md_cli.gz"][1] == res["gated"]["ddao/nvt"]["gz_sha256"]  # the timed ELF travels too
    assert "build" not in res and not (root / "work" / "build_md_cli.log").exists()
    hw = res["paired"]["w7018/nvt"]["headline"]
    s_ns = round(1600.0 * 1.03 * 0.97, 3)
    assert hw["ratio_of_medians"] == round(3000.0 / s_ns, 4) == hw["conservative_min_engine_over_max_stock"]
    assert hw["of_record_worker"] is True and hw["cap_w"] == [220.0] and hw["n_ok"] == {"stock": 3, "engine": 3}
    assert res["paired"]["ddao/nvt"]["conditions_worker"] == {f"V{i}": True for i in range(1, 7)}
    assert res["paired"]["ddao/nvt"]["input_set_sha256"] == res["inputs"]["input_sets"]["ddao"]["sha256"]
    pw = res["paired"]["w7018/nvt"]
    assert pw["n_pairs"] == 3 and pw["median_ratio"] == round(3000.0 / round(1600.0 * 1.03 * 0.97, 3), 4)
    assert res["paired"]["ddao/nvt"]["arms"]["engine"] == {"n": 3, "median_ns_day": 2400.0}
    assert res["paired_caps_w"] == [220.0]
    for x in legs:  # sub-second fake legs may fall between two 100 ms samples; real legs are >= 30 s
        assert x["telemetry"]["caps_w"] in ([220.0], []) and x["t1"] > x["t0"]
    assert sum(x["telemetry"]["caps_w"] == [220.0] for x in legs) >= 3
    for rel in ("telemetry/gpu.csv", "m4/bin/m3x_aa_md_cli.gz", "m4/start_w7018/start.trr.gz",
                "m4/start_ddao/start.trr.gz", "results/m4_legs.tsv", "results/m4_results.json",
                f"m4/legs/{stock[0]['id']}/leg.log.gz", f"m4/legs/{legs[1]['id']}/run_summary.json"):
        assert rel in man, rel
    assert res["gated"]["w7018/nvt"]["elf_sha256"] == ab.sha256_file(root / "src" / "fake_md.py")
    tsv = (root / "outbox" / "results" / "m4_legs.tsv").read_text().splitlines()
    assert len(tsv) == 13 and tsv[0].startswith("order_index\tid\tconfig\tarm\trep\tverdict\tns_day")


def test_the_stock_budget_skips_stock_legs_and_kills_one_that_would_overrun(tmp_path, monkeypatch):
    root = paired_root(tmp_path / "a", budget_s=6.0, est_s=3.0, slow_gmx=2)  # ~2.1 s stock legs: room for two
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "a")
    stock = [x for x in res["legs"] if x["arm"] == "stock"]
    ran = [x for x in stock if x["verdict"] == "OK"]
    assert 1 <= len(ran) <= 2 and stock[:len(ran)] == ran
    assert all(x["verdict"] == "NOT_RUN_BUDGET" and x["why"].startswith("stock budget") and
               x["skip_reason"] == "stock_budget" for x in stock[len(ran):])
    assert all(x["verdict"] == "OK" for x in res["legs"] if x["arm"] == "engine")
    assert res["stock_seconds"] == round(sum(x["wall_s"] for x in ran), 3) and res["stock_seconds"] <= 6.0
    assert any("NOT_RUN_BUDGET (stock budget" in x for x in res["problems"])
    assert res["paired"]["ddao/nvt"]["headline"]["status"].startswith("descriptive, conditions not met: V1")
    root = paired_root(tmp_path / "b", budget_s=31.0, est_s=30.0, reps=1, slow_gmx=40)  # the first leg overruns
    t0 = time.monotonic()
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "b")
    assert time.monotonic() - t0 < 38.0
    s = [x for x in res["legs"] if x["arm"] == "stock"]
    assert s[0]["verdict"] == "TIMEOUT" and "killed at the stock budget" in s[0]["why"]
    assert 30.0 <= res["stock_seconds"] <= 31.0 + 3.0  # the timeout is what was left of the budget
    assert s[1]["verdict"] == "NOT_RUN_BUDGET" and s[1]["why"].startswith("stock budget")


def test_paired_engine_failures_and_nonzero_misses_void_the_pairs(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MD_FAIL", "1")
    root = paired_root(tmp_path / "a", reps=1)
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "a")
    aa = [x for x in res["legs"] if x["arm"] == "engine"]
    assert all(x["verdict"] == "FAILED" and "rc=1" in x["why"] and "no ns_per_day" in x["why"] for x in aa)
    assert all(p["ratio"] is None for c in res["paired"].values() for p in c["pairs"])
    monkeypatch.delenv("FAKE_MD_FAIL")
    monkeypatch.setenv("FAKE_MD_MISSED", "3")
    root = paired_root(tmp_path / "b", reps=1)
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "b")
    assert all(x["verdict"] == "FAILED" and x["why"] == "missed_pairs=3" for x in res["legs"] if x["arm"] == "engine")
    monkeypatch.delenv("FAKE_MD_MISSED")
    monkeypatch.setenv("FAKE_MD_WALL", "12.5")
    root = paired_root(tmp_path / "c", reps=1)
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "c")
    assert all(x["verdict"] == "OK" for x in res["legs"])  # a short window is a problem, not a leg failure
    assert any(x.startswith("measured window under 30 s in legs: ") for x in res["problems"])
    assert all(p["window_ok"] is False and p["ratio"] is not None for c in res["paired"].values() for p in c["pairs"])
    assert all(c["conditions_worker"]["V2"] is False for c in res["paired"].values())
    monkeypatch.delenv("FAKE_MD_WALL")
    monkeypatch.setenv("FAKE_MD_WATER_MODE", "full")  # the timed run is not the gated G1 run's physics
    root = paired_root(tmp_path / "d", reps=1)
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "d")
    aa = [x for x in res["legs"] if x["arm"] == "engine"]
    assert all(x["verdict"] == "FAILED" and "V6: run_summary physics differ" in x["why"] for x in aa)
    monkeypatch.delenv("FAKE_MD_WATER_MODE")
    monkeypatch.setenv("FAKE_MD_OVF", "2")  # a list overflow voids a timed leg
    root = paired_root(tmp_path / "e", reps=1)
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "e")
    assert all(x["verdict"] == "FAILED" and x["why"] == "overflow_flags=2" for x in res["legs"] if x["arm"] == "engine")


def test_paired_summary_flags_a_cap_change_between_arms_and_thin_windows(tmp_path, monkeypatch):
    root = paired_root(tmp_path, reps=1)
    monkeypatch.setattr(ab, "effective_cpus", lambda: 16.0)
    w = ab.make_worker(root, "2099-01-01T00:00:00Z", 16, "plan_m4.json")
    w.plan["v4_per_30s"] = 22
    nv = {"enforced.power.limit": 220.0}

    def leg(i, c, arm, cap, samples, ns):
        return {"id": f"{i:03d}", "config": c, "arm": arm, "rep": 1, "verdict": "OK", "ns_day": ns, "t0": 0.0,
                "t1": 40.0, "telemetry": {"caps_w": [cap], "enforced_limits_w": [cap], "samples": samples},
                "nvml_before": nv, "nvml_after": nv}
    w.results["legs"] = [leg(1, "w7018/nvt", "stock", 285.0, 29, 1000.0), leg(2, "w7018/nvt", "engine", 220.0, 29, 1500.0),
                         leg(3, "ddao/nvt", "stock", 220.0, 29, 1000.0), leg(4, "ddao/nvt", "engine", 220.0, 28, 2000.0)]
    w.results["legs"][0]["mdrun_wall_s"] = 30.0
    for x in w.results["legs"][1:]:
        x["mdrun_wall_s" if x["arm"] == "stock" else "measured_wall_s"] = 31.0
    w.results["legs"][3]["measured_wall_s"] = 29.9
    out, caps, probs = w.paired_summary()
    assert "measured window under 30 s in legs: ['004']" in probs
    assert out["w7018/nvt"]["pairs"][0]["window_ok"] is True and out["ddao/nvt"]["pairs"][0]["window_ok"] is False
    assert caps == [220.0, 285.0] and "GPU power cap differs across the paired legs: [220.0, 285.0] W" in probs
    assert any(x.startswith("telemetry is thin in leg windows: ['004']") for x in probs)
    assert out["w7018/nvt"]["median_ratio"] == 1.5 and out["ddao/nvt"]["pairs"][0]["ratio"] == 2.0


M4_GRO_DDAO = ("ddao\n    5\n    1SUR     C1    1   1.000   1.000   1.000\n    1SUR     H1    2   1.100   1.000   1.000\n"
                "    2SOL     OW    3   2.000   2.000   2.000\n    2SOL    HW1    4   2.100   2.000   2.000\n"
                "    2SOL    HW2    5   2.000   2.100   2.000\n   3.0   3.0   3.0\n")


def m4_local_inputs(tmp_path, monkeypatch, *, ndx_group="1 2"):
    """The M0-pinned inputs the cadence proof reads (md.mdp xtc group; ndx group == the engine's solute)."""
    li = tmp_path / "aa_inputs"
    files = {"w7018/w7018.gro": "w7018\n    3\n    1SOL     OW    1   1.000   1.000   1.000\n   3.0   3.0   3.0\n",
             "w7018/md.mdp": "integrator = md\nnstxout-compressed = 0\n",
             "ddao/pre_em.gro": M4_GRO_DDAO,
             "ddao/md.mdp": "integrator = md\nnstxout-compressed = 1000\ncompressed-x-grps = DT2_SOLUTE\n",
             "ddao/grompp.ndx": f"[ System ]\n1 2 3 4 5\n[ DT2_SOLUTE ]\n{ndx_group}\n"}
    for rel, text in files.items():
        (li / rel).parent.mkdir(parents=True, exist_ok=True)
        (li / rel).write_text(text)
    monkeypatch.setattr(ab, "LOCAL_INPUTS", li)
    return {f"in/{rel}": ab.sha256_file(li / rel) for rel in files}


def m4_planner_env(tmp_path, monkeypatch, *, spec=None, npt_tpr_matches=False):
    run, root = tmp_path / "run", tmp_path / "root"
    (run / "m0" / "results").mkdir(parents=True)
    (root / "src").mkdir(parents=True)
    (root / "src" / "aa_md_cli.cu").write_text('#include "aa_x.cuh"\nint main() { return 0; }\n')
    (root / "src" / "aa_x.cuh").write_text("// engine header\n")
    spec = spec or {"schema": "nova.aa.m4_arms/1",
                    "arms": {c: {"env": {"GMX5X_AA_WATER_MODE": "half", "GMX5X_AA_PLAIN_STEP": "1"},
                                 "argv": ["{MD}", "--mode", "bench", "--dir", "{INDIR}", "--gro", "{GRO}", "--trr",
                                          "{START}", "--nsteps", "750000", "--ld-seed", "-103688710", "--out-dir",
                                          "{OUT}", "--nstcalcenergy", "1000", "--nstenergy", "5000", "--nstlog", "50000", "--nsttcouple", "100", "--nstcomm", "100"] + (["--solute-xtc-every", "1000"]
                                          if c.startswith("ddao") else []), "timeout_s": 300}
                             for c in ("w7018/nvt", "ddao/nvt", "ddao/npt")}}
    (root / "src" / "aa_m4_arms.json").write_text(json.dumps(spec))
    m0 = {"inputs": m4_local_inputs(tmp_path, monkeypatch),
          "systems": {"ddao": {"gro": "pre_em.gro", "ndx": "grompp.ndx"}, "w7018": {"gro": "w7018.gro"}},
          "stock": {"dir": "gmx-2026.4", "so": "11", "gmx_sha256": "d" * 64, "lib_sha256": "e" * 64},
          "version_require": ["CUDA"]}
    (run / "plan_m0.json").write_text(json.dumps(m0))
    sha = {"w7018/nvt": "1" * 64, "ddao/nvt": "2" * 64, "ddao/npt": "3" * 64}
    rows = [f"tpr/{c}.tpr\t509420\t{s if (c != 'ddao/npt' or npt_tpr_matches) else '9' * 64}" for c, s in sha.items()]
    (run / "m0" / "MANIFEST.tsv").write_text("\n".join(rows) + "\n")
    legs = []
    for i, (c, s) in enumerate(sha.items()):
        sysk, ens = c.split("/")
        legs.append({"id": f"03{i}_formal_{sysk}_{ens}_nt_r1", "kind": "formal", "verdict": "OK", "arm": "nt",
                     "system": sysk, "ens": ens, "tpr_sha256": s, "env": {"GMX_CUDA_GRAPH": "1"}, "ns_day": 1082.37,
                     "argv": ["gmx", "mdrun", "-s", f"/root/aa/work/{sysk}/{ens}.tpr", "-deffnm", "leg", "-nsteps",
                              "348000", *NT_FLAGS, "-bonded", "cpu" if sysk == "w7018" else "gpu", "-notunepme",
                              "-noconfout", "-resetstep", "116000"]})
    res = {"legs": legs, "systems": {
        sysk: {"equil": {"dir": f"/root/aa/work/{sysk}/legs/001_equil_{sysk}_npt_g0"},
               "tprs": {"nvt": {"sha256": sha[f"{sysk}/nvt"], "natoms": "21054" if sysk == "w7018" else "21089"}}}
        for sysk in ("w7018", "ddao")}}
    (run / "m0" / "results" / "m0_results.json").write_text(json.dumps(res))
    monkeypatch.setattr(ab, "LOCAL_RUN", run)
    monkeypatch.setattr(ab, "PLAN_PATH", run / "plan_m0.json")
    monkeypatch.setattr(ab, "ROOT", root)
    return run, root


def test_plan_paired_replays_the_m0_nt_legs_and_pins_the_engine_spec(tmp_path, monkeypatch):
    run, root = m4_planner_env(tmp_path, monkeypatch)
    m4_rarchive(tmp_path, monkeypatch)
    assert ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", "--gated", "w7018=m3w,ddao=m3d"]) == 0
    plan = json.loads((run / "plan_m4.json").read_text())
    assert plan["kind"] == "paired" and plan["tag"] == "m4" and len(plan["legs"]) == 12
    assert [x["arm"] for x in plan["legs"][:6]] == ["stock", "engine", "engine", "stock", "stock", "engine"]
    sa = plan["stock_arms"]["w7018/nvt"]
    assert sa["flags"] == NT_FLAGS + ["-bonded", "cpu", "-notunepme", "-noconfout"] and sa["env"] == {"GMX_CUDA_GRAPH": "1"}
    assert sa["tpr"] == "../work/w7018/nvt.tpr" and sa["tpr_sha256"] == "1" * 64
    assert plan["stock_arms"]["ddao/nvt"]["flags"][-4:] == ["-bonded", "gpu", "-notunepme", "-noconfout"]
    assert (plan["stock_nsteps"], plan["stock_resetstep"], plan["stock_budget_s"]) == (250000, 40000, 370.0)
    assert plan["stock_target_window_s"] == 0.0
    assert plan["telemetry"] == {"period_ms": 1000, "required": True} and plan["min_window_s"] == 30.0
    assert {f["rel"] for f in plan["files"]} == {"src/aa_md_cli.cu", "src/aa_x.cuh", "src/aa_m4_arms.json"}
    assert set(plan["starts"]) == {"w7018", "ddao"} and plan["gros"] == {"w7018": "w7018.gro", "ddao": "pre_em.gro"}
    assert plan["engine"]["arms"]["ddao/nvt"]["env"] == {"GMX5X_AA_WATER_MODE": "half", "GMX5X_AA_PLAIN_STEP": "1"}
    with pytest.raises(ab.BenchError, match="manifest's tpr/ddao/npt.tpr is not the TPR"):  # live M0: npt TPRs differ
        ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", "--configs", "ddao/npt", "--gated", "ddao=m3d"])
    for bad, why in ((["--tag", "m6"], "tag must be m4 or m5"), (["--tag", "m5pp"], "tag must be m4 or m5"),
                     (["--configs", "w7018/nvt,w7018/nvt"], "each once"),
                     (["--configs", "w7018/em"], "comma list"), (["--reps", "0"], "reps"),
                     (["--stock-resetstep", "300000"], "stock-resetstep"), (["--stock-budget-s", "5"], "budget"),
                     (["--stock-target-window-s", "20"], "stock-target-window-s"),
                     (["--engine-spec", "src/other.json"], "not an existing")):
        with pytest.raises(ab.BenchError, match=why):
            ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", "--gated", "w7018=m3w,ddao=m3d", *bad])
    # AA-M5-3: the same paired harness with an m5 tag and NOVA's src/aa_m5_<name>.json; m6 names stay refused
    spec = (root / "src" / "aa_m4_arms.json").read_text()
    for name in ("aa_m5_arms.json", "aa_m6_arms.json"):
        (root / "src" / name).write_text(spec)
    assert ab.main(["plan-paired", "--tag", "m5", "--engine-spec", "src/aa_m5_arms.json",
                    "--gated", "w7018=m3w,ddao=m3d"]) == 0
    p5 = json.loads((run / "plan_m5.json").read_text())
    assert p5["kind"] == "paired" and p5["tag"] == "m5" and p5["engine"]["spec"] == "src/aa_m5_arms.json"
    assert "src/aa_m5_arms.json" in {f["rel"] for f in p5["files"]} and len(p5["legs"]) == 12
    with pytest.raises(ab.BenchError, match="not an existing"):
        ab.main(["plan-paired", "--tag", "m5b", "--engine-spec", "src/aa_m6_arms.json", "--gated", "w7018=m3w,ddao=m3d"])


def test_plan_paired_refuses_unsafe_engine_specs_and_unreplayable_stock_legs(tmp_path, monkeypatch):
    base = {"schema": "nova.aa.m4_arms/1",
            "arms": {"w7018/nvt": {"env": {}, "argv": ["{MD}", "--out-dir", "{OUT}"], "timeout_s": 300}}}
    cases = (({"build": ["nvcc", "-o", "{MD}"]}, "takes no build"),
             ({"arms": {"w7018/nvt": {"env": {}, "argv": ["{MD}", "{HOME}"], "timeout_s": 300}}}, "placeholders"),
             ({"arms": {"w7018/nvt": {"env": {}, "argv": ["/bin/sh", "-c", "x"], "timeout_s": 300}}}, "must run"),
             ({"arms": {"w7018/nvt": {"env": {"LD_PRELOAD": "x"}, "argv": ["{MD}"], "timeout_s": 300}}}, "env must be"),
             ({"arms": {"w7018/nvt": {"env": {}, "argv": ["{MD}", "a b"], "timeout_s": 300}}}, "plain string tokens"),
             ({"arms": {"w7018/nvt": {"env": {}, "argv": ["{MD}"], "timeout_s": 5000}}}, "timeout_s"),
             ({"arms": {}}, "no arm for w7018/nvt"), ({"schema": "x"}, "schema"))
    for i, (edit, why) in enumerate(cases):
        run, root = m4_planner_env(tmp_path / str(i), monkeypatch, spec={**base, **edit})
        m4_rarchive(tmp_path / str(i), monkeypatch)
        with pytest.raises(ab.BenchError, match=why):
            ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", "--configs", "w7018/nvt", "--gated", "w7018=m3w"])
    assert ab.stock_replay_flags(["gmx", "mdrun", "-s", "x", "-ntomp", "8", "-notunepme", "-noconfout"]) == \
        ["-ntomp", "8", "-notunepme", "-noconfout"]
    for argv, why in ((["gmx", "mdrun", "-ntomp", "8", "-gpu_id", "0", "-notunepme", "-noconfout"], "not replayable"),
                      (["gmx", "mdrun", "-ntomp", "8", "-noconfout"], "not an nt"), (["gmx", "grompp"], "not a gmx mdrun")):
        with pytest.raises(ab.BenchError, match=why):
            ab.stock_replay_flags(argv)


def add_device_tests(root, specs):
    plan_p = root / "in" / "plan_m4.json"
    plan = json.loads(plan_p.read_text())
    plan["device_tests"], plan["device_build"], plan["device_timeout_s"] = [], ["cp", "{SRC}", "{BIN}"], 30.0
    for name, code, lines in specs:
        rel = f"src/tests/aa_{name}_device_test.cu"
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        body = "".join(f"print({json.dumps(json.dumps(x))})\n" for x in lines)
        f.write_text(f"#!/usr/bin/env python3\n{body}import sys\nsys.exit({code})\n")
        f.chmod(0o755)
        plan["files"].append({"rel": rel, "sha256": ab.sha256_file(f), "size": f.stat().st_size})
        plan["device_tests"].append({"src": rel, "name": f"aa_{name}_device_test"})
    plan_p.write_text(json.dumps(plan))


def test_paired_device_tests_run_before_the_legs_and_a_failure_is_a_problem_not_a_stop(tmp_path, monkeypatch):
    root = paired_root(tmp_path, reps=1)
    add_device_tests(root, [("lincs", 1, [{"seed": 11, "pass": True}, {"seed": 12, "pass": False}]),
                            ("pcouple", 0, [{"case": "npt", "pass": True}])])
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path)
    dt = {x["name"]: x for x in res["device_tests"]}
    assert dt["aa_lincs_device_test"]["pass"] is False and dt["aa_lincs_device_test"]["rc"] == 1
    assert dt["aa_lincs_device_test"]["lines"] == [{"seed": 11, "pass": True}, {"seed": 12, "pass": False}]
    assert dt["aa_pcouple_device_test"]["pass"] is True and dt["aa_pcouple_device_test"]["build_rc"] == 0
    assert "device test aa_lincs_device_test: build rc=0, rc=1" in res["problems"]
    assert not any("pcouple" in x for x in res["problems"]) and res["state"] == "done"
    assert all(x["verdict"] == "OK" for x in res["legs"])  # the timing legs still ran
    for rel in ("m4/logs/run_aa_lincs_device_test.log", "m4/logs/build_aa_pcouple_device_test.log",
                "m4/logs/run_aa_pcouple_device_test.log"):
        assert rel in man, rel
    ev = [json.loads(x) for x in (root / "state" / "events.jsonl").read_text().splitlines()]
    first_leg = next(i for i, e in enumerate(ev) if e.get("event") == "leg")
    assert max(i for i, e in enumerate(ev) if e.get("event") == "device_test") < first_leg


def test_plan_paired_pins_device_tests_and_their_includes(tmp_path, monkeypatch):
    run, root = m4_planner_env(tmp_path, monkeypatch)
    m4_rarchive(tmp_path, monkeypatch)
    (root / "src" / "tests").mkdir()
    (root / "src" / "tests" / "aa_lincs_device_test.cu").write_text('#include "../aa_y.cuh"\nint main() { return 0; }\n')
    (root / "src" / "aa_y.cuh").write_text("// lincs header\n")
    assert ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", "--gated", "w7018=m3w,ddao=m3d",
                    "--device-tests", "src/tests/aa_lincs_device_test.cu"]) == 0
    plan = json.loads((run / "plan_m4.json").read_text())
    assert plan["device_tests"] == [{"src": "src/tests/aa_lincs_device_test.cu", "name": "aa_lincs_device_test"}]
    assert {"src/tests/aa_lincs_device_test.cu", "src/aa_y.cuh"} <= {f["rel"] for f in plan["files"]}
    assert plan["device_build"] == ["nvcc", "-std=c++17", "-O3", "-arch={ARCH}", "-Isrc", "{SRC}", "-o", "{BIN}"]
    for bad in ("src/aa_x.cuh", "src/tests/aa_lincs_device_test.cu,src/tests/aa_lincs_device_test.cu",
                "src/tests/aa_missing_device_test.cu"):
        with pytest.raises(ab.BenchError, match="--device-tests"):
            ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", "--gated", "w7018=m3w,ddao=m3d",
                     "--device-tests", bad])
    assert ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", "--gated", "w7018=m3w,ddao=m3d"]) == 0
    assert json.loads((run / "plan_m4.json").read_text())["device_tests"] == []



def test_stock_legs_after_the_first_are_sized_to_the_target_window_at_the_slowest_rate(tmp_path, monkeypatch):
    root = paired_root(tmp_path, reps=1)
    pp = root / "in" / "plan_m4.json"
    plan = json.loads(pp.read_text())
    plan.update(stock_nsteps=250000, stock_resetstep=40000, stock_target_window_s=33.0, stock_est_s=60.0)
    pp.write_text(json.dumps(plan))
    monkeypatch.setattr(ab, "effective_cpus", lambda: 16.0)
    w = ab.make_worker(root, "2099-01-01T00:00:00Z", 16, "plan_m4.json")
    assert w.next_stock_nsteps() == 250000 and w.stock_estimate(250000) == 60.0
    def leg(n, mw, wall, verdict="OK"):
        return {"arm": "stock", "verdict": verdict, "nsteps": n, "measured_steps": n - 40000, "mdrun_wall_s": mw,
                "wall_s": wall}
    w.results["legs"] = [leg(250000, 67.0, 69.5)]  # 3134.3 steps/s: 33 s -> 104,000 measured
    assert w.next_stock_nsteps() == 144000
    assert w.stock_estimate(144000) == pytest.approx(1.1 * 69.5 * 144000 / 250000)
    w.results["legs"].append(leg(144000, 36.0, 38.0))  # slower, 2888.9 steps/s: 96,000 measured
    assert w.next_stock_nsteps() == 136000
    w.results["legs"].append(leg(136000, 100.0, 120.0, verdict="HARD_FAIL"))  # failed legs set no rate or estimate
    assert w.next_stock_nsteps() == 136000
    assert w.stock_estimate(136000) == pytest.approx(max(1.1 * 69.5 * 136000 / 250000, 1.1 * 38.0 * 136000 / 144000))
    w.results["legs"] = [leg(250000, 20.0, 22.0)]  # faster than planned: never longer than planned
    assert w.next_stock_nsteps() == 250000
    w.results["legs"] = [leg(250000, 67.0, 3.0, verdict="HARD_FAIL")]  # no OK leg: planned or failed wall
    assert w.next_stock_nsteps() == 250000 and w.stock_estimate(250000) == 60.0
    w.results["legs"] = [leg(250000, 67.0, 75.0, verdict="HARD_FAIL")]
    assert w.stock_estimate(250000) == 75.0
    w.plan["stock_target_window_s"] = 0.0  # fixed -nsteps
    w.results["legs"] = [leg(250000, 67.0, 69.5)]
    assert w.next_stock_nsteps() == 250000
    w.plan.update(stock_target_window_s=33.0, stock_min_measured=210000)  # the 210k floor: sizing cannot shorten
    assert w.next_stock_nsteps() == 250000
    w.plan["stock_min_measured"] = 100000
    assert w.next_stock_nsteps() == 144000
    w.plan["stock_min_measured"] = 200000
    assert w.next_stock_nsteps() == 240000


def test_a_gated_binary_that_does_not_match_its_pins_is_refused_before_any_leg(tmp_path, monkeypatch):
    root = paired_root(tmp_path, reps=1)
    pp = root / "in" / "plan_m4.json"
    plan = json.loads(pp.read_text())
    plan["gated"]["ddao/nvt"]["elf_sha256"] = "0" * 64
    pp.write_text(json.dumps(plan))
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path)
    assert rc == 1 and res["state"] == "error" and res["legs"] == [] and res["stock_seconds"] == 0.0
    assert any("V6: the gated ELF of ddao/nvt unpacks to" in x for x in res["problems"])
    assert not (tmp_path / "md_calls.jsonl").exists()
    root = paired_root(tmp_path / "b", reps=1)
    with open(root / "gated" / "m3x_aa_md_cli.gz", "ab") as f:
        f.write(b"\0")  # the staged gz is not the pinned file
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "b")
    assert rc == 1 and res["legs"] == [] and any("is not the pinned one" in x for x in res["problems"])
    root = paired_root(tmp_path / "c", reps=1)
    pp = root / "in" / "plan_m4.json"
    plan = json.loads(pp.read_text())
    plan["gated"]["w7018/nvt"]["vm_rel"] = "../src/fake_md.py"
    pp.write_text(json.dumps(plan))
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "c")
    assert rc == 1 and res["legs"] == [] and any("bad gated binary path for w7018/nvt" in x for x in res["problems"])


def test_engine_and_device_test_runs_go_through_stdbuf(tmp_path, monkeypatch):
    log = tmp_path / "stdbuf.log"
    wrap = tmp_path / "stdbuf_wrap"
    wrap.write_text(f'#!/bin/sh\necho "$1 $(basename "$2")" >> {log}\nshift\nexec "$@"\n')
    wrap.chmod(0o755)
    monkeypatch.setattr(ab, "STDBUF", [str(wrap), "-oL"])
    root = paired_root(tmp_path, reps=1)
    add_device_tests(root, [("pcouple", 0, [{"case": "npt", "pass": True}])])
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path)
    calls = log.read_text().splitlines()
    assert calls.count("-oL aa_pcouple_device_test") == 1 and calls.count("-oL m3x_aa_md_cli") == 2 and len(calls) == 3


def test_the_headline_is_the_ratio_of_medians_and_v_conditions_gate_it(tmp_path, monkeypatch):
    root = paired_root(tmp_path, reps=3)
    monkeypatch.setattr(ab, "effective_cpus", lambda: 16.0)
    w = ab.make_worker(root, "2099-01-01T00:00:00Z", 16, "plan_m4.json")
    w.plan["v4_per_30s"], w.plan["telemetry"]["period_ms"] = 22, 1000  # 40 s legs at 1 Hz need >= 29 samples
    sha = w.plan["gated"]["w7018/nvt"]["elf_sha256"]
    nv = {"enforced.power.limit": 220.0}

    def leg(i, arm, r, ns, mw=31.0, samples=40, cap=220.0, verdict="OK", **kw):
        x = {"order_index": i, "id": f"{i:03d}", "config": "w7018/nvt", "arm": arm, "rep": r, "verdict": verdict,
             "ns_day": ns, "t0": 0.0, "t1": 40.0, "nvml_before": nv, "nvml_after": nv,
             "telemetry": {"caps_w": [cap], "enforced_limits_w": [cap], "samples": samples},
             "cadence": dict(CADENCE["w7018/nvt"]), "xtc_natoms": None, "xtc_first_step": None}
        if arm == "stock":
            x.update(mdrun_wall_s=mw, tpr_sha256=w.plan["stock_arms"]["w7018/nvt"]["tpr_sha256"])
        else:
            x.update(measured_wall_s=mw, elf_sha256=sha, v6_physics_ok=True)
        x.update(kw)
        return x
    base = [leg(1, "stock", 1, 1000.0), leg(2, "engine", 1, 1500.0), leg(3, "engine", 2, 1700.0), leg(4, "stock", 2, 1100.0),
            leg(5, "stock", 3, 900.0), leg(6, "engine", 3, 1600.0)]
    w.results["legs"] = [dict(x) for x in base]
    out, caps, probs = w.paired_summary()
    h = out["w7018/nvt"]["headline"]
    assert h["ratio_of_medians"] == round(1600.0 / 1000.0, 4) and h["conservative_min_engine_over_max_stock"] == round(
        1500.0 / 1100.0, 4)
    assert h["of_record_worker"] is True and out["w7018/nvt"]["conditions_worker"]["V4"] is True
    assert out["w7018/nvt"]["median_ratio"] == round(1700.0 / 1100.0, 4)  # per-rep pairs stay descriptive
    cases = (({5: dict(verdict="NOT_RUN_BUDGET")}, "V1"), ({2: dict(measured_wall_s=29.9)}, "V2"),
             ({4: dict(telemetry={"caps_w": [285.0], "enforced_limits_w": [285.0], "samples": 40})}, "V3"),
             ({1: dict(nvml_after={"error": "unavailable"})}, "V4"), ({3: dict(telemetry={"samples": 28})}, "V4"),
             ({4: dict(tpr_sha256="0" * 64)}, "V5"), ({6: dict(elf_sha256="1" * 64)}, "V6"),
             ({2: dict(v6_physics_ok=False)}, "V6"),
             ({5: dict(cadence={**CADENCE["w7018/nvt"], "nstenergy": 1000})}, "V6"),  # a stock leg off the cadence
             ({3: dict(xtc_natoms=35, xtc_first_step=0)}, "V6"))  # LYRA 0752 C2: an XTC where the record says none
    for edits, cond in cases:
        w.results["legs"] = [dict(x, **edits.get(x["order_index"], {})) for x in base]
        out, caps, probs = w.paired_summary()
        h = out["w7018/nvt"]["headline"]
        assert h["of_record_worker"] is False and h["status"].endswith(cond) or f"{cond}," in h["status"], (cond, h)
        assert out["w7018/nvt"]["conditions_worker"][cond] is False
        assert any(x.startswith("w7018/nvt: headline descriptive") for x in probs)
    w.results["legs"] = [dict(x) for x in base]
    w.results["legs"][1].update(measured_steps=1000000, dt=0.002, measured_wall_s=100.0)  # 1728 ns/day, printed 1500
    w.results["legs"][1]["ns_day_recomputed"], w.results["legs"][1]["ns_day_rel_diff"] = ab.recompute_ns_day(
        w.results["legs"][1])
    out, caps, probs = w.paired_summary()
    assert w.results["legs"][1]["ns_day_recomputed"] == 1728.0
    assert any(x.startswith("printed ns/day off the recomputed value") and "'002'" in x for x in probs)
    assert ab.recompute_ns_day({"measured_steps": 210000, "dt": 0.002, "measured_wall_s": 33.5, "ns_day": 1083.4}) == (
        1083.224, 0.00016)  # 210000 x 0.002 / 33.5 x 86.4
    assert ab.recompute_ns_day({"measured_steps": None, "dt": 0.002, "measured_wall_s": 33.5}) == (None, None)


def test_sized_stock_legs_run_the_sized_nsteps_and_never_go_under_the_measured_floor(tmp_path, monkeypatch):
    root = paired_root(tmp_path, reps=3)
    pp = root / "in" / "plan_m4.json"
    plan = json.loads(pp.read_text())
    plan["stock_target_window_s"] = 16.0  # the fake mdrun prints 30.000 s: 20000 measured -> 11000 in 16 s, then less
    pp.write_text(json.dumps(plan))
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path)
    stock = [x for x in res["legs"] if x["arm"] == "stock"]
    assert [x["nsteps"] for x in stock] == [30000, 21000, 20000, 20000, 20000, 20000]
    assert all(x["argv"][x["argv"].index("-nsteps") + 1] == str(x["nsteps"]) for x in stock)
    assert [x["measured_steps"] for x in stock] == [20000, 11000, 10000, 10000, 10000, 10000]
    root = paired_root(tmp_path / "f", reps=3)
    pp = root / "in" / "plan_m4.json"
    plan = json.loads(pp.read_text())
    plan.update(stock_target_window_s=16.0, stock_min_measured=15000)
    pp.write_text(json.dumps(plan))
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "f")
    stock = [x for x in res["legs"] if x["arm"] == "stock"]
    assert [x["nsteps"] for x in stock] == [30000, 25000, 25000, 25000, 25000, 25000]


def m4_rarchive(tmp_path, monkeypatch, physics=None):
    rarch = tmp_path / "rarch"
    for tag, ens in (("m3w", "nvt"), ("m3d", "nvt")):
        b = rarch / tag / tag
        (b / "bin").mkdir(parents=True)
        with gzip.open(b / "bin" / "aa_md_cli.gz", "wb") as f:
            f.write(b"ELF " + tag.encode())
        idx = rarch / "SHA256SUMS.txt"
        with open(idx, "a") as f:
            f.write(f"{ab.sha256_file(b / 'bin' / 'aa_md_cli.gz')}  {tag}/{tag}/bin/aa_md_cli.gz\n")
        (b / f"g1_{ens}").mkdir()
        (b / f"g1_{ens}" / "run_summary.json").write_text(json.dumps(physics or {
            "water_mode": "half", "ewald_mode": "lut1536", "nstlist": 25, "prune_stride": 5, "rlist_outer": 1.46,
            "rlist_inner": 1.27, "natoms": 21054 if tag == "m3w" else 21089, "ndof": 42105, "ns_per_day": 1.0}))
    for i, c in enumerate(("w7018/nvt", "ddao/nvt", "ddao/npt")):  # m4_planner_env's M0 nt legs
        sysk, ens = c.split("/")
        rel = f"m0/legs/03{i}_formal_{sysk}_{ens}_nt_r1/leg.log.gz"
        (rarch / rel).parent.mkdir(parents=True, exist_ok=True)
        log = "\n".join(["GROMACS version:     2026.4", "   dt                             = 0.002",
                         "   nstcomm                        = 100", "   nstlog                         = 50000",
                         "   nstcalcenergy                  = 1000", "   nstenergy                      = 5000",
                         "   nstxout-compressed             = %d" % (1000 if sysk == "ddao" else 0),
                         "   nsttcouple                     = 100", ""])
        with gzip.open(rarch / rel, "wb") as f:
            f.write(log.encode())
        with open(rarch / "SHA256SUMS.txt", "a") as f:
            f.write(f"{ab.sha256_file(rarch / rel)}  {rel}\n")
    monkeypatch.setattr(ab, "R_ARCHIVE", rarch)
    return rarch


def test_plan_paired_pins_the_gated_binaries_blocked_order_and_the_210k_floor(tmp_path, monkeypatch):
    run, root = m4_planner_env(tmp_path, monkeypatch)
    rarch = m4_rarchive(tmp_path, monkeypatch)
    G = ["--gated", "w7018=m3w,ddao=m3d"]
    assert ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", *G]) == 0
    plan = json.loads((run / "plan_m4.json").read_text())
    assert plan["order"] == "blocked" and [x["order_index"] for x in plan["legs"]] == list(range(1, 13))
    assert [(x["config"], x["arm"], x["rep"]) for x in plan["legs"][:6]] == [
        ("w7018/nvt", "stock", 1), ("w7018/nvt", "engine", 1), ("w7018/nvt", "engine", 2), ("w7018/nvt", "stock", 2),
        ("w7018/nvt", "stock", 3), ("w7018/nvt", "engine", 3)]
    assert {x["config"] for x in plan["legs"][6:]} == {"ddao/nvt"}
    g = plan["gated"]["w7018/nvt"]
    assert g["tag"] == "m3w" and g["elf_sha256"] == hashlib.sha256(b"ELF m3w").hexdigest()
    assert g["gz_sha256"] == ab.sha256_file(rarch / "m3w" / "m3w" / "bin" / "aa_md_cli.gz")
    assert g["physics"]["natoms"] == 21054 and "ns_per_day" not in g["physics"] and g["g1_rel"] == "m3w/m3w/g1_nvt/run_summary.json"
    assert plan["gated"]["ddao/nvt"]["physics"]["natoms"] == 21089
    assert g["local"] == g["vm_rel"] == "gated/m3w_aa_md_cli.gz" and ab.sha256_file(run / g["local"]) == g["gz_sha256"]
    assert "build" not in plan["engine"] and not list(run.glob("gated/*.part"))
    assert (plan["stock_nsteps"], plan["stock_resetstep"], plan["stock_min_measured"], plan["stock_target_window_s"]) == (
        250000, 40000, 210000, 0.0)
    assert ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", *G, "--order", "interleaved"]) == 0
    plan = json.loads((run / "plan_m4.json").read_text())
    assert [x["config"] for x in plan["legs"][:4]] == ["w7018/nvt", "w7018/nvt", "ddao/nvt", "ddao/nvt"]
    for bad, why in (([], "--gated is"), (["--gated", "w7018=m3w"], "no gated run for ddao"),
                     (["--gated", "w7018=m3w,w7018=m3d"], "each system once"), (["--gated", "w7018=/etc"], "--gated is"),
                     ([*G, "--stock-nsteps", "200000"], "--stock-min-measured"), ([*G, "--order", "random"], "--order"),
                     (["--gated", "w7018=m3w,ddao=m3q"], "no gated binary m3q/m3q")):
        with pytest.raises(ab.BenchError, match=why):
            ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", *bad])


def test_plan_paired_refuses_a_gated_binary_the_r_index_does_not_vouch_for(tmp_path, monkeypatch):
    run, root = m4_planner_env(tmp_path, monkeypatch)
    rarch = m4_rarchive(tmp_path, monkeypatch)
    G = ["--gated", "w7018=m3w,ddao=m3d"]
    gz = rarch / "m3d" / "m3d" / "bin" / "aa_md_cli.gz"
    good = gz.read_bytes()
    with gzip.open(gz, "wb") as f:  # bytes the pull never recorded
        f.write(b"ELF other")
    with pytest.raises(ab.BenchError, match="m3d/m3d/bin/aa_md_cli.gz is not the archived bytes"):
        ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", *G])
    gz.write_bytes(good)
    lines = (rarch / "SHA256SUMS.txt").read_text().splitlines()
    (rarch / "SHA256SUMS.txt").write_text("\n".join(ln for ln in lines if "m3w/" not in ln) + "\n")
    with pytest.raises(ab.BenchError, match="m3w/m3w/bin/aa_md_cli.gz is not the archived bytes"):
        ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", *G])
    (rarch / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    assert ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", *G]) == 0


def test_cadence_from_md_log_and_from_the_engine_argv():
    log = "\n".join(["Input Parameters:", "   nstcomm                        = 100",
                     "   nstlog                         = 50000", "   nstcalcenergy                  = 1000",
                     "   nstenergy                      = 5000", "   nstxout-compressed             = 1000",
                     "   nsttcouple                     = 100"])
    want = dict(CADENCE["ddao/nvt"])
    assert ab.mdlog_cadence(log, "DT2_SOLUTE") == want
    off = log.replace("nstxout-compressed             = 1000", "nstxout-compressed             = 0")
    assert ab.mdlog_cadence(off, "DT2_SOLUTE") == {**want, "xtc_every": 0, "xtc_group": "none"}
    assert ab.mdlog_cadence("", "X") == {k: None for k in ab.CADENCE_KEYS}  # missing -> null, never a default
    assert ab.mdlog_cadence(log, None)["xtc_group"] is None  # a plan without the group fails V6, never guesses
    argv = ["md", "--nstcalcenergy", "100", "--nstenergy", "5000", "--nstlog", "50000", "--nsttcouple", "100",
            "--nstcomm", "100", "--solute-xtc-every", "1000", "--nstcalcenergy", "1000"]  # the last flag wins
    assert ab.argv_cadence(argv, "DT2_SOLUTE") == want
    assert ab.argv_cadence(argv[:11] + argv[13:], "DT2_SOLUTE") == {**want, "xtc_every": 0, "xtc_group": "none"}
    assert ab.argv_cadence(["md", "--nstlog", "x"], "G")["nstlog"] is None
    assert ab.argv_cadence(["md"], "G") == {**{k: None for k in ab.CADENCE_INT}, "xtc_every": 0, "xtc_group": "none"}
    o = {"xtc_natoms": 35, "xtc_first_step": 0}  # the C2 observation that xtc_every 1000 implies
    assert ab.cadence_same([{"t0": 1, "cadence": want, **o}, {"t0": 2, "cadence": dict(want), **o}, {"cadence": None}])
    assert not ab.cadence_same([{"t0": 1, "cadence": want, **o}, {"t0": 2, "cadence": {**want, "nstlog": 1000}, **o}])
    assert not ab.cadence_same([{"t0": 1, "cadence": {**want, "nsttcouple": None}, **o}])
    assert not ab.cadence_same([{"cadence": want, **o}])  # no run leg: nothing proves the cadence
    assert ab.iso_utc(0.5) == "1970-01-01T00:00:00.500000+00:00"


def test_paired_legs_carry_the_lyra_m4_contract_fields(tmp_path, monkeypatch):
    root = paired_root(tmp_path / "a")
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "a")
    assert rc == 0 and res["problems"] == [], res["problems"]
    for x in res["legs"]:
        assert x["arm"] in ("stock", "engine") and x["verdict"] in ("OK", "FAILED", "TIMEOUT", "NOT_RUN_BUDGET")
        assert x["t0_utc"].endswith("+00:00") and x["t1_utc"].endswith("+00:00")  # explicit UTC, never naive local
        assert abs(ab.datetime.fromisoformat(x["t0_utc"]).timestamp() - x["t0"]) < 1e-5
        assert abs(ab.datetime.fromisoformat(x["t1_utc"]).timestamp() - x["t1"]) < 1e-5 and x["t1"] > x["t0"]
        assert x["dir"] == f"m4/legs/{x['id']}" and x["cadence"] == CADENCE[x["config"]], x
        assert f"{x['dir']}/{'leg.log.gz' if x['arm'] == 'stock' else 'run_summary.json'}" in man
        want = (35, 0) if x["config"] == "ddao/nvt" else (None, None)  # LYRA 0752 C2
        assert (x["xtc_natoms"], x["xtc_first_step"], x["xtc_error"]) == (*want, None), x
        if x["arm"] == "engine":
            assert x["engine_bin"] == "m4/bin/m3x_aa_md_cli.gz" and x["engine_bin"] in man
            assert x["engine_elf_sha256"] == res["gated"][x["config"]]["elf_sha256"]
        else:
            assert "engine_bin" not in x and x["tpr_sha256"]
    assert all(res["paired"][c]["conditions_worker"]["V6"] is True for c in CADENCE)
    # one engine arm off the stock cadence: the worker's V6 mirror fails that config only
    root = paired_root(tmp_path / "b")
    plan = json.loads((root / "in" / "plan_m4.json").read_text())
    argv = plan["engine"]["arms"]["ddao/nvt"]["argv"]
    argv[argv.index("--nstlog") + 1] = "1000"
    (root / "in" / "plan_m4.json").write_text(json.dumps(plan))
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "b")
    cw = {c: res["paired"][c]["conditions_worker"]["V6"] for c in CADENCE}
    assert cw == {"w7018/nvt": True, "ddao/nvt": False}
    assert res["paired"]["ddao/nvt"]["headline"]["status"].endswith("V6")
    # C2: the engine writes 34 atoms while the stock writes 35: the observation contradicts the cadence record
    root = paired_root(tmp_path / "c")
    monkeypatch.setenv("FAKE_MD_XTC_NATOMS", "34")
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path / "c")
    assert {x["xtc_natoms"] for x in res["legs"] if x["config"] == "ddao/nvt"} == {34, 35}
    cw = {c: res["paired"][c]["conditions_worker"]["V6"] for c in CADENCE}
    assert cw == {"w7018/nvt": True, "ddao/nvt": False}
    monkeypatch.delenv("FAKE_MD_XTC_NATOMS")


def test_xtc_head_reads_the_first_frame_header(tmp_path):
    f = tmp_path / "a.xtc"
    assert ab.xtc_head(f) == (None, None, None)
    f.write_bytes(b"".join(v.to_bytes(4, "big") for v in (1995, 35, 0)) + b"rest")
    assert ab.xtc_head(f) == (35, 0, None)
    f.write_bytes(b"".join(v.to_bytes(4, "big") for v in (1996, 35, 0)))
    assert ab.xtc_head(f) == (None, None, "XTC magic 1996 != 1995")
    f.write_bytes(b"\0\0")
    assert ab.xtc_head(f)[2].startswith("unreadable XTC header")
    base = {"t0": 1, "cadence": dict(CADENCE["ddao/nvt"]), "xtc_natoms": 35, "xtc_first_step": 0}
    assert ab.cadence_same([base, dict(base)])
    assert not ab.cadence_same([base, {**base, "xtc_first_step": 1000}])  # a different first frame
    assert not ab.cadence_same([{**base, "xtc_natoms": None, "xtc_first_step": None}] * 2)  # xtc_every 1000, no file
    assert not ab.cadence_same([{**base, "xtc_error": "XTC magic 1 != 1995"}] * 2)
    none = {"t0": 1, "cadence": dict(CADENCE["w7018/nvt"]), "xtc_natoms": None, "xtc_first_step": None}
    assert ab.cadence_same([none, dict(none)]) and not ab.cadence_same([none, {**none, "xtc_natoms": 3, "xtc_first_step": 0}])


def test_the_paired_worker_refuses_a_non_utc_telemetry_clock(tmp_path, monkeypatch):
    assert ab.tz_offset(ab.nvsmi_env()) == "+0000"  # nvidia-smi runs with TZ=UTC
    root = paired_root(tmp_path)
    monkeypatch.setattr(ab, "nvsmi_env", lambda: {**os.environ, "TZ": "EST5", "LC_ALL": "C"})
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path)
    assert rc != 0 and res["legs"] == [] and res["host"]["tz_offset"]["nvidia_smi_env"] == "-0500"
    assert any("C4: the telemetry clock is not UTC" in x for x in res["problems"]), res["problems"]


def test_the_stop_and_deadline_skips_are_not_run_budget_with_a_reason(tmp_path, monkeypatch):
    root = paired_root(tmp_path)
    monkeypatch.setattr(ab.PairedWorker, "can_start", lambda self, est, leg_id: (False, "past the worker deadline"))
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path)
    assert [(x["verdict"], x["skip_reason"]) for x in res["legs"]] == [("NOT_RUN_BUDGET", "deadline")] * 12
    assert all("t0_utc" not in x and "dir" not in x for x in res["legs"])


LYRA_SCORER_SHA = "bc2543c754796fdb5180d9a4ade01f16f3076ee7bde19803a7f2d5dc45cc54e3"  # aa_m4_score v1.2, NEON 659749d
M0_G2_CENSUS = ("Running on 1 node with total 28 cores, 56 processing units, 1 compatible GPU\n"
                "    CPU limit set by OS: 53.76   Recommended max number of threads: 54\n")


def lyra_score(tmp_path, root, res, results_name):
    """Score a harness outbox with LYRA's aa_m4_score; v1.2 adds --m0-root (AA-M0 nt md.logs: the V7 references) and
    reads AA-M0's ddao/npt probe legs for R1. Returns the receipt and the per-config condition statuses."""
    scorer = Path(ab.__file__).resolve().parent / "aa_m4_score.py"
    if not scorer.is_file():
        pytest.skip("LYRA's aa_m4_score.py is not in this tree")
    # the harness is validated against this exact scorer (aa_m4_score v1.2, NEON 659749d); a new scorer means a re-check
    assert ab.sha256_file(scorer) == LYRA_SCORER_SHA
    ob = root / "outbox"
    plan = json.loads(next((root / "in").glob("plan_m*.json")).read_text())
    m0root = tmp_path / "m0root"
    m0 = {"stock": {"gmx_sha256": "c" * 64, "lib_sha256": "d" * 64, "data_files": 471, "ok": True}, "legs": []}
    for c, sa in plan["stock_arms"].items():
        s, ens = c.split("/")
        m0["legs"].append({"id": sa["m0_leg"], "kind": "formal", "verdict": "OK", "arm": "nt", "system": s,
                           "ens": ens, "tpr_sha256": sa["tpr_sha256"], "env": sa["env"],
                           "argv": ["gmx", "mdrun", "-s", f"/root/aa/work/{s}/nvt.tpr", "-deffnm", "leg", "-nsteps",
                                    "348000", *sa["flags"], "-resetstep", "116000"]})
        d = m0root / "legs" / sa["m0_leg"]
        d.mkdir(parents=True)
        (d / "leg.log").write_text("GROMACS version:     2026.4-dev-20261002-6c69f72-unknown\n" + M0_G2_CENSUS)
    r1 = (plan.get("host_reprobe") or {}).get("r1") or {}
    for i, c in enumerate(r1.get("candidates", [])):
        m0["legs"].append({"id": f"00{i + 1}_probe_ddao_npt_g0_nt{c}", "kind": "probe", "arm": "g0", "system": "ddao",
                           "ens": "npt", "ntomp": c, "env": {}, "verdict": "OK", "tpr_sha256": r1["tpr_sha256"],
                           "argv": r1["m0_argv"][str(c)]})
    (tmp_path / "m0_results.json").write_text(json.dumps(m0))
    args = []
    for c in CADENCE:
        eng = next(x for x in res["legs"] if x["config"] == c and x["arm"] == "engine")
        args += ["--gated", f"{c}={res['gated'][c]['elf_sha256']}",
                 "--gated-summary", f"{c}={ob / eng['dir'] / 'run_summary.json'}"]
    out = tmp_path / "receipt.json"
    p = subprocess.run([sys.executable, "-B", str(scorer), "score", "--root", str(ob),
                        "--results", str(ob / "results" / results_name),
                        "--m0-results", str(tmp_path / "m0_results.json"), "--m0-root", str(m0root), *args,
                        "--out", str(out)], capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    rec = json.loads(out.read_text())
    assert rec["blocked"] == [] and rec.get("verdict") != "BLOCKED"
    return rec, {c: {k: v["status"] for k, v in rec["configs"][c]["conditions"].items()} for c in CADENCE}


def test_paired_outbox_is_scored_not_blocked_by_lyra_m4_scorer(tmp_path, monkeypatch):
    root = paired_root(tmp_path)
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path)
    assert rc == 0 and res["problems"] == [], res["problems"]
    rec, st = lyra_score(tmp_path, root, res, "m4_results.json")
    for c in CADENCE:
        # sub-second fake legs cannot hold 22 telemetry samples: V4 fails on content, every schema field scores. V7
        # fails on the fixture (no hardware census in the fake md.log, stubbed stock identity), so R1-R3 decide, and
        # they fail: an M4 outbox has no R1 legs (LYRA 1159: "R1-R3 FAIL, as they must with no R1 legs")
        assert st[c] == {"V1": "PASS", "V2": "PASS", "V3": "PASS", "V4": "FAIL", "V5": "PASS", "V6": "PASS",
                         "V7": "FAIL", "R1": "FAIL", "R2": "FAIL", "R3": "FAIL"}, rec["configs"][c]["conditions"]
    assert "no R1 legs" in rec["r1"]["reasons"]


def test_plan_paired_pins_the_cadence_reference_and_refuses_a_mismatch(tmp_path, monkeypatch):
    run, root = m4_planner_env(tmp_path / "a", monkeypatch)
    m4_rarchive(tmp_path / "a", monkeypatch)
    assert ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", "--gated", "w7018=m3w,ddao=m3d"]) == 0
    plan = json.loads((run / "plan_m4.json").read_text())
    assert {c: plan["cadence"][c]["ref"] for c in CADENCE} == CADENCE
    assert plan["cadence"]["ddao/nvt"]["xtc_proof"]["group"] == "DT2_SOLUTE"
    assert plan["cadence"]["ddao/nvt"]["xtc_proof"]["last_atom"] == 2 and plan["cadence"]["w7018/nvt"]["xtc_proof"] is None
    assert plan["cadence"]["w7018/nvt"]["m0_mdlog"] == "m0/legs/030_formal_w7018_nvt_nt_r1/leg.log.gz"
    assert plan["stock_arms"]["ddao/nvt"]["xtc_group"] == "DT2_SOLUTE" and plan["stock_arms"]["w7018/nvt"]["xtc_group"] == "none"
    assert plan["engine"]["arms"]["ddao/nvt"]["xtc_group"] == "DT2_SOLUTE"
    assert plan["engine"]["arms"]["w7018/nvt"]["xtc_group"] == "none"  # no XTC at the reference: no phantom group
    assert plan["cadence"]["ddao/nvt"]["xtc_proof"]["engine_gro"] == "{GRO}" and "C3" in plan["cadence"]["w7018/nvt"]["note"]
    assert [x["arm"] for x in plan["legs"][:2]] == ["stock", "engine"]
    G = ["--gated", "w7018=m3w,ddao=m3d"]
    spec = json.loads((root / "src" / "aa_m4_arms.json").read_text())
    for i, (edit, why) in enumerate((
            (lambda a: a.__setitem__(a.index("--nstlog") + 1, "1000"), r"differs from the M0 stock md.log on \['nstlog'\]"),
            (lambda a: a.__delitem__(slice(a.index("--nsttcouple"), a.index("--nsttcouple") + 2)), r"\['nsttcouple'\]"),
            (lambda a: a.__delitem__(slice(a.index("--solute-xtc-every"), a.index("--solute-xtc-every") + 2)),
             r"\['xtc_every', 'xtc_group'\]"))):
        bad = json.loads(json.dumps(spec))
        edit(bad["arms"]["ddao/nvt"]["argv"])
        run, root = m4_planner_env(tmp_path / f"b{i}", monkeypatch, spec=bad)
        m4_rarchive(tmp_path / f"b{i}", monkeypatch)
        with pytest.raises(ab.BenchError, match=why):
            ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", *G])
    run, root = m4_planner_env(tmp_path / "c", monkeypatch)  # the ndx group is not the engine's solute
    m4_local_inputs(tmp_path / "c", monkeypatch, ndx_group="1 2 3")
    m0 = json.loads((run / "plan_m0.json").read_text())
    m0["inputs"]["in/ddao/grompp.ndx"] = ab.sha256_file(tmp_path / "c" / "aa_inputs" / "ddao" / "grompp.ndx")
    (run / "plan_m0.json").write_text(json.dumps(m0))
    m4_rarchive(tmp_path / "c", monkeypatch)
    with pytest.raises(ab.BenchError, match="is not the engine's solute"):
        ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", *G])
    run, root = m4_planner_env(tmp_path / "d", monkeypatch)  # an M0 md.log the R: index does not vouch for
    rarch = m4_rarchive(tmp_path / "d", monkeypatch)
    rel = "m0/legs/031_formal_ddao_nvt_nt_r1/leg.log.gz"
    with gzip.open(rarch / rel, "wb") as f:
        f.write(b"   nstlog = 1\n")
    with pytest.raises(ab.BenchError, match="not vouched for by the R: index"):
        ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", *G])
    bad = json.loads(json.dumps(spec))  # C1: the proof is about the gro the engine loads
    a = bad["arms"]["ddao/nvt"]["argv"]
    a[a.index("--gro") + 1] = "/elsewhere/pre_em.gro"
    run, root = m4_planner_env(tmp_path / "f", monkeypatch, spec=bad)
    m4_rarchive(tmp_path / "f", monkeypatch)
    with pytest.raises(ab.BenchError, match=r"needs the engine to load --gro \{GRO\}"):
        ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", *G])
    run, root = m4_planner_env(tmp_path / "g", monkeypatch)  # C3: a 100 in the reference would be rewritten
    rarch = m4_rarchive(tmp_path / "g", monkeypatch)
    rel = "m0/legs/030_formal_w7018_nvt_nt_r1/leg.log.gz"
    log = gzip.decompress((rarch / rel).read_bytes()).replace(b"= 5000", b"= 100")
    with gzip.open(rarch / rel, "wb") as f:
        f.write(log)
    with open(rarch / "SHA256SUMS.txt", "a") as f:
        f.write(f"{ab.sha256_file(rarch / rel)}  {rel}\n")
    with pytest.raises(ab.BenchError, match="bench mode rewrites to 1000"):
        ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", *G])
    run, root = m4_planner_env(tmp_path / "e", monkeypatch)  # a local md.mdp that is not the M0 pin
    m4_rarchive(tmp_path / "e", monkeypatch)
    (tmp_path / "e" / "aa_inputs" / "ddao" / "md.mdp").write_text("compressed-x-grps = System\n")
    with pytest.raises(ab.BenchError, match="in/ddao/md.mdp is not the M0-pinned input"):
        ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", *G])


def test_each_config_times_its_own_gated_binary(tmp_path, monkeypatch):
    """M4 ships m3f's ELF for W7018 and m3d's for DDAO (LYRA 0726 (ii)): every engine leg runs, records and ships the
    binary gated on its own system."""
    root = paired_root(tmp_path)
    plan = json.loads((root / "in" / "plan_m4.json").read_text())
    md2 = FAKE_MD + "# a second gated build\n"
    gz = root / "gated" / "m3d_aa_md_cli.gz"
    with open(gz, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as g:
        g.write(md2.encode())
    plan["gated"]["ddao/nvt"].update(tag="m3d", elf_sha256=hashlib.sha256(md2.encode()).hexdigest(),
                                     gz_sha256=ab.sha256_file(gz), local="gated/m3d_aa_md_cli.gz",
                                     vm_rel="gated/m3d_aa_md_cli.gz")
    (root / "in" / "plan_m4.json").write_text(json.dumps(plan))
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path)
    assert rc == 0 and res["problems"] == [], res["problems"]
    assert res["gated"]["ddao/nvt"]["elf_sha256"] != res["gated"]["w7018/nvt"]["elf_sha256"]
    want = {"w7018/nvt": "m3x_aa_md_cli", "ddao/nvt": "m3d_aa_md_cli"}
    eng = [x for x in res["legs"] if x["arm"] == "engine"]
    assert len(eng) == 6
    for x in eng:
        assert x["argv"][0] == want[x["config"]], (x["config"], x["argv"][0])  # the binary that ran
        assert x["engine_bin"] == f"m4/bin/{want[x['config']]}.gz" and x["engine_bin"] in man
        assert x["engine_elf_sha256"] == x["elf_sha256"] == res["gated"][x["config"]]["elf_sha256"]
        assert man[x["engine_bin"]][1] == res["gated"][x["config"]]["gz_sha256"]


def test_a_stock_leg_records_the_tpr_it_ran_not_the_plan_pin(tmp_path, monkeypatch):
    root = paired_root(tmp_path)
    plan = json.loads((root / "in" / "plan_m4.json").read_text())
    monkeypatch.setenv("FAKE_GMX_TOUCH_TPR", "1")  # every stock run rewrites its TPR after reading it
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path)
    for c in ("w7018/nvt", "ddao/nvt"):
        stock = sorted((x for x in res["legs"] if x["config"] == c and x["arm"] == "stock"), key=lambda x: x["order_index"])
        pin = plan["stock_arms"][c]["tpr_sha256"]
        assert [x["tpr_sha256"] == pin for x in stock] == [True, False, False], c  # rep 1 ran the pinned file
        assert res["paired"][c]["conditions_worker"]["V5"] is False


def test_a_stop_mid_run_skips_the_rest_with_the_stop_reason(tmp_path, monkeypatch):
    root = paired_root(tmp_path, reps=1)
    orig = ab.PairedWorker.stock_leg

    def stock_then_stop(self, leg, d, nsteps):  # a SIGTERM lands while the first stock leg runs
        out = orig(self, leg, d, nsteps)
        self.stop_requested = True
        return out
    monkeypatch.setattr(ab.PairedWorker, "stock_leg", stock_then_stop)
    rc, status, man, res = run_paired_worker(root, monkeypatch, tmp_path)
    legs = sorted(res["legs"], key=lambda x: x["order_index"])
    assert len(legs) == 4 and legs[0]["verdict"] == "OK" and "skip_reason" not in legs[0]
    assert [(x["verdict"], x["skip_reason"], x["why"]) for x in legs[1:]] == [
        ("NOT_RUN_BUDGET", "stop", "stop requested (SIGTERM)")] * 3  # LYRA 0752: the reason travels verbatim


G2_STUB_SCRIPT = r"""#!/usr/bin/env bash
set -u
IN="$1"; START="$2"; OUT="$3"; GRO="$4"
mkdir -p "$OUT/logs"
test -f "$IN/$GRO" || { echo "no gro"; exit 7; }
sha256sum "$AA_MD_BIN" | cut -d' ' -f1 > "$OUT/logs/md_sha.txt"
sha256sum "$AA_G2_START_TRR" | cut -d' ' -f1 > "$OUT/logs/g2_start_sha.txt"
"$AA_MD_BIN" > "$OUT/logs/g2_npt.log"
env | grep -E '^AA_' | sort > "$OUT/logs/env.txt"
echo '{"steps": [{"step": "g2_npt", "rc": 0}]}' > "$OUT/suite_summary.json"
"""
G2_FAKE_ELF = "#!/bin/sh\necho gated engine ran\n"


def g2_suite_root(tmp_path, *, tamper_gz=False, elf_pin=None, tamper_extra=False, env_extra=None):
    root, raw = suite_root(tmp_path, env_extra=env_extra)
    plan = json.loads((root / "in" / "plan_m1.json").read_text())
    (root / "src" / "aa_run_g2_ddao.sh").write_text(G2_STUB_SCRIPT)
    gz = root / "gated" / "m3d_aa_md_cli.gz"
    gz.parent.mkdir()
    with open(gz, "wb") as rawf, gzip.GzipFile(filename="", mode="wb", fileobj=rawf, mtime=0) as g:
        g.write(G2_FAKE_ELF.encode())
    gz_sha = ab.sha256_file(gz)
    if tamper_gz:
        with open(gz, "ab") as f:
            f.write(b"x")
    extra = root / "extra" / "g2d" / "ddao_chtc.trr"
    extra.parent.mkdir(parents=True)
    extra.write_bytes(b"chtc start frame")
    ex_sha = ab.sha256_file(extra)
    if tamper_extra:
        extra.write_bytes(b"other frame")
    plan.update(tag="g2d", files=[{"rel": "src/aa_run_g2_ddao.sh", "sha256": ab.sha256_file(root / "src" / "aa_run_g2_ddao.sh"),
                                   "size": (root / "src" / "aa_run_g2_ddao.sh").stat().st_size}],
                gated={"tag": "m3d", "elf_sha256": elf_pin or hashlib.sha256(G2_FAKE_ELF.encode()).hexdigest(),
                       "gz_sha256": gz_sha, "local": "gated/m3d_aa_md_cli.gz", "vm_rel": "gated/m3d_aa_md_cli.gz"},
                extra_inputs={"AA_G2_START_TRR": {"local": "extra/g2d/ddao_chtc.trr", "vm_rel": "extra/g2d/ddao_chtc.trr",
                                                  "sha256": ex_sha, "size": 16, "source": ".work/x/ddao_chtc.trr"}})
    plan["suite"]["script"] = "src/aa_run_g2_ddao.sh"
    (root / "in" / "plan_g2d.json").write_text(json.dumps(plan))
    return root


def run_g2_worker(root, monkeypatch):
    monkeypatch.setattr(ab, "effective_cpus", lambda: 8.0)
    monkeypatch.setattr(ab.Worker, "verify_stock", lambda self: {"ok": True, "stubbed": True})
    deadline = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3600))
    rc = ab.main(["worker", "--root", str(root), "--plan-name", "plan_g2d.json", "--deadline-utc", deadline, "--vcpu", "4"])
    man = {}
    for line in (root / "outbox" / "MANIFEST.tsv").read_text().splitlines():
        rel, size, sha = line.split("\t")
        man[rel] = (int(size), sha)
    return rc, man, json.loads((root / "outbox" / "results" / "g2d_results.json").read_text())


def test_g2_suite_worker_runs_the_shipped_gated_elf_with_its_pinned_extra_input(tmp_path, monkeypatch):
    root = g2_suite_root(tmp_path)
    rc, man, res = run_g2_worker(root, monkeypatch)
    assert rc == 0 and res["state"] == "done" and res["suite"]["rc"] == 0, res.get("problems")
    elf = hashlib.sha256(G2_FAKE_ELF.encode()).hexdigest()
    plan = json.loads((root / "in" / "plan_g2d.json").read_text())
    assert res["gated"] == {"tag": "m3d", "elf_sha256": elf, "gz_sha256": plan["gated"]["gz_sha256"], "match": True}
    assert res["extra_inputs"] == {"AA_G2_START_TRR": plan["extra_inputs"]["AA_G2_START_TRR"]["sha256"]}
    ob = root / "outbox" / "g2d"
    assert (ob / "logs" / "md_sha.txt").read_text().strip() == elf  # the script ran exactly the gated ELF
    assert (ob / "logs" / "g2_start_sha.txt").read_text().strip() == plan["extra_inputs"]["AA_G2_START_TRR"]["sha256"]
    assert (ob / "logs" / "g2_npt.log").read_text() == "gated engine ran\n"
    env = dict(x.split("=", 1) for x in (ob / "logs" / "env.txt").read_text().splitlines())
    assert env["AA_MD_BIN"] == str(root / "work" / "bin" / "m3d_aa_md_cli")
    assert env["AA_G2_START_TRR"] == str((root / "extra" / "g2d" / "ddao_chtc.trr").resolve())
    assert man["g2d/bin/aa_md_cli.gz"][1] == plan["gated"]["gz_sha256"]  # LYRA 0815: bin/aa_md_cli.gz, as for G1
    assert res["collected"]["binaries"] == {}  # nothing was built


def test_g2_suite_worker_refuses_a_wrong_gz_elf_or_extra_input_before_the_script(tmp_path, monkeypatch):
    for i, (kw, why) in enumerate(((dict(tamper_gz=True), "is not the pinned one"),
                                   (dict(elf_pin="0" * 64), "unpacks to"),
                                   (dict(tamper_extra=True), "staged files differ from the plan"),
                                   (dict(env_extra={"AA_MD_BIN": "/tmp/other"}), "suite env AA_MD_BIN refused"))):
        root = g2_suite_root(tmp_path / str(i), **kw)
        rc, man, res = run_g2_worker(root, monkeypatch)
        assert rc != 0 and any(why in x for x in res["problems"]), (why, res["problems"])
        assert not (root / "work" / "suite_out" / "logs" / "md_sha.txt").exists()  # the script never ran


def test_plan_suite_g2_ships_the_r_archive_elf_builds_nothing_and_pins_extra_inputs(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "m0" / "results").mkdir(parents=True)
    m0 = {"inputs": {"in/ddao/pre_em.gro": "b" * 64, "in/ddao/md.mdp": "c" * 64},
          "systems": {"ddao": {"gro": "pre_em.gro"}},
          "stock": {"dir": "gmx-2026.4", "so": "11", "gmx_sha256": "d" * 64, "lib_sha256": "e" * 64},
          "version_require": ["CUDA"]}
    (run / "plan_m0.json").write_text(json.dumps(m0))
    (run / "m0" / "MANIFEST.tsv").write_text(f"tpr/ddao/nvt.tpr\t510000\t{'6' * 64}\n")
    res = {"systems": {"ddao": {"equil": {"dir": "/root/aa/work/ddao/legs/001_equil_ddao_npt_g0"},
                                "tprs": {"nvt": {"sha256": "6" * 64, "natoms": "21089"}}}}}
    (run / "m0" / "results" / "m0_results.json").write_text(json.dumps(res))
    monkeypatch.setattr(ab, "LOCAL_RUN", run)
    monkeypatch.setattr(ab, "PLAN_PATH", run / "plan_m0.json")
    m4_rarchive(tmp_path, monkeypatch)  # gated m3w / m3d in a fake R: archive (index-checked)
    wt = tmp_path / "wt"  # the worktree: NOVA's g2 script and LYRA's start frame
    (wt / "src").mkdir(parents=True)
    (wt / "src" / "aa_run_g2_ddao.sh").write_text(G2_STUB_SCRIPT)
    (wt / "src" / "aa_run_m1_suite.sh").write_text(STUB_SUITE)
    (wt / "src" / "aa_types.cuh").write_text("// a real source file: --gated must still refuse it (nothing is built)\n")
    trr = wt / ".work" / "lyra" / "runs" / "g2start" / "ddao_chtc.trr"
    trr.parent.mkdir(parents=True)
    trr.write_bytes(b"chtc start frame")
    tsha = ab.sha256_file(trr)
    monkeypatch.setattr(ab, "ROOT", wt)
    X = f"AA_G2_START_TRR=.work/lyra/runs/g2start/ddao_chtc.trr@{tsha}"
    base = ["plan-suite", "--tag", "g2d", "--start-cpt", "ddao", "--script", "src/aa_run_g2_ddao.sh", "--gated", "m3d"]
    assert ab.main([*base, "--extra-input", X, "--env", "AA_G2_NPT_TRR_EVERY=200000"]) == 0
    plan = json.loads((run / "plan_g2d.json").read_text())
    g = plan["gated"]
    assert g["tag"] == "m3d" and g["vm_rel"] == g["local"] == "gated/m3d_aa_md_cli.gz"
    assert ab.sha256_file(run / g["local"]) == g["gz_sha256"]
    with gzip.open(run / g["local"], "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == g["elf_sha256"]
    assert [f["rel"] for f in plan["files"]] == ["src/aa_run_g2_ddao.sh"]  # no sources: nothing can be built
    e = plan["extra_inputs"]["AA_G2_START_TRR"]
    assert e == {"local": "extra/g2d/ddao_chtc.trr", "vm_rel": "extra/g2d/ddao_chtc.trr", "sha256": tsha, "size": 16,
                 "source": ".work/lyra/runs/g2start/ddao_chtc.trr"}
    assert (run / "extra" / "g2d" / "ddao_chtc.trr").read_bytes() == b"chtc start frame"
    assert plan["suite"]["env"] == {"AA_NVCC_ARCH": "sm_89", "AA_G2_NPT_TRR_EVERY": "200000"}
    assert plan["start"]["kind"] == "cpt" and plan["start"]["system"] == "ddao"
    for bad, why in (
            (["plan-suite", "--tag", "g2d", "--start-cpt", "ddao", "--script", "src/aa_run_g2_ddao.sh"], "--gated"),
            (["plan-suite", "--tag", "m3x", "--start-cpt", "ddao", "--gated", "m3d"], "--gated"),
            ([*base[:6], "src/aa_run_m1_suite.sh", *base[7:]], "takes a src/aa_run_g"),
            ([*base, "--extra", "src/aa_run_m1_suite.sh"], "not a source file"),
            ([*base, "--extra", "src/aa_types.cuh"], "no --extra sources"),  # a valid source: refused only for --gated
            ([*base[:-1], "m3q"], "no gated binary"),
            ([*base[:-1], "m3d/.."], "not an R: run tag"),
            ([*base, "--env", "AA_MD_BIN=x"], "set by the worker"),
            ([*base, "--extra-input", "AA_G2_START_TRR"], "refused"),
            ([*base, "--extra-input", "AA_G2_START_TRR=.work/lyra/runs/g2start/ddao_chtc.trr"], "refused"),
            ([*base, "--extra-input", f"AA_MD_BIN=.work/lyra/runs/g2start/ddao_chtc.trr@{tsha}"], "refused"),
            ([*base, "--extra-input", f"PATH=.work/lyra/runs/g2start/ddao_chtc.trr@{tsha}"], "refused"),
            ([*base, "--extra-input", f"AA_G2_START_TRR=.work/lyra/runs/g2start/ddao_chtc.trr@{'0' * 64}"],
             r"ddao_chtc\.trr is not the pinned bytes \(0{16}\)"),
            ([*base, "--extra-input", f"AA_G2_START_TRR=/etc/hostname@{tsha}"], "not a file in the worktree"),
            ([*base, "--extra-input", f"AA_G2_START_TRR=../../etc/hostname@{tsha}"], "not a file in the worktree"),
            ([*base, "--extra-input", X, "--extra-input", X.replace("AA_G2_START_TRR", "AA_OTHER")], "given twice"),
            ([*base, "--extra-input", X, "--extra-input", X], "refused")):
        with pytest.raises(ab.BenchError, match=why):
            ab.main(bad)
    copy = run / "extra" / "g2d" / "ddao_chtc.trr"  # a wrong pin is refused before anything reaches the run dir
    copy.unlink()
    with pytest.raises(ab.BenchError, match=r"is not the pinned bytes \(0{16}\)"):
        ab.main([*base, "--extra-input", f"AA_G2_START_TRR=.work/lyra/runs/g2start/ddao_chtc.trr@{'0' * 64}"])
    assert not copy.exists()


# ------------------------------------------------------------------------------------------------ AA-M5-3 R1-R3
M0_PROBE_FLAGS = ["-ntmpi", "1", "-pin", "on", "-nb", "gpu", "-pme", "gpu", "-pmefft", "gpu", "-update", "gpu",
                  "-bonded", "gpu", "-noconfout"]
R1_RATES = {"6": 0.80, "8": 0.90, "12": 0.95, "16": 1.0}


def m0_probe_argv(c, tpr="/root/aa/work/ddao/npt_eq.tpr"):
    """The live M0 layout-probe argv (m0_results.json legs 001-004)."""
    return ["gmx", "mdrun", "-s", tpr, "-deffnm", "leg", "-nsteps", "123000", "-ntomp", str(c), *M0_PROBE_FLAGS,
            "-resetstep", "82000"]


def m0_warmup_argv():
    w = m0_probe_argv(16)
    w[w.index("-nsteps") + 1] = "100000"
    return w


def add_m0_probes(run, *, edit=None, sha="4" * 64, cands=(6, 8, 12, 16)):
    """M0's layout probe: plan_m0 candidates/tie, results layout + one probe leg per candidate, manifest npt_eq."""
    m0 = json.loads((run / "plan_m0.json").read_text())
    m0.update(ntomp_candidates=list(cands), startup_s=7.0,
              probe={"arm": "g0", "ens": "npt", "system": "ddao", "tie_frac": 0.02})
    (run / "plan_m0.json").write_text(json.dumps(m0))
    res_p = run / "m0" / "results" / "m0_results.json"
    res = json.loads(res_p.read_text())
    res["legs"] = [{"id": f"00{i + 1}_probe_ddao_npt_g0_nt{c}", "kind": "probe", "arm": "g0", "system": "ddao",
                    "ens": "npt", "ntomp": c, "env": {}, "tpr_sha256": sha, "argv": m0_probe_argv(c), "verdict": "OK"}
                   for i, c in enumerate(cands)] + res["legs"]
    res["layout"] = {"candidates": list(cands), "chosen_ntomp": max(cands), "rule": "fastest; within 2% of it the "
                     "fewest threads", "ns_day": {str(c): 800.0 + 10 * c for c in cands}}
    if edit:
        edit(res)
    res_p.write_text(json.dumps(res))
    with open(run / "m0" / "MANIFEST.tsv", "a") as f:
        f.write(f"tpr/ddao/npt_eq.tpr\t541644\t{sha}\n")


def test_mdlog_census_gives_r1_its_logical_cpu_count():
    live = ("Running on 1 node with total 28 cores, 56 processing units, 1 compatible GPU\n"
            "    CPU limit set by OS: 53.76   Recommended max number of threads: 54\n")
    c = ab.mdlog_census(live)  # the live M0 g2 lines: L = 54, not 56 (LYRA 1127)
    assert c["L"] == 54 and c["running_on"]["processing_units"] == 56 and c["cpu_limit"]["cpu_limit_os"] == "53.76"
    assert ab.mdlog_census(live.splitlines()[0] + "\n")["L"] == 56  # no OS limit printed: the processing units
    assert ab.mdlog_census(live + live)["L"] == 54  # the same lines twice are one census
    bad = ab.mdlog_census(live + live.replace("56 processing", "48 processing"))
    assert bad["L"] is None and bad["problems"] == ["running_on conflict"]
    assert ab.mdlog_census("")["L"] is None and ab.mdlog_census("")["problems"] == ["running_on missing"]


def test_plan_paired_host_reprobe_copies_m0s_probe_and_places_r1_and_r3(tmp_path, monkeypatch):
    run, root = m4_planner_env(tmp_path, monkeypatch)
    m4_rarchive(tmp_path, monkeypatch)
    add_m0_probes(run)
    (root / "src" / "aa_m5_arms.json").write_text((root / "src" / "aa_m4_arms.json").read_text())
    G = ["--engine-spec", "src/aa_m5_arms.json", "--gated", "w7018=m3w,ddao=m3d"]
    assert ab.main(["plan-paired", "--tag", "m5", *G, "--host-reprobe"]) == 0
    plan = json.loads((run / "plan_m5.json").read_text())
    h = plan["host_reprobe"]
    r1, warm = h["r1"], h["warmup"]
    assert r1["tpr"] == "../work/ddao/npt_eq.tpr" and r1["tpr_m0_rel"] == "tpr/ddao/npt_eq.tpr"
    assert r1["tpr_sha256"] == "4" * 64 and r1["env"] == {} and r1["flags"] == M0_PROBE_FLAGS
    assert r1["m0_argv"] == {str(c): m0_probe_argv(c) for c in (6, 8, 12, 16)}  # verbatim: only -s is free
    assert (r1["nsteps"], r1["resetstep"], r1["candidates"], r1["tie_frac"]) == (123000, 82000, [6, 8, 12, 16], 0.02)
    assert warm["argv"] == m0_warmup_argv() and warm["ntomp"] == 16 and warm["must_be_ok"] and not warm["in_choice"]
    assert warm["m0_probe_leg"] == "004_probe_ddao_npt_g0_nt16" and r1["est_s_m0"]["warmup"] > 7.0
    assert h["r3"] == {"per_config": 1, "position": "after_rep1", "env_unset": ["GMX_CUDA_GRAPH"]}
    legs = plan["legs"]
    assert [(x["arm"], x.get("ntomp")) for x in legs[:5]] == [("r1_warmup", 16), ("r1_probe", 6), ("r1_probe", 8),
                                                              ("r1_probe", 12), ("r1_probe", 16)]
    assert all(x["config"] == "ddao/npt" and x["rep"] == 0 for x in legs[:5])
    for c in ("w7018/nvt", "ddao/nvt"):  # LYRA 1127: S E [R3] E S S E, strictly inside each block
        block = [x for x in legs if x["config"] == c]
        assert [x["arm"] for x in block] == ["stock", "engine", "r3_sentinel", "engine", "stock", "stock", "engine"]
        assert [x["rep"] for x in block] == [1, 1, 0, 2, 2, 3, 3]
    assert [x["order_index"] for x in legs] == list(range(1, 20)) and len({x["id"] for x in legs}) == 19
    for bad, why in ((["--order", "interleaved"], "needs --order blocked"), (["--reps", "1"], "strictly inside"),
                     (["--stock-target-window-s", "40"], "stays fixed")):
        with pytest.raises(ab.BenchError, match=why):
            ab.main(["plan-paired", "--tag", "m5", *G, "--host-reprobe", *bad])
    with pytest.raises(ab.BenchError, match="m5 tags only"):
        ab.main(["plan-paired", "--engine-spec", "src/aa_m4_arms.json", "--gated", "w7018=m3w,ddao=m3d", "--host-reprobe"])


@pytest.mark.parametrize("edit,why", [
    (lambda r: r["legs"][1]["argv"].__setitem__(7, "124000"), "differs from .* beyond -ntomp"),
    (lambda r: r["legs"][2].__setitem__("env", {"GMX_CUDA_GRAPH": "1"}), "GMX_CUDA_GRAPH unset"),
    (lambda r: r["legs"][3].__setitem__("tpr_sha256", "5" * 64), "differs from .* beyond -ntomp"),
    (lambda r: [x["argv"].insert(-2, "-notunepme") for x in r["legs"][:4]], "replays tuned probes only"),
    (lambda r: r["layout"].__setitem__("candidates", [6, 8, 12]), "not its layout candidates"),
])
def test_plan_paired_host_reprobe_refuses_an_m0_probe_it_cannot_replay(tmp_path, monkeypatch, edit, why):
    run, root = m4_planner_env(tmp_path, monkeypatch)
    m4_rarchive(tmp_path, monkeypatch)
    add_m0_probes(run, edit=edit)
    (root / "src" / "aa_m5_arms.json").write_text((root / "src" / "aa_m4_arms.json").read_text())
    with pytest.raises(ab.BenchError, match=why):
        ab.main(["plan-paired", "--tag", "m5", "--engine-spec", "src/aa_m5_arms.json", "--gated", "w7018=m3w,ddao=m3d",
                 "--host-reprobe"])


def test_plan_paired_host_reprobe_needs_m0s_npt_eq_tpr_and_an_nt16_probe(tmp_path, monkeypatch):
    run, root = m4_planner_env(tmp_path, monkeypatch)
    m4_rarchive(tmp_path, monkeypatch)
    (root / "src" / "aa_m5_arms.json").write_text((root / "src" / "aa_m4_arms.json").read_text())
    G = ["plan-paired", "--tag", "m5", "--engine-spec", "src/aa_m5_arms.json", "--gated", "w7018=m3w,ddao=m3d",
         "--host-reprobe"]
    with pytest.raises(ab.BenchError, match="no layout-probe legs"):
        ab.main(G)
    add_m0_probes(run, cands=(6, 8, 12))
    with pytest.raises(ab.BenchError, match="no nt16 probe leg"):
        ab.main(G)
    run2, root2 = m4_planner_env(tmp_path / "b", monkeypatch)
    m4_rarchive(tmp_path / "b", monkeypatch)
    (root2 / "src" / "aa_m5_arms.json").write_text((root2 / "src" / "aa_m4_arms.json").read_text())
    add_m0_probes(run2)
    man = run2 / "m0" / "MANIFEST.tsv"
    man.write_text(man.read_text().replace("tpr/ddao/npt_eq.tpr\t541644\t" + "4" * 64, "tpr/ddao/npt_eq.tpr\t541644\t" + "6" * 64))
    with pytest.raises(ab.BenchError, match="is not the TPR M0's probe ran"):
        ab.main(G)


def r1_paired_root(tmp_path):
    """paired_root as an M5-3 plan with R1-R3 (VERA 1122 + LYRA 1127): warm-up, R1 x4, S E [R3] E S S E blocks."""
    root = paired_root(tmp_path)
    vm = root.parent
    plan = json.loads((root / "in" / "plan_m4.json").read_text())
    tpr = vm / "work" / "ddao" / "npt_eq.tpr"
    tpr.write_text(json.dumps({"mdp": {"nsteps": "5000000", "dt": "0.002", **CADENCE_MDP, "nstxout-compressed": "0"},
                               "natoms": 3, "cpt": None, "gro": str(vm / "in" / "ddao" / "pre_em.gro")}))
    plan["tag"] = "m5"
    plan["host_reprobe"] = {
        "rules": "LYRA 0930 R1-R3", "schema": "VERA 1122 + LYRA 1127",
        "r1": {"system": "ddao", "ens": "npt", "tpr": "../work/ddao/npt_eq.tpr", "tpr_m0_rel": "tpr/ddao/npt_eq.tpr",
               "tpr_sha256": ab.sha256_file(tpr), "m0_argv": {str(c): m0_probe_argv(c) for c in (6, 8, 12, 16)},
               "flags": M0_PROBE_FLAGS, "env": {}, "nsteps": 123000, "resetstep": 82000, "candidates": [6, 8, 12, 16],
               "tie_frac": 0.02, "rule": "fastest; within 2% of it the fewest threads",
               "est_s_m0": {"6": 2.0, "8": 2.0, "12": 2.0, "16": 2.0, "warmup": 2.0}},
        "warmup": {"arm": "r1_warmup", "ntomp": 16, "nsteps": 100000, "resetstep": 82000, "argv": m0_warmup_argv(),
                   "env": {}, "must_be_ok": True, "in_choice": False},
        "r3": {"per_config": 1, "position": "after_rep1", "env_unset": ["GMX_CUDA_GRAPH"]}}
    legs = [{"config": "ddao/npt", "arm": "r1_warmup", "rep": 0, "ntomp": 16}]
    legs += [{"config": "ddao/npt", "arm": "r1_probe", "rep": 0, "ntomp": c} for c in (6, 8, 12, 16)]
    for c in ("w7018/nvt", "ddao/nvt"):
        for r in (1, 2, 3):
            legs += [{"config": c, "arm": arm, "rep": r} for arm in (("stock", "engine") if r % 2 else ("engine", "stock"))]
            if r == 1:
                legs.append({"config": c, "arm": "r3_sentinel", "rep": 0})
    for k, x in enumerate(legs, 1):
        x.update(order_index=k, id=f"{k:03d}_{x['config'].replace('/', '_')}_{x['arm']}_" +
                 (f"nt{x['ntomp']}" if "ntomp" in x else f"r{x['rep']}"))
    plan["legs"] = legs
    (root / "in" / "plan_m4.json").unlink()
    (root / "in" / "plan_m5.json").write_text(json.dumps(plan))
    return root


def run_r1_worker(root, monkeypatch, tmp_path, *, census, fail=None):
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "gmx_calls.jsonl"))
    monkeypatch.setenv("FAKE_MD_LOG", str(tmp_path / "md_calls.jsonl"))
    monkeypatch.setenv("FAKE_RATE_BY_NTOMP", json.dumps(R1_RATES))
    monkeypatch.setenv("FAKE_CENSUS", census)
    if fail:
        monkeypatch.setenv("FAKE_FAIL", fail)
    monkeypatch.setattr(ab, "effective_cpus", lambda: 16.0)
    monkeypatch.setattr(ab.Worker, "verify_stock", lambda self: {"ok": True, "stubbed": True})
    deadline = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 3600))
    rc = ab.main(["worker", "--root", str(root), "--plan-name", "plan_m5.json", "--deadline-utc", deadline, "--vcpu", "16"])
    res = json.loads((root / "outbox" / "results" / "m5_results.json").read_text())
    calls = [json.loads(x) for x in (tmp_path / "gmx_calls.jsonl").read_text().splitlines()]
    return rc, res, calls


def free_s(argv):
    """argv with the -s value masked (LYRA 1127: the only free value of an R1 leg)."""
    return [("<s>" if i and argv[i - 1] == "-s" else t) for i, t in enumerate(argv)]


def test_r1_warmup_and_probes_replay_m0_then_r2_and_r3_run_at_the_choice(tmp_path, monkeypatch):
    root = r1_paired_root(tmp_path)
    rc, res, calls = run_r1_worker(root, monkeypatch, tmp_path, census="16")
    legs = {x["id"]: x for x in res["legs"]}
    assert rc == 0 and res["state"] == "done", res["problems"]
    w = next(x for x in res["legs"] if x["arm"] == "r1_warmup")
    probes = [x for x in res["legs"] if x["arm"] == "r1_probe"]
    assert w["verdict"] == "OK" and free_s(w["argv"]) == free_s(m0_warmup_argv()) and w["env"] == {}
    assert w["census"]["L"] == 16 and w["ntomp"] == 16 and w["rep"] == 0
    for x in probes:  # M0's probe argv verbatim but for -s; GRAPH unset; the contract fields LYRA 1127 lists
        assert x["verdict"] == "OK" and free_s(x["argv"]) == free_s(m0_probe_argv(x["ntomp"])) and x["env"] == {}
        assert all(k in x for k in ("t0_utc", "t1_utc", "dir", "argv", "env", "tpr_sha256", "ntomp", "nvml_before",
                                    "nvml_after")) and x["rep"] == 0
        assert (root / "outbox" / x["dir"] / "leg.log.gz").is_file()
    assert [c["graph"] for c in calls if c["argv"][0] == "mdrun" and "123000" in c["argv"]] == [None] * 4
    r1 = res["r1"]
    assert r1["ok"] and r1["why"] == [] and r1["chosen_ntomp"] == 16 and r1["chosen_ntomp_recomputed"] == 16
    assert (r1["logical_cpus"], r1["logical_cpus_source"], r1["candidates_run"]) == (16, "warmup_mdlog_census",
                                                                                     [6, 8, 12, 16])
    assert (r1["ntomp_used"], r1["ntomp_source"], r1["ntomp_m0"]) == (16, "r1", 16)
    first = next(x for x in res["legs"] if x["arm"] not in ("r1_warmup", "r1_probe"))
    assert r1["first_paired_leg_utc"] == first["t0_utc"] and r1["recorded_utc"] <= first["t0_utc"]
    assert max(x["t1_utc"] for x in probes + [w]) <= first["t0_utc"]
    disk = json.loads((root / "outbox" / "m5" / "r1.json").read_text())
    assert disk == dict(r1, first_paired_leg_utc=None)  # LYRA 1127: equal but for first_paired_leg_utc
    for c in ("w7018/nvt", "ddao/nvt"):
        st = [x for x in res["legs"] if x["config"] == c and x["arm"] == "stock"]
        r3 = [x for x in res["legs"] if x["config"] == c and x["arm"] == "r3_sentinel"]
        assert len(st) == 3 and len(r3) == 1 and all(x["verdict"] == "OK" for x in st + r3)
        assert all(x["argv"] == st[0]["argv"] for x in st + r3)  # LYRA 1127 R3: argv equal to every stock leg's
        assert st[0]["argv"][st[0]["argv"].index("-ntomp") + 1] == "16"
        assert all((x["ntomp"], x["ntomp_m0"], x["ntomp_source"]) == (16, 16, "r1") for x in st + r3)
        assert all(x["env"] == {"GMX_CUDA_GRAPH": "1"} for x in st) and r3[0]["env"] == {}
        assert r3[0]["cadence"] == st[0]["cadence"] and r3[0]["rep"] == 0
        p = res["paired"][c]
        assert p["n_pairs"] == 3 and p["conditions_worker"]["V1"] and p["headline"]["r1"]["ntomp_source"] == "r1"
        assert p["headline"]["r3_sentinel"]["legs"] == [r3[0]["id"]]
        assert p["headline"]["r3_sentinel"]["beats_comparator_median"] is False  # 0.97 tuned-off vs 1.03 GRAPH
    sent = [c for c in calls if c["argv"][0] == "mdrun" and "30000" in c["argv"]]
    assert sorted(c["graph"] for c in sent if c["graph"]) == ["1"] * 6 and [c["graph"] for c in sent].count(None) == 2
    assert "ddao/npt" not in res["paired"] and not any("ddao/npt" in x for x in res["problems"])
    assert len(legs) == 19


def test_r1_os_cpu_limit_marks_candidates_above_l_not_run_and_r2_follows(tmp_path, monkeypatch):
    root = r1_paired_root(tmp_path)
    rc, res, calls = run_r1_worker(root, monkeypatch, tmp_path, census="16:11.52:12")
    assert rc == 0 and res["state"] == "done", res["problems"]
    w = next(x for x in res["legs"] if x["arm"] == "r1_warmup")
    assert w["verdict"] == "OK" and w["ntomp"] == 16  # the warm-up is M0's nt16 argv whatever L is (LYRA 1127)
    pr = {x["ntomp"]: x for x in res["legs"] if x["arm"] == "r1_probe"}
    assert [pr[c]["verdict"] for c in (6, 8, 12)] == ["OK"] * 3 and pr[16]["verdict"] == "NOT_RUN"
    assert pr[16]["why"] == "-ntomp 16 > L = 12 (warmup_mdlog_census)" and "t0" not in pr[16]
    r1 = res["r1"]
    assert r1["ok"] and (r1["logical_cpus"], r1["candidates_run"], r1["chosen_ntomp"]) == (12, [6, 8, 12], 12)
    st = [x for x in res["legs"] if x["arm"] in ("stock", "r3_sentinel")]
    assert all(x["argv"][x["argv"].index("-ntomp") + 1] == "12" and x["ntomp"] == 12 and x["ntomp_m0"] == 16
               for x in st)
    assert [c["argv"][c["argv"].index("-ntomp") + 1] for c in calls if c["argv"][0] == "mdrun" and "123000" in
            c["argv"]] == ["6", "8", "12"]


def test_r1_fails_closed_without_an_ok_warmup_and_the_comparator_keeps_m0s_ntomp(tmp_path, monkeypatch):
    root = r1_paired_root(tmp_path)
    rc, res, calls = run_r1_worker(root, monkeypatch, tmp_path, census="16", fail="g0_100000_3")
    w = next(x for x in res["legs"] if x["arm"] == "r1_warmup")
    assert w["verdict"] == "FAILED" and w["census"]["L"] is None
    r1 = res["r1"]
    assert not r1["ok"] and r1["chosen_ntomp"] is None and r1["logical_cpus_source"] == "vcpu"
    assert "the warm-up is not OK" in r1["why"] and "no md.log census for L" in r1["why"]
    assert (r1["ntomp_used"], r1["ntomp_source"]) == (16, "m0")
    st = [x for x in res["legs"] if x["arm"] in ("stock", "r3_sentinel")]
    assert st and all(x["ntomp_source"] == "m0" and x["argv"][x["argv"].index("-ntomp") + 1] == "16" for x in st)
    assert any("r1_warmup" in x and "FAILED" in x for x in res["problems"])


def test_r1r3_outbox_is_scored_by_lyra_v12_with_r1_and_r2_passing(tmp_path, monkeypatch):
    """LYRA 1159 sec 4 / NEON 659749d: v1.2 on the harness's own M5-3 outbox. OS limit 12: nt16 NOT_RUN, c* = 12."""
    root = r1_paired_root(tmp_path)
    gmx = root.parent / "stock" / "bin" / "gmx"  # each stock mdrun lasts 0.4 s, so every R1 window holds samples
    real = gmx.with_name("gmx_real")
    gmx.rename(real)
    gmx.write_text(f"#!/bin/sh\nif [ \"$1\" = mdrun ]; then sleep 0.4; fi\nexec {real} \"$@\"\n")
    gmx.chmod(0o755)
    rc, res, calls = run_r1_worker(root, monkeypatch, tmp_path, census="16:11.52:12")
    assert rc == 0 and res["state"] == "done", res["problems"]
    assert [(x["arm"], x["ntomp"]) for x in res["legs"] if x["verdict"] == "NOT_RUN"] == [("r1_probe", 16)]
    rec, st = lyra_score(tmp_path, root, res, "m5_results.json")
    r1 = rec["r1"]
    assert (r1["status"], r1["logical_cpus"], r1["candidates_expected"], r1["chosen_ntomp"]) == \
        ("PASS", 12, [6, 8, 12], 12), r1
    for c in CADENCE:
        cond = rec["configs"][c]["conditions"]
        # V7 fails on the fixture, so R1-R3 decide (the new-host path). V5 is literal -ntomp 16: c* = 12 fails it by design
        # (reported only once V7 fails). R3's only miss is the 22-sample telemetry floor that a 0.4 s leg cannot hold;
        # V6 PASS covers the r3_sentinel cadence (LYRA 1159 sec 4 item 1)
        assert st[c] == {"V1": "PASS", "V2": "PASS", "V3": "PASS", "V4": "FAIL", "V5": "FAIL", "V6": "PASS",
                         "V7": "FAIL", "R1": "PASS", "R2": "PASS", "R3": "FAIL"}, cond
        assert cond["R3"]["problems"] and all("telemetry coverage fails the V4 rule" in x
                                              for x in cond["R3"]["problems"]), cond["R3"]
