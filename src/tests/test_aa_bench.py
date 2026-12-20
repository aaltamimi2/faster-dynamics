"""Offline tests for src/aa_bench.py (VERA AA-M0 harness): parsers on real GROMACS text, input builders, and the
VM worker end to end against a fake gmx / nsys (no GPU, no network). Run: python3 -m pytest -q src/tests/test_aa_bench.py
"""
import gzip
import hashlib
import json
import os
import shutil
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
    L = ["GROMACS version:     2026.4-dev-20261002-6c69f72-unknown"]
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
    L += ["", "               Core t (s)   Wall t (s)        (%)", "       Time:      300.000       30.000     1000.0",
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
        Path(d + ".xtc").write_text("xtc every %s of %s\n" % (m["nstxout-compressed"], m.get("compressed-x-grps", "System")))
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
