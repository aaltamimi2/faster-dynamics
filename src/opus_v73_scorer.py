#!/usr/bin/env python3
"""OPUS V73 automated G-0..G-4 scorer (independent of the engine; uses the sealed FP64 oracle read-only).

Gates: notes/opus_v73_validation_spec.md (sealed on main at 5d0bcd6) with its pre-data addendum section 8 (NEON 1845 and
1916 rulings, ASTRA 1921 G-1 radii; v1.1 sealed at 4b208a8), plus scorer conventions C1..C22 below. v1.2 (c8bed21)
changed G-0 only in the C15 same-start guard (exact lattice images) and G-3 (C18 = the NEON-ratified P1, C19 = the
section 8.4 census and fail-closed rows). v1.3 changes G-3 only (C20 = the NEON-ratified section 8.8: calibrated SE for
slow observables, G-3.6 thermo blocks and P1-T, G-3.6 same-x lattice identity); every G-0, G-1, G-2 and G-4 function
is byte-identical to v1.2. v1.4 changes only the G-3 section 5.1 start entry point (C21 = the NEON-ratified section 8.9):
score_start is section 5.1 v2, the v1.3 score_start is kept verbatim as score_start_v1 beside the unchanged
stationarity(); every other function is byte-identical to v1.3. v1.5 changes only G-2.3 and the G-3.6 -pforce 0 parity
(C22 = the NEON-ratified section 8.10): G-2.3 v2 (one Fisher decision per scope with a no-R1 power requirement; the v1
per-branch horizon test is reported, not gated) and the exact FMA observer contract (bit-exact |F|, exact block, objdump
fingerprint of the printing library); every other function is byte-identical to v1.4.
Locked inputs, sha256:
  src/opus_v73_oracle.py           2032080a853bce9a922b6634c6ba00e0e21d1bf5c861f0e58f8777e57738eb69 (v1.1, sealed)
  src/opus_vals6_drift_decomp.py   333f1a67cbf266e324925c74c65d1ad55079490ce0b01483229bd48c772fdf32 (S3-6, G-3.2)
Exit codes: 0 gate PASS (every item passes and coverage is complete), 1 gate FAIL, 2 input or contract error.
  opus_v73_scorer.py {g0|g1|g2|g3|g4} --manifest M.json --out RECEIPT_DIR [--cache DIR]
  opus_v73_scorer.py selftest --g0 <sealed stock g0 root> --no-dd <no-dd root> --fixtures <fixtures root> [--n11 <root>]
      [--sc13-ref <dir>] [--scope2-root <dir>] [--pforce-ref <observer dir>] [--pforce-lib <library> ...]

ENGINE OUTPUT CONTRACT (ASTRA 1825/1839 layout, NEON 1845 telemetry and 1916 sidecar rulings)
---------------------------------------------------------------------------------------------
Run directory: mdrun.out (combined stdout/stderr), md.log, traj.trr (unrounded x/v/f), ener.edr, proof.json
  ({"energies": {EDR name: value}} as for the no-dd probes), exit_code (process exit status as text).
mdrun.out lines (fixed whitespace KEY=VALUE; *_hex fields are C99 %a of the float32 value used):
  GMX5X_CHARGE step M nTypes tier(none|rf|direct|spme) alpha rcElec k_half grid replans epsfac epsfac_hex k_rf
       k_rf_hex c_rf c_rf_hex beta beta_hex n_excl beyond beyond_total first cutoff_jump_state cutoff_jump_integral
       therm_integral baros_integral    (every nstcalcenergy step, step 0 and the last step included; the unmodified
                                        EDR frames are a subset)
  GMX5X_THERMO step conserved etot epot ekin T P Pxx Pyy Pzz Vxx Vyy Vzz Lx Ly Lz V
       (nstcalcenergy sidecar, NEON 1916 ruling 3: the native values behind the EDR terms Conserved En., Total Energy,
       Potential, Kinetic En., Temperature, Pressure, Pres-XX/YY/ZZ, Vir-XX/YY/ZZ, Box-X/Y/Z, Volume; printed to exact
       round-trip precision; at EDR steps they must equal the EDR within 1e-6 relative + 1e-5 absolute)
  GMX5X_MULT step N M Ci nTypes mode format rcElec ljEps realEps lj=I,E,T,A,m,x,d real=I,E,T,A,m,x,d
       correction=I,E,T,A,m,x,d outer=n,sum,sum2,max,cap inner=n,sum,sum2,max,cap wrongType excludedLJ injected clean
       (every NS step of G-1 runs; directed hits; I = FP64 inside r < rc - eps, E = |r - rc| <= eps, T = edge hits
       taken, A = accepted hits, m/x/d = missing/extra/duplicate)
  GMX5X_CAP step inner=n,sum,sum2,max,cap              (non-NS prune steps of G-1 runs)
  GMX5X_PLANT kind=omission|duplicate|exclusion_flip i j  (N8/N9/N10 debug-flag runs; global 0-based atom indices in
       TPR order; compact charged indices may be added as ci, cj)
  GMX5X_FAILURE step flags=0x..                        (any step with a non-zero failure word)
  GMX5X_SUMMARY steps failure_flags=0x..               (exactly once per run)
  Refusals: exit_code != 0 before step 0 and the exact refusal code token in mdrun.out or md.log.
G-0 layout: <g0_root>/<id>/<mode>/<tier>/<repeat 1|2>/ per GPU; tiers: none (q = 0), rf, direct and spme (Ewald).
G-1 run dir: traj.trr with x/box at every NS step; nb_pairs.json {"steps": [...], "nstlist": n, "nsteps": >= 200,
  "orientation": "full" or {"lj","real","correction": "full|half"}, "kind": "interaction" (default) | "list",
  "radius_nm" (list only), "lj_skips_zero_params" (default false: the LJ set holds every non-excluded pair
  r < rc, zero C6/C12 pairs included)}; per NS step nb_pairs_s<step>.npz (directed accepted LJ hits i, j),
  real_hits_s<step>.npz (directed real-space charge hits: every charged pair, excluded pairs included, r < rcElec),
  either i, j or (PME, ASTRA 1921) the compact bitset {"charged": int32 ascending original indices of the M charged
  atoms, "real_bits": uint32 little-endian, ceil(M*M/32) words, bit b = i*M + j (compact i, j) in word b>>5 at bit
  b&31, both directions set, diagonal 0, "duplicates": uint32 compact ids i*M + j, one per extra occurrence},
  corr_hits_s<step>.npz (directed exclusion-correction hits i, j: charged excluded pairs r < rcoulomb),
  excl_pairs_s<step>.npz (i, j, cls: 0 = excluded formula
  r < rc, 1 = RF dropped r >= rc, 2 = PME interacting r >= rc; every charged excluded pair exactly once). Charge
  files may be absent when M = 0.
Manifest "opus_v73_scorer_manifest/1": {"schema", "engine": {"binary_sha256", "label"}, "gpus": [...],
  "stock": {"g0", "no_dd", "fixtures"}, "counter_bits": ["0x40000"],
  "g0_roots": {gpu: dir} and/or "g0": [arms], "g1": {"roots": {gpu: dir} and/or "arms": [...], "largest": [ids],
  "controls": [...]}, "g2": [arms], "g3": {...}, "g4": {...}}; relative paths resolve against the manifest dir.
  G-0 arm {"id","mode","tier","gpu","run","rep","expect": "pass" | {"refuse": code},"dump"?,"top"?,"stock_ref"?}
  control {"name": N1..N11, "gpu", "kind": refusal {"code","run"} | plant {"id","mode","g0_run" (N8, N10),
           "g1_run" (N8, N9)} | stretched {"id","mode","tier","run","dump","top","stock_ref": dir | "none","counter": 1}}
    G-0 "stock_ref" (any arm): explicit stock probe dir; default no-dd, then g0 by id/mode (C15 same-start guard)
  G-2 arm {"id","mode","N","r1": bool,"state_pairs": [{"what","a","b"}],"diagnostics": [{"what","a","b"}],
           "null": {"trrs": [20 in-memory CANON continuations], "energies": [20 files], "time_ps"},
           "restarts": {"append"|"noappend": {"trr","energies","outputs": {"trr": [...],"xtc": [...],"edr_xvg": [...]}}},
           "horizons": [100, 1000, 5000], "dt", "strides": {"trr","xtc","edr"}, "final_step"}
    labels r1: append_import_vs_canon, noappend_import_vs_canon, cpt_xvbox_vs_canon_export;
    labels no-R1 (N = 50): append_import_vs_noappend_import, cpt_xvbox_vs_captured, import_vs_fresh_import.
    G-2.3 v2 (C22a): an arm with a null has exactly 20 null TRRs; with the append and noappend TRRs they are 22 distinct
    files with x/box at N+5000 (N+100 and N+1000 reported) and the step N+1 frame (census); no-R1 arms carry the
    paired R1 null for the power requirement.
  series spec: a legend xvg path, or {"thermo": [mdrun.out...], "dt", "edr_xvg"?} (GMX5X_THERMO rows; EDR overlap check)
  G-3 {"starts": [{"id","model","series","params": {"pcoupltype","ref_p"},"attempts"?}],
       "drift": [{"id","model" (rf | pme-direct | pme-spme),"natoms","npt","series","mdrun_out": [...],"dt"?,"params"? (NPT:
                  pcoupltype, compress[3], tau-p, nstpcouple, dt, ref_t[], ref_p[]),"ref": {"kind": frozen_same_box |
                  V73_neutral_counterpart | SELF_NEUTRAL | N/A_UNSUPPORTED_BY_FROZEN,"natoms","series","mdrun_out"?
                  (counterpart),"params"?},"anchors"?: [{"label","natoms","series","params" (pcoupltype names the class)}],
                  "remeasure"?: {"series","mdrun_out","dt"?,"params"?,"ref": {"series","mdrun_out"?,"params"?}} (C18)}],
       "cross": [{"id","gate","pair": cross_tier | rf_vs_rf_nvt | archived_stock (gate G-3.5),"observables","n_lipids"?,
                  "A": [replicas],"B": [replicas]}]  (replica = series spec, or a list of specs merged by column)
       "sanity": [{"id","model" (rf | rf_nvt | pme-direct | pme-spme),"series": [replicas],"ref_t","ref_p" (value or
                   {P_xy, P_zz, P}),"p_names","apl_band"? (not on census rows),"n_lipids"?,"contact_series"?: [one per
                   replica],"rupture_series"?: [one per replica],"logs": [one mdrun.out per replica at least]}],
       "zero_regression": [{"id","frozen_engine": "V71.4-sc13" | "V71.5-swarmcg","v73": [trr],
                            "frozen": [>= 2 trr or force-sidecar npz {x,f,box,step}],
                            "pforce"?: [-pforce 0 texts, one per npz],"pforce_binary": [the library that printed
                            each text] (C22b, required with pforce),"edr_parity"?: {"sidecar": [step-0 energies of
                            the sidecar dumps],"unmodified": [>= 2 unmodified frozen -nsteps 0 runs]} (both required with
                            npz sidecars),"thermo"?,"bitwise"?: {"declared","v73_trr","frozen_trr"}}]}
  G-4 {"pairs": [{"arm","ns_day": [[ref, v73] x >= 5],"cap_w": {"before","after"},"kernel_us"?,"tier_switch"?}],
       "receipts": [g0..g3 receipt files]}

SCORER CONVENTIONS (pre-registered with this file's sha256)
  C1 G-2.3 (NEON 1845): null = K >= 20 in-memory CANON continuations; p = #{runs with stat >= restart's}/(K+1),
     stat = mean over horizons of log(mean rms dx to the other runs); PASS iff p >= 0.05 (min p 1/21).
  C2 G-0.4: the beyond counter may differ from the oracle count by at most the number of charged excluded pairs
     inside the cutoff-edge window (G-1.1 edge rule); that number is reported.
  C3 G-2.2 / G-3.6: envelope = max over atoms (or the term) and over all pairs of the null runs; limit =
     3 max(envelope, floor); floors: pressure 0.05 bar, virial 0.05 V/(2 presfac), forces and energies
     4 * 2^-24 * |reference| (+1e-5 kJ/mol/nm, +1e-6 kJ/mol).
  C4 G-3.3: SE_combined = sqrt(SE_A^2 + SE_B^2), SE_side = sqrt(sum_r SE_r^2)/n_rep from 10-block SEs; the
     between-replica SE is reported and flagged (> 2x), not gated.
  C5 G-1.1: kind "interaction" gates pairs beyond rc + edge; kind "list" reports pairs beyond its radius.
  C6 G-1.4: overflow (max > cap) is gated on every MULT/CAP row; mean + 4 sd <= cap on arms listed "largest".
  C7 G-3.4: collapse = >= 10 consecutive frames of the supplied min charged-pair distance below 0.3 nm;
     rupture/poration = any non-zero frame of the supplied flag series.
  C8 G-4: protocol validity needs >= 5 ABAB pairs and the enforced cap before/after recorded and equal within 1 W.
  C9 G-2 no-R1 arms (N = 50 without CANON): G-2.1 identity labels and G-2.4 are gated; G-2.2/G-2.3 are reported
     if a null is supplied (no CANON reference exists by construction), labelled UNPAIRED_DIAGNOSTIC (NEON 2012).
  C10 G-1: every MULT row must be clean (m = x = d = 0, wrongType = excludedLJ = injected = 0, clean = 1), A = I + T,
     A = exported hits; I and E must match the scorer's FP64 counts with the row's eps within the number of pairs
     lying within the coordinate-rounding width of the window boundaries.
  C11 G-3.1/G-3.2: every V73 drift leg needs its mdrun.out; cutoff_jump_integral is the telescoped cutoff_jump_state
     joined to the EDR frames by step = round(t/dt) (a frame without a matching line is a contract error). The G-3.2
     bookkeeping comparison uses the slope of (Conserved - cutoff_jump_integral): "raw" means before removing
     baros_integral; the literal raw slope is reported.
  C12 G-3.6 bitwise declaration: every frame and every field present (x, v, f, box) identical, last step >= 1000.
  C13 G-3.1/G-3.2 decidability (reported): s = OLS slope SE with AR(1) correction; a row with 3 s > limit is
     undecidable, and a FAIL there is labelled FAIL_UNDECIDABLE_C13 (it remains a FAIL unless NEON rules otherwise).
  C14 drift legs need >= 50 rows over >= 1998 ps; with nstenergy 25000 the GMX5X_THERMO sidecar is the series.
  C15 G-0.2: the stock reference must start from the engine's step-0 configuration (box bitwise; non-vsite x bitwise
     or, per v1.2, an exact orthogonal lattice identity, x_s - x_e - kL == 0 in FP64 with |k| = 1 and an identical
     orthogonal box, no tolerance, counted and reported with the raw bitwise flag; vsite
     x within 1e-4 nm min-image); synthetic fixtures (N11) name their own stock probe. (Scope 1B: the stock
     reference keeps a raw input coordinate z == L_z that the engine writes as its in-box image 0.)
  C17 G-1 radii (ASTRA 1921): LJ at rvdw (= rcoulomb) with the row's ljEps; correction at rcoulomb with ljEps;
     real at the row's rcElec with realEps. RF: rcElec = float32(rcoulomb) (1e-6 relative). PME: rcElec >=
     float32(rcoulomb) and equal to the same-step GMX5X_CHARGE rcElec when present; required real set = every charged
     pair with r < rcElec - edge (excluded pairs r >= rcoulomb interact under stock parity). Set membership uses the
     sealed EDGE_K coordinate band at each set's own radius; ljEps/realEps enter only the C10 I/E counts. A G-1 radius
     reaching half the shortest box edge is a contract error (min-image audit undefined). Bitset hits = popcount +
     len(duplicates) = MULT A; missing/extra are counted per directed bit. MULT and CHARGE rcElec must agree at every
     step where both lines exist (ASTRA 1935); charged G-1 runs must print GMX5X_CHARGE at step 0 and at the final step.
  C18 P1 (NEON-ratified section 8.6): a drift row is FAIL_UNDECIDABLE_C13 only when the slope test is its sole failing
     conjunct and 3 s > limit. Such a row may carry "remeasure": fresh 4 ns legs on both sides (each >= 3998 ps, new
     files, same reference kind and N). The re-measured result is final (FAIL_FINAL_P1 otherwise) and the 2 ns row is
     kept verbatim; "remeasure" on any other row is ignored; there is no second re-measurement.
  C19 G-3 census (validation spec section 8.4), gated for completeness; only passing items count:
     9 starts (id, rf | pme) plus the 3 G-2-only starts (NEON 2012: Q1_BINARY_PM rf and pme-direct, TYPES_32 rf);
     24 drift rows (id x model x nvt/npt) whose reference kind is fixed: MEM_NEUT_SC13 NPT
     frozen_same_box, MEM_NEUT_SC13 NVT SELF_NEUTRAL or N/A_UNSUPPORTED_BY_FROZEN, every other row
     V73_neutral_counterpart, whose NPT rows must report a same-host frozen anchor of the same geometry class
     (semi-iso for membranes, iso otherwise); 6 cross rows with >= 3 replicas a side (archived stock >= 1) and the
     named observables: Temperature, Potential, plus Pressure, one of Density/Volume/Box-X, Nagg_mean, N_micelles,
     RDF1_height, RDF1_pos (iso surfactant cross_tier); P_xy, P_zz, APL, Thickness_PP, CHOL_tilt, RDF1_height,
     RDF1_pos (membrane cross_tier); Nagg_mean, N_micelles, RDF1_height, RDF1_pos (rf_vs_rf_nvt); one of APL,
     Thickness_PP, CHOL_tilt (archived_stock); 14 sanity rows, one per production leg, 3 replicas pooled (mean of
     means; SE = sqrt(sum SE_r^2)/n): T always, P_xy/P_zz (membranes) or P (iso) for NPT legs and none for rf_nvt,
     collapse for charged fixtures, rupture for membranes, a log per replica, APL reported only; 2 zero-regression
     rows (V71.4-sc13, V71.5-swarmcg), each with forces, 50k-step thermo and a declaration. A series whose GMX5X_THERMO
     rows disagree with its EDR fails its sanity or cross row as it fails a drift row.
  C16 dual anchor (NEON 1916 ruling 1): frozen_same_box rows (NPT only) compare slope(Conserved - cutoff_jump_integral)
     of both legs (identical box and barostat, so equal bookkeeping); V73_neutral_counterpart rows use the full G-3.1/2
     metric on both legs (same ensemble, same N, counterpart telemetry required); SELF_NEUTRAL and
     N/A_UNSUPPORTED_BY_FROZEN rows are recorded, not gated; geometry-class anchors are reported only.
  C20 section 8.8 (NEON 2104, ratified pre-data; calibration receipt 224c902c from the archived SC13 stock 1 us):
     (a) G-3.5 archived_stock rows: the native SE is sigma_W, the SD of the non-overlapping 10 ns window means of the
     archived stock series itself (no 1/sqrt(n_rep) reduction; >= 30 windows), the stock SE is its 10-block SE, and
     z <= 3; native replicas must span >= 10 ns; observables named in "report_only" are reported. The census row
     (MEM_NEUT_SC13) gates exactly APL, Box-Z and d_HH_CER, its stock series must be the pinned EDR XVG and structural
     CSV, and its bands must reproduce the receipt pins. The sealed 10-block z and the stock first-window mean are
     reported. Series specs may be {"csv": path, "columns": {observable: column}, "time_col", "time_scale_ps"}.
     (b) G-3.3 membrane rows (id MEM_*, not archived_stock): every 10-block SE is multiplied by F (G33_MEM_F; RDF* 1.0);
     a gated observable without a pre-registered F is refused. (c) Nagg_mean and N_micelles are reported (z and the
     per-replica count of frames differing from frame 0), never gated; they stay census-required. (d) G-3.6 thermo:
     Temperature, Pressure, Volume and Potential are gated and required; other observables are reported (mean and
     Theil-Sen slope per leg). Blocks are the EDR frame intervals: "edr_frames" uses the instantaneous frames after
     frame 0, "edr_interval_mean" the gmx energy -aver interval means at the same times; a short final interval (an
     unscheduled last frame) is dropped and any other irregular interval is refused. Per engine the blockwise mean over
     >= 2 legs with identical block times gives SE = SD/sqrt(n_blocks) (>= 5 blocks); k = |dmean| / hypot(F SE_v73,
     F SE_frozen) <= 2 with G36_F. P1-T: a failing gated observable may be re-measured once with fresh legs (new files,
     >= 2 per engine, same block mode); the result is final for that observable (PASS_P1T / FAIL_FINAL_P1T) and the
     original is kept verbatim; a re-measurement when nothing failed is ignored. (e) G-3.6 same-x guard: box bitwise
     and every atom bitwise or an exact lattice image (the C15 rule, vsites included).
  C21 section 8.9 (NEON 2323, ratified pre-data; calibration receipt 88c269da from the archived SC13 stock 1 us; the held
     Scope 2 SC13 v1 FAIL, scope2_s89_g23 ed7862c2, stays verbatim): score_start is section 5.1 v2. Pressure, every start:
     |mean P_d - P_ref| < 4.604094871349992 SE_5block per dimension (t(4) 0.995, alpha 1 %). Iso box unchanged
     (|slope| 500 ps / mean < 0.002 over the window rows). Semi-iso box: the same expression on the six rows at
     t_end - k 100 ps (k = 0..5, the stock EDR geometry; a missing row is refused) with per-fixture bounds: MEM_NEUT_SC13
     L_z < 0.0103 and L_xy < 0.0054 (stock q99.5 each), MEM_POPC_POPG_Q4 0.05 (gross-instability screen; no stock null
     exists); any other semi-iso fixture is refused; the full-resolution statistic is reported, not gated. Window,
     length, extension and EDR-overlap rules are unchanged. A series that reproduces a pinned held Scope 2 SC13 row
     (every shared term within the EDR-overlap tolerance) is refused; score_start_v1 (the v1.3 score_start, verbatim)
     with the unchanged stationarity() re-verifies the held receipts. Stock pins (six-row geometry, 9996 windows):
     48 / 48 / 73 fail L_z / L_xy / either, a +2 % per 500 ps L_z ramp fails 9959, SC13 start null 0.0778 %.
  C22 section 8.10 (NEON 0046, ratified pre-data; the Scope 2B records stay verbatim: G-2 FAIL under v1, SC13 G-3 HOLD):
     (a) G-2.3 v2, one decision per scope. A seam (an arm with a null) has 22 runs: exactly 20 in-memory CANON nulls,
     append and noappend (22 distinct TRRs). md_i = mean rmsd_min_image (box of null-00) to the other 21 runs at
     N+5000; R_s = rank_from_top(append) + rank_from_top(noappend), ties counted against the restarts; p_s = #{2-subsets
     of 1..22 with rank sum <= R_s}/231 (exact). Family: Fisher X = -2 sum ln p_s over every gated R1 seam; its exact
     discrete null is the k-fold convolution of the per-seam law of -2 ln p_s with every value rounded up to a 1e-4 grid
     (conservative decision value; the rounded-down p is reported). G-2.3 PASS iff p_family >= 0.01. Power: the same
     statistic over the no-R1 seams, each with its paired R1 null, must give p_family < 0.01, else G-2.3 =
     INCONCLUSIVE; an R1 arm without the statistic makes it INCOMPLETE; a seam listed twice is a contract error. The
     decision is a gate item (tag G-2.3-v2-family, receipt body "G-2.3"). Reported, not gated: the v1 per-branch
     horizon test (C1; label REPORTED_V1_NOT_GATED), v2 at N+100 and N+1000, and the N+1 bitwise census (atoms whose
     bits differ in x, v, f: null-null, restart-null, append-noappend). A branch passes on G-2.4 and, for R1, G-2.2;
     an arm passes on G-2.1 and both branches.
     (b) Exact FMA observer contract. pforce_parity regenerates the -pforce 0 block of the step from the float32 sidecar,
     PFORCE_FMT % (step, i + 1, x_i, |F_i|) for every atom in order with |F| = sqrtf(fmaf(fz, fz, fmaf(fx, fx,
     round32(fy*fy)))) computed bit-exactly (exact float64 product, TwoSum, round-to-odd, one rounding to float32), and
     the force lines of that step in the text must equal it line for line, byte for byte (no tolerance; einsum
     removed). Each pforce text names its library in pforce_binary; the scorer records the library sha256 and
     fingerprints print_large_forces with objdump (main and .cold parts; no objdump is a refusal): exactly one chain
     vmovss Y,[B+0x4]; vmovss X,[B]; vmovss Z,[B+0x8] -> vmulss T,Y,Y -> vfmadd132ss X,T,X -> vfmadd132ss Z,X,Z in
     straight-line code without intervening writes; every sqrt-family instruction is vsqrtss S,Z,Z with Z holding that
     force2 on every path from the entry (no call, no write in between); each S reaches xmm3 of a printf call through
     vcvtss2sd and register or stack moves, with rdx pointing at exactly PLF_FORMAT; every printf call is such a call;
     indirect jumps or calls are refused. Any difference is a refusal, never a wider tolerance.
"""
from __future__ import annotations

import argparse
import contextlib
import fnmatch
import hashlib
import importlib.util
import io
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

VERSION = "opus_v73_scorer 1.5 (2026-12-21)"
SCHEMA = "opus_v73_scorer_manifest/1"
ORACLE_SHA_SEALED = "2032080a853bce9a922b6634c6ba00e0e21d1bf5c861f0e58f8777e57738eb69"
DRIFT_TOOL_SHA = "333f1a67cbf266e324925c74c65d1ad55079490ce0b01483229bd48c772fdf32"
HERE = Path(__file__).resolve().parent
U32F = 2.0 ** -24

G05_FRACTION = 0.10
ENV_K = 3.0
ENV_ULP = 4.0
NULL_MIN = 20
HORIZON_ALPHA = 0.05
DRIFT_K = 3.0
DRIFT_FLOOR_PER_1000 = 0.01
DRIFT_SPAN_PS = 1998.0
BOOKKEEPING_REL = 0.25
STAT_DL = 0.002
Z_MAX = 3.0
REGRESSION_SE = 2.0
NBLOCKS = 10
PFLOOR_BAR = 0.05
PRESFAC = 16.605390666
CAP_SIGMA = 4.0
CONTACT_NM = 0.3
CONTACT_FRAMES = 10
G1_MIN_STEPS = 200
G4_MIN_PAIRS = 5
G4_BOOT = 10000

REFUSAL_CODES = {"TYPES_33": "types_exceed_32", "GEMINI_M16386": "charged_sites_exceed_M_max",
                 "SITE_5": "charged_site_magnitude"}
CONTROL_CODES = {"N1": "types_exceed_32", "N2": "charged_sites_exceed_M_max", "N3": "charged_site_magnitude",
                 "N4": "ewald_net_charge", "N5": "ewald_geometry", "N6": "ewald_triclinic", "N7": "ewald_box_too_small"}
CONTROL_PLANT = {"N8": "omission", "N9": "duplicate", "N10": "exclusion_flip"}
G2_REQUIRED = [("Q1_BINARY*", "rf"), ("Q1_BINARY*", "pme"), ("MEM_NEUT_SC13", "rf"), ("MEM_POPC_POPG_Q4", "pme"),
               ("GEMINI_Q4_PURE", "rf"), ("GEMINI_Q4_PURE", "pme"), ("TYPES_32", "rf"), ("GEMINI_M16384", "pme")]
G2_LABELS = {True: ("append_import_vs_canon", "noappend_import_vs_canon", "cpt_xvbox_vs_canon_export"),
             False: ("append_import_vs_noappend_import", "cpt_xvbox_vs_captured", "import_vs_fresh_import")}
PME_TYPES = ("PME", "Ewald")
SETS = (("lj", "nb_pairs"), ("real", "real_hits"), ("correction", "corr_hits"))


class ScoreError(RuntimeError):
    """Input or contract error (FAIL for the affected item; exit 2 when it stops a whole gate)."""


def need(cond: bool, msg: str) -> None:
    if not cond:
        raise ScoreError(msg)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_module(path: Path, expect: str, name: str):
    need(path.exists(), f"{name} not found: {path}")
    h = sha256(path)
    need(h == expect, f"{name} sha256 {h} != pinned {expect}")
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod, h


def jdefault(v):
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, (set, tuple)):
        return list(v)
    raise TypeError(type(v))


# =================================================================================================
# Engine output (mdrun.out)
# =================================================================================================
_LINE = re.compile(r"^\s*GMX5X_(CHARGE|MULT|CAP|PLANT|FAILURE|SUMMARY)\b(.*)$")
_KV = re.compile(r'(\w+)=("([^"]*)"|\S+)')


def parse_gmx5x(text: str) -> List[Tuple[str, Dict[str, str]]]:
    out = []
    for line in text.splitlines():
        m = _LINE.match(line)
        if m:
            out.append((m.group(1), {k: (q if v.startswith('"') else v) for k, v, q in _KV.findall(m.group(2))}))
    return out


def read_out(run: Path) -> List[Tuple[str, Dict[str, str]]]:
    p = run / "mdrun.out"
    need(p.exists(), f"{run.name}: mdrun.out missing")
    return parse_gmx5x(p.read_text(errors="replace"))


def refusal_text(run: Path) -> str:
    return "\n".join(p.read_text(errors="replace") for p in (run / "mdrun.out", run / "md.log") if p.exists())


def hexf(v: Optional[str]) -> Optional[float]:
    if v is None or "x" not in v.lower() or "p" not in v.lower():
        return None
    return float.fromhex(v)


def num(v: str) -> float:
    """Decimal or C99 hex-float text (e.g. 0x1.8p+1) to float."""
    t = v.strip()
    return float.fromhex(t) if "x" in t.lower() and "p" in t.lower() else float(t)


def hexint(v: str) -> int:
    return int(v, 16) if v.lower().startswith("0x") else int(v)


def ints(v: str, k: int) -> List[int]:
    f = [int(t) for t in v.split(",")]
    need(len(f) == k, f"expected {k} comma-separated integers, got {v!r}")
    return f


def f32_ulps(a: float, b: float) -> int:
    def ordered(x):
        i = int(np.frombuffer(np.float32(x).tobytes(), np.int32)[0])
        return i if i >= 0 else -(i & 0x7FFFFFFF)
    return abs(ordered(a) - ordered(b))


def flags_check(entries, counter_bits: int) -> dict:
    bad = []
    summ = [kv for k, kv in entries if k == "SUMMARY"]
    for k, kv in entries:
        if k == "FAILURE" and hexint(kv.get("flags", "0")) & ~counter_bits:
            bad.append({"step": kv.get("step"), "flags": kv.get("flags")})
    for kv in summ:
        if hexint(kv.get("failure_flags", "0")) & ~counter_bits:
            bad.append({"summary_flags": kv.get("failure_flags")})
    return {"pass": not bad and len(summ) == 1, "failures": bad[:20], "n_summary": len(summ)}


def capacity_check(entries, largest: bool) -> dict:
    rows, ok = [], True
    for k, kv in entries:
        if k not in ("MULT", "CAP"):
            continue
        for nm in ("outer", "inner"):
            if nm not in kv:
                continue
            n, s, s2, mx, cap = (float(t) for t in kv[nm].split(","))
            mean = s / n if n else 0.0
            sd = math.sqrt(max(s2 / n - mean * mean, 0.0)) if n else 0.0
            head = cap >= mean + CAP_SIGMA * sd
            ok &= mx <= cap and (head or not largest)
            if mx > cap or not head or len(rows) < 8:
                rows.append({"kind": k, "step": kv.get("step"), "list": nm, "max": mx, "cap": cap, "mean": mean, "sd": sd,
                             "overflow": mx > cap, "headroom_4sd": head})
    if largest:
        ok &= bool(rows)
    return {"pass": bool(ok), "largest": largest, "rows_reported": rows[:40]}


# =================================================================================================
# Files
# =================================================================================================
def frame_at(o, trr, step: int, fields=("f",)):
    frs = [f for f in o.read_trr(trr) if f.step == step]
    need(len(frs) == 1, f"{Path(trr).name}: no unique step {step} frame")
    for k in fields:
        need(getattr(frs[0], k) is not None, f"{Path(trr).name}: step {step} frame lacks {k}")
    return frs[0]


def has_step0(o, trr: Path) -> bool:
    if not trr.exists() or trr.stat().st_size == 0:
        return False
    try:
        return any(f.step == 0 for f in o.read_trr(trr))
    except Exception:   # unreadable output still counts as output
        return True


def xbox_hash(fr) -> str:
    return hashlib.sha256(np.ascontiguousarray(fr.x, "<f4").tobytes() + np.ascontiguousarray(fr.box, "<f4").tobytes()).hexdigest()


def read_xvg(o, path) -> Dict[str, np.ndarray]:
    return {k: np.asarray(v, dtype=np.float64) for k, v in o.parse_xvg(Path(path).read_text()).items()}


def energies_at(o, path: Path, time_ps: Optional[float]) -> Dict[str, float]:
    if path.suffix == ".json":
        return {k: v[0] for k, v in o.load_energies(path).items()}
    d = read_xvg(o, path)
    t = d.pop("time")
    need(time_ps is not None, f"{path.name}: xvg energies need time_ps")
    k = int(np.argmin(np.abs(t - time_ps)))
    need(abs(t[k] - time_ps) <= 1e-4 + 1e-7 * abs(time_ps), f"{path.name}: no row at t={time_ps}")
    return {nm: float(v[k]) for nm, v in d.items()}


def read_xtc_steps(path) -> List[int]:
    data = Path(path).read_bytes()
    off, steps = 0, []
    while off < len(data):
        need(off + 92 <= len(data), f"{path}: truncated XTC frame")
        magic, natoms, step = struct.unpack_from(">iii", data, off)
        need(magic == 1995, f"{path}: XTC magic {magic} unsupported")
        need(struct.unpack_from(">i", data, off + 52)[0] == natoms, f"{path}: XTC natoms mismatch")
        off += 56
        if natoms <= 9:
            off += 12 * natoms
        else:
            off += 36 + (struct.unpack_from(">i", data, off + 32)[0] + 3) // 4 * 4
        need(off <= len(data), f"{path}: truncated XTC frame")
        steps.append(step)
    return steps


def continuity_rule(parts: List[List[int]], stride: int, N: int, final: int) -> dict:
    """Regular frames (multiples of stride) complete from 0 to the last multiple <= final; no duplicates except one
    seam frame where a part starts at the step the previous part ended; irregular frames only at N or final."""
    need(stride > 0, "continuity needs a positive stride")
    within_dup = sum(len(p) - len(set(p)) for p in parts)
    within_back = sum(int(np.sum(np.diff(p) < 0)) for p in parts if len(p) > 1)
    seq, back_junction = [], 0
    for p in parts:
        p = list(p)
        if seq and p:
            if p[0] < seq[-1]:
                back_junction += 1
            elif p[0] == seq[-1]:
                p = p[1:]
        seq += p
    reg = sorted(s for s in set(seq) if s % stride == 0)
    want = set(range(0, final // stride * stride + 1, stride))
    missing = sorted(want - set(reg))
    extra = sorted(set(reg) - want)
    irregular = sorted(set(s for s in seq if s % stride) - {N, final})
    dups = len(seq) - len(set(seq))
    ok = within_dup == 0 and within_back == 0 and back_junction == 0 and dups == 0 and not missing and not extra and not irregular
    return {"pass": ok, "frames": len(seq), "stride": stride, "missing": missing[:20], "n_missing": len(missing),
            "extra": extra[:20], "irregular": irregular[:20], "duplicates": dups + within_dup,
            "backwards": within_back + back_junction, "parts": [len(p) for p in parts]}


def dump_header_value(dump: Path, key: str) -> Optional[str]:
    with open(dump, "r", errors="replace") as fh:
        head = fh.read(1 << 18)
    m = re.search(r"(?m)^\s*" + re.escape(key) + r"\s*=\s*(\S+)", head)
    return m.group(1) if m else None


_QRE = re.compile(r"\bq=\s*([-+]?\d+\.\d+e[-+]\d+)")


def dump_has_charge(dump: Path) -> bool:
    return any(float(v) != 0.0 for v in _QRE.findall(Path(dump).read_text(errors="replace")))


def a3_affected(probe_dir: Path, dump: Path) -> bool:
    log = probe_dir / "md.log"
    if not log.exists() or "Initializing Domain Decomposition on" not in log.read_text(errors="replace"):
        return False
    txt = dump.read_text(errors="replace")
    return bool(re.search(r"(?m)^\s*continuation\s*=\s*(true|yes)", txt)) and bool(re.search(r"ptype=\s*VSite", txt))


# =================================================================================================
# Oracle evaluation and limits
# =================================================================================================
def oracle_eval(o, osha: str, dump: Path, top: Path, trr: Path, step: int, cache: Path) -> Tuple[Path, str]:
    fr = frame_at(o, trr, step, ("x", "box"))
    key = hashlib.sha256(f"{osha}|{sha256(dump)}|{sha256(top)}|{xbox_hash(fr)}|{step}".encode()).hexdigest()[:32]
    odir = cache / key
    if not (odir / "oracle_receipt.json").exists():
        ns = argparse.Namespace(dump=str(dump), trr=str(trr), top=str(top), out=str(odir), frame=step, spme=True,
                                allow_net_charge=False, stale_nb_vsites=False)
        with contextlib.redirect_stdout(io.StringIO()):
            o.cmd_eval(ns)
    return odir, key


def limit_parts(o, odir: Path, mode: str) -> dict:
    """Reference forces and per-atom limits, built exactly as the oracle's compare() builds them."""
    res = json.loads((odir / "oracle_receipt.json").read_text())
    F, S, R = (np.load(odir / f"{k}.npy") for k in ("F", "S", "R"))
    pme = "stock_spme" in res or "target" in res
    extra, Fref = np.zeros(len(S)), F
    if pme and mode == "stock":
        Fref = F + np.load(odir / "F_spme_minus_exact.npy")
        extra = o.SPME_FREL * np.linalg.norm(np.load(odir / "F_recip.npy"), axis=1)
    elif pme and mode == "engine":
        Fref = np.load(odir / "F_target_total.npy")
        extra = o.ENGINE_EWALD_FREL * np.linalg.norm(np.load(odir / "F_target.npy"), axis=1)
    Fedge = np.load(odir / ("Fedge_stock.npy" if mode == "stock" else "Fedge_target.npy"))
    L = o.K_SAFE * (o.C_REL * o.U32 * S + R) + extra + Fedge + o.F_FLOOR
    return {"Fref": Fref, "L": L, "S": S, "R": R, "extra": extra, "Fedge": Fedge, "res": res, "pme": pme}


def worst(o, p: dict, dF: np.ndarray, lim: np.ndarray) -> dict:
    k = int(np.argmax(dF / lim))
    return {"atom": k, "dF": float(dF[k]), "limit": float(lim[k]), "ratio": float(dF[k] / lim[k]),
            "S": float(p["S"][k]), "R": float(p["R"][k]), "extra": float(p["extra"][k]), "Fedge": float(p["Fedge"][k]),
            "formula": "K_SAFE*(C_REL*U32*S + R) + extra + Fedge + F_FLOOR",
            "constants": {"K_SAFE": o.K_SAFE, "C_REL": o.C_REL, "U32": o.U32, "F_FLOOR": o.F_FLOOR}}


def build_sysm(o, dump: Path, top: Path):
    return o.build_system(o.parse_tpr_dump(Path(dump).read_text()), o.parse_top_literals(top))


def excl_keys(o, sysm) -> np.ndarray:
    return np.sort(o.pair_keys(sysm.excl[:, 0], sysm.excl[:, 1], sysm.natoms)) if len(sysm.excl) else np.zeros(0, np.int64)


def charged_excl_geometry(o, sysm, x: np.ndarray, box: np.ndarray) -> dict:
    rc = sysm.ir["rcoulomb"]
    edge = o.EDGE_K * o.coord_delta(x, box, rc)
    ex, q = sysm.excl, sysm.q
    e = ex[(q[ex[:, 0]] != 0.0) & (q[ex[:, 1]] != 0.0)] if len(ex) else np.zeros((0, 2), np.int64)
    if len(e) == 0:
        return {"n": 0, "ge_rc": 0, "edge": 0, "pairs": e, "r": np.zeros(0), "edge_width": edge}
    r = np.linalg.norm(o.min_image(x[e[:, 0]] - x[e[:, 1]], box), axis=1)
    return {"n": int(len(e)), "ge_rc": int(np.sum(r >= rc)), "edge": int(np.sum(np.abs(r - rc) < edge)),
            "pairs": e, "r": r, "edge_width": edge}


# =================================================================================================
# G-0
# =================================================================================================
def arm_tag(a: dict) -> str:
    return "-".join(str(a[k]) for k in ("id", "mode", "tier", "gpu") if a.get(k))


def arm_dump_top(a: dict, ctx: dict) -> Tuple[Path, Path]:
    dump = ctx["res"](a["dump"]) if a.get("dump") else (ctx["stock_g0"] / a["id"] / a["mode"] / "probe.dump")
    top = ctx["res"](a["top"]) if a.get("top") else (ctx["fixtures"] / a["id"] / "system.top")
    need(dump.exists() and top.exists(), f"{arm_tag(a)}: dump/top missing")
    return dump, top


def check_expect(expect, allowed: Tuple[str, ...]) -> None:
    need(expect == "pass" or (isinstance(expect, dict) and len(expect) == 1 and next(iter(expect)) in allowed),
         f"unknown expect {expect!r}")


def exit_code_of(run: Path) -> int:
    p = run / "exit_code"
    need(p.exists(), f"{run.name}: exit_code file missing")
    return int(p.read_text().strip())


def energies_file(run: Path) -> Path:
    for nm in ("proof.json", "energy.xvg"):
        if (run / nm).exists():
            return run / nm
    raise ScoreError(f"{run.name}: no proof.json or energy.xvg")


_TIERS: Dict[Tuple[str, float, int], Tuple[str, ...]] = {}


def tiers_for(dump: Path) -> Tuple[str, ...]:
    st_ = Path(dump).stat()
    key = (str(Path(dump).resolve()), st_.st_mtime, st_.st_size)
    if key not in _TIERS:
        _TIERS[key] = (("none",) if not dump_has_charge(dump) else
                       ("direct", "spme") if dump_header_value(dump, "coulombtype") in PME_TYPES else ("rf",))
    return _TIERS[key]


def same_start_images(frs, fr, vm) -> dict:
    """C15 (v1.2): every non-vsite atom is bitwise equal, or each differing component is an exact orthogonal lattice
    identity one box length away: x_s - x_e - k L == 0 exactly in FP64 with |k| = 1, identical orthogonal box, no
    tolerance (the in-box representation of the same position, e.g. a stock coordinate z == L_z written as 0)."""
    xs, xe = np.asarray(frs.x, np.float32), np.asarray(fr.x, np.float32)
    eq = np.all(xs == xe, axis=1)
    img = np.zeros(len(xe), dtype=bool)
    box = np.asarray(fr.box, np.float32)
    L = box if box.ndim == 1 else np.diagonal(box)
    rect = box.ndim == 1 or not np.any(box - np.diag(L))
    if rect and np.array_equal(np.asarray(frs.box, np.float32), box) and not np.all(eq | vm):
        L64 = L.astype(np.float64)
        d = xs.astype(np.float64) - xe.astype(np.float64)
        k = np.rint(d / L64)
        comp = (xs == xe) | ((np.abs(k) == 1) & ((d - k * L64) == 0.0))
        img = ~eq & np.all(comp, axis=1)
    nv = ~np.asarray(vm, dtype=bool)
    idx = np.flatnonzero(img & nv)
    return {"ok": bool(np.all((eq | img)[nv])), "bitwise": bool(np.all(eq[nv])), "n_images": int(idx.size),
            "atoms": idx[:20].tolist()}


def stock_reference(a: dict, ctx: dict, dump: Path) -> Tuple[Optional[Path], str]:
    if a.get("stock_ref") == "none":
        return None, "declared not applicable (synthetic fixture)"
    if a.get("stock_ref"):
        d = ctx["res"](a["stock_ref"])
        need((d / "traj.trr").exists(), f"{arm_tag(a)}: explicit stock_ref has no traj.trr")
        need(not a3_affected(d, dump), f"{arm_tag(a)}: explicit stock_ref is A3-affected (single-rank DD with vsites)")
        return d, "explicit"
    nodd = ctx.get("stock_nodd")
    if nodd is not None and (nodd / a["id"] / a["mode"] / "traj.trr").exists():
        d = nodd / a["id"] / a["mode"]
        need("Initializing Domain Decomposition" not in (d / "md.log").read_text(errors="replace"),
             f"{arm_tag(a)}: no-dd reference md.log shows domain decomposition")
        return d, "no-dd"
    g = ctx["stock_g0"] / a["id"] / a["mode"]
    need((g / "traj.trr").exists(), f"{arm_tag(a)}: no stock probe in g0")
    need(not a3_affected(g, dump), f"{arm_tag(a)}: g0 probe is A3-affected and no no-dd reference exists")
    return g, "g0"


def charge_line(entries, step: int) -> Optional[Dict[str, str]]:
    rows = [kv for k, kv in entries if k == "CHARGE" and kv.get("step") == str(step)]
    return rows[0] if len(rows) == 1 else None


def g0_constants(o, sysm, kv: dict) -> dict:
    cc = o.coulomb_constants(sysm.ir)
    M = int(np.sum(sysm.q != 0.0))
    want = {}
    if M:
        want["epsfac_hex"] = cc["epsfac_f32"]
        if sysm.ir["coulombtype"] == "Reaction-Field":
            want.update(k_rf_hex=cc["krf_f32"], c_rf_hex=cc["crf_f32"])
        else:
            want["beta_hex"] = cc["beta"]
    checks, ulps = {}, {}
    for k, w in want.items():
        got = hexf(kv.get(k))
        ulps[k] = f32_ulps(got, w) if got is not None else None
        checks[k] = ulps[k] == 0
    checks["M"] = kv.get("M") == str(M)
    checks["nTypes"] = kv.get("nTypes") == str(int(sysm.c6.shape[0]))
    rce = kv.get("rcElec")
    return {"pass": all(checks.values()), "checks": checks, "ulps": ulps,
            "oracle_f32_hex": {k: float(v).hex() for k, v in want.items()},
            "rcElec_report": {"engine": rce, "tpr_rc": float(np.float32(sysm.ir["rcoulomb"]))}}


def g0_telemetry(o, sysm, kv: dict, x, box, res: dict, tier: str) -> dict:
    geo = charged_excl_geometry(o, sysm, x, box)
    ok_key = res["info"].get("charged_excluded_pairs_ge_rc")
    need(ok_key is None or ok_key == geo["ge_rc"], "scorer and oracle charged_excluded_pairs_ge_rc disagree")
    got = int(kv.get("beyond", -1))
    cnt = abs(got - geo["ge_rc"]) <= geo["edge"]
    return {"pass": bool(cnt and kv.get("tier") == tier), "engine_beyond": got, "oracle_ge_rc": geo["ge_rc"],
            "edge_ambiguous_C2": geo["edge"], "engine_tier": kv.get("tier"), "arm_tier": tier,
            "n_excl_report": {"engine": kv.get("n_excl"), "oracle_charged_excluded_pairs": geo["n"]},
            "oracle_key_source": "oracle" if ok_key is not None else "scorer (same definition)"}


def score_refusal(o, run: Path, code_want: str, tagd: dict) -> dict:
    code = exit_code_of(run)
    tokens = sorted(set(re.findall(r"\b(" + "|".join(sorted(set(REFUSAL_CODES.values()) | set(CONTROL_CODES.values()))) + r")\b",
                                   refusal_text(run))))
    out0 = has_step0(o, run / "traj.trr")
    ok = code != 0 and code_want in tokens and not out0
    return dict(tagd, **{"exit_code": code, "codes_found": tokens, "step0_output": out0, "expected": code_want, "pass": ok})


def score_g0_arm(o, osha, a: dict, ctx: dict) -> dict:
    tag = arm_tag(a)
    expect = a.get("expect", "pass")
    check_expect(expect, ("refuse",))
    run = ctx["res"](a["run"])
    base = {"tag": tag, "id": a["id"], "mode": a["mode"], "tier": a.get("tier"), "gpu": a.get("gpu")}
    if isinstance(expect, dict):
        want = expect["refuse"]
        need(REFUSAL_CODES.get(a["id"], want) == want, f"{tag}: expected code differs from the sealed {REFUSAL_CODES.get(a['id'])}")
        r = score_refusal(o, run, want, dict(base, kind="refusal"))
        return dict(r, **{"G-0.3": {"pass": r["pass"]}})
    need(a["id"] not in REFUSAL_CODES, f"{tag}: refusal fixture scored as positive")
    entries = read_out(run)
    code = exit_code_of(run)
    need(code == 0, f"{tag}: positive arm exited {code}")
    out = dict(base, kind="positive", exit_code=code, inputs={"mdrun_out_sha256": sha256(run / "mdrun.out")})
    dump, top = arm_dump_top(a, ctx)
    need(a.get("tier") in tiers_for(dump), f"{tag}: tier must be one of {tiers_for(dump)}")
    trr, efile = run / "traj.trr", energies_file(run)
    fr = frame_at(o, trr, 0, ("x", "v", "f", "box"))
    odir, key = oracle_eval(o, osha, dump, top, trr, 0, ctx["cache"])
    r01 = o.compare(odir, trr, efile, tag, 0, "engine")
    pe = limit_parts(o, odir, "engine")
    F = fr.f.astype(np.float64)
    dF = np.linalg.norm(F - pe["Fref"], axis=1)
    ratio = dF / pe["L"]
    need(abs(float(ratio.max()) - r01["force"]["max_ratio"]) <= 1e-9 * max(1.0, float(ratio.max())), "limit replication mismatch")
    vir_ok = pe["res"]["info"].get("n_constraints", 0) > 0 or len(r01.get("virial", {})) == 9
    out["G-0.1"] = {"pass": bool(r01["pass"] and vir_ok), "virial_present_or_constrained": vir_ok, "force": r01["force"],
                    "energies": r01.get("energies"), "virial": r01.get("virial"), "edge": r01.get("edge"),
                    "worst_atom": worst(o, pe, dF, pe["L"]), "over_limit_atoms": np.where(ratio > 1)[0][:50].tolist(),
                    "oracle_eval": key}
    sysm = build_sysm(o, dump, top)
    sref, which = stock_reference(a, ctx, dump)
    if sref is None:
        out["G-0.2"] = {"pass": True, "applies": False, "reason": which}
    else:
        frs = frame_at(o, sref / "traj.trr", 0, ("x", "f", "box"))
        vm = sysm.vsite_mask.astype(bool)
        dvs = (np.linalg.norm(o.min_image(frs.x[vm].astype(np.float64) - fr.x[vm].astype(np.float64), fr.box.astype(np.float64)),
                              axis=1).max() if vm.any() else 0.0)
        ss = same_start_images(frs, fr, vm)
        need(np.array_equal(frs.box, fr.box) and ss["ok"] and dvs <= 1e-4,
             f"{tag}: stock reference does not start from the engine's step-0 configuration (G-0.2 same-start guard)")
        sdir, skey = oracle_eval(o, osha, dump, top, sref / "traj.trr", 0, ctx["cache"])
        ps = limit_parts(o, sdir, "stock")
        Fs = frs.f.astype(np.float64)
        dsp = np.linalg.norm(np.load(sdir / "F_spme_minus_exact.npy"), axis=1) if ps["pme"] else np.zeros(len(F))
        lim = pe["L"] + ps["L"] + dsp
        d2 = np.linalg.norm(F - Fs, axis=1)
        w = worst(o, pe, d2, lim)
        w.update({"L_eng": float(pe["L"][w["atom"]]), "L_stock": float(ps["L"][w["atom"]]), "dF_spme": float(dsp[w["atom"]])})
        out["G-0.2"] = {"pass": bool(np.all(d2 <= lim)), "applies": True, "stock_ref": which, "max_ratio": float((d2 / lim).max()),
                        "n_over": int(np.sum(d2 > lim)), "worst_atom": w, "stock_trr_sha256": sha256(sref / "traj.trr"),
                        "oracle_eval": skey, "formula": "L_eng + L_stock + |F_spme - F_exact|",
                        "same_start": {"x_non_vsite_bitwise": ss["bitwise"], "lattice_images": ss["n_images"],
                                       "image_atoms": ss["atoms"], "box_bitwise": True, "max_vsite_dx_nm": float(dvs)}}
    kv = charge_line(entries, 0)
    if kv is None:
        out["G-0.4"] = {"pass": False, "error": "no unique step-0 GMX5X_CHARGE line"}
    else:
        c = g0_constants(o, sysm, kv)
        t = g0_telemetry(o, sysm, kv, fr.x.astype(np.float64), fr.box.astype(np.float64), pe["res"], a["tier"])
        fl = flags_check(entries, ctx["counter_bits"])
        out["G-0.4"] = {"pass": c["pass"] and t["pass"] and fl["pass"], "constants": c, "telemetry": t, "flags": fl}
    need(bool(a.get("rep")), f"{tag}: G-0.5 needs a repeat run (rep)")
    rep = ctx["res"](a["rep"])
    need(exit_code_of(rep) == 0, f"{tag}: repeat run failed")
    frr = frame_at(o, rep / "traj.trr", 0, ("x", "f", "box"))
    need(xbox_hash(frr) == xbox_hash(fr), f"{tag}: repeat run starts from different x/box")
    dd = np.linalg.norm(frr.f.astype(np.float64) - F, axis=1)
    out["G-0.5"] = {"pass": bool((dd / pe["L"]).max() < G05_FRACTION), "max_env_over_limit": float((dd / pe["L"]).max()),
                    "max_abs_dF": float(dd.max()), "bitwise": bool(np.array_equal(frr.f, fr.f)),
                    "rep_trr_sha256": sha256(rep / "traj.trr")}
    out["inputs"].update({"trr_sha256": sha256(trr), "energies_sha256": sha256(efile), "dump_sha256": sha256(dump),
                          "top_sha256": sha256(top), "xbox_sha256": xbox_hash(fr)})
    out["pass"] = all(out[k]["pass"] for k in ("G-0.1", "G-0.2", "G-0.4", "G-0.5"))
    return out


def g0_expected(ctx: dict) -> Tuple[set, set]:
    key = str(ctx["stock_g0"])
    if key in ctx.setdefault("_expected", {}):
        return ctx["_expected"][key]
    pos, ref = set(), set()
    for d in sorted(p for p in ctx["stock_g0"].iterdir() if p.is_dir()):
        for m in sorted(p for p in d.iterdir() if p.is_dir()):
            if d.name in REFUSAL_CODES:
                ref.add((d.name, m.name))
            else:
                for t in tiers_for(m / "probe.dump"):
                    pos.add((d.name, m.name, t))
    ctx["_expected"][key] = (pos, ref)
    return pos, ref


def expand_g0_roots(roots: Dict[str, str], ctx: dict) -> List[dict]:
    pos, ref = g0_expected(ctx)
    arms = []
    for gpu, root in roots.items():
        R = ctx["res"](root)
        for idd, mode, tier in sorted(pos):
            arms.append({"id": idd, "mode": mode, "tier": tier, "gpu": gpu, "run": str(R / idd / mode / tier / "1"),
                         "rep": str(R / idd / mode / tier / "2")})
        for idd, mode in sorted(ref):
            cand = [R / idd / mode / t / "1" for t in ("rf", "direct", "spme", "none")]
            arms.append({"id": idd, "mode": mode, "gpu": gpu, "run": str(next((c for c in cand if c.exists()), cand[0])),
                         "expect": {"refuse": REFUSAL_CODES[idd]}})
    return arms


def g0_coverage(items: List[dict], ctx: dict, gpus: List[str]) -> dict:
    pos, ref = g0_expected(ctx)
    got_p = {(i.get("id"), i.get("mode"), i.get("tier"), i.get("gpu")) for i in items if i.get("kind") == "positive"}
    got_r = {(i.get("id"), i.get("mode"), i.get("gpu")) for i in items if i.get("kind") == "refusal"}
    miss = [list(k) + [g] for g in gpus for k in sorted(pos) if tuple(list(k) + [g]) not in got_p]
    miss += [list(k) + ["refusal", g] for g in gpus for k in sorted(ref) if tuple(list(k) + [g]) not in got_r]
    return {"complete": not miss, "gpus": gpus, "expected_positive_per_gpu": len(pos),
            "expected_positive_id_mode": len({(a, b) for a, b, _ in pos}), "expected_refusal_per_gpu": len(ref),
            "n_missing": len(miss), "missing": miss[:100]}


# =================================================================================================
# G-1
# =================================================================================================
def g1_header(run: Path) -> dict:
    hdr = json.loads((run / "nb_pairs.json").read_text())
    o_ = hdr.get("orientation", "full")
    orient = {k: o_ for k, _ in SETS} if isinstance(o_, str) else dict(o_)
    need(all(orient.get(k) in ("half", "full") for k, _ in SETS), "nb_pairs.json: orientation must be half|full per set")
    hdr["orientation"] = orient
    hdr.setdefault("kind", "interaction")
    need(hdr["kind"] in ("interaction", "list"), "nb_pairs.json: kind must be interaction|list")
    need(hdr["kind"] == "interaction" or isinstance(hdr.get("radius_nm"), (int, float)), "nb_pairs.json: list kind needs radius_nm")
    need(isinstance(hdr.get("steps"), list) and hdr["steps"], "nb_pairs.json: steps required")
    return hdr


def category_mask(sysm, keys: np.ndarray, ek: np.ndarray, cat: str, in_sorted, lj_skip_zero: bool = False) -> np.ndarray:
    n = sysm.natoms
    if len(keys) == 0:
        return np.zeros(0, bool)
    exm = in_sorted(keys, ek)
    if cat == "lj":
        if not lj_skip_zero:
            return ~exm
        ti, tj = sysm.types[keys // n], sysm.types[keys % n]
        return ~exm & ((sysm.c6[ti, tj] != 0.0) | (sysm.c12[ti, tj] != 0.0))
    ch = (sysm.q[keys // n] != 0.0) & (sysm.q[keys % n] != 0.0)
    return ch if cat == "real" else (ch & exm)


def half_box_guard(box: np.ndarray, rmax: float, what: str) -> None:
    need(rmax < 0.5 * float(np.min(np.diag(box))), f"{what}: radius {rmax:.6g} nm reaches half the shortest box edge; "
         "the min-image G-1 audit is undefined there")


def charged_pairs_blocked(o, x: np.ndarray, box: np.ndarray, idx: np.ndarray, rmax: float, block: int = 64):
    """Pairs a < b of idx with FP64 min-image r < rmax (any radius up to half the box); global sorted keys and r."""
    half_box_guard(box, rmax, "real (i, j)")
    n_all = len(x)
    ks, rs = [], []
    xc = x[idx]
    M = len(idx)
    for r0 in range(0, M, block):
        r1 = min(M, r0 + block)
        d = o.min_image((xc[None, :, :] - xc[r0:r1, None, :]).reshape(-1, 3), box).reshape(r1 - r0, M, 3)
        r = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
        ii, jj = np.nonzero((np.arange(M)[None, :] > np.arange(r0, r1)[:, None]) & (r < rmax))
        ks.append(o.pair_keys(idx[ii + r0], idx[jj], n_all))
        rs.append(r[ii, jj])
    k = np.concatenate(ks) if ks else np.zeros(0, np.int64)
    r = np.concatenate(rs) if rs else np.zeros(0)
    order = np.argsort(k)
    return k[order], r[order]


def candidates(o, sysm, x, box, cat: str, radius: float, extra: float, ek: np.ndarray, skip0: bool):
    """Sorted keys and FP64 r of every pair of one category with r < radius + extra (correction: all charged exclusions)."""
    n = sysm.natoms
    if cat == "correction":
        ex = sysm.excl
        e = ex[(sysm.q[ex[:, 0]] != 0.0) & (sysm.q[ex[:, 1]] != 0.0)] if len(ex) else np.zeros((0, 2), np.int64)
        k = o.pair_keys(e[:, 0], e[:, 1], n)
        r = np.linalg.norm(o.min_image(x[e[:, 0]] - x[e[:, 1]], box), axis=1) if len(e) else np.zeros(0)
        order = np.argsort(k)
        return k[order], r[order]
    if cat == "real":
        idx = np.where(sysm.q != 0.0)[0]
        if len(idx) < 2:
            return np.zeros(0, np.int64), np.zeros(0)
        return charged_pairs_blocked(o, x, box, idx, radius + extra)
    i, j, _, r2, _ = o.pairs_within(x, box, radius + extra)
    k = o.pair_keys(i, j, n)
    cm = category_mask(sysm, k, ek, "lj", o.in_sorted, skip0)
    k, r = k[cm], np.sqrt(r2)[cm]
    order = np.argsort(k)
    return k[order], r[order]


def window_counts(r: np.ndarray, radius: float, eps: float, dlt: float, mult: int) -> Tuple[int, int, int]:
    I_m = mult * int(np.sum(r < radius - eps))
    E_m = mult * int(np.sum(np.abs(r - radius) <= eps))
    tol = mult * int(np.sum((np.abs(r - (radius - eps)) < dlt) | (np.abs(r - (radius + eps)) < dlt)))
    return I_m, E_m, tol


def set_check(o, sysm, x, box, ek, cand_k, cand_r, z, orient, cat, radius, edge, kind="interaction", list_radius=None,
              skip0: bool = False) -> dict:
    """Exact-once coverage of one exported i, j hit set (G-1.1, C5) against the FP64 candidates of its category."""
    n = sysm.natoms
    ei, ej = z["i"].astype(np.int64), z["j"].astype(np.int64)
    need(len(ei) == len(ej) and (len(ei) == 0 or (min(ei.min(), ej.min()) >= 0 and max(ei.max(), ej.max()) < n)),
         f"{cat}: indices out of range")
    req = cand_k[cand_r < radius - edge]
    edg = cand_k[np.abs(cand_r - radius) < edge]
    selfp = int(np.sum(ei == ej))
    keep = ei != ej
    ei, ej = ei[keep], ej[keep]
    uk = o.pair_keys(ei, ej, n)
    if orient == "half":
        uq, cnt = np.unique(uk, return_counts=True)
        dup_keys, asym = uq[cnt > 1], 0
    else:
        dq, dcnt = np.unique(ei * n + ej, return_counts=True)
        dup_keys = np.unique(o.pair_keys(dq[dcnt > 1] // n, dq[dcnt > 1] % n, n))
        lone = dq[~o.in_sorted(dq, np.unique(ej * n + ei))]
        lone_u = o.pair_keys(lone // n, lone % n, n)
        asym = int(np.sum(~o.in_sorted(lone_u, edg)))
        uq = np.unique(uk)
    miss = req[~o.in_sorted(req, uq)]
    cm = category_mask(sysm, uq, ek, cat, o.in_sorted, skip0)
    ok_k = o.in_sorted(uq, req) | o.in_sorted(uq, edg)
    if kind == "list":
        r_uq = np.linalg.norm(o.min_image(x[uq // n] - x[uq % n], box), axis=1) if len(uq) else np.zeros(0)
        buf = cm & (r_uq < list_radius + edge)
    else:
        buf = np.zeros(len(uq), bool)
    bad = ~(ok_k | buf)
    wrong_cat = int(np.sum(bad & ~cm))
    beyond = int(np.sum(bad & cm))
    gate_beyond = kind == "interaction"
    ok = len(miss) == 0 and len(dup_keys) == 0 and selfp == 0 and asym == 0 and wrong_cat == 0 and (beyond == 0 or not gate_beyond)
    return {"pass": bool(ok), "format": "ij", "radius_nm": radius, "edge_nm": edge, "required": int(len(req)),
            "edge_pairs": int(len(edg)), "hits": int(len(z["i"])), "missing": int(len(miss)), "duplicates": int(len(dup_keys)),
            "self_pairs": selfp, "asymmetric": asym, "wrong_category": wrong_cat, "beyond": beyond, "beyond_gated": gate_beyond,
            "missing_keys": miss[:20].tolist(), "duplicate_keys": dup_keys[:20].tolist()}


def real_bitset_check(o, sysm, x, box, z, radius: float, edge: float, eps: float, dlt: float, block: int = 64) -> dict:
    """PME real-space hits as a compact directed bit matrix over the charged atoms (ASTRA 1921), checked in blocks."""
    n = sysm.natoms
    half_box_guard(box, radius + max(edge, eps + dlt), "real_bits")
    charged = np.asarray(z["charged"]).astype(np.int64)
    need(np.array_equal(charged, np.where(sysm.q != 0.0)[0]), "real_bits: 'charged' differs from the topology's charged atoms")
    M = len(charged)
    bits = np.ascontiguousarray(np.asarray(z["real_bits"]).astype("<u4"))
    need(len(bits) == (M * M + 31) // 32, f"real_bits: length {len(bits)} != ceil(M*M/32) = {(M * M + 31) // 32}")
    by = bits.view(np.uint8)
    dup = np.asarray(z["duplicates"]).astype(np.int64) if "duplicates" in z.files else np.zeros(0, np.int64)
    need(len(dup) == 0 or (dup.min() >= 0 and dup.max() < M * M), "real_bits: duplicate ids out of range")
    xc = x[charged]
    miss = extra = selfp = hits = req_n = band_n = 0
    I_m = E_m = tol = 0
    miss_keys: List[int] = []
    extra_keys: List[int] = []
    for r0 in range(0, M, block):
        r1 = min(M, r0 + block)
        b0, b1 = r0 * M, r1 * M
        y0 = b0 >> 3
        ub = np.unpackbits(by[y0:(b1 + 7) >> 3], bitorder="little")
        sl = ub[b0 - 8 * y0: b0 - 8 * y0 + (b1 - b0)].reshape(r1 - r0, M).astype(bool)
        d = o.min_image((xc[None, :, :] - xc[r0:r1, None, :]).reshape(-1, 3), box).reshape(r1 - r0, M, 3)
        r = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
        off = np.arange(M)[None, :] != np.arange(r0, r1)[:, None]
        selfp += int(np.sum(sl & ~off))
        rq = off & (r < radius - edge)
        bd = off & (np.abs(r - radius) < edge)
        mm = rq & ~sl
        xx = off & sl & ~(rq | bd)
        miss += int(mm.sum())
        extra += int(xx.sum())
        req_n += int(rq.sum())
        band_n += int(bd.sum())
        hits += int(sl.sum())
        for arr, sink in ((mm, miss_keys), (xx, extra_keys)):
            if len(sink) < 20 and arr.any():
                a_, b_ = np.nonzero(arr)
                sink.extend(o.pair_keys(charged[a_ + r0], charged[b_], n)[:20 - len(sink)].tolist())
        I_m += int(np.sum(off & (r < radius - eps)))
        E_m += int(np.sum(off & (np.abs(r - radius) <= eps)))
        tol += int(np.sum(off & ((np.abs(r - (radius - eps)) < dlt) | (np.abs(r - (radius + eps)) < dlt))))
    dup_keys = np.unique(o.pair_keys(charged[dup // M], charged[dup % M], n)) if len(dup) else np.zeros(0, np.int64)
    ok = miss == 0 and extra == 0 and selfp == 0 and len(dup) == 0
    return {"pass": bool(ok), "format": "bitset", "radius_nm": radius, "edge_nm": edge, "M": M, "required_directed": req_n,
            "edge_directed": band_n, "hits": hits + int(len(dup)), "missing": miss, "duplicates": int(len(dup)), "self_pairs": selfp,
            "asymmetric": 0, "wrong_category": 0, "beyond": extra, "beyond_gated": True,
            "missing_keys": sorted(set(miss_keys)), "duplicate_keys": dup_keys[:20].tolist(), "extra_keys": sorted(set(extra_keys)),
            "counts": (I_m, E_m, tol)}


def mult_crosscheck(row: dict, sizes: Dict[str, int], counts: Dict[str, Tuple[int, int, int]], radius_ok: dict) -> dict:
    """C10: clean row; per set A = I + T, T <= E, A = exported hits, and I/E equal to the scorer's FP64 window counts
    (row eps; LJ and correction ljEps at the stock radius, real realEps at rcElec) within the boundary tolerance."""
    ok = row.get("clean") == "1" and all(row.get(k) == "0" for k in ("wrongType", "excludedLJ", "injected")) and radius_ok["pass"]
    det = {"clean": row.get("clean"), "wrongType": row.get("wrongType"), "excludedLJ": row.get("excludedLJ"),
           "injected": row.get("injected"), "rcElec": radius_ok}
    for cat in ("lj", "real", "correction"):
        I, E, T, A, m, xx, d = ints(row[cat], 7)
        I_m, E_m, tol = counts[cat]
        c_ok = (m == 0 and xx == 0 and d == 0 and A == I + T and T <= E and A == sizes.get(cat, -1)
                and abs(I - I_m) <= tol and abs(E - E_m) <= tol)
        det[cat] = {"row": [I, E, T, A, m, xx, d], "scorer_inside": I_m, "scorer_edge": E_m, "tolerance": tol,
                    "exported_hits": sizes.get(cat), "pass": bool(c_ok)}
        ok &= c_ok
    det["pass"] = bool(ok)
    return det


def rc_elec_of(sysm, row: Optional[dict], charge_kv: Optional[dict]) -> Tuple[Optional[float], dict]:
    rc = float(np.float32(sysm.ir["rcoulomb"]))
    vals = [num(v["rcElec"]) for v in (row, charge_kv) if v is not None and "rcElec" in v]
    if not vals:
        return None, {"pass": False, "error": "no rcElec (GMX5X_MULT or GMX5X_CHARGE) at this NS step"}
    rce = vals[0]
    same = all(abs(v - rce) <= 1e-6 * rce for v in vals)
    if sysm.ir["coulombtype"] == "Reaction-Field":
        ok = same and abs(rce - rc) <= 1e-6 * rc
        why = "RF rcElec must equal float32(rcoulomb)"
    else:
        ok = same and rce >= rc * (1 - 1e-6)
        why = "PME rcElec must be >= float32(rcoulomb) and agree between MULT and CHARGE"
    return rce, {"pass": bool(ok), "rcElec": rce, "rcoulomb_f32": rc, "sources_agree": same, "rule": why}


def g1_step(o, sysm, fr, run: Path, step: int, hdr: dict, row: Optional[dict], charge_kv: Optional[dict] = None) -> dict:
    x, box = fr.x.astype(np.float64), fr.box.astype(np.float64)
    n, rc = sysm.natoms, sysm.ir["rcoulomb"]
    ek = excl_keys(o, sysm)
    M = int(np.sum(sysm.q != 0.0))
    skip0 = bool(hdr.get("lj_skips_zero_params"))
    rce, rce_chk = rc_elec_of(sysm, row, charge_kv)
    eps = {"lj": float(row["ljEps"]) if row else 0.0, "real": float(row["realEps"]) if row else 0.0,
           "correction": float(row["ljEps"]) if row else 0.0}
    radius = {"lj": rc, "real": rce if rce is not None else rc, "correction": rc}
    out = {"step": step, "radius_nm": radius, "rcElec_check": rce_chk}
    sizes, counts = {}, {}
    for cat, stem in SETS:
        R = radius[cat]
        dlt = o.coord_delta(x, box, R)
        edge = o.EDGE_K * dlt
        half_box_guard(box, R + max(edge, eps[cat] + dlt), cat)
        p = run / f"{stem}_s{step}.npz"
        mult = 2 if hdr["orientation"][cat] == "full" else 1
        z = np.load(p) if p.exists() else None
        if cat == "real" and z is not None and "real_bits" in z.files:
            r_ = real_bitset_check(o, sysm, x, box, z, R, edge, eps[cat], dlt)
            counts[cat] = r_.pop("counts")
            sizes[cat] = r_["hits"]
            out[cat] = r_
            continue
        ck, cr = candidates(o, sysm, x, box, cat, R, max(edge, eps[cat] + dlt), ek, skip0 and cat == "lj")
        counts[cat] = window_counts(cr, R, eps[cat], dlt, mult)
        if z is None:
            out[cat] = {"pass": cat != "lj" and M == 0, "error": f"{p.name} missing"}
            sizes[cat] = 0
            continue
        sizes[cat] = int(len(z["i"]))
        out[cat] = set_check(o, sysm, x, box, ek, ck, cr, z, hdr["orientation"][cat], cat, R, edge,
                             hdr["kind"] if cat == "lj" else "interaction", hdr.get("radius_nm"), skip0 and cat == "lj")
    geo = charged_excl_geometry(o, sysm, x, box)
    ex = {"pass": True, "n_expected": geo["n"]}
    if geo["n"]:
        p = run / f"excl_pairs_s{step}.npz"
        if not p.exists():
            ex = {"pass": False, "error": f"{p.name} missing (system has charged exclusions)"}
        else:
            zz = np.load(p)
            k = o.pair_keys(zz["i"].astype(np.int64), zz["j"].astype(np.int64), n)
            cls = zz["cls"].astype(np.int64)
            kq, kc = np.unique(k, return_counts=True)
            want = o.pair_keys(geo["pairs"][:, 0], geo["pairs"][:, 1], n)
            order = np.argsort(want)
            ws, rs = want[order], geo["r"][order]
            pos = np.minimum(np.searchsorted(ws, k), len(ws) - 1)
            hit = ws[pos] == k
            r_of = np.where(hit, rs[pos], np.nan)
            far = 1 if sysm.ir["coulombtype"] == "Reaction-Field" else 2
            amb = np.abs(r_of - rc) < geo["edge_width"]
            wcls = np.where(r_of < rc, 0, far)
            bad = int(np.sum(hit & ~amb & (cls != wcls)) + np.sum(hit & amb & ~np.isin(cls, (0, far))))
            m_, e_ = int(np.sum(~o.in_sorted(ws, kq))), int(np.sum(~o.in_sorted(kq, ws)))
            ex = {"pass": m_ == 0 and e_ == 0 and int(np.sum(kc > 1)) == 0 and bad == 0, "n_expected": geo["n"],
                  "missing": m_, "extra": e_, "duplicates": int(np.sum(kc > 1)), "wrong_class": bad, "ge_rc": geo["ge_rc"],
                  "far_class": far}
    out["excl"] = ex
    out["mult"] = mult_crosscheck(row, sizes, counts, rce_chk) if row is not None else {
        "pass": False, "error": "no GMX5X_MULT row at this NS step"}
    out["pass"] = all(out[k]["pass"] for k in ("lj", "real", "correction", "excl", "mult"))
    return out


def score_g1_arm(o, a: dict, ctx: dict) -> dict:
    tag = arm_tag(a)
    check_expect(a.get("expect", "pass"), ())
    run = ctx["res"](a["run"])
    hdr = g1_header(run)
    steps = sorted(int(s) for s in hdr["steps"])
    if a.get("ns_steps"):
        want = sorted(int(s) for s in a["ns_steps"])
    else:
        need(int(hdr.get("nsteps", 0)) >= G1_MIN_STEPS and int(hdr.get("nstlist", 0)) > 0,
             f"{tag}: nb_pairs.json needs nsteps >= {G1_MIN_STEPS} and nstlist")
        want = list(range(0, int(hdr["nsteps"]) + 1, int(hdr["nstlist"])))
    missing_steps = sorted(set(want) - set(steps))
    dump, top = arm_dump_top(a, ctx)
    sysm = build_sysm(o, dump, top)
    entries = read_out(run)
    rows = {int(kv["step"]): kv for k, kv in entries if k == "MULT"}
    crow = {int(kv["step"]): kv for k, kv in entries if k == "CHARGE"}
    frames = {f.step: f for f in o.read_trr(run / "traj.trr") if f.x is not None and f.box is not None}
    per = []
    for s in steps:
        need(s in frames, f"{tag}: traj.trr lacks x/box at exported step {s}")
        per.append(g1_step(o, sysm, frames[s], run, s, hdr, rows.get(s), crow.get(s)))
    fl = flags_check(entries, ctx["counter_bits"])
    cap = capacity_check(entries, a["id"] in ctx.get("largest", ()) or bool(a.get("largest")))
    rf = sysm.ir["coulombtype"] == "Reaction-Field"
    g11 = all(p["lj"]["pass"] and p["real"]["pass"] and p["correction"]["pass"] and p["mult"]["pass"] for p in per)
    charged = bool(np.any(sysm.q != 0.0))
    miss_charge = [s for s in sorted({0, int(hdr.get("nsteps", 0))}) if s not in crow] if charged else []
    out = {"tag": tag, "id": a["id"], "mode": a["mode"], "tier": a.get("tier"), "gpu": a.get("gpu"), "kind": "positive",
           "G-1.1": {"pass": bool(g11 and not missing_steps and not miss_charge), "missing_ns_steps": missing_steps,
                     "ns_steps": len(want), "charge_rows_missing": miss_charge,
                     "rcElec_overlaps": sum(1 for s in steps if s in crow)},
           ("G-1.2" if rf else "G-1.3"): {"pass": all(p["excl"]["pass"] for p in per)},
           "G-1.4": {"pass": fl["pass"] and cap["pass"], "flags": fl, "capacity": cap},
           "steps": per, "inputs": {"trr_sha256": sha256(run / "traj.trr"), "dump_sha256": sha256(dump)}}
    out["pass"] = all(out[k]["pass"] for k in ("G-1.1", "G-1.2" if rf else "G-1.3", "G-1.4"))
    return out


def plant_pair(entries, kind: str) -> Tuple[int, int]:
    pl = [kv for k, kv in entries if k == "PLANT"]
    need(len(pl) == 1 and pl[0].get("kind") == kind, f"expected one GMX5X_PLANT kind={kind} line")
    return int(pl[0]["i"]), int(pl[0]["j"])


def score_control(o, osha, c: dict, ctx: dict) -> dict:
    name = c.get("name")
    need(name in CONTROL_CODES or name in CONTROL_PLANT or name == "N11", f"unknown control {name!r}")
    out = {"tag": f"control-{name}-{c.get('mode', '')}-{c.get('gpu', '')}", "name": name, "mode": c.get("mode"),
           "gpu": c.get("gpu"), "kind": "control"}
    if name in CONTROL_CODES:
        need(c.get("kind") == "refusal" and c.get("code") == CONTROL_CODES[name], f"{name}: must be refusal {CONTROL_CODES[name]}")
        r = score_refusal(o, ctx["res"](c["run"]), c["code"], {})
        out.update(r)
        out["detected"] = r["pass"]
    elif name in CONTROL_PLANT:
        kind = CONTROL_PLANT[name]
        need(c.get("kind") == "plant", f"{name}: kind must be plant")
        det = True
        if name in ("N8", "N10"):
            run = ctx["res"](c["g0_run"])
            i, j = plant_pair(read_out(run), kind)
            dump, top = arm_dump_top(c, ctx)
            odir, _ = oracle_eval(o, osha, dump, top, run / "traj.trr", 0, ctx["cache"])
            pe = limit_parts(o, odir, "engine")
            F = frame_at(o, run / "traj.trr", 0, ("f",)).f.astype(np.float64)
            ratio = np.linalg.norm(F - pe["Fref"], axis=1) / pe["L"]
            over = sorted(int(k) for k in np.where(ratio > 1.0)[0])
            ok = over == sorted({i, j})
            out["G-0.1"] = {"detected": ok, "planted": [i, j], "over_limit_atoms": over[:20],
                            "ratio_planted": [float(ratio[i]), float(ratio[j])]}
            det &= ok
        if name in ("N8", "N9"):
            run = ctx["res"](c["g1_run"])
            entries = read_out(run)
            i, j = plant_pair(entries, kind)
            hdr = g1_header(run)
            dump, top = arm_dump_top(c, ctx)
            sysm = build_sysm(o, dump, top)
            s = int(sorted(hdr["steps"])[0])
            rows = {int(kv["step"]): kv for k, kv in entries if k == "MULT"}
            r = g1_step(o, sysm, frame_at(o, run / "traj.trr", s, ("x", "box")), run, s, hdr, rows.get(s))
            key = int(min(i, j) * sysm.natoms + max(i, j))
            pair_ok = (not r["real"]["pass"]) and key in (r["real"]["missing_keys"] if kind == "omission" else r["real"]["duplicate_keys"])
            out["G-1.1"] = {"detected": bool(pair_ok), "planted_key": key, "real": {k: r["real"].get(k) for k in ("missing", "duplicates")},
                            "mult_row_flags_defect": not r["mult"]["pass"]}
            det &= pair_ok
        out["detected"] = bool(det)
    else:
        need(c.get("kind") == "stretched" and int(c.get("counter", -1)) == 1, "N11: kind stretched, counter 1")
        dump, _ = arm_dump_top(c, ctx)
        arm = dict(c, tier=c.get("tier") or tiers_for(dump)[0], expect="pass")
        arm.setdefault("rep", c["run"])
        arm.pop("kind", None)
        arm.pop("name", None)
        r = score_g0_arm(o, osha, arm, ctx)
        t = r["G-0.4"].get("telemetry", {})
        ok = r["G-0.1"]["pass"] and t.get("engine_beyond") == 1 and t.get("oracle_ge_rc") == 1
        out.update({"detected": bool(ok), "G-0.1": r["G-0.1"]["pass"], "telemetry": t,
                    "semantics": "RF dropped" if "rf" in str(c.get("mode")) else "PME interacting"})
    out["pass"] = bool(out["detected"])
    return out


def control_coverage(items: List[dict], gpus: List[str]) -> dict:
    miss = []
    for g in gpus:
        got: Dict[str, set] = {}
        for i in items:
            if i.get("kind") == "control" and i.get("pass") and i.get("gpu") == g:
                got.setdefault(i["name"], set()).add(str(i.get("mode")))
        miss += [f"{nm}@{g}" for nm in list(CONTROL_CODES) + list(CONTROL_PLANT) if nm not in got]
        n11 = got.get("N11", set())
        miss += [f"N11-{m}@{g}" for m in ("rf", "pme") if not any(v.startswith(m) for v in n11)]
    return {"complete": not miss, "gpus": gpus, "missing_or_undetected": miss}


def expand_g1_roots(roots: Dict[str, str], ctx: dict) -> List[dict]:
    pos, _ = g0_expected(ctx)
    arms = []
    for gpu, root in roots.items():
        R = ctx["res"](root)
        for idd, mode, tier in sorted(pos):
            arms.append({"id": idd, "mode": mode, "tier": tier, "gpu": gpu, "run": str(R / idd / mode / tier)})
    return arms


# =================================================================================================
# G-2
# =================================================================================================
def env_gate_forces(F_test: np.ndarray, F_ref0: np.ndarray, F_null: List[np.ndarray]) -> dict:
    need(len(F_null) >= 3, "G-2.2 envelope needs a null of >= 3 runs")
    env = max(float(np.linalg.norm(F_null[a] - F_null[b], axis=1).max()) for a in range(len(F_null)) for b in range(a + 1, len(F_null)))
    floor = ENV_ULP * U32F * float(np.linalg.norm(F_ref0, axis=1).max()) + 1e-5
    dev = np.linalg.norm(F_test - F_ref0, axis=1)
    lim = ENV_K * max(env, floor)
    return {"pass": float(dev.max()) <= lim, "max_dev": float(dev.max()), "argmax": int(dev.argmax()),
            "envelope": env, "floor": floor, "limit": lim, "null_runs": len(F_null)}


def env_gate_scalar(v_test: float, v_null: List[float], floor: float) -> dict:
    env = max(abs(v_null[a] - v_null[b]) for a in range(len(v_null)) for b in range(a + 1, len(v_null)))
    lim = ENV_K * max(env, floor)
    dev = abs(v_test - v_null[0])
    return {"pass": dev <= lim, "dev": dev, "envelope": env, "floor": floor, "limit": lim}


def rmsd_min_image(xa: np.ndarray, xb: np.ndarray, box: np.ndarray) -> float:
    L = np.diag(box).astype(np.float64)
    d = xa - xb
    d -= np.round(d / L) * L
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def horizon_test(X: List[Dict[int, np.ndarray]], boxes: Dict[int, np.ndarray], restart_index: int) -> dict:
    R1 = len(X)
    need(R1 >= NULL_MIN + 1, f"G-2.3 needs >= {NULL_MIN} null runs plus the restart (C1); got {R1} runs")
    stat = np.zeros(R1)
    per = {}
    for h in sorted(boxes):
        D = np.zeros((R1, R1))
        for a in range(R1):
            for b in range(a + 1, R1):
                D[a, b] = D[b, a] = rmsd_min_image(X[a][h], X[b][h], boxes[h])
        md = D.sum(1) / (R1 - 1)
        per[str(h)] = {"restart_mean_rmsd": float(md[restart_index]), "median_mean_rmsd": float(np.median(md)),
                       "p": int(np.sum(md >= md[restart_index])) / R1}
        stat += np.log(np.maximum(md, 1e-12))
    p = int(np.sum(stat >= stat[restart_index])) / R1
    return {"pass": p >= HORIZON_ALPHA, "p": p, "runs": R1, "per_horizon": per,
            "statistic": "mean over horizons of log(mean rms dx to the other runs)"}


# C22(a) section 8.10(a) G-2.3 v2 (NEON 0046, ratified pre-data)
G23_V2_RULE = "section 8.10(a) G-2.3 v2 (NEON 0046)"
G23_V2_NULLS = 20
G23_V2_RUNS = 22
G23_V2_HORIZON = 5000
G23_V2_ALPHA = 0.01
G23_V2_POWER_ALPHA = 0.01
G23_V2_GRID = 1e-4
G23_V1_LABEL = "REPORTED_V1_NOT_GATED (section 8.10(a))"
_G23_NULL_CACHE: Dict[tuple, np.ndarray] = {}


def g23_pairsum_counts(m: int = G23_V2_RUNS) -> List[int]:
    """cnt[t] = number of 2-subsets of {1..m} whose ranks sum to t: the exact null law of the two restarts' rank sum when
    all m runs are exchangeable."""
    cnt = [0] * (2 * m + 1)
    for i in range(1, m + 1):
        for j in range(i + 1, m + 1):
            cnt[i + j] += 1
    return cnt


def g23_ranks(md: np.ndarray, restarts: Tuple[int, int]) -> Tuple[int, int]:
    """Ranks from the top (1 = largest mean distance) of the two restarts among all runs; ties count against the
    restarts (a restart is ordered before every run with an equal mean distance)."""
    md = np.asarray(md, dtype=np.float64)
    need(bool(np.all(np.isfinite(md))), "G-2.3 v2: non-finite mean distance")
    late = np.ones(len(md), dtype=np.int64)
    late[list(restarts)] = 0
    order = np.lexsort((late, -md))
    pos = np.empty(len(md), dtype=np.int64)
    pos[order] = np.arange(1, len(md) + 1)
    return int(pos[restarts[0]]), int(pos[restarts[1]])


def g23_seam_p(R: int, m: int = G23_V2_RUNS) -> Tuple[int, float]:
    """p_s = #{2-subsets of {1..m} with rank sum <= R} / C(m, 2): exact, minimum 1/C(m, 2)."""
    num = int(sum(g23_pairsum_counts(m)[:R + 1]))
    return num, num / (m * (m - 1) // 2)


def g23_fisher_null(k: int, up: bool, m: int = G23_V2_RUNS, grid: float = G23_V2_GRID) -> np.ndarray:
    """Exact null law of Fisher's X = -2 sum ln p_s over k exchangeable seams: the k-fold convolution of the per-seam law
    of -2 ln p_s with every value rounded up (conservative) or down to the grid; array index = X / grid."""
    key = (k, up, m, grid)
    if key not in _G23_NULL_CACHE:
        cnt = g23_pairsum_counts(m)
        tot = m * (m - 1) // 2
        cum = np.cumsum(cnt)
        rnd = math.ceil if up else math.floor
        vals = {t: int(rnd(-2.0 * math.log(cum[t] / tot) / grid)) for t in range(len(cnt)) if cnt[t]}
        dist = np.ones(1)
        for _ in range(k):
            new = np.zeros(len(dist) + max(vals.values()))
            for t, v in vals.items():
                new[v:v + len(dist)] += (cnt[t] / tot) * dist
            dist = new
        _G23_NULL_CACHE[key] = dist
    return _G23_NULL_CACHE[key]


def g23_fisher(ps: List[float], m: int = G23_V2_RUNS, grid: float = G23_V2_GRID) -> dict:
    """Fisher combination of exact seam p-values: X = -2 sum ln p_s; p_family = P(X' >= X) under the exact discrete null
    with the values rounded up to the grid (the conservative decision value); p_family_lower rounds them down."""
    need(len(ps) >= 1, "G-2.3 v2: a family needs at least one seam")
    X = float(-2.0 * sum(math.log(p) for p in ps))
    idx = int(math.ceil(X / grid - 1e-9))
    out = {"seams": len(ps), "fisher_X": X}
    for name, up in (("p_family", True), ("p_family_lower", False)):
        dist = g23_fisher_null(len(ps), up, m, grid)
        out[name] = float(dist[idx:].sum()) if idx < len(dist) else 0.0
    return out


def g2_first_step_census(frames: list) -> dict:
    """N+1 bitwise census (reported, section 8.10(a)): per field present in every run, the number of atoms whose bits
    differ between two runs; runs 0..19 are the nulls, 20 append and 21 noappend."""
    out = {}
    for fld in ("x", "v", "f"):
        arrs = [None if fr is None else getattr(fr, fld, None) for fr in frames]
        if any(v is None for v in arrs):
            out[fld] = "absent"
            continue
        need(len({np.shape(v) for v in arrs}) == 1, f"G-2.3 v2 census: step N+1 {fld} arrays differ in shape")
        bits = []
        for v in arrs:
            v = np.ascontiguousarray(v)
            bits.append(v.view(np.uint32 if v.dtype == np.float32 else np.uint64).reshape(len(v), -1))

        def nd(i, j):
            return int(np.any(bits[i] != bits[j], axis=1).sum())
        nn = [nd(i, j) for i in range(G23_V2_NULLS) for j in range(i + 1, G23_V2_NULLS)]
        rn = {w: [nd(k, i) for i in range(G23_V2_NULLS)] for w, k in (("append", G23_V2_NULLS), ("noappend", G23_V2_NULLS + 1))}
        out[fld] = {"null_null": {"pairs": len(nn), "min": min(nn), "median": float(np.median(nn)), "max": max(nn)},
                    "restart_null": {w: {"median": float(np.median(v)), "min": min(v), "max": max(v), "per_null": v}
                                     for w, v in rn.items()},
                    "append_noappend": nd(G23_V2_NULLS, G23_V2_NULLS + 1)}
    return out


def g23_v2_seam(o, a: dict, null: dict, rss: dict, ctx: dict, gated: bool) -> dict:
    """Section 8.10(a) seam statistic: 22 runs (20 nulls, append, noappend); md_i = mean rmsd_min_image (box of null-00)
    to the other 21 runs; R = the restarts' rank sum from the top; p_s exact; gated at N+5000 only (others reported)."""
    res = ctx["res"]
    N = int(a["N"])
    hs = sorted(int(h) for h in a.get("horizons", [100, 1000, 5000]))
    need(G23_V2_HORIZON in hs, f"G-2.3 v2 needs x at N+{G23_V2_HORIZON} (section 8.10(a))")
    trrs = list(null.get("trrs", []))
    need(len(trrs) == G23_V2_NULLS, f"G-2.3 v2 needs exactly {G23_V2_NULLS} in-memory CANON nulls (22 runs per seam, "
                                    f"section 8.10(a)); got {len(trrs)}")
    paths = [res(p) for p in trrs] + [res(rss[w]["trr"]) for w in ("append", "noappend")]
    need(len({str(Path(p).resolve()) for p in paths}) == G23_V2_RUNS, "G-2.3 v2: the 22 runs must be 22 distinct TRR files")
    X, boxes, first = [], {}, []
    for p in paths:
        frs = {f.step: f for f in o.read_trr(p)}
        need(all((N + h) in frs and frs[N + h].x is not None and frs[N + h].box is not None for h in hs),
             f"{Path(p).name} lacks x/box at steps N+{hs}")
        X.append({h: frs[N + h].x.astype(np.float64) for h in hs})
        for h in hs:
            boxes.setdefault(h, frs[N + h].box.astype(np.float64))
        first.append(frs.get(N + 1))
    iu = np.triu_indices(G23_V2_NULLS, 1)
    tot = G23_V2_RUNS * (G23_V2_RUNS - 1) // 2
    per = {}
    for h in hs:
        D = np.zeros((G23_V2_RUNS, G23_V2_RUNS))
        for i in range(G23_V2_RUNS):
            for j in range(i + 1, G23_V2_RUNS):
                D[i, j] = D[j, i] = rmsd_min_image(X[i][h], X[j][h], boxes[h])
        md = D.sum(1) / (G23_V2_RUNS - 1)
        ra, rn = g23_ranks(md, (G23_V2_NULLS, G23_V2_NULLS + 1))
        num, p = g23_seam_p(ra + rn)
        per[str(h)] = {"rank_append": ra, "rank_noappend": rn, "R": ra + rn, "p": p, "p_count": f"{num}/{tot}",
                       "gated": bool(gated and h == G23_V2_HORIZON), "md_append": float(md[G23_V2_NULLS]),
                       "md_noappend": float(md[G23_V2_NULLS + 1]), "md_null_median": float(np.median(md[:G23_V2_NULLS])),
                       "d_append_noappend": float(D[G23_V2_NULLS, G23_V2_NULLS + 1]),
                       "d_null_pair_median": float(np.median(D[:G23_V2_NULLS, :G23_V2_NULLS][iu]))}
    g = per[str(G23_V2_HORIZON)]
    return {"rule": G23_V2_RULE, "gated": bool(gated), "label": "R1_FAMILY_MEMBER" if gated else "NO_R1_POWER_CONTROL",
            "runs": G23_V2_RUNS, "horizon": G23_V2_HORIZON, "R": g["R"], "p": g["p"], "per_horizon": per,
            "first_step_census": g2_first_step_census(first)}


def score_restart(o, a: dict, which: str, rs: dict, null: Optional[dict], ctx: dict, gated: bool) -> dict:
    res = ctx["res"]
    N = int(a["N"])
    out = {}
    if null:
        trrs = [res(p) for p in null["trrs"]]
        F_null = [frame_at(o, p, N + 1, ("f",)).f.astype(np.float64) for p in trrs]
        fr_r = frame_at(o, res(rs["trr"]), N + 1, ("f", "box"))
        g22 = {"forces": env_gate_forces(fr_r.f.astype(np.float64), F_null[0], F_null)}
        en_null = [energies_at(o, res(p), null.get("time_ps")) for p in null["energies"]]
        er = energies_at(o, res(rs["energies"]), null.get("time_ps"))
        V = abs(float(np.linalg.det(fr_r.box.astype(np.float64))))
        terms = {}
        for t in sorted(set(er).intersection(*[set(e) for e in en_null])):
            floor = (PFLOOR_BAR if t.startswith("Pres") else PFLOOR_BAR * V / (2.0 * PRESFAC) if t.startswith("Vir-")
                     else ENV_ULP * U32F * abs(en_null[0][t]) + 1e-6)
            terms[t] = env_gate_scalar(er[t], [e[t] for e in en_null], floor)
        need(any(t.startswith("Vir-") for t in terms), f"{which}: G-2.2 needs the virial at step N+1")
        g22["energies"] = terms
        g22["pass"] = bool(g22["forces"]["pass"] and all(v["pass"] for v in terms.values()))
        g22["gated"] = gated
        out["G-2.2"] = g22
        hs = [int(h) for h in a.get("horizons", [100, 1000, 5000])]
        X, boxes = [], {}
        for p in trrs + [res(rs["trr"])]:
            frs = {f.step: f for f in o.read_trr(p) if f.x is not None and f.box is not None}
            need(all((N + h) in frs for h in hs), f"{p.name} lacks x at steps N+{hs}")
            X.append({h: frs[N + h].x.astype(np.float64) for h in hs})
            for h in hs:
                boxes.setdefault(h, frs[N + h].box.astype(np.float64))
        out["G-2.3"] = dict(horizon_test(X, boxes, len(X) - 1), gated=False, label=G23_V1_LABEL)   # C22a: reported only
    else:
        need(not gated, f"{which}: R1 arms need the K = 20 in-memory CANON null")
    outs, cont = rs.get("outputs", {}), {}
    strides = a.get("strides", {})
    for kind in ("trr", "xtc", "edr_xvg"):
        files = [res(p) for p in outs.get(kind, [])]
        if not files:
            continue
        if kind == "trr":
            parts = [[f.step for f in o.read_trr(p)] for p in files]
        elif kind == "xtc":
            parts = [read_xtc_steps(p) for p in files]
        else:
            dt = float(a["dt"])
            parts = [[int(round(t / dt)) for t in read_xvg(o, p)["time"]] for p in files]
        key = {"edr_xvg": "edr"}.get(kind, kind)
        need(key in strides, f"{which}: strides.{key} required for G-2.4")
        cont[kind] = continuity_rule(parts, int(strides[key]), N, int(a["final_step"]))
    need(bool(cont), f"{which}: G-2.4 needs outputs")
    out["G-2.4"] = {"pass": all(c["pass"] for c in cont.values()), "outputs": cont}
    if not gated:
        for k in ("G-2.2", "G-2.3"):
            if k in out:
                out[k]["label"] = "UNPAIRED_DIAGNOSTIC"
    keys = ["G-2.4"] + (["G-2.2"] if gated else [])
    out["pass"] = all(out[k]["pass"] for k in keys)
    return out


def score_g2_arm(o, a: dict, ctx: dict) -> dict:
    res = ctx["res"]
    N, r1 = int(a["N"]), bool(a.get("r1"))
    need(r1 or N == 50, "no-R1 restarts are defined on-NS only (N = 50)")
    tag = f"{a['id']}-{a['mode']}-N{N}-{'r1' if r1 else 'noR1'}"
    out = {"tag": tag, "id": a["id"], "mode": a["mode"], "N": N, "r1": r1, "kind": "restart"}
    rows = []
    for s in a.get("state_pairs", []):
        pa, pb = res(s["a"]), res(s["b"])
        need(pa.exists() and pb.exists() and pa.stat().st_size > 0, f"{tag}: state blob missing or empty ({s['what']})")
        rows.append({"what": s["what"], "a_sha256": sha256(pa), "b_sha256": sha256(pb), "equal": sha256(pa) == sha256(pb)})
    have = {r["what"] for r in rows}
    out["G-2.1"] = {"pass": set(G2_LABELS[r1]) <= have and all(r["equal"] for r in rows if r["what"] in G2_LABELS[r1]),
                    "pairs": rows, "missing_labels": sorted(set(G2_LABELS[r1]) - have)}
    diag = []
    for s in a.get("diagnostics", []):
        pa, pb = res(s["a"]), res(s["b"])
        diag.append({"what": s["what"], "equal": pa.exists() and pb.exists() and sha256(pa) == sha256(pb)})
    out["diagnostics"] = diag
    null = a.get("null")
    if r1:
        need(bool(null) and len(null.get("trrs", [])) >= NULL_MIN and len(null.get("energies", [])) >= NULL_MIN,
             f"{tag}: R1 arms need K >= {NULL_MIN} in-memory CANON continuations (trrs and energies)")
    rss = a.get("restarts", {})
    need(set(rss) == {"append", "noappend"}, f"{tag}: restarts must be append and noappend")
    for which in ("append", "noappend"):
        out[which] = score_restart(o, a, f"{tag}-{which}", rss[which], null, ctx, gated=r1)
    if null:
        out["G-2.3_v2"] = g23_v2_seam(o, a, null, rss, ctx, gated=r1)
    out["pass"] = bool(out["G-2.1"]["pass"] and out["append"]["pass"] and out["noappend"]["pass"])
    return out


def g2_coverage(items: List[dict]) -> dict:
    miss = []
    for pat, mode in G2_REQUIRED:
        for N, r1 in ((7, True), (50, True), (50, False)):
            if not any(i.get("kind") == "restart" and fnmatch.fnmatch(str(i.get("id")), pat) and i.get("mode") == mode
                       and i.get("N") == N and i.get("r1") == r1 for i in items):
                miss.append(f"{pat}-{mode}-N{N}-{'r1' if r1 else 'noR1'}")
    return {"complete": not miss, "missing": miss}


def g23_family(arms: List[dict], items: List[dict]) -> dict:
    """Section 8.10(a): the one G-2.3 decision of a scope (a gate item). Fisher over every gated R1 seam: PASS iff
    p_family >= G23_V2_ALPHA at N+5000; the same statistic over the no-R1 seams (each with its paired R1 null) must give
    p_family < G23_V2_POWER_ALPHA, else INCONCLUSIVE; an R1 arm without the statistic makes it INCOMPLETE. The family p
    at the other horizons is reported, not gated."""
    need(len(items) >= len(arms), "G-2.3 v2: one scored item per arm is required")
    seen, rows, missing = set(), {"R1": [], "noR1": []}, {"R1": [], "noR1": []}
    for arm, it in zip(arms, items):
        r1 = bool(arm.get("r1"))
        key = (str(arm.get("id")), str(arm.get("mode")), str(arm.get("N")), r1)
        need(key not in seen, f"G-2.3 v2: seam {key[0]}-{key[1]}-N{key[2]}-{'r1' if r1 else 'noR1'} is listed twice "
                              "(each seam enters the family once)")
        seen.add(key)
        grp = "R1" if r1 else "noR1"
        v2 = it.get("G-2.3_v2")
        if isinstance(v2, dict):
            rows[grp].append((str(it.get("tag")), v2))
        else:
            missing[grp].append(str(it.get("tag")))
    H = str(G23_V2_HORIZON)
    fam = {}
    for grp, lst_ in rows.items():
        per = {}
        for h in sorted({h for _, v in lst_ for h in v["per_horizon"]}, key=int):
            ps = [v["per_horizon"][h]["p"] for _, v in lst_ if h in v["per_horizon"]]
            if len(ps) == len(lst_):
                per[h] = dict(g23_fisher(ps), gated=bool(h == H and grp == "R1"), power_check=bool(h == H and grp == "noR1"))
        fam[grp] = {"seams": [t for t, _ in lst_], "missing_statistic": missing[grp], "per_horizon": per,
                    "seam_p": {t: v["per_horizon"][H]["p"] for t, v in lst_ if H in v["per_horizon"]}}
    r1h, pwh = fam["R1"]["per_horizon"].get(H), fam["noR1"]["per_horizon"].get(H)
    decision = None if r1h is None else ("PASS" if r1h["p_family"] >= G23_V2_ALPHA else "FAIL")
    power = bool(rows["noR1"]) and not missing["noR1"] and pwh is not None and pwh["p_family"] < G23_V2_POWER_ALPHA
    verdict = "INCOMPLETE" if (missing["R1"] or decision is None) else (decision if power else "INCONCLUSIVE")
    return {"tag": "G-2.3-v2-family", "kind": "family", "rule": G23_V2_RULE, "verdict": verdict, "pass": verdict == "PASS",
            "r1_decision": decision, "power_established": bool(power), "alpha": G23_V2_ALPHA,
            "power_alpha": G23_V2_POWER_ALPHA, "horizon": G23_V2_HORIZON,
            "p_family": None if r1h is None else r1h["p_family"], "p_power": None if pwh is None else pwh["p_family"],
            "families": fam}


# =================================================================================================
# G-3
# =================================================================================================
THERMO_MAP = {"conserved": "Conserved En.", "etot": "Total Energy", "epot": "Potential", "ekin": "Kinetic En.",
              "T": "Temperature", "P": "Pressure", "Pxx": "Pres-XX", "Pyy": "Pres-YY", "Pzz": "Pres-ZZ",
              "Vxx": "Vir-XX", "Vyy": "Vir-YY", "Vzz": "Vir-ZZ", "Lx": "Box-X", "Ly": "Box-Y", "Lz": "Box-Z", "V": "Volume"}
DRIFT_MIN_ROWS = 50
STAT_WINDOW_PS = 500.0
STAT_BLOCKS = 5
EQUIL_MIN_PS, EQUIL_MAX_PS = 1998.0, 4002.0
# C21 (validation spec section 8.9, NEON 2323 ratified pre-data; calibration receipt 88c269da from the SC13 stock 1 us)
STAT_V2_RULE = "section 5.1 v2 (validation spec section 8.9, NEON 2323)"
STAT_V2_T4 = 4.604094871349992          # t(4) 0.995 quantile: alpha = 1 % per pressure dimension
STAT_V2_ROWS_PS = 100.0                 # semi-iso box rows at t_end - k * 100 ps, k = 0..5 (the stock EDR geometry)
STAT_V2_NROWS = 6
STAT_V2_ROW_TOL_PS = 1e-3
STAT_V2_SEMI_BOUNDS = {"MEM_NEUT_SC13": ("semi_iso_SC13_calibrated", {"L_xy": 0.0054, "L_z": 0.0103}),   # stock q99.5 each
                       "MEM_POPC_POPG_Q4": ("semi_iso_C3_gross_screen", {"L_xy": 0.05, "L_z": 0.05})}    # no stock null exists
STAT_V2_STOCK_PINS = {"windows": 9996, "fail_L_z": 48, "fail_L_xy": 48, "fail_either": 73, "ramp_2pct_fail_L_z": 9959,
                      "procedure_SC13": 0.0007783188595522564}
# held Scope 2 SC13 rows (scope2_s89_g23 ed7862c2, MEM_NEUT_SC13/none merged GMX5X_THERMO at steps 50k/100k/150k/200k)
STAT_V2_HELD_ROWS = {
    1000.0: {'Conserved En.': -289493.59375, 'Total Energy': -300253.65625, 'Potential': -368750.90625, 'Kinetic En.': 68497.2265625,
             'Temperature': 301.19085693359375, 'Pressure': -45.343509674072266, 'Pres-XX': -24.791362762451172,
             'Pres-YY': -25.969192504882812, 'Pres-ZZ': -85.26998138427734, 'Vir-XX': 24493.884765625, 'Vir-YY': 24746.1953125,
             'Vir-ZZ': 27865.71875, 'Box-X': 13.880825996398926, 'Box-Y': 13.880825996398926, 'Box-Z': 10.907949447631836,
             'Volume': 2101.714599609375},
    2000.0: {'Conserved En.': -276946.5625, 'Total Energy': -300366.46875, 'Potential': -369479.125, 'Kinetic En.': 69112.671875,
             'Temperature': 303.89703369140625, 'Pressure': 14.61585521697998, 'Pres-XX': 21.5006046295166,
             'Pres-YY': 34.57042694091797, 'Pres-ZZ': -12.223467826843262, 'Vir-XX': 21945.53125, 'Vir-YY': 21242.48828125,
             'Vir-ZZ': 23155.0625, 'Box-X': 13.840951919555664, 'Box-Y': 13.840951919555664, 'Box-Z': 10.950087547302246,
             'Volume': 2097.7294921875},
    3000.0: {'Conserved En.': -264545.8125, 'Total Energy': -299276.09375, 'Potential': -368962.8125, 'Kinetic En.': 69686.703125,
             'Temperature': 306.421142578125, 'Pressure': 15.867571830749512, 'Pres-XX': -15.115100860595703,
             'Pres-YY': 44.3997688293457, 'Pres-ZZ': 18.31804656982422, 'Vir-XX': 24289.72265625, 'Vir-YY': 20626.580078125,
             'Vir-ZZ': 21758.916015625, 'Box-X': 13.82394027709961, 'Box-Y': 13.82394027709961, 'Box-Z': 10.994229316711426,
             'Volume': 2101.01171875},
    4000.0: {'Conserved En.': -252017.375, 'Total Energy': -298881.125, 'Potential': -368750.3125, 'Kinetic En.': 69869.1640625,
             'Temperature': 307.22344970703125, 'Pressure': 42.46134567260742, 'Pres-XX': 68.20143127441406,
             'Pres-YY': 43.152862548828125, 'Pres-ZZ': 16.029741287231445, 'Vir-XX': 19076.392578125, 'Vir-YY': 20806.64453125,
             'Vir-ZZ': 21939.107421875, 'Box-X': 13.856064796447754, 'Box-Y': 13.856064796447754, 'Box-Z': 10.927462577819824,
             'Volume': 2097.96923828125}}
NVT_NO_PRESSURE = ("Pressure", "Pres-XX", "Pres-YY", "Pres-ZZ", "Volume", "Box-X", "Box-Y", "Box-Z", "Density", "APL")
# G-3 census pre-registered in validation spec section 8.4 (C19): every row below must be present and pass.
G3_START_REQUIRED = (("Q1_PURE_PLUS", "rf"), ("Q1_PURE_PLUS", "pme"), ("MEM_NEUT_SC13", "rf"), ("MEM_POPC_POPG_Q4", "rf"),
                     ("MEM_POPC_POPG_Q4", "pme"), ("GEMINI_Q4_PURE", "rf"), ("GEMINI_Q4_PURE", "pme"), ("GEMINI_M16384", "rf"),
                     ("GEMINI_M16384", "pme"))
G2_ONLY_STARTS = (("Q1_BINARY_PM", "rf"), ("Q1_BINARY_PM", "pme"), ("TYPES_32", "rf"))   # NEON 2012 (pme = direct tier)
G3_DRIFT_MODELS = {"Q1_PURE_PLUS": ("rf", "pme-direct", "pme-spme"), "MEM_NEUT_SC13": ("rf",),
                   "MEM_POPC_POPG_Q4": ("rf", "pme-direct", "pme-spme"), "GEMINI_Q4_PURE": ("rf", "pme-direct", "pme-spme"),
                   "GEMINI_M16384": ("rf", "pme-spme")}
G3_PROD = {"Q1_PURE_PLUS": ("rf", "rf_nvt", "pme-direct", "pme-spme"), "MEM_NEUT_SC13": ("rf",),
           "MEM_POPC_POPG_Q4": ("rf", "pme-direct", "pme-spme"), "GEMINI_Q4_PURE": ("rf", "rf_nvt", "pme-direct", "pme-spme"),
           "GEMINI_M16384": ("rf", "pme-spme")}
G3_MEMBRANES = ("MEM_NEUT_SC13", "MEM_POPC_POPG_Q4")
G3_CHARGED = ("Q1_PURE_PLUS", "MEM_POPC_POPG_Q4", "GEMINI_Q4_PURE", "GEMINI_M16384")
G3_CROSS_REQUIRED = (("Q1_PURE_PLUS", "cross_tier"), ("MEM_POPC_POPG_Q4", "cross_tier"), ("GEMINI_Q4_PURE", "cross_tier"),
                     ("Q1_PURE_PLUS", "rf_vs_rf_nvt"), ("GEMINI_Q4_PURE", "rf_vs_rf_nvt"), ("MEM_NEUT_SC13", "archived_stock"))
G3_ZERO_REQUIRED = ("V71.4-sc13", "V71.5-swarmcg")
OBS_STRUCT_SURF = ("Nagg_mean", "N_micelles", "RDF1_height", "RDF1_pos")
OBS_STRUCT_MEM = ("APL", "Thickness_PP", "CHOL_tilt")
OBS_CHARGED_RDF = ("RDF1_height", "RDF1_pos")
P1_SPAN_PS = 3998.0
# C20 (validation spec section 8.8, NEON 2104 ratified pre-data; receipt 224c902c from the archived SC13 stock 1 us)
G35_WINDOW_PS = 10000.0
G35_MIN_WINDOWS = 30
G35_STOCK_SHA = ("852e92319683c00bed1b6261256f5da95f04706594d25edcd6be09bcb8195ddb",   # reference_1us/prod_energy.xvg
                 "446833fb39182691ea9be411244cdbd7387775a667774f54c006e7d75e722b44")   # reference_1us/timeseries_Water.csv
G35_BAND_PINS = {"APL": 0.002707221845554812, "Box-Z": 0.08709004786476467, "d_HH_CER": 0.03710738172539628}
G35_BAND_RTOL = 1e-9
G33_MEM_F = {"Temperature": 1.0, "Pressure": 1.1, "P_xy": 1.1, "P_zz": 1.1, "Potential": 2.2, "Volume": 1.6, "Density": 1.6,
             "APL": 4.5, "Box-X": 4.5, "Box-Y": 4.5, "Box-Z": 4.7, "Thickness_PP": 4.7, "d_HH_CER": 4.7, "CHOL_tilt": 4.7}
OBS_REPORT_ONLY = ("Nagg_mean", "N_micelles")
G36_GATED = ("Temperature", "Pressure", "Volume", "Potential")
G36_F = {"Temperature": 1.1, "Pressure": 1.1, "Volume": 1.2, "Potential": 1.6}
G36_MIN_BLOCKS = 5


def g3_ref_kinds(idd: str, ens: str) -> Tuple[str, ...]:
    if idd == "MEM_NEUT_SC13":
        return ("frozen_same_box",) if ens == "npt" else ("SELF_NEUTRAL", "N/A_UNSUPPORTED_BY_FROZEN")
    return ("V73_neutral_counterpart",)


def g3_cross_required_obs(idd: str, pair: str) -> Tuple[List[str], Tuple[str, ...]]:
    """(observables that must all be present, observables of which at least one must be present) for census rows."""
    if pair == "archived_stock":
        return [], OBS_STRUCT_MEM
    base = ["Temperature", "Potential"]
    if pair == "rf_vs_rf_nvt":
        return base + list(OBS_STRUCT_SURF), ()
    if idd in G3_MEMBRANES:
        return base + ["P_xy", "P_zz"] + list(OBS_STRUCT_MEM) + list(OBS_CHARGED_RDF), ()
    return base + ["Pressure"] + list(OBS_STRUCT_SURF), ("Density", "Volume", "Box-X")


def theil_sen_per_ns(t_ps: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import theilslopes
    need(len(t_ps) >= 10, "drift fit needs >= 10 points")
    return float(theilslopes(y, t_ps)[0]) * 1000.0


def slope_se_per_ns(t_ps: np.ndarray, y: np.ndarray) -> float:
    """OLS slope standard error with an AR(1) effective-sample correction (reported, C13)."""
    t = np.asarray(t_ps, float)
    y = np.asarray(y, float)
    A = np.vstack([t - t.mean(), np.ones_like(t)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    rho = float(np.corrcoef(r[:-1], r[1:])[0, 1]) if len(r) > 3 and r.std() > 0 else 0.0
    rho = min(max(rho, 0.0), 0.99)
    se = math.sqrt(float(r @ r) / max(len(t) - 2, 1) / float(((t - t.mean()) ** 2).sum()))
    return se * math.sqrt((1 + rho) / (1 - rho)) * 1000.0


def block_se(y: np.ndarray, nblocks: int = NBLOCKS) -> Tuple[float, float]:
    y = np.asarray(y, dtype=np.float64)
    m = len(y) // nblocks * nblocks
    need(m >= 2 * nblocks, f"block SE needs >= {2 * nblocks} samples")
    b = y[:m].reshape(nblocks, -1).mean(axis=1)
    return float(b.mean()), float(b.std(ddof=1) / math.sqrt(nblocks))


def charge_table(o, files: List[Path]) -> Tuple[Dict[int, Dict[str, float]], dict]:
    """step -> {cutoff_jump_state, baros_integral}; seam steps must agree; per-file telescoping is checked."""
    tab: Dict[int, Dict[str, float]] = {}
    seam_bad, tel_bad = 0, 0
    for f in files:
        rows = [kv for k, kv in parse_gmx5x(Path(f).read_text(errors="replace")) if k == "CHARGE"]
        need(rows, f"{Path(f).name}: no GMX5X_CHARGE lines")
        s0 = float(rows[0]["cutoff_jump_state"])
        i0 = float(rows[0]["cutoff_jump_integral"])
        for kv in rows:
            st, cj = int(kv["step"]), float(kv["cutoff_jump_state"])
            if abs((float(kv["cutoff_jump_integral"]) - i0) - (cj - s0)) > 1e-6 * max(1.0, abs(cj)):
                tel_bad += 1
            val = {"cutoff_jump_state": cj, "baros_integral": float(kv.get("baros_integral", "0"))}
            if st in tab:
                if abs(tab[st]["cutoff_jump_state"] - cj) > 1e-6 * max(1.0, abs(cj)):
                    seam_bad += 1
                continue
            tab[st] = val
    return tab, {"seam_mismatch": seam_bad, "telescoping_mismatch": tel_bad, "pass": seam_bad == 0 and tel_bad == 0}


def thermo_rows(files: List[Path]) -> Dict[int, Dict[str, float]]:
    tab: Dict[int, Dict[str, float]] = {}
    for f in files:
        for line in Path(f).read_text(errors="replace").splitlines():
            m = re.match(r"^\s*GMX5X_THERMO\b(.*)$", line)
            if not m:
                continue
            kv = {k: v for k, v, _ in _KV.findall(m.group(1))}
            st = int(kv["step"])
            row = {THERMO_MAP[k]: num(v) for k, v in kv.items() if k in THERMO_MAP}
            need(len(row) == len(THERMO_MAP), f"{Path(f).name}: GMX5X_THERMO step {st} lacks fields "
                 f"{sorted(set(THERMO_MAP) - set(kv))}")
            if st in tab:
                need(tab[st] == row, f"{Path(f).name}: seam GMX5X_THERMO step {st} differs between parts")
                continue
            tab[st] = row
    return tab


def load_series(o, spec, ctx: dict) -> Tuple[Dict[str, np.ndarray], dict]:
    """A legend xvg path, or {"thermo": [mdrun.out...], "dt": ps, "edr_xvg"?: path} (GMX5X_THERMO sidecar rows)."""
    res = ctx["res"]
    if isinstance(spec, str):
        return read_xvg(o, res(spec)), {"source": "xvg"}
    need(isinstance(spec, dict) and spec.get("thermo") and float(spec.get("dt", 0)) > 0, "series spec: thermo files and dt required")
    tab = thermo_rows([res(p) for p in spec["thermo"]])
    need(len(tab) >= 2, "series spec: no GMX5X_THERMO rows")
    steps = sorted(tab)
    dt = float(spec["dt"])
    s = {"time": np.array(steps, float) * dt, "_steps": np.array(steps, np.int64)}
    for nm in THERMO_MAP.values():
        s[nm] = np.array([tab[st][nm] for st in steps])
    info = {"source": "GMX5X_THERMO", "rows": len(steps)}
    if spec.get("edr_xvg"):
        e = read_xvg(o, res(spec["edr_xvg"]))
        es = np.rint(e["time"] / dt).astype(np.int64)
        common = [k for k, st in enumerate(es) if int(st) in tab]
        bad = []
        for k in common:
            for nm, v in e.items():
                if nm in THERMO_MAP.values():
                    w = tab[int(es[k])][nm]
                    if abs(v[k] - w) > 1e-6 * max(abs(v[k]), abs(w)) + 1e-5:
                        bad.append({"step": int(es[k]), "term": nm, "edr": float(v[k]), "sidecar": w})
        info["edr_overlap"] = {"frames": len(common), "edr_frames": int(len(es)), "mismatches": len(bad), "first": bad[:10],
                               "pass": len(common) >= 1 and len(common) == len(es) and not bad}
    return s, info


def drift_leg(o, leg: dict, ctx: dict, npt: bool, telemetry: bool) -> dict:
    """Arrays for one drift leg; V73 legs join their GMX5X_CHARGE lines (cutoff_jump, baros) by step."""
    s, info = load_series(o, leg["series"], ctx)
    need("Conserved En." in s, "drift series has no 'Conserved En.'")
    t, raw = s["time"], s["Conserved En."]
    cj, ba, chk = np.zeros(len(t)), np.zeros(len(t)), None
    if telemetry:
        need(bool(leg.get("mdrun_out")), "V73 drift legs need their mdrun.out (GMX5X_CHARGE cutoff_jump/baros, C11)")
        tab, chk = charge_table(o, [ctx["res"](p) for p in leg["mdrun_out"]])
        dt = float(leg["series"]["dt"]) if isinstance(leg["series"], dict) else float(leg.get("dt", 0))
        need(dt > 0, "drift legs with GMX5X_CHARGE need dt")
        steps = np.rint(t / dt).astype(np.int64)
        miss = [int(st) for st in steps if int(st) not in tab]
        need(not miss, f"{len(miss)} drift rows without a matching-step GMX5X_CHARGE line (first {miss[:3]})")
        cj = np.array([tab[int(st)]["cutoff_jump_state"] for st in steps])
        cj = cj - cj[0]
        if npt:
            ba = np.array([tab[int(st)]["baros_integral"] for st in steps])
    span = float(t[-1] - t[0])
    return {"t": t, "raw": raw, "cj": cj, "baros": ba, "full": raw - cj - ba, "raw_minus_cj": raw - cj, "cols": s,
            "span_ps": span, "rows": int(len(t)), "source": info, "charge_checks": chk,
            "rows_ok": len(t) >= DRIFT_MIN_ROWS and span >= DRIFT_SPAN_PS}


def predict_rate(tool, leg: dict, prm: dict) -> dict:
    cols = {k: leg["cols"][k] for k in ("Pres-XX", "Pres-YY", "Pres-ZZ", "Vir-XX", "Vir-YY", "Vir-ZZ", "Volume") if k in leg["cols"]}
    need(len(cols) == 7, "bookkeeping prediction needs Pres-XX/YY/ZZ, Vir-XX/YY/ZZ and Volume")
    pred = tool.predict_baros(cols, np.ones(len(leg["t"]), bool), prm)
    return {"R_pred": pred["rate_pred_kj_mol_ps"] * 1000.0,
            "prediction": {k: v for k, v in pred.items() if k != "channels"}}


REF_KINDS = ("frozen_same_box", "V73_neutral_counterpart", "SELF_NEUTRAL", "N/A_UNSUPPORTED_BY_FROZEN")


def _score_drift_once(o, d: dict, ctx: dict, tool) -> dict:
    """G-3.1 (NVT) / G-3.2 (NPT), dual-anchor references (NEON 1916 ruling 1)."""
    npt = bool(d.get("npt"))
    rf = d.get("ref") or {}
    kind = rf.get("kind", "V73_neutral_counterpart")
    need(kind in REF_KINDS, f"{d['id']}: ref.kind must be one of {REF_KINDS}")
    tag = f"drift-{d['id']}-{d.get('model', '')}-{'npt' if npt else 'nvt'}"
    out = {"tag": tag, "id": d["id"], "model": d.get("model"), "gate": "G-3.2" if npt else "G-3.1", "ref_kind": kind,
           "ensemble": "npt" if npt else "nvt"}
    if kind in ("SELF_NEUTRAL", "N/A_UNSUPPORTED_BY_FROZEN"):
        out.update({"gated": False, "pass": True, "note": "recorded row; no executable independent reference"})
        return out
    need(kind != "frozen_same_box" or npt, f"{d['id']}: frozen engines run NPT only (NVT rows are N/A_UNSUPPORTED_BY_FROZEN)")
    need(int(rf["natoms"]) == int(d["natoms"]), f"{d['id']}: the reference must have the same N")
    m = drift_leg(o, d, ctx, npt, telemetry=True)
    frozen = kind == "frozen_same_box"
    mr = drift_leg(o, rf, ctx, npt and not frozen, telemetry=not frozen)
    metric = "raw_minus_cj" if frozen else "full"
    R, R_ref = theil_sen_per_ns(m["t"], m[metric]), theil_sen_per_ns(mr["t"], mr[metric])
    se, se_ref = slope_se_per_ns(m["t"], m[metric]), slope_se_per_ns(mr["t"], mr[metric])
    floor = DRIFT_FLOOR_PER_1000 * int(d["natoms"]) / 1000.0
    lim = DRIFT_K * max(abs(R_ref), floor)
    ok_rows = m["rows_ok"] and mr["rows_ok"]
    tel_ok = all(x["charge_checks"] is None or x["charge_checks"]["pass"] for x in (m, mr))
    src_ok = all(x["source"].get("edr_overlap", {"pass": True})["pass"] for x in (m, mr))
    out.update({"gated": True, "metric": {"full": "Conserved - baros_integral - cutoff_jump_integral (NPT) / Conserved - "
                                                  "cutoff_jump_integral (NVT)", "raw_minus_cj": "Conserved - cutoff_jump_integral "
                                                  "(frozen same-box anchor: identical box and barostat on both legs)"}[metric],
                "R": R, "R_ref": R_ref, "R_floor": floor, "limit": lim, "R_raw_conserved": theil_sen_per_ns(m["t"], m["raw"]),
                "se_R_C13": se, "se_R_ref_C13": se_ref, "decidable_C13": bool(3.0 * se <= lim),
                "rows": [m["rows"], mr["rows"]], "span_ps": [m["span_ps"], mr["span_ps"]], "rows_ok": ok_rows,
                "sources": [m["source"], mr["source"]], "charge_line_checks": m["charge_checks"], "telemetry_ok": tel_ok})
    ok = abs(R) <= lim and ok_rows and tel_ok and src_ok
    if npt:
        prm = d.get("params")
        need(isinstance(prm, dict), f"{d['id']}: NPT drift needs params for the bookkeeping prediction")
        p = predict_rate(tool, m, prm)
        Rb = theil_sen_per_ns(m["t"], m["raw_minus_cj"])
        bk = abs(Rb - p["R_pred"]) <= BOOKKEEPING_REL * abs(p["R_pred"])
        out["bookkeeping"] = {"pass": bool(bk), "R_pred": p["R_pred"], "R_conserved_minus_cutoff_jump_C11": Rb,
                              "R_raw_literal": out["R_raw_conserved"], "tolerance": BOOKKEEPING_REL,
                              "rel_dev": (Rb - p["R_pred"]) / p["R_pred"] if p["R_pred"] else None, "prediction": p["prediction"]}
        if frozen and rf.get("params"):
            pf = predict_rate(tool, mr, rf["params"])
            out["frozen_residual_report"] = {"V73_full": theil_sen_per_ns(m["t"], m["full"]),
                                             "frozen_raw_minus_pred": R_ref - pf["R_pred"], "frozen_R_pred": pf["R_pred"]}
        ok &= bk
    anchors = []
    for an in d.get("anchors", []):
        a_ = drift_leg(o, an, ctx, False, telemetry=False)
        row = {"label": an.get("label"), "natoms": an.get("natoms"), "R_raw": theil_sen_per_ns(a_["t"], a_["raw"]),
               "rows": a_["rows"], "span_ps": a_["span_ps"]}
        if an.get("natoms"):
            row["R_raw_per_1000"] = row["R_raw"] * 1000.0 / float(an["natoms"])
        if an.get("params"):
            pa = predict_rate(tool, a_, an["params"])
            row.update({"R_pred": pa["R_pred"], "R_raw_minus_pred": row["R_raw"] - pa["R_pred"],
                        "pcoupltype": str(an["params"].get("pcoupltype", ""))})
        anchors.append(row)
    if anchors:
        out["frozen_geometry_class_anchors_reported"] = anchors
    out["pass"] = bool(ok)
    slope_only = abs(R) > lim and ok_rows and tel_ok and src_ok and (not npt or out["bookkeeping"]["pass"])
    if not ok and slope_only and not out["decidable_C13"]:
        out["status"] = "FAIL_UNDECIDABLE_C13"
    return out


def spec_sha(spec, ctx: dict) -> str:
    specs = spec if isinstance(spec, list) else [spec]
    files: List[str] = []
    for sp in specs:
        files += [sp] if isinstance(sp, str) else list(sp.get("thermo", [])) + ([sp["edr_xvg"]] if sp.get("edr_xvg") else [])
    return hashlib.sha256("|".join(sha256(ctx["res"](f)) for f in files).encode()).hexdigest()


def score_drift(o, d: dict, ctx: dict, tool) -> dict:
    """G-3.1/G-3.2 row plus C18 (P1, NEON-ratified section 8.6): a FAIL_UNDECIDABLE_C13 row is re-measured once with
    fresh 4 ns legs on both sides; that result is final and the 2 ns row is kept verbatim."""
    out = _score_drift_once(o, d, ctx, tool)
    rm = d.get("remeasure")
    eligible = out.get("status") == "FAIL_UNDECIDABLE_C13"
    if not rm:
        if eligible:
            out["p1"] = {"eligible": True, "note": "P1: re-measure once with fresh 4 ns legs on both sides; that result is final"}
        return out
    if not eligible:
        out["p1"] = {"eligible": False, "remeasure_ignored": True,
                     "note": "P1 applies only to FAIL_UNDECIDABLE_C13 rows; the 2 ns verdict stands"}
        return out
    need(isinstance(rm.get("ref"), dict) and rm.get("series") and rm["ref"].get("series"),
         f"{d['id']}: P1 re-measurement needs series and ref.series (both legs)")
    d4 = {k: v for k, v in d.items() if k not in ("remeasure", "anchors")}
    d4.update({k: rm[k] for k in ("series", "mdrun_out", "dt", "params") if k in rm})
    r4 = dict(d["ref"])
    r4.update(rm["ref"])
    need(r4.get("kind", "V73_neutral_counterpart") == d["ref"].get("kind", "V73_neutral_counterpart")
         and int(r4["natoms"]) == int(d["ref"]["natoms"]), f"{d['id']}: P1 re-measurement keeps the reference kind and N")
    d4["ref"] = r4
    need(spec_sha(d4["series"], ctx) != spec_sha(d["series"], ctx) and spec_sha(r4["series"], ctx) != spec_sha(d["ref"]["series"], ctx),
         f"{d['id']}: P1 re-measurement legs must be new runs, not the 2 ns legs")
    out4 = _score_drift_once(o, d4, ctx, tool)
    need(min(out4["span_ps"]) >= P1_SPAN_PS, f"{d['id']}: P1 re-measured legs must each span >= 4 ns (got {out4['span_ps']})")
    fin = {k: out.get(k) for k in ("tag", "id", "model", "gate", "ref_kind", "ensemble")}
    fin.update({"gated": True, "p1": "applied (NEON-ratified section 8.6: one shot, final)", "row_2ns_verbatim": out,
                "remeasure_4ns": out4, "pass": bool(out4["pass"])})
    if not out4["pass"]:
        fin["status"] = "FAIL_FINAL_P1" + ("" if out4.get("decidable_C13", True) else "_UNDECIDABLE")
    return fin


def stationarity(s: Dict[str, np.ndarray], prm: dict) -> dict:
    """Section 5.1 (NEON 1916 ruling 3): final 0.5 ns; linear-fit |dL_d/L_d| < 0.2 %; |mean P_d - P_ref| < 2 SE (5 blocks)."""
    pc = str(prm.get("pcoupltype", "")).lower()
    need(pc.startswith("iso") or pc.startswith("semi"), f"stationarity: pcoupltype {pc!r} unsupported (iso or semi-iso only)")
    t = s["time"]
    span = float(t[-1] - t[0])
    sel = t >= t[-1] - STAT_WINDOW_PS - 1e-6
    tw = t[sel]
    if pc.startswith("semi"):
        L = {"L_xy": np.sqrt(s["Box-X"] * s["Box-Y"]), "L_z": s["Box-Z"]}
        P = {"P_xy": 0.5 * (s["Pres-XX"] + s["Pres-YY"]), "P_zz": s["Pres-ZZ"]}
        ref = {"P_xy": float(prm["ref_p"][0]), "P_zz": float(prm["ref_p"][-1])}
    else:
        L = {"L": s["Box-X"]}
        P = {"P": s["Pressure"]}
        ref = {"P": float(prm["ref_p"][0])}
    dl, pr = {}, {}
    for k, v in L.items():
        b = np.polyfit(tw, v[sel], 1)[0]
        dl[k] = {"dL_over_L": float(abs(b) * STAT_WINDOW_PS / np.mean(v[sel])), "pass": bool(abs(b) * STAT_WINDOW_PS / np.mean(v[sel]) < STAT_DL)}
    for k, v in P.items():
        m_, se = block_se(v[sel], STAT_BLOCKS)
        pr[k] = {"mean": m_, "se_5block": se, "ref": ref[k], "pass": bool(abs(m_ - ref[k]) < 2.0 * se)}
    # v1.2 (ASTRA 2029): the length is the actual elapsed span of an inclusive series that starts exactly at t = 0.
    starts_at_zero = bool(len(t) > 1 and float(t[0]) == 0.0)
    length_ok = starts_at_zero and EQUIL_MIN_PS <= span <= EQUIL_MAX_PS
    ok = length_ok and all(v["pass"] for v in dl.values()) and all(v["pass"] for v in pr.values())
    return {"pass": bool(ok), "length_ps": span, "extended": span > 2000.0 + 1.0, "length_ok": bool(length_ok),
            "starts_at_step_zero": starts_at_zero, "window_rows": int(sel.sum()), "dL": dl, "pressure": pr}


def score_start_v1(o, st_: dict, ctx: dict) -> dict:
    """Section 5.1 v1: the v1.3 score_start verbatim (C21), kept to re-verify the held Scope 2 receipts."""
    s, info = load_series(o, st_["series"], ctx)
    r = stationarity(s, st_["params"])
    ok = r["pass"] and info.get("edr_overlap", {"pass": True})["pass"]
    return {"tag": f"start-{st_['id']}-{st_.get('model', '')}", "id": st_["id"], "model": st_.get("model"),
            "gate": "G-3 5.1 start", "pass": bool(ok), "stationarity": r, "source": info,
            "attempts_reported": st_.get("attempts")}


def held_v1_rows(s: Dict[str, np.ndarray]) -> List[float]:
    """C21 guard: times of the pinned held Scope 2 SC13 rows that this series reproduces (every shared term, >= 3, within the
    EDR-overlap tolerance). A fresh run diverges within ~1e3 steps; a match is held data or a bitwise replay of it."""
    t = np.asarray(s["time"], dtype=np.float64)
    hits = []
    for th, row in STAT_V2_HELD_ROWS.items():
        k = np.flatnonzero(np.abs(t - th) <= STAT_V2_ROW_TOL_PS)
        terms = [nm for nm in row if nm in s]
        if k.size != 1 or len(terms) < 3:
            continue
        if all(abs(float(s[nm][k[0]]) - row[nm]) <= 1e-6 * max(abs(float(s[nm][k[0]])), abs(row[nm])) + 1e-5 for nm in terms):
            hits.append(float(th))
    return hits


def stat_rows6(t: np.ndarray) -> np.ndarray:
    """C21: indices of the rows at t_end - k * 100 ps, k = 5..0 (the stock EDR geometry); a missing row is refused."""
    idx = []
    for k in range(STAT_V2_NROWS - 1, -1, -1):
        target = float(t[-1]) - k * STAT_V2_ROWS_PS
        j = np.flatnonzero(np.abs(t - target) <= STAT_V2_ROW_TOL_PS)
        need(j.size == 1, f"section 8.9: the semi-iso box needs exactly one row at t_end - {k * STAT_V2_ROWS_PS:g} ps "
             f"(t = {target:.3f} ps); found {j.size}")
        idx.append(int(j[0]))
    return np.array(idx, dtype=np.int64)


def stationarity_v2(s: Dict[str, np.ndarray], prm: dict, fixture: str) -> dict:
    """Section 5.1 v2 (validation spec section 8.9, NEON 2323; C21): final 0.5 ns; |mean P_d - P_ref| < t(4, 0.995) SE
    (5 blocks); iso box unchanged; semi-iso box on the six 100 ps rows with the per-fixture STAT_V2_SEMI_BOUNDS."""
    pc = str(prm.get("pcoupltype", "")).lower()
    need(pc.startswith("iso") or pc.startswith("semi"), f"stationarity: pcoupltype {pc!r} unsupported (iso or semi-iso only)")
    t = s["time"]
    span = float(t[-1] - t[0])
    sel = t >= t[-1] - STAT_WINDOW_PS - 1e-6
    tw = t[sel]
    if pc.startswith("semi"):
        need(fixture in STAT_V2_SEMI_BOUNDS, f"section 8.9: no pre-registered semi-iso box class for fixture {fixture!r} "
             f"(pre-registered: {sorted(STAT_V2_SEMI_BOUNDS)})")
        box_class, bounds = STAT_V2_SEMI_BOUNDS[fixture]
        L = {"L_xy": np.sqrt(s["Box-X"] * s["Box-Y"]), "L_z": s["Box-Z"]}
        P = {"P_xy": 0.5 * (s["Pres-XX"] + s["Pres-YY"]), "P_zz": s["Pres-ZZ"]}
        ref = {"P_xy": float(prm["ref_p"][0]), "P_zz": float(prm["ref_p"][-1])}
        i6 = stat_rows6(t)
    else:
        box_class, bounds = "iso", {"L": STAT_DL}
        L = {"L": s["Box-X"]}
        P = {"P": s["Pressure"]}
        ref = {"P": float(prm["ref_p"][0])}
        i6 = None
    dl, pr = {}, {}
    for k, v in L.items():
        b = np.polyfit(tw, v[sel], 1)[0]
        full = float(abs(b) * STAT_WINDOW_PS / np.mean(v[sel]))
        if i6 is None:
            dl[k] = {"dL_over_L": full, "bound": bounds[k], "rows": int(sel.sum()), "pass": bool(full < bounds[k])}
        else:
            t6, v6 = t[i6], v[i6]
            g = float(abs(np.polyfit(t6, v6, 1)[0]) * STAT_WINDOW_PS / np.mean(v6))
            dl[k] = {"dL_over_L": g, "bound": bounds[k], "rows": STAT_V2_NROWS, "row_times": [float(x) for x in t6],
                     "full_resolution_dL_over_L": full, "full_resolution_gated": False, "pass": bool(g < bounds[k])}
    for k, v in P.items():
        m_, se = block_se(v[sel], STAT_BLOCKS)
        pr[k] = {"mean": m_, "se_5block": se, "ref": ref[k], "t": float((m_ - ref[k]) / se) if se > 0 else None,
                 "crit": STAT_V2_T4, "pass": bool(abs(m_ - ref[k]) < STAT_V2_T4 * se)}
    starts_at_zero = bool(len(t) > 1 and float(t[0]) == 0.0)
    length_ok = starts_at_zero and EQUIL_MIN_PS <= span <= EQUIL_MAX_PS
    ok = length_ok and all(v["pass"] for v in dl.values()) and all(v["pass"] for v in pr.values())
    return {"pass": bool(ok), "rule": STAT_V2_RULE, "box_class": box_class, "length_ps": span, "extended": span > 2000.0 + 1.0,
            "length_ok": bool(length_ok), "starts_at_step_zero": starts_at_zero, "window_rows": int(sel.sum()), "dL": dl,
            "pressure": pr}


def score_start(o, st_: dict, ctx: dict) -> dict:
    """Section 5.1 v2 (C21): the automatic G-3 start entry point. A series that reproduces a pinned held Scope 2 SC13 row is
    refused: that v1 FAIL stays verbatim and is re-verified with score_start_v1 only."""
    s, info = load_series(o, st_["series"], ctx)
    held = held_v1_rows(s)
    need(not held, f"start {st_.get('id')}: the series reproduces held Scope 2 SC13 rows at t = {held} ps; section 8.9 keeps "
         "that v1 FAIL verbatim (score_start_v1 only)")
    r = stationarity_v2(s, st_["params"], str(st_["id"]))
    ok = r["pass"] and info.get("edr_overlap", {"pass": True})["pass"]
    return {"tag": f"start-{st_['id']}-{st_.get('model', '')}", "id": st_["id"], "model": st_.get("model"),
            "gate": "G-3 5.1 start", "pass": bool(ok), "stationarity": r, "source": info,
            "attempts_reported": st_.get("attempts")}


def load_series_multi(o, spec, ctx: dict) -> Tuple[Dict[str, np.ndarray], List[dict]]:
    """One replica: a series spec, or a list of specs whose columns are merged (EDR plus analysis series)."""
    specs = spec if isinstance(spec, list) else [spec]
    need(bool(specs), "empty series list")
    merged: Dict[str, np.ndarray] = {}
    infos = []
    for sp in specs:
        s, info = load_series(o, sp, ctx)
        infos.append(info)
        for k, v in s.items():
            if k == "time":
                merged.setdefault("time", v)
                continue
            need(k not in merged, f"observable {k!r} is supplied by more than one series file")
            merged[k] = v
    return merged, infos


def sources_ok(infos: List[dict]) -> bool:
    return all(i.get("edr_overlap", {"pass": True})["pass"] for i in infos)


def observable(s: Dict[str, np.ndarray], nm: str, n_lipids) -> np.ndarray:
    if nm == "P_xy" and nm not in s:
        need("Pres-XX" in s and "Pres-YY" in s, "P_xy needs Pres-XX and Pres-YY")
        return 0.5 * (s["Pres-XX"] + s["Pres-YY"])
    if nm == "P_zz" and nm not in s:
        need("Pres-ZZ" in s, "P_zz needs Pres-ZZ")
        return s["Pres-ZZ"]
    if nm == "APL":
        need(n_lipids and "Box-X" in s and "Box-Y" in s, "APL needs n_lipids and Box-X/Box-Y")
        return s["Box-X"] * s["Box-Y"] / (0.5 * float(n_lipids))
    need(nm in s, f"observable {nm!r} missing")
    return s[nm]


def read_csv_series(path: Path, columns: Dict[str, str], time_col: str,
                    time_scale_ps: float) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """C20: a structural CSV -> ({observable: values}, {observable: time ps}); empty cells drop that column's row only."""
    import csv as csv_
    with open(path, newline="") as fh:
        rows = list(csv_.DictReader(fh))
    need(bool(rows), f"{Path(path).name}: empty CSV")
    need(time_col in rows[0], f"{Path(path).name}: no time column {time_col!r}")
    t = np.array([float(r[time_col]) for r in rows], dtype=np.float64) * float(time_scale_ps)
    ser: Dict[str, np.ndarray] = {}
    tim: Dict[str, np.ndarray] = {}
    for obs, col in columns.items():
        need(col in rows[0], f"{Path(path).name}: no column {col!r}")
        keep = np.array([(r[col] or "").strip() != "" for r in rows])
        need(int(keep.sum()) >= 2, f"{Path(path).name}: column {col!r} has fewer than 2 values")
        ser[obs] = np.array([float(r[col]) for r, k in zip(rows, keep) if k], dtype=np.float64)
        tim[obs] = t[keep]
    return ser, tim


def load_series_t(o, spec, ctx: dict) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], dict]:
    """C20: load_series with a per-observable time axis (ps); also takes {"csv": path, "columns", "time_col",
    "time_scale_ps"}. File specs report their sha256."""
    res = ctx["res"]
    if isinstance(spec, dict) and "csv" in spec:
        p = res(spec["csv"])
        need(isinstance(spec.get("columns"), dict) and spec["columns"], "csv spec needs a non-empty columns map")
        ser, tim = read_csv_series(p, dict(spec["columns"]), spec.get("time_col", "time"), float(spec.get("time_scale_ps", 1.0)))
        return ser, tim, {"source": "csv", "sha256": sha256(p), "rows": {k: int(len(v)) for k, v in ser.items()}}
    s, info = load_series(o, spec, ctx)
    t = np.asarray(s["time"], dtype=np.float64)
    ser = {k: v for k, v in s.items() if k != "time"}
    info = dict(info)
    if isinstance(spec, str):
        info["sha256"] = sha256(res(spec))
    return ser, {k: t for k in ser}, info


def load_series_multi_t(o, spec, ctx: dict) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], List[dict]]:
    """C20: one replica from one spec or a list of specs, columns merged, each observable keeps its own time axis."""
    specs = spec if isinstance(spec, list) else [spec]
    need(bool(specs), "empty series list")
    ser: Dict[str, np.ndarray] = {}
    tim: Dict[str, np.ndarray] = {}
    infos = []
    for sp in specs:
        s, t, info = load_series_t(o, sp, ctx)
        infos.append(info)
        for k, v in s.items():
            need(k not in ser, f"observable {k!r} is supplied by more than one series file")
            ser[k], tim[k] = v, t[k]
    return ser, tim, infos


def obs_t(ser: Dict[str, np.ndarray], tim: Dict[str, np.ndarray], nm: str, n_lipids) -> Tuple[np.ndarray, np.ndarray]:
    """(time ps, values) of one observable; APL takes the Box-X axis (Box-X and Box-Y must share it)."""
    if nm == "APL":
        need("Box-X" in tim and "Box-Y" in tim and np.array_equal(tim["Box-X"], tim["Box-Y"]),
             "APL needs Box-X and Box-Y on one time axis")
        return tim["Box-X"], observable(ser, nm, n_lipids)
    y = observable(ser, nm, n_lipids)
    return tim[nm], y


def window_null(t: np.ndarray, y: np.ndarray, W: float) -> dict:
    """C20(a): SD of the non-overlapping W-ps window means (from the first sample; complete windows only)."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    starts = np.arange(t[0], t[-1] - W + 1e-6, W)
    wins = [y[(t >= s - 1e-6) & (t < s + W - 1e-6)] for s in starts]
    need(len(wins) >= G35_MIN_WINDOWS, f"window null needs >= {G35_MIN_WINDOWS} complete {W:g} ps windows (got {len(wins)})")
    need(all(len(w) >= 2 * NBLOCKS for w in wins), f"every {W:g} ps null window needs >= {2 * NBLOCKS} samples")
    means = np.array([w.mean() for w in wins])
    ses = np.array([block_se(w)[1] for w in wins])
    sd = float(means.std(ddof=1))
    return {"sigma_W": sd, "n_windows": len(wins), "window_ps": W, "first_window_mean": float(means[0]),
            "f_vs_10block": float(sd / max(float(ses.mean()), 1e-300))}


def frames_differ(y: np.ndarray) -> int:
    y = np.asarray(y)
    return int(np.sum(y != y[0])) if len(y) else 0


def score_cross(o, c: dict, ctx: dict) -> dict:
    gate = c.get("gate", "G-3.3")
    need(gate in ("G-3.3", "G-3.5"), f"{c['id']}: gate must be G-3.3 or G-3.5")
    pair = c.get("pair", "cross_tier")
    need(pair in ("cross_tier", "rf_vs_rf_nvt", "archived_stock"), f"{c['id']}: unknown pair {pair!r}")
    need((pair == "archived_stock") == (gate == "G-3.5"), f"{c['id']}: archived_stock rows are gate G-3.5, and only they")
    need(bool(c.get("observables")), f"{c['id']}: observables must be non-empty")
    census = (c["id"], pair) in G3_CROSS_REQUIRED
    if census:
        req_all, req_any = g3_cross_required_obs(c["id"], pair)
        miss = sorted(set(req_all) - set(c["observables"]))
        need(not miss, f"{c['id']} {pair}: census row lacks observables {miss}")
        need(not req_any or bool(set(req_any) & set(c["observables"])), f"{c['id']} {pair}: needs one of {list(req_any)}")
        need(len(c["A"]) >= 3 and len(c["B"]) >= (1 if pair == "archived_stock" else 3),
             f"{c['id']} {pair}: census rows need the 3 production replicas per side")
        ro_ = set(c.get("report_only", []))
        bad_ro = sorted((set(req_all) - set(OBS_REPORT_ONLY)) & ro_)
        need(not bad_ro, f"{c['id']} {pair}: census-required observables cannot be report_only {bad_ro}")
        need(not req_any or bool((set(req_any) & set(c["observables"])) - ro_ - set(OBS_REPORT_ONLY)),
             f"{c['id']} {pair}: one of {list(req_any)} must stay gated (not report_only)")
    if pair == "rf_vs_rf_nvt":
        bad = sorted(set(c["observables"]) & set(NVT_NO_PRESSURE))
        need(not bad, f"{c['id']}: rf vs rf_nvt cannot compare box-dependent observables {bad} (NVT box is fixed)")
    stock = pair == "archived_stock"
    membrane = str(c["id"]).startswith("MEM_") and not stock
    declared_ro = list(c.get("report_only", []))
    need(set(declared_ro) <= set(c["observables"]), f"{c['id']}: report_only names observables the row does not list")
    report_only = set(declared_ro) | set(OBS_REPORT_ONLY)
    gated_names = [nm for nm in c["observables"] if nm not in report_only]
    need(bool(gated_names), f"{c['id']}: no gated observable left (section 8.8c)")
    if stock:
        need(len(c["B"]) == 1, f"{c['id']}: archived_stock rows take exactly one stock series")
        if census:
            need(set(gated_names) == set(G35_BAND_PINS),
                 f"{c['id']}: the G-3.5 census row gates exactly {sorted(G35_BAND_PINS)} (section 8.8a); report the rest")
    if membrane:
        unk = sorted(nm for nm in gated_names if nm not in G33_MEM_F and not nm.startswith("RDF"))
        need(not unk, f"{c['id']}: no pre-registered section 8.8b SE factor for {unk}")
    loaded = {k: [load_series_multi_t(o, p, ctx) for p in c[k]] for k in ("A", "B")}
    src = all(sources_ok(inf) for k in ("A", "B") for _, _, inf in loaded[k])
    if stock and census:
        shas = sorted(str(inf.get("sha256")) for inf in loaded["B"][0][2])
        need(shas == sorted(G35_STOCK_SHA),
             f"{c['id']}: the G-3.5 census stock series must be exactly the pinned archived files "
             f"{[s_[:8] for s_ in G35_STOCK_SHA]} (got {[s_[:8] for s_ in shas]})")
    side = {k: [{nm: block_se(observable(sr, nm, c.get("n_lipids"))) for nm in c["observables"]} for sr, _, _ in loaded[k]]
            for k in ("A", "B")}
    obs, ok = {}, src
    for nm in c["observables"]:
        st = {}
        for k in ("A", "B"):
            means = np.array([r[nm][0] for r in side[k]])
            ses = np.array([r[nm][1] for r in side[k]])
            n = len(means)
            se = float(np.sqrt(np.sum(ses ** 2)) / n)
            se_rep = float(np.std(means, ddof=1) / math.sqrt(n)) if n > 1 else None
            st[k] = {"mean": float(means.mean()), "se": se, "se_between_replicas": se_rep,
                     "flag_replica_scatter": bool(se_rep is not None and se_rep > 2.0 * se)}
        gated = nm not in report_only
        z_raw = abs(st["A"]["mean"] - st["B"]["mean"]) / max(math.hypot(st["A"]["se"], st["B"]["se"]), 1e-300)
        row = {"A": st["A"], "B": st["B"], "gated": gated}
        if stock:
            sr_b, tim_b, _ = loaded["B"][0]
            tb, yb = obs_t(sr_b, tim_b, nm, c.get("n_lipids"))
            wn = window_null(tb, yb, G35_WINDOW_PS)
            spans = [float(obs_t(sr_a, tim_a, nm, c.get("n_lipids"))[0][-1] - obs_t(sr_a, tim_a, nm, c.get("n_lipids"))[0][0])
                     for sr_a, tim_a, _ in loaded["A"]]
            need(min(spans) >= G35_WINDOW_PS - 1e-6,
                 f"{c['id']}: native replicas of {nm} must span >= {G35_WINDOW_PS:g} ps (shortest {min(spans):g})")
            scale = math.hypot(wn["sigma_W"], st["B"]["se"])
            z = abs(st["A"]["mean"] - st["B"]["mean"]) / max(scale, 1e-300)
            row.update({"z": z, "z_10block_descriptive": z_raw, "null": wn, "band_abs": Z_MAX * scale, "native_spans_ps": spans})
            if census and nm in G35_BAND_PINS:
                pin = G35_BAND_PINS[nm]
                need(abs(row["band_abs"] - pin) <= G35_BAND_RTOL * pin,
                     f"{c['id']}: {nm} band {row['band_abs']:.12g} does not reproduce the section 8.8a pin {pin:.12g}")
                row["band_pin"] = pin
        elif membrane:
            F = 1.0 if nm.startswith("RDF") else float(G33_MEM_F.get(nm, 1.0))
            z = z_raw / F
            row.update({"z": z, "z_10block_raw": z_raw, "F": F})
        else:
            z = z_raw
            row["z"] = z
        if nm in OBS_REPORT_ONLY:
            row["frames_differing_from_first"] = {k: [frames_differ(observable(sr, nm, c.get("n_lipids"))) for sr, _, _ in loaded[k]]
                                                  for k in ("A", "B")}
        row["pass"] = z <= Z_MAX
        obs[nm] = row
        if gated:
            ok &= z <= Z_MAX
    rule = ("section 8.8a: native SE = sigma_10ns of the archived stock series, stock SE = its 10-block SE" if stock else
            "section 8.8b: 10-block SE x F (membrane)" if membrane else "10-block SE (sealed section 5.3)")
    return {"tag": f"cross-{c['id']}-{pair}", "id": c["id"], "gate": gate, "pair": pair, "census_row": census, "pass": bool(ok),
            "observables": obs, "sources_edr_overlap_ok": src, "c20_rule": rule,
            "reported_not_gated": sorted(nm for nm in c["observables"] if nm in report_only),
            "note": "descriptive z-scores (shared starts)"}


def score_sanity(o, s_: dict, ctx: dict) -> dict:
    """G-3.4. Census rows (validation spec section 8.4, C19) must carry every check their class needs."""
    res = ctx["res"]
    reps = s_["series"] if isinstance(s_["series"], list) else [s_["series"]]
    loaded = [load_series_multi(o, r, ctx) for r in reps]
    S = [sr for sr, _ in loaded]
    src = all(sources_ok(inf) for _, inf in loaded)
    as_list = lambda v: v if isinstance(v, list) else ([v] if v else [])  # noqa: E731
    contacts, ruptures = as_list(s_.get("contact_series")), as_list(s_.get("rupture_series"))
    census = s_["id"] in G3_PROD and s_.get("model") in G3_PROD[s_["id"]]
    if census:
        tg = f"{s_['id']}/{s_.get('model')}"
        want_p = [] if s_["model"] == "rf_nvt" else (["P_xy", "P_zz"] if s_["id"] in G3_MEMBRANES else ["P"])
        need(len(S) >= 3, f"{tg}: G-3.4 census rows need the 3 production replicas")
        need(s_.get("ref_t") is not None, f"{tg}: ref_t required")
        need(sorted(s_.get("p_names", [])) == sorted(want_p), f"{tg}: p_names must be {want_p}")
        need(s_["id"] not in G3_CHARGED or len(contacts) == len(S), f"{tg}: one contact_series per replica required (C7)")
        need(s_["id"] not in G3_MEMBRANES or len(ruptures) == len(S), f"{tg}: one rupture_series per replica required (C7)")
        need(len(s_.get("logs", [])) >= len(S), f"{tg}: one mdrun.out per replica required (flags)")
    chk: dict = {"sources_edr_overlap": {"pass": src}}
    reported: dict = {}
    if s_.get("ref_t") is not None:
        ms = [block_se(observable(sr, "Temperature", None))[0] for sr in S]
        m = float(np.mean(ms))
        chk["T"] = {"mean": m, "per_replica": ms, "ref": s_["ref_t"], "pass": abs(m - float(s_["ref_t"])) <= 1.0}
    for pn in s_.get("p_names", []):
        nm = {"P_zz": "P_zz", "P_xy": "P_xy", "P": "Pressure"}.get(pn, pn)
        vals = [block_se(observable(sr, nm, None)) for sr in S]
        m = float(np.mean([a for a, _ in vals]))
        se = float(math.sqrt(sum(b * b for _, b in vals)) / len(vals))
        refp = s_["ref_p"][pn] if isinstance(s_["ref_p"], dict) else s_["ref_p"]
        chk[pn] = {"mean": m, "se_pooled": se, "per_replica": vals, "ref": refp, "pass": abs(m - float(refp)) < 3.0 * se}
    if census:
        if s_.get("n_lipids"):
            reported["APL"] = float(np.mean([block_se(observable(sr, "APL", s_["n_lipids"]))[0] for sr in S]))
        if s_.get("apl_band"):
            reported["apl_band_ignored"] = "APL is reported, not gated (NEON-approved design note: 20 % CHOL fixtures)"
    elif s_.get("apl_band"):
        m = float(np.mean([block_se(observable(sr, "APL", s_.get("n_lipids")))[0] for sr in S]))
        lo, hi = s_["apl_band"]
        chk["APL"] = {"mean": m, "band": [lo, hi], "pass": lo <= m <= hi}
    if contacts:
        rows = []
        for cpath in contacts:
            c = read_xvg(o, res(cpath))
            col = [k for k in c if k != "time"][0]
            run = mx = 0
            for b in c[col] < CONTACT_NM:
                run = run + 1 if b else 0
                mx = max(mx, run)
            rows.append({"max_consecutive_below": int(mx), "min_nm": float(c[col].min()), "pass": mx < CONTACT_FRAMES})
        chk["collapse_C7"] = {"per_replica": rows, "pass": all(r["pass"] for r in rows),
                              "max_consecutive_below": max(r["max_consecutive_below"] for r in rows),
                              "min_nm": min(r["min_nm"] for r in rows)}
    if ruptures:
        rows = []
        for rpath in ruptures:
            r = read_xvg(o, res(rpath))
            col = [k for k in r if k != "time"][0]
            rows.append({"frames_flagged": int(np.sum(r[col] != 0)), "pass": bool(np.all(r[col] == 0))})
        chk["rupture_C7"] = {"per_replica": rows, "pass": all(r["pass"] for r in rows)}
    fl = [flags_check(parse_gmx5x(res(p).read_text(errors="replace")), ctx["counter_bits"]) for p in s_.get("logs", [])]
    chk["flags"] = {"pass": bool(fl) and all(f["pass"] for f in fl), "runs": fl}
    return {"tag": f"sanity-{s_['id']}-{s_.get('model', '')}", "id": s_["id"], "model": s_.get("model"), "gate": "G-3.4",
            "census_row": census, "replicas": len(S), "pass": all(v["pass"] for v in chk.values()), "checks": chk,
            "reported": reported}


_PFORCE = re.compile(r"^step\s+(-?\d+)\s+atom\s+(\d+)\s+x\s+(\S+)\s+(\S+)\s+(\S+)\s+force\s+(\S+)\s*$")


# C22(b) section 8.10(b): exact print_large_forces observer contract (NEON 0046, ratified pre-data)
PFORCE_RULE = "section 8.10(b) exact FMA observer contract (NEON 0046)"
PFORCE_FMT = "step %d atom %6d  x %8.3f %8.3f %8.3f  force %12.5e"
PLF_SYMBOL = ("_ZN3gmx18print_large_forcesEP8_IO_FILERKNS_7MDAtomsEPK12gmx_domdec_tlfNS_8ArrayRefIKNS_11BasicVectorIf"
              "EEEESC_")
PLF_FORMAT = b"step %ld atom %6d  x %8.3f %8.3f %8.3f  force %12.5e\n"


def fmaf32(a, b, c) -> np.ndarray:
    """Bit-exact float32 fmaf(a, b, c) on float32 arrays: the float64 product of two float32 values is exact; the float64
    sum with c is made round-to-odd from its exact TwoSum error and then rounded once to float32, which equals the
    single rounding of the exact a*b + c because 53 >= 24 + 2 (Boldo-Melquiond)."""
    p = np.atleast_1d(np.asarray(a, dtype=np.float32)).astype(np.float64) * np.atleast_1d(np.asarray(b, dtype=np.float32)).astype(np.float64)
    q = np.atleast_1d(np.asarray(c, dtype=np.float32)).astype(np.float64)
    s = np.array(p + q, dtype=np.float64)
    bb = s - p
    e = (p - (s - bb)) + (q - bb)
    fix = (e != 0) & ((s.view(np.int64) & 1) == 0)
    s[fix] = np.nextafter(s[fix], np.where(e[fix] > 0, np.inf, -np.inf))
    return s.astype(np.float32)


def pforce_norm32(f) -> np.ndarray:
    """|F| exactly as the frozen print_large_forces computes it (section 8.10(b)):
    sqrtf(fmaf(fz, fz, fmaf(fx, fx, round32(fy * fy)))); the float32 square root is correctly rounded."""
    f = np.asarray(f, dtype=np.float32).reshape(-1, 3)
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    yy = (fy.astype(np.float64) * fy.astype(np.float64)).astype(np.float32)
    return np.sqrt(fmaf32(fz, fz, fmaf32(fx, fx, yy)), dtype=np.float32)


def pforce_parity(path: Path, x: np.ndarray, f: np.ndarray, step: int) -> dict:
    """C22(b) C-a: the force lines of `step` in the frozen engine's -pforce 0 text, in file order, must equal byte for byte
    the block regenerated from the float32 sidecar: PFORCE_FMT % (step, i + 1, x_i, |F_i|) for i = 0..n-1 in order with
    |F| = pforce_norm32(f). No tolerance. Mismatches are classified for the report; the v1.4 keys are kept."""
    x64, f64 = np.asarray(x, dtype=np.float64), np.asarray(f, dtype=np.float64)
    x32, f32 = x64.astype(np.float32), f64.astype(np.float32)
    need(x32.shape == f32.shape and x32.ndim == 2 and x32.shape[1] == 3, "pforce parity needs (n, 3) x and f")
    need(bool(np.isfinite(x64).all() and np.isfinite(f64).all()), "pforce parity: non-finite x or f in the sidecar")
    need(np.array_equal(x32.astype(np.float64), x64) and np.array_equal(f32.astype(np.float64), f64),
         "pforce parity needs the float32 sidecar values (x or f is not exactly float32)")
    n = len(f32)
    fn = pforce_norm32(f32)
    want = [PFORCE_FMT % (step, i + 1, float(x32[i, 0]), float(x32[i, 1]), float(x32[i, 2]), float(fn[i])) for i in range(n)]
    got, order, first_bad = [], [], []
    seen = np.zeros(n, np.int64)
    bad_x = bad_f = bad_fmt = 0
    for line in Path(path).read_text(errors="replace").splitlines():
        m = _PFORCE.match(line.strip())
        if not m or int(m.group(1)) != step:
            continue
        k = int(m.group(2)) - 1
        need(0 <= k < n, f"pforce atom {k + 1} out of range")
        got.append(line)
        order.append(k)
        seen[k] += 1
        if line != want[k]:
            fg, fw = [m.group(i) for i in range(3, 7)], list(_PFORCE.match(want[k]).groups()[2:])
            bad_x += int(fg[:3] != fw[:3])
            bad_f += int(fg[3] != fw[3])
            bad_fmt += int(fg == fw)
            if len(first_bad) < 8:
                first_bad.append(k + 1)
    blk = "".join(s + "\n" for s in got)
    exp = "".join(s + "\n" for s in want)
    return {"pass": got == want, "rule": PFORCE_RULE, "atoms_once": int(np.sum(seen == 1)), "natoms": n,
            "missing": int(np.sum(seen == 0)), "repeated": int(np.sum(seen > 1)), "in_order": order == sorted(order),
            "x_mismatch": bad_x, "force_mismatch": bad_f, "format_mismatch": bad_fmt, "lines": len(got),
            "first_mismatch_atoms": first_bad, "block_sha256": hashlib.sha256(blk.encode()).hexdigest(),
            "expected_sha256": hashlib.sha256(exp.encode()).hexdigest()}


_PLF_HDR = re.compile(r"^([0-9a-f]+) <([^>]+)>:\s*$")
_PLF_INS = re.compile(r"^\s*([0-9a-f]+):\s+(\S.*?)\s*$")
_PLF_JT = re.compile(r"([0-9a-f]+)\s+<([^>]*)>")
_PLF_LOAD = re.compile(r"DWORD PTR \[([a-z0-9]+)(?:\+0x([0-9a-f]+))?\]")
_PLF_SQRT = re.compile(r"^(v?r?sqrt|vrsqrt|fsqrt)")
_PLF_PREFIX = frozenset({"notrack", "bnd", "rep", "repz", "repnz", "repe", "repne", "lock", "data16", "addr32", "cs", "ds",
                         "es", "fs", "gs", "ss"})
_PLF_NORETURN = ("__stack_chk_fail", "_Unwind_Resume", "gmx_fatal", "__cxa_throw", "__cxa_rethrow", "_ZSt9terminate",
                 "abort", "exit@", "__throw_")
_PLF_NOWRITE = frozenset({"cmp", "test", "bt", "comiss", "ucomiss", "vcomiss", "vucomiss", "comisd", "ucomisd", "vcomisd",
                          "vucomisd", "ptest", "vptest", "vtestps", "vtestpd", "push", "nop", "endbr64", "ret", "ud2", "hlt",
                          "int3", "pause", "lfence", "sfence", "mfence", "prefetcht0", "prefetcht1", "prefetcht2",
                          "prefetchnta", "prefetchw"})
_PLF_IMPLICIT = {"cdq": {"rdx"}, "cqo": {"rdx"}, "cwd": {"rdx"}, "cdqe": {"rax"}, "cwde": {"rax"}, "cbw": {"rax"},
                 "cpuid": {"rax", "rbx", "rcx", "rdx"}, "rdtsc": {"rax", "rdx"}, "rdtscp": {"rax", "rcx", "rdx"},
                 "syscall": {"rax", "rcx", "r11"}, "stos": {"rdi", "rcx"}, "movs": {"rsi", "rdi", "rcx"},
                 "lods": {"rax", "rsi", "rcx"}, "scas": {"rdi", "rcx"}, "cmps": {"rsi", "rdi", "rcx"}, "loop": {"rcx"},
                 "push": {"rsp"}, "pop": {"rsp"}, "leave": {"rsp", "rbp"}, "enter": {"rsp", "rbp"}}


def _plf_gpr_map() -> Dict[str, str]:
    g = {}
    for b, ns in (("rax", "eax ax al ah"), ("rbx", "ebx bx bl bh"), ("rcx", "ecx cx cl ch"), ("rdx", "edx dx dl dh"),
                  ("rsi", "esi si sil"), ("rdi", "edi di dil"), ("rbp", "ebp bp bpl"), ("rsp", "esp sp spl")):
        for n_ in [b] + ns.split():
            g[n_] = b
    for k in range(8, 16):
        for s in ("", "d", "w", "b"):
            g[f"r{k}{s}"] = f"r{k}"
    return g


_PLF_GPR = _plf_gpr_map()
_PLF_VREGS = frozenset(f"v{k}" for k in range(32))
_PLF_CALL_CLOBBER = frozenset({"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"}) | _PLF_VREGS


def _plf_reg(op: str) -> Optional[str]:
    """Canonical register name of a bare register operand (xmm/ymm/zmm N -> vN, GPR -> 64-bit name), else None."""
    t = op.strip().lower()
    m = re.fullmatch(r"[xyz]mm(\d+)", t)
    return "v" + m.group(1) if m else _PLF_GPR.get(t)


def _plf_mem(op: str) -> Optional[str]:
    m = re.search(r"\[([^\]]*)\]", op)
    return "[" + m.group(1) + "]" if m else None


def _plf_ins(addr: int, text: str, part: str) -> dict:
    body, _, cmt = text.partition("#")
    toks = body.split(None, 1)
    while len(toks) > 1 and toks[0] in _PLF_PREFIX:
        toks = toks[1].split(None, 1)
    mnem = toks[0] if toks else ""
    rest = toks[1].strip() if len(toks) > 1 else ""
    ins = {"addr": addr, "mnem": mnem, "text": text.strip(), "part": part, "ops": [], "target": None, "tsym": None,
           "va": None}
    cm = re.match(r"\s*([0-9a-f]+)\b", cmt)
    if cm:
        ins["va"] = int(cm.group(1), 16)
    jm = _PLF_JT.fullmatch(rest)
    if (mnem.startswith("j") or mnem.startswith("loop") or mnem == "call") and jm:
        ins["target"], ins["tsym"] = int(jm.group(1), 16), jm.group(2)
    elif rest:
        ins["ops"] = [s.strip() for s in rest.split(",")]
    return ins


def _plf_parse(text: str, symbol: str, part: str) -> List[dict]:
    """Instructions of one symbol in an `objdump -d -M intel --no-show-raw-insn --disassemble=SYMBOL` listing."""
    lines = text.splitlines()
    heads = [k for k, ln in enumerate(lines) if _PLF_HDR.match(ln) and _PLF_HDR.match(ln).group(2) == symbol]
    if not heads:
        return []
    need(len(heads) == 1, f"C22b: symbol {symbol} appears {len(heads)} times in the disassembly; refusing")
    out = []
    for ln in lines[heads[0] + 1:]:
        if _PLF_HDR.match(ln) or ln.startswith("Disassembly of section"):
            break
        m = _PLF_INS.match(ln)
        if m:
            out.append(_plf_ins(int(m.group(1), 16), m.group(2), part))
    return out


def _plf_writes(x: dict) -> set:
    """Registers an instruction may write (canonical names); calls clobber every caller-saved register."""
    m, ops = x["mnem"], x["ops"]
    regs = [_plf_reg(o_) for o_ in ops]
    if m == "call":
        return set(_PLF_CALL_CLOBBER)
    if m == "vzeroall":
        return set(_PLF_VREGS)
    w = set(_PLF_IMPLICIT.get(m, set()))
    if m in ("xchg", "xadd", "cmpxchg") or m.startswith(("vgather", "vpgather")):
        return w | {r for r in regs if r} | ({"rax"} if m == "cmpxchg" else set())
    if m in ("mul", "imul", "div", "idiv") and len(ops) == 1:
        w |= {"rax", "rdx"}
    if not (m in _PLF_NOWRITE or m.startswith("j")) and regs and regs[0]:
        w.add(regs[0])
    return w


def _plf_objdump(lib: Path, symbol: str, which=shutil.which) -> str:
    exe = which("objdump")
    need(bool(exe), "C22b: objdump (GNU binutils) is required to fingerprint print_large_forces; refusing")
    r = subprocess.run([exe, "-d", "-M", "intel", "--no-show-raw-insn", f"--disassemble={symbol}", str(lib)],
                       capture_output=True, text=True, timeout=600)
    need(r.returncode == 0, f"C22b: objdump failed on {Path(lib).name} (rc {r.returncode})")
    return r.stdout


def elf_cstring(path: Path, va: int) -> Optional[bytes]:
    """NUL-terminated string at virtual address va of a little-endian ELF64 file (from its section headers)."""
    with open(path, "rb") as fh:
        hdr = fh.read(64)
        need(hdr[:4] == b"\x7fELF" and hdr[4] == 2 and hdr[5] == 1, f"{Path(path).name}: not a little-endian ELF64 file")
        shoff = struct.unpack_from("<Q", hdr, 0x28)[0]
        shentsize, shnum = struct.unpack_from("<HH", hdr, 0x3A)
        fh.seek(shoff)
        sh = fh.read(shentsize * shnum)
        for k in range(shnum):
            _, typ, _, addr, off, size = struct.unpack_from("<IIQQQQ", sh, k * shentsize)
            if typ not in (0, 8) and addr and addr <= va < addr + size:
                fh.seek(off + va - addr)
                return fh.read(min(4096, addr + size - va)).split(b"\0", 1)[0]
    return None


def _plf_trace(main: List[dict], k: int, S: str, cstr1) -> int:
    """Follow the float32 sqrt result S from main[k] in straight-line code: vcvtss2sd D,_,S, then register and stack moves
    until a printf call that takes it in xmm3 with rdx = the address of PLF_FORMAT. Returns the call's index."""
    at = f"{main[k]['addr']:x}"
    D, locs, rdx_va = None, set(), None
    for j in range(k + 1, len(main)):
        x = main[j]
        m, ops = x["mnem"], x["ops"]
        need(not (m.startswith("j") or m.startswith("loop") or m in ("ret", "ud2", "hlt")),
             f"C22b: the sqrt at {at} does not reach a printf call in straight-line code; refusing")
        w = _plf_writes(x)
        if D is None:
            r = [_plf_reg(o_) for o_ in ops]
            if m == "vcvtss2sd" and len(r) == 3 and r[2] == S and r[0] is not None:
                D = r[0]
                locs = {D}
                continue
            need(S not in w, f"C22b: the sqrt result at {at} is overwritten before vcvtss2sd; refusing")
            continue
        if m == "call":
            if "printf" in (x["tsym"] or ""):
                need("v3" in locs, f"C22b: xmm3 at the printf call {x['addr']:x} is not the sqrt at {at}; refusing")
                need(rdx_va is not None, f"C22b: no rip-relative format pointer in rdx at the printf call {x['addr']:x}")
                fmt = cstr1(rdx_va)
                need(fmt == PLF_FORMAT, f"C22b: the printf format at {rdx_va:x} is {fmt!r}, not {PLF_FORMAT!r}; refusing")
                return j
            need(not any(s in (x["tsym"] or "") for s in _PLF_NORETURN), f"C22b: noreturn call after the sqrt at {at}")
            locs = {l_ for l_ in locs if l_.startswith("[")}
            rdx_va = None
            continue
        if m == "lea" and len(ops) == 2 and _plf_reg(ops[0]) == "rdx":
            rdx_va = x["va"] if "[rip" in ops[1] else None
            continue
        if m in ("vmovsd", "movsd", "vmovq", "movq", "vmovapd", "movapd", "vmovaps", "movaps") and len(ops) == 2:
            rd, rs = _plf_reg(ops[0]), _plf_reg(ops[1])
            if "[" in ops[0] and rs in locs:
                locs.add(_plf_mem(ops[0]))
                continue
            if rd is not None and (("[" in ops[1] and _plf_mem(ops[1]) in locs) or (rs is not None and rs in locs)):
                locs.add(rd)
                continue
        locs -= w
        if "rdx" in w:
            rdx_va = None
        if ops and "[" in ops[0]:
            locs.discard(_plf_mem(ops[0]))
        for l_ in [l_ for l_ in locs if l_.startswith("[")]:
            if _PLF_GPR.get(re.match(r"\[([a-z0-9]*)", l_).group(1)) in w:
                locs.discard(l_)
    raise ScoreError(f"C22b: the sqrt at {at} reaches no printf call; refusing")


def plf_fingerprint(lib: Path, disasm=None, cstr=None) -> dict:
    """C22(b) C-b: bind the library that printed a -pforce 0 text (sha256) and refuse unless its print_large_forces
    computes the printed |F| exactly as pforce_norm32 emulates it (rules: module docstring C22(b))."""
    lib = Path(lib)
    need(lib.is_file(), f"C22b: pforce_binary {lib.name} is missing")
    dis, cs = disasm or _plf_objdump, cstr or elf_cstring
    main = _plf_parse(dis(lib, PLF_SYMBOL), PLF_SYMBOL, "main")
    need(bool(main), f"C22b: print_large_forces ({PLF_SYMBOL}) not found in {lib.name}; refusing")
    cold = _plf_parse(dis(lib, PLF_SYMBOL + ".cold"), PLF_SYMBOL + ".cold", "cold")
    allins = main + cold
    need(not any(x["mnem"] in ("", "(bad)") for x in allins), f"C22b: undecodable instruction in {lib.name}; refusing")
    lo, hi = main[0]["addr"], main[-1]["addr"]
    at = {x["addr"]: k for k, x in enumerate(main)}
    need(len(at) == len(main), "C22b: duplicate instruction addresses; refusing")

    def is_jump(m):
        return m.startswith("j") or m.startswith("loop")

    def noreturn(x):
        return x["mnem"] == "call" and any(s in (x["tsym"] or "") for s in _PLF_NORETURN)
    for x in allins:
        if (is_jump(x["mnem"]) or x["mnem"] == "call") and x["target"] is None:
            raise ScoreError(f"C22b: indirect {x['mnem']} at {x['addr']:x} in {lib.name}; refusing")
        if is_jump(x["mnem"]) and lo <= x["target"] <= hi:
            need(x["part"] == "main", f"C22b: the .cold part jumps back into print_large_forces at {x['addr']:x}; refusing")
            need(x["target"] in at, f"C22b: jump into the middle of an instruction at {x['target']:x}; refusing")
    # basic blocks and edges of the main part (a jump out of it, to .cold or a tail call, leaves the function)
    jt = {at[x["target"]] for x in main if is_jump(x["mnem"]) and x["target"] in at}
    leaders = {0} | jt | {k + 1 for k, x in enumerate(main)
                          if k + 1 < len(main) and (is_jump(x["mnem"]) or x["mnem"] in ("ret", "ud2", "hlt") or noreturn(x))}
    starts = sorted(leaders)
    blocks = [(s, starts[i + 1] if i + 1 < len(starts) else len(main)) for i, s in enumerate(starts)]
    blk_of = {k: bi for bi, (s, e) in enumerate(blocks) for k in range(s, e)}
    succ = [[] for _ in blocks]
    for bi, (s, e) in enumerate(blocks):
        x = main[e - 1]
        if is_jump(x["mnem"]):
            if x["target"] in at:
                succ[bi].append(blk_of[at[x["target"]]])
            if x["mnem"] != "jmp" and bi + 1 < len(blocks):
                succ[bi].append(bi + 1)
        elif not (x["mnem"] in ("ret", "ud2", "hlt") or noreturn(x)) and bi + 1 < len(blocks):
            succ[bi].append(bi + 1)
    preds = [[] for _ in blocks]
    for bi, ss in enumerate(succ):
        for t in ss:
            preds[t].append(bi)
    pad = {bi for bi in range(1, len(blocks)) if not preds[bi] and all(main[k]["mnem"] == "nop" for k in range(*blocks[bi]))}
    preds = [[p for p in ps if p not in pad] for ps in preds]
    W = [_plf_writes(x) for x in main]

    def regs(x):
        return [_plf_reg(o_) for o_ in x["ops"]]

    def last_write(k, r):
        return next((j for j in range(k - 1, -1, -1) if r in W[j]), None)

    def load_base(j, r, off):
        x = main[j]
        mm = _PLF_LOAD.fullmatch(x["ops"][1]) if x["mnem"] == "vmovss" and len(x["ops"]) == 2 else None
        if not mm or _plf_reg(x["ops"][0]) != r or (int(mm.group(2), 16) if mm.group(2) else 0) != off:
            return None
        return _plf_reg(mm.group(1))
    chains = []
    for k0, x0 in enumerate(main):
        r0 = regs(x0)
        if x0["mnem"] != "vmulss" or len(r0) != 3 or None in r0 or r0[1] != r0[2] or r0[0] == r0[1]:
            continue
        T, Y = r0[0], r0[1]
        k1 = next((j for j in range(k0 + 1, len(main)) if main[j]["mnem"] == "vfmadd132ss" and T in regs(main[j])), None)
        r1 = regs(main[k1]) if k1 is not None else []
        if not (len(r1) == 3 and r1[1] == T and r1[0] == r1[2] and r1[0] not in (T, Y) and last_write(k1, T) == k0):
            continue
        Xr = r1[0]
        k2 = next((j for j in range(k1 + 1, len(main)) if main[j]["mnem"] == "vfmadd132ss" and Xr in regs(main[j])), None)
        r2 = regs(main[k2]) if k2 is not None else []
        if not (len(r2) == 3 and r2[1] == Xr and r2[0] == r2[2] and r2[0] not in (T, Y, Xr) and last_write(k2, Xr) == k1):
            continue
        Z = r2[0]
        jy, jx, jz = last_write(k0, Y), last_write(k1, Xr), last_write(k2, Z)
        if None in (jy, jx, jz):
            continue
        B = {load_base(jy, Y, 4), load_base(jx, Xr, 0), load_base(jz, Z, 8)}
        if len(B) != 1 or None in B:
            continue
        B = B.pop()
        w0, wl = min(jy, jx, jz), max(jy, jx, jz)
        straight = (not any(is_jump(main[j]["mnem"]) or main[j]["mnem"] in ("call", "ret", "ud2", "hlt") for j in range(w0, k2))
                    and not any(j in jt for j in range(w0 + 1, k2 + 1)) and not any(B in W[j] for j in range(w0, wl)))
        chains.append({"k": (jy, jx, jz, k0, k1, k2), "B": B, "Y": Y, "X": Xr, "Z": Z, "T": T, "straight": straight})
    need(len(chains) == 1 and chains[0]["straight"],
         f"C22b: {lib.name} needs exactly one straight-line force2 chain (vmovss [B+0x4], [B], [B+0x8] -> vmulss -> "
         f"vfmadd132ss x2); found {len(chains)}, {sum(1 for c_ in chains if c_['straight'])} straight; refusing")
    c = chains[0]
    Z, k2 = c["Z"], c["k"][5]

    def transfer(bi, fact, upto=None):
        s, e = blocks[bi]
        for k in range(s, e if upto is None else upto):
            fact = True if k == k2 else (False if Z in W[k] else fact)
        return fact

    def fact_in(bi, OUT):
        return False if (bi == 0 or not preds[bi]) else all(OUT[p] for p in preds[bi])
    OUT = [True] * len(blocks)
    changed = True
    while changed:
        changed = False
        for bi in range(len(blocks)):
            fo = transfer(bi, fact_in(bi, OUT))
            if fo != OUT[bi]:
                OUT[bi], changed = fo, True
    sq = [x for x in allins if _PLF_SQRT.match(x["mnem"])]
    need(bool(sq), f"C22b: no square root in print_large_forces of {lib.name}; refusing")
    sites = []
    for x in sq:
        r = regs(x)
        need(x["part"] == "main" and x["mnem"] == "vsqrtss" and len(r) == 3 and r[1] == Z and r[2] == Z and r[0] is not None,
             f"C22b: {x['text']} at {x['addr']:x} is not vsqrtss S,Z,Z on the force2 register; refusing")
        k = at[x["addr"]]
        need(transfer(blk_of[k], fact_in(blk_of[k], OUT), upto=k),
             f"C22b: the sqrt at {x['addr']:x} is reachable without the force2 chain (or after a call or write); refusing")
        sites.append((k, r[0], _plf_trace(main, k, r[0], lambda va: cs(lib, va))))
    pcalls = sorted(x["addr"] for x in allins if x["mnem"] == "call" and "printf" in (x["tsym"] or ""))
    need(pcalls == sorted({main[j]["addr"] for _, _, j in sites}),
         f"C22b: a printf call in print_large_forces of {lib.name} is not fed by a verified sqrt site; refusing")
    xmm = lambda r: "xmm" + r[1:] if r.startswith("v") else r  # noqa: E731
    shape = {"loads": "vmovss Y,[B+0x4]; vmovss X,[B]; vmovss Z,[B+0x8]",
             "chain": "vmulss T,Y,Y; vfmadd132ss X,T,X; vfmadd132ss Z,X,Z",
             "sqrt": "vsqrtss S,Z,Z; vcvtss2sd D,S,S -> xmm3 of printf", "sqrt_sites": len(sites),
             "printf_calls": len(pcalls), "format": PLF_FORMAT.decode()}
    return {"pass": True, "rule": PFORCE_RULE, "library": lib.name, "sha256": sha256(lib), "symbol": PLF_SYMBOL,
            "instructions": {"main": len(main), "cold": len(cold)},
            "chain": {"base": c["B"], "regs": {k_: xmm(c[k_]) for k_ in ("Y", "X", "Z", "T")},
                      "at": [f"{main[k]['addr']:x}" for k in c["k"]]},
            "sqrt_sites": [{"at": f"{main[k]['addr']:x}", "S": xmm(S), "printf_at": f"{main[j]['addr']:x}"} for k, S, j in sites],
            "shape": shape, "fingerprint_sha256": hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()}


def forces_from(o, path: Path, step: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if path.suffix == ".npz":
        z = np.load(path)
        need(int(z["step"]) == step, f"{path.name}: step {int(z['step'])} != {step}")
        return z["x"].astype(np.float64), z["f"].astype(np.float64), z["box"].astype(np.float64)
    fr = frame_at(o, path, step, ("x", "f", "box"))
    return fr.x.astype(np.float64), fr.f.astype(np.float64), fr.box.astype(np.float64)


def read_aver_xvg(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """gmx energy -aver table for one term: time, instantaneous value, interval mean (esum/nsum), interval rmsd."""
    rows = []
    for ln in Path(path).read_text(errors="replace").splitlines():
        s = ln.strip()
        if not s or s[0] in "#@":
            continue
        v = [float(x) for x in s.split()]
        need(len(v) >= 3, f"{Path(path).name}: not a gmx energy -aver table (time, value, interval mean)")
        rows.append(v[:3])
    need(len(rows) >= 2, f"{Path(path).name}: fewer than 2 -aver rows")
    a = np.array(rows, dtype=np.float64)
    return a[:, 0], a[:, 2]


def g36_leg_blocks(o, frames, aver, nm: str, mode: str, ctx: dict) -> Tuple[np.ndarray, np.ndarray, bool]:
    """C20(d): one 50k leg -> (block times ps, block values, short final interval dropped)."""
    s, _ = load_series(o, frames, ctx)
    need(nm in s, f"G-3.6 thermo: observable {nm!r} missing from a leg")
    t = np.asarray(s["time"], dtype=np.float64)
    y = np.asarray(s[nm], dtype=np.float64)
    need(len(t) >= 3, "G-3.6 thermo: a leg needs >= 3 EDR frames")
    d = np.diff(t)
    nominal = float(np.median(d))
    regular = np.abs(d - nominal) <= 1e-6 * max(nominal, 1.0)
    dropped, t_drop = False, None
    if not regular[-1] and d[-1] < nominal:
        dropped, t_drop = True, float(t[-1])
        t, y, regular = t[:-1], y[:-1], regular[:-1]
    need(bool(np.all(regular)), f"G-3.6 thermo {nm}: irregular EDR frame interval (only a short final interval may be dropped)")
    bt, bv = t[1:], y[1:]
    if mode == "edr_interval_mean":
        ta, va = read_aver_xvg(ctx["res"](aver))
        if dropped:
            keep = np.abs(ta - t_drop) > 1e-6
            ta, va = ta[keep], va[keep]
        need(len(ta) == len(bt) and bool(np.allclose(ta, bt, rtol=0.0, atol=1e-6)),
             f"G-3.6 thermo {nm}: -aver rows do not match the EDR frame intervals")
        bv = va
    return bt, bv, dropped


def g36_side(o, legs: list, avers, nm: str, mode: str, ctx: dict) -> Tuple[dict, np.ndarray]:
    need(len(legs) >= 2, f"G-3.6 thermo {nm}: >= 2 legs per engine")
    if mode == "edr_interval_mean":
        need(isinstance(avers, list) and len(avers) == len(legs), f"G-3.6 thermo {nm}: one -aver file per leg")
    bl = [g36_leg_blocks(o, legs[i], avers[i] if mode == "edr_interval_mean" else None, nm, mode, ctx) for i in range(len(legs))]
    t0 = bl[0][0]
    need(all(len(b[0]) == len(t0) and bool(np.allclose(b[0], t0, rtol=0.0, atol=1e-6)) for b in bl),
         f"G-3.6 thermo {nm}: legs have different block times")
    B = np.mean(np.array([b[1] for b in bl]), axis=0)
    need(len(B) >= G36_MIN_BLOCKS, f"G-3.6 thermo {nm}: needs >= {G36_MIN_BLOCKS} blocks (got {len(B)})")
    return ({"mean": float(B.mean()), "se": float(B.std(ddof=1) / math.sqrt(len(B))), "n_blocks": int(len(B)), "legs": len(legs),
             "first_last_block_ps": [float(t0[0]), float(t0[-1])], "dropped_short_final": [bool(b[2]) for b in bl]}, t0)


def g36_compare(o, T: dict, names: List[str], ctx: dict) -> Dict[str, dict]:
    mode = T.get("blocks")
    need(mode in ("edr_frames", "edr_interval_mean"), "G-3.6 thermo needs blocks = edr_frames | edr_interval_mean (section 8.8d)")
    out = {}
    for nm in names:
        av_v = (T.get("v73_aver") or {}).get(nm) if mode == "edr_interval_mean" else None
        av_f = (T.get("frozen_aver") or {}).get(nm) if mode == "edr_interval_mean" else None
        sv, tv = g36_side(o, list(T["v73"]), av_v, nm, mode, ctx)
        sf, tf = g36_side(o, list(T["frozen"]), av_f, nm, mode, ctx)
        need(len(tv) == len(tf) and bool(np.allclose(tv, tf, rtol=0.0, atol=1e-6)), f"G-3.6 thermo {nm}: V73 and frozen block times differ")
        F = float(G36_F[nm])
        k = abs(sv["mean"] - sf["mean"]) / max(math.hypot(F * sv["se"], F * sf["se"]), 1e-300)
        out[nm] = {"v73": sv, "frozen": sf, "F": F, "k_se": k, "pass": k <= REGRESSION_SE}
    return out


def g36_files(T: dict) -> set:
    fs = {str(p) for p in list(T.get("v73", [])) + list(T.get("frozen", []))}
    for key in ("v73_aver", "frozen_aver"):
        for v in (T.get(key) or {}).values():
            fs |= {str(p) for p in v}
    return fs


def thermo_c20(o, z: dict, ctx: dict) -> Tuple[dict, bool]:
    """C20(d) G-3.6 50k thermo (section 8.8d) with P1-T."""
    T = z["thermo"]
    res = ctx["res"]
    names = list(T.get("observables", []))
    miss = [nm for nm in G36_GATED if nm not in names]
    need(not miss, f"{z['id']}: G-3.6 thermo must gate {list(G36_GATED)} (section 8.8d); missing {miss}")
    gated = g36_compare(o, T, list(G36_GATED), ctx)
    reported = {}
    for nm in [n for n in names if n not in G36_GATED]:
        legs = []
        for key in ("v73", "frozen"):
            for p in T[key]:
                s, _ = load_series(o, p, ctx)
                need(nm in s, f"{z['id']}: reported thermo observable {nm!r} missing from a leg")
                tt, yy = np.asarray(s["time"], dtype=np.float64), np.asarray(s[nm], dtype=np.float64)
                legs.append({"engine": key, "mean": float(yy.mean()),
                             "theil_sen_per_ns": theil_sen_per_ns(tt, yy) if len(tt) >= 10 else None})
        reported[nm] = {"gated": False, "legs": legs}
    failing = [nm for nm, r in gated.items() if not r["pass"]]
    out = {"rule": "section 8.8d: EDR-interval blocks, blockwise mean over legs, k = |dmean| / hypot(F SE_v73, F SE_frozen) <= 2",
           "blocks": T.get("blocks"), "gated": gated, "reported": reported}
    R = T.get("remeasure")
    if R and not failing:
        out["p1t_note"] = "remeasure ignored: no gated observable failed"
    elif R:
        need(R.get("blocks", T.get("blocks")) == T.get("blocks"), f"{z['id']}: P1-T re-measurement must keep the block mode")
        need(len(R.get("v73", [])) >= 2 and len(R.get("frozen", [])) >= 2, f"{z['id']}: P1-T re-measurement needs >= 2 fresh legs per engine")
        old = {sha256(res(p)) for p in g36_files(T)}
        new = {sha256(res(p)) for p in g36_files(R)}
        need(not (old & new), f"{z['id']}: P1-T re-measurement must use fresh legs (new files)")
        rm = g36_compare(o, dict(R, blocks=T.get("blocks")), failing, ctx)
        for nm in failing:
            gated[nm] = {"status": "PASS_P1T" if rm[nm]["pass"] else "FAIL_FINAL_P1T", "pass": rm[nm]["pass"],
                         "original_verbatim": gated[nm], "remeasure": rm[nm]}
        out["p1t"] = {"failing_original": failing}
    for nm in gated:
        gated[nm].setdefault("status", ("PASS" if gated[nm]["pass"] else "FAIL"))
    return out, all(r["pass"] for r in gated.values())


def score_zero_regression(o, z: dict, ctx: dict) -> dict:
    res = ctx["res"]
    step = int(z.get("step", 0))
    xv, Fv, bv = forces_from(o, res(z["v73"][0]), step)
    frz = [forces_from(o, res(p), step) for p in z["frozen"]]
    need(len(frz) >= 2, f"{z['id']}: frozen self-vs-self envelope needs >= 2 runs")
    from types import SimpleNamespace
    images = 0
    for xf, _, bf in frz:
        ss = same_start_images(SimpleNamespace(x=xf, box=bf), SimpleNamespace(x=xv, box=bv), np.zeros(len(xv), dtype=bool))
        need(np.array_equal(np.float32(bf), np.float32(bv)) and ss["ok"],
             f"{z['id']}: V73 and frozen step-{step} forces are not at the same x/box (bitwise or exact lattice image, C20e)")
        images = max(images, ss["n_images"])
    Ff = [f_ for _, f_, _ in frz]
    env = max(float(np.linalg.norm(Ff[a] - Ff[b], axis=1).max()) for a in range(len(Ff)) for b in range(a + 1, len(Ff)))
    floor = ENV_ULP * U32F * float(np.linalg.norm(Ff[0], axis=1).max()) + 1e-5
    dev = float(np.linalg.norm(Fv - Ff[0], axis=1).max())
    out = {"tag": f"zero-{z['id']}", "id": z["id"], "gate": "G-3.6", "frozen_engine": z.get("frozen_engine"),
           "forces": {"pass": dev <= ENV_K * max(env, floor), "max_dev": dev, "envelope": env, "floor": floor,
                      "frozen_source": [Path(p).suffix for p in z["frozen"]],
                      "same_x": {"x_bitwise": images == 0, "lattice_images": images}}}
    ok = out["forces"]["pass"]
    if z.get("pforce"):
        need(len(z["pforce"]) == len(z["frozen"]), f"{z['id']}: one pforce text per frozen force sidecar")
        libs = z.get("pforce_binary")
        need(isinstance(libs, list) and len(libs) == len(z["pforce"]),
             f"{z['id']}: pforce needs pforce_binary, the library that printed each text (C22b, section 8.10(b) C-b)")
        tools = ctx.get("plf_tools") or (None, None)     # selftest-only seam: manifests cannot set ctx keys
        out["pforce_binary"] = [plf_fingerprint(res(b), *tools) for b in libs]
        pp = [pforce_parity(res(t), xf, ff, step) for (xf, ff, _), t in zip(frz, z["pforce"])]
        out["pforce_parity"] = pp
        ok &= all(p["pass"] for p in pp)
    elif any(Path(p).suffix == ".npz" for p in z["frozen"]):
        raise ScoreError(f"{z['id']}: frozen force sidecars need their -pforce 0 text for parity (NEON 1916 ruling 4)")
    if z.get("edr_parity"):
        E = z["edr_parity"]
        side = [o.load_energies(res(p)) for p in E["sidecar"]]
        unm = [o.load_energies(res(p)) for p in E["unmodified"]]
        need(len(side) >= 1 and len(unm) >= 2, f"{z['id']}: edr_parity needs sidecar energy files and >= 2 unmodified frozen runs")
        names = sorted(set.intersection(*(set(d) for d in side + unm)))
        need(names, f"{z['id']}: edr_parity: no EDR term common to every file")
        terms, okp = {}, True
        for nm in names:
            vu = [float(d[nm][0]) for d in unm]
            fl = ENV_ULP * U32F * max(abs(v) for v in vu) + 1e-6
            rr = [env_gate_scalar(float(d[nm][0]), vu, fl) for d in side]
            terms[nm] = max(rr, key=lambda q: q["dev"] / max(q["limit"], 1e-300))
            okp &= all(q["pass"] for q in rr)
        out["edr_parity"] = {"pass": bool(okp), "n_terms": len(names), "terms": terms,
                             "rule": "step-0 EDR of each sidecar dump within 3 max(unmodified self-envelope, 4 u |E| + 1e-6)"}
        ok &= okp
    elif any(Path(p).suffix == ".npz" for p in z["frozen"]):
        raise ScoreError(f"{z['id']}: frozen force sidecars need EDR parity against >= 2 unmodified frozen runs (NEON 1916 ruling 4)")
    if z.get("thermo"):
        th, tok = thermo_c20(o, z, ctx)
        out["thermo"] = th
        ok &= tok
    if z.get("bitwise"):
        b = z["bitwise"]
        need(b.get("declared") in ("bitwise", "deviation"), f"{z['id']}: declared must be bitwise|deviation")
        if b["declared"] == "bitwise":
            A = {f.step: f for f in o.read_trr(res(b["v73_trr"]))}
            B = {f.step: f for f in o.read_trr(res(b["frozen_trr"]))}

            def eq(fa, fb, k):
                va, vb = getattr(fa, k), getattr(fb, k)
                return (va is None) == (vb is None) and (va is None or np.array_equal(va, vb))
            same = sorted(A) == sorted(B) and all(all(eq(A[s], B[s], k) for k in ("x", "v", "f", "box")) for s in A)
            span = max(A) if A else -1
            out["bitwise"] = {"declared": "bitwise", "identical": bool(same), "frames": len(A), "last_step": span,
                              "fields": "x, v, f, box (every field present)", "pass": bool(same and span >= 1000)}
        else:
            out["bitwise"] = {"declared": "deviation", "pass": True, "note": "non-bitwise declared (NEON 1916 ruling 4)"}
        ok &= out["bitwise"]["pass"]
    out["pass"] = bool(ok)
    return out


# =================================================================================================
# G-4
# =================================================================================================
def score_g4(g4: dict, ctx: dict) -> dict:
    res = ctx["res"]
    rec, gates = [], set()
    for p in g4.get("receipts", []):
        sm = json.loads(res(p).read_text()).get("summary", {})
        gates.add(sm.get("gate"))
        rec.append({"file": Path(p).name, "gate": sm.get("gate"), "gate_pass": bool(sm.get("gate_pass"))})
    pre = bool(rec) and all(r["gate_pass"] for r in rec) and {"G-0", "G-1", "G-2", "G-3"} <= gates
    arms = []
    rng = np.random.default_rng(20261220)
    for a in g4.get("pairs", []):
        P = np.asarray(a["ns_day"], dtype=np.float64)
        need(P.ndim == 2 and P.shape[1] == 2 and np.all(P > 0), f"{a.get('arm')}: ns_day must be [[ref, v73], ...]")
        r = P[:, 1] / P[:, 0]
        boot = rng.choice(r, size=(G4_BOOT, len(r)), replace=True).mean(axis=1)
        cw = a.get("cap_w") or {}
        caps_ok = cw.get("before") is not None and cw.get("after") is not None and abs(float(cw["before"]) - float(cw["after"])) <= 1.0
        arms.append({"tag": f"g4-{a['arm']}", "arm": a["arm"], "pairs": int(len(r)), "ratio_mean": float(r.mean()),
                     "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "cap_w": cw,
                     "caps_ok_C8": caps_ok, "kernel_us": a.get("kernel_us"), "tier_switch": a.get("tier_switch"),
                     "pass": len(r) >= G4_MIN_PAIRS and caps_ok})
    return {"preconditions": {"pass": pre, "receipts": rec, "gates_present": sorted(g for g in gates if g)},
            "arms": arms, "pass": pre and bool(arms) and all(x["pass"] for x in arms)}


# =================================================================================================
# Runner
# =================================================================================================
def load_manifest(path: Path) -> Tuple[dict, dict]:
    m = json.loads(Path(path).read_text())
    need(m.get("schema") == SCHEMA, f"manifest schema must be {SCHEMA!r}")
    base = Path(path).resolve().parent

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else (base / q)

    st = m.get("stock", {})
    ctx = {"res": res, "stock_g0": res(st["g0"]) if st.get("g0") else None,
           "stock_nodd": res(st["no_dd"]) if st.get("no_dd") else None,
           "fixtures": res(st["fixtures"]) if st.get("fixtures") else None,
           "counter_bits": sum(int(b, 16) for b in m.get("counter_bits", ["0x40000"]))}
    return m, ctx


def write_receipt(outdir: Path, name: str, rep: dict) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / name
    p.write_text(json.dumps(rep, indent=1, sort_keys=True, default=jdefault))
    files = sorted(q for q in outdir.iterdir() if q.is_file() and q.name != "SHA256SUMS")
    (outdir / "SHA256SUMS").write_text("".join(f"{sha256(q)}  {q.name}\n" for q in files))
    return p


def safe(fn, base: dict, *args) -> dict:
    try:
        return fn(*args)
    except Exception as ex:   # one failing item fails that item, never the whole gate silently
        kind = "error" if isinstance(ex, ScoreError) or type(ex).__name__ == "OracleError" else "exception"
        return dict(base, **{"pass": False, kind: f"{type(ex).__name__}: {ex}"})


def g3_anchor_ok(it: dict, idd: str) -> bool:
    rows = it.get("frozen_geometry_class_anchors_reported") or (it.get("row_2ns_verbatim") or {}).get(
        "frozen_geometry_class_anchors_reported") or []
    want = "semi" if idd in G3_MEMBRANES else "iso"
    return any(str(r.get("pcoupltype", "")).lower().startswith(want) for r in rows)


def g3_coverage(items: List[dict]) -> dict:
    """C19: the section 8.4 census, fail-closed (only passing items count)."""
    ok = [i for i in items if i.get("pass")]
    miss: List[str] = []
    starts = {(i.get("id"), i.get("model")) for i in ok if i.get("gate") == "G-3 5.1 start"}
    miss += [f"start {a}/{b}" for a, b in G3_START_REQUIRED if (a, b) not in starts]
    miss += [f"start {a}/{b} (G-2-only, NEON 2012)" for a, b in G2_ONLY_STARTS if (a, b) not in starts]
    drift = {(i.get("id"), i.get("model"), i.get("ensemble")): i for i in ok if i.get("gate") in ("G-3.1", "G-3.2")}
    for idd, models in G3_DRIFT_MODELS.items():
        for mdl in models:
            for ens in ("nvt", "npt"):
                it, want = drift.get((idd, mdl, ens)), g3_ref_kinds(idd, ens)
                if it is None:
                    miss.append(f"drift {idd}/{mdl}/{ens}")
                elif it.get("ref_kind") not in want:
                    miss.append(f"drift {idd}/{mdl}/{ens}: reference kind {it.get('ref_kind')} not in {list(want)}")
                elif want == ("V73_neutral_counterpart",) and ens == "npt" and not g3_anchor_ok(it, idd):
                    miss.append(f"drift {idd}/{mdl}/npt: same-host frozen geometry-class anchor missing")
    cross = {(i.get("id"), i.get("pair")) for i in ok if i.get("gate") in ("G-3.3", "G-3.5") and i.get("census_row")}
    miss += [f"cross {a}/{b}" for a, b in G3_CROSS_REQUIRED if (a, b) not in cross]
    san = {(i.get("id"), i.get("model")) for i in ok if i.get("gate") == "G-3.4" and i.get("census_row")}
    miss += [f"sanity {a}/{m}" for a, ms in G3_PROD.items() for m in ms if (a, m) not in san]
    zero = {i.get("frozen_engine") for i in ok if i.get("gate") == "G-3.6" and "thermo" in i and "bitwise" in i}
    miss += [f"zero-regression {z} (forces + 50k thermo + declaration)" for z in G3_ZERO_REQUIRED if z not in zero]
    return {"complete": not miss, "n_missing": len(miss), "missing": miss}


def run_gate(gate: str, a) -> int:
    o, osha = load_module(Path(a.oracle) if a.oracle else HERE / "opus_v73_oracle.py", a.oracle_sha, "opus_v73_oracle")
    m, ctx = load_manifest(Path(a.manifest))
    tmp = None
    if a.cache:
        ctx["cache"] = Path(a.cache)
        ctx["cache"].mkdir(parents=True, exist_ok=True)
    else:
        tmp = ctx["cache"] = Path(tempfile.mkdtemp(prefix="opus_v73_scorer_"))
    prov = {"scorer": VERSION, "scorer_sha256": sha256(__file__), "oracle_sha256": osha, "manifest_sha256": sha256(a.manifest),
            "engine": m.get("engine"), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    items: List[dict] = []
    body: dict = {}
    complete = True

    def note(it):
        items.append(it)
        print(json.dumps({k: it.get(k) for k in ("tag", "pass", "error", "exception")}), flush=True)

    try:
        if gate in ("g0", "g1"):
            need(ctx["stock_g0"] is not None and ctx["fixtures"] is not None, "manifest needs stock.g0 and stock.fixtures")
        if gate == "g0":
            arms = expand_g0_roots(m.get("g0_roots", {}), ctx) + list(m.get("g0", []))
            need(bool(arms), "manifest needs g0_roots or g0 arms")
            for arm in arms:
                note(safe(score_g0_arm, {"tag": arm_tag(arm), "id": arm.get("id"), "mode": arm.get("mode")}, o, osha, arm, ctx))
            body["coverage"] = g0_coverage(items, ctx, list(m.get("gpus", ["sm_86", "sm_89"])))
            complete = body["coverage"]["complete"]
        elif gate == "g1":
            g1 = m.get("g1") or {}
            ctx["largest"] = set(g1.get("largest", []))
            need(bool(ctx["largest"]), "g1.largest must name the largest fixture(s) for the G-1.4 headroom check")
            arms = expand_g1_roots(g1.get("roots", {}), ctx) + list(g1.get("arms", []))
            need(bool(arms), "manifest needs g1.roots or g1.arms")
            for arm in arms:
                note(safe(score_g1_arm, {"tag": arm_tag(arm), "id": arm.get("id"), "mode": arm.get("mode")}, o, arm, ctx))
            for c in g1.get("controls", []):
                note(safe(score_control, {"tag": f"control-{c.get('name')}-{c.get('mode', '')}-{c.get('gpu', '')}", "name": c.get("name"),
                                          "mode": c.get("mode"), "gpu": c.get("gpu"), "kind": "control"}, o, osha, c, ctx))
            pos, _ = g0_expected(ctx)
            gpus = list(m.get("gpus", ["sm_86", "sm_89"]))
            got = {(i.get("id"), i.get("mode"), i.get("tier"), i.get("gpu")) for i in items if i.get("kind") == "positive" and i.get("pass")}
            body["coverage"] = {"arms_missing": [list(k) + [g] for g in gpus for k in sorted(pos) if tuple(list(k) + [g]) not in got][:100],
                                "gpus": gpus, "controls": control_coverage(items, gpus)}
            body["coverage"]["complete"] = not body["coverage"]["arms_missing"] and body["coverage"]["controls"]["complete"]
            complete = body["coverage"]["complete"]
        elif gate == "g2":
            need(isinstance(m.get("g2"), list) and m["g2"], "manifest needs g2 arms")
            for arm in m["g2"]:
                note(safe(score_g2_arm, {"tag": f"{arm.get('id')}-{arm.get('mode')}-N{arm.get('N')}", "id": arm.get("id"),
                                         "mode": arm.get("mode")}, o, arm, ctx))
            body["coverage"] = g2_coverage(items)
            body["G-2.3"] = g23_family(m["g2"], items)          # C22a: the scope's single G-2.3 decision, a gate item
            note({k: body["G-2.3"][k] for k in ("tag", "kind", "rule", "verdict", "pass", "p_family", "p_power")})
            complete = body["coverage"]["complete"]
        elif gate == "g3":
            tool, tsha = load_module(HERE / "opus_vals6_drift_decomp.py", DRIFT_TOOL_SHA, "opus_vals6_drift_decomp")
            prov["drift_tool_sha256"] = tsha
            g3 = m.get("g3") or {}
            need(bool(g3), "manifest needs g3")
            for st_ in g3.get("starts", []):
                note(safe(score_start, {"tag": f"start-{st_.get('id')}-{st_.get('model', '')}"}, o, st_, ctx))
            for d in g3.get("drift", []):
                note(safe(score_drift, {"tag": f"drift-{d.get('id')}-{d.get('model', '')}"}, o, d, ctx, tool))
            for c in g3.get("cross", []):
                note(safe(score_cross, {"tag": f"cross-{c.get('id')}"}, o, c, ctx))
            for s in g3.get("sanity", []):
                note(safe(score_sanity, {"tag": f"sanity-{s.get('id')}"}, o, s, ctx))
            for z in g3.get("zero_regression", []):
                note(safe(score_zero_regression, {"tag": f"zero-{z.get('id')}"}, o, z, ctx))
            body["coverage"] = g3_coverage(items)
            complete = body["coverage"]["complete"]
        elif gate == "g4":
            need(bool(m.get("g4")), "manifest needs g4")
            body = score_g4(m["g4"], ctx)
            items = body["arms"] + [{"tag": "preconditions", "pass": body["preconditions"]["pass"]}]
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    allp = bool(items) and all(i.get("pass") for i in items)
    summ = {"gate": gate.upper().replace("G", "G-"), "n": len(items), "n_pass": sum(1 for i in items if i.get("pass")),
            "all_pass": allp, "complete": bool(complete), "gate_pass": allp and bool(complete), **prov}
    p = write_receipt(Path(a.out), f"{gate}_receipt.json", {"summary": summ, "items": items, "body": body})
    print(json.dumps({k: summ[k] for k in ("gate", "n", "n_pass", "all_pass", "complete", "gate_pass")}), "->", p.name)
    return 0 if summ["gate_pass"] else 1


# =================================================================================================
# Self-test: detection power on real stock references plus synthetic engine outputs
# =================================================================================================
def trr_bytes(template: Path, steps: List[int], xs=None, fs=None, dt=0.02) -> bytes:
    data = Path(template).read_bytes()
    n = struct.unpack_from(">i", data, 64)[0]
    need(len(data) == 120 + 36 * n and struct.unpack_from(">3i12s", data) == (1993, 13, 12, b"GMX_trn_file"),
         "template must be a single-frame float TRR with box/x/v/f")
    out = bytearray()
    for k, s in enumerate(steps):
        fr = bytearray(data)
        struct.pack_into(">i", fr, 68, int(s))
        struct.pack_into(">f", fr, 76, float(s) * dt)
        if xs is not None and xs[k] is not None:
            fr[120:120 + 12 * n] = np.asarray(xs[k], dtype=">f4").tobytes()
        if fs is not None and fs[k] is not None:
            fr[120 + 24 * n:120 + 36 * n] = np.asarray(fs[k], dtype=">f4").tobytes()
        out += fr
    return bytes(out)


def write_xvg(path: Path, t: np.ndarray, cols: Dict[str, np.ndarray]) -> None:
    names = list(cols)
    lines = [f'@ s{k} legend "{nm}"' for k, nm in enumerate(names)]
    lines += [" ".join([f"{t[r]:.6f}"] + [f"{cols[nm][r]:.10g}" for nm in names]) for r in range(len(t))]
    path.write_text("\n".join(lines) + "\n")


def charge_text(o, sysm, x, box, tier, step=0, *, epsfac_bump=0, m_bump=0, beyond_bump=0, cj=0.0, cji=0.0, baros=0.0) -> str:
    cc = o.coulomb_constants(sysm.ir)
    ef = np.frombuffer(np.float32(cc["epsfac_f32"]).tobytes(), np.int32)[0] + epsfac_bump
    ef = float(np.frombuffer(np.int32(ef).tobytes(), np.float32)[0])
    geo = charged_excl_geometry(o, sysm, x, box) if x is not None else {"ge_rc": 0, "n": 0}
    pme = sysm.ir["coulombtype"] in PME_TYPES
    h = lambda v: float(v).hex()  # noqa: E731
    return ("GMX5X_CHARGE step=%d M=%d nTypes=%d tier=%s alpha=%s rcElec=%s k_half=0 grid=0,0,0 replans=0 epsfac=%.8g "
            "epsfac_hex=%s k_rf=%.8g k_rf_hex=%s c_rf=%.8g c_rf_hex=%s beta=%.8g beta_hex=%s n_excl=%d beyond=%d "
            "beyond_total=0 first=-1 cutoff_jump_state=%.10g cutoff_jump_integral=%.10g therm_integral=0,0,0 baros_integral=%.10g\n") % (
        step, int(np.sum(sysm.q != 0)) + m_bump, sysm.c6.shape[0], tier, h(cc.get("beta", 0.0)), h(np.float32(sysm.ir["rcoulomb"])),
        ef, h(ef), cc["krf_f32"], h(cc["krf_f32"]), cc["crf_f32"], h(cc["crf_f32"]), cc.get("beta", 0.0),
        h(cc["beta"]) if pme else "nan", geo["n"], geo["ge_rc"] + beyond_bump, cj, cji, baros)


def summary_text(flags=0, steps=0) -> str:
    return ("GMX5X_FAILURE step=0 flags=0x%x\n" % flags if flags else "") + "GMX5X_SUMMARY steps=%d failure_flags=0x%x\n" % (steps, flags)


def selftest(a) -> Tuple[bool, list]:
    rep: list = []
    st = {"ok": True}

    def expect(name, got, want, detail=None):
        ok = bool(got) == bool(want)
        st["ok"] &= ok
        rep.append({"test": name, "want_pass": bool(want), "got_pass": bool(got), "ok": ok, "detail": detail})

    def raises(name, fn):
        try:
            fn()
            expect(name, True, False)
        except ScoreError as ex:
            expect(name, False, False, str(ex)[:160])

    o, osha = load_module(Path(a.oracle) if a.oracle else HERE / "opus_v73_oracle.py", a.oracle_sha, "opus_v73_oracle")
    tool, _ = load_module(HERE / "opus_vals6_drift_decomp.py", DRIFT_TOOL_SHA, "opus_vals6_drift_decomp")
    need(a.g0 and a.fixtures, "selftest needs --g0 and --fixtures")
    g0, fx = Path(a.g0).resolve(), Path(a.fixtures).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="opus_v73_scorer_selftest_"))
    ctx = {"res": lambda p: Path(p) if Path(p).is_absolute() else tmp / p, "stock_g0": g0,
           "stock_nodd": Path(a.no_dd).resolve() if a.no_dd else None, "fixtures": fx, "counter_bits": 0x40000, "cache": tmp / "cache"}
    ctx["cache"].mkdir()

    def mkrun(name, src_trr, out_text, code=0, forces=None, proof=None, xs=None, steps=(0,)):
        d = tmp / name
        d.mkdir(parents=True, exist_ok=True)
        if src_trr is not None:
            (d / "traj.trr").write_bytes(trr_bytes(src_trr, list(steps), xs=xs, fs=[forces] * len(steps) if forces is not None else None))
        if proof is not None:
            shutil.copyfile(proof, d / "proof.json")
        (d / "mdrun.out").write_text(out_text)
        (d / "exit_code").write_text(f"{code}\n")
        return d

    try:
        # ---------- sealed arm census ----------
        pos, ref = g0_expected(ctx)
        n_idmode = len({(x_, y_) for x_, y_, _ in pos})
        none_ids = sorted({x_ for x_, _, t in pos if t == "none"})
        expect("g0_census_79_positive_6_refusal", n_idmode == 79 and len(ref) == 6, True,
               {"positive_id_mode": n_idmode, "refusal": len(ref), "positive_with_tiers": len(pos), "tier_none": none_ids})
        expect("g0_neutral_sc13_fixtures_expect_tier_none", none_ids == ["MEM_NEUT_SC13", "MEM_NEUT_SC13_MIX", "MEM_NEUT_SC13_SURF"], True, none_ids)
        arms = expand_g0_roots({"sm_86": "r86", "sm_89": "r89"}, ctx)
        expect("g0_root_expansion_counts", len(arms) == 2 * (len(pos) + len(ref)), True, len(arms))
        # ---------- limit replication ----------
        for idd, mode in (("GEMINI_Q2_PURE", "rf"), ("GEMINI_Q2_PURE", "pme")):
            pd = g0 / idd / mode
            od, _ = oracle_eval(o, osha, pd / "probe.dump", fx / idd / "system.top", pd / "traj.trr", 0, ctx["cache"])
            for md in ("stock", "engine"):
                r = o.compare(od, pd / "traj.trr", None, "x", 0, md)
                p = limit_parts(o, od, md)
                mr = float((np.linalg.norm(frame_at(o, pd / "traj.trr", 0).f.astype(np.float64) - p["Fref"], axis=1) / p["L"]).max())
                expect(f"limits_replicate_compare_{idd}_{mode}_{md}", abs(mr - r["force"]["max_ratio"]) <= 1e-12 * max(1.0, mr), True,
                       {"scorer": mr, "oracle": r["force"]["max_ratio"]})
        # ---------- G-0 with the RF probe standing in for the engine ----------
        idd, mode = "GEMINI_Q2_PURE", "rf"
        pd = g0 / idd / mode
        sysm = build_sysm(o, pd / "probe.dump", fx / idd / "system.top")
        fr = frame_at(o, pd / "traj.trr", 0, ("x", "f", "box"))
        x, box, F0 = fr.x.astype(np.float64), fr.box.astype(np.float64), fr.f.astype(np.float64)
        good = charge_text(o, sysm, x, box, "rf") + summary_text()
        base = mkrun("clean", pd / "traj.trr", good, proof=pd / "proof.json")
        repd = mkrun("clean_rep", pd / "traj.trr", good, proof=pd / "proof.json")
        arm = {"id": idd, "mode": mode, "tier": "rf", "gpu": "selftest", "run": str(base), "rep": str(repd)}
        r = score_g0_arm(o, osha, arm, ctx)
        expect("g0_clean_rf_probe_as_engine", r["pass"], True, {k: r[k]["pass"] for k in ("G-0.1", "G-0.2", "G-0.4", "G-0.5")})
        q, n = sysm.q, sysm.natoms
        ch = np.where(q != 0)[0]
        i, j, d, r2, _ = o.pairs_within(x, box, sysm.ir["rcoulomb"], idx=ch)
        ek = excl_keys(o, sysm)
        exm = o.in_sorted(o.pair_keys(i, j, n), ek)
        cc = o.coulomb_constants(sysm.ir)
        rr = np.sqrt(r2)
        kqq = cc["epsfac"] * q[i] * q[j]
        g_ne = kqq * (1.0 / rr ** 3 - 2.0 * cc["krf"])
        k1 = int(np.argmax(np.where(~exm, np.abs(g_ne) * rr, -1)))
        fpair = g_ne[k1] * d[k1]
        pi_, pj_ = int(i[k1]), int(j[k1])
        for name, sign in (("omission", -1.0), ("duplicate", +1.0)):
            Fp = F0.copy()
            Fp[pi_] += sign * fpair
            Fp[pj_] -= sign * fpair
            run = mkrun(f"plant_{name}", pd / "traj.trr", good.replace("GMX5X_SUMMARY", f"GMX5X_PLANT kind={name} i={pi_} j={pj_}\nGMX5X_SUMMARY"),
                        forces=Fp, proof=pd / "proof.json")
            rr_ = score_g0_arm(o, osha, dict(arm, run=str(run), rep=str(run)), ctx)
            expect(f"g0_planted_{name}_fails_G01_on_exactly_the_two_atoms",
                   (not rr_["G-0.1"]["pass"]) and sorted(rr_["G-0.1"]["over_limit_atoms"]) == sorted([pi_, pj_]), True,
                   {"over": rr_["G-0.1"]["over_limit_atoms"][:6], "pair": [pi_, pj_]})
            expect(f"g0_planted_{name}_fails_G02", rr_["G-0.2"]["pass"], False, rr_["G-0.2"]["max_ratio"])
        if np.any(exm):
            k2 = int(np.argmin(np.where(exm, rr, np.inf)))
            dflip = kqq[k2] * (1.0 / rr[k2] ** 3) * d[k2]
            Fp = F0.copy()
            Fp[int(i[k2])] += dflip
            Fp[int(j[k2])] -= dflip
            run = mkrun("plant_flip", pd / "traj.trr", good.replace("GMX5X_SUMMARY", f"GMX5X_PLANT kind=exclusion_flip i={int(i[k2])} j={int(j[k2])}\nGMX5X_SUMMARY"),
                        forces=Fp, proof=pd / "proof.json")
            c = score_control(o, osha, {"name": "N10", "kind": "plant", "id": idd, "mode": mode, "g0_run": str(run)}, ctx)
            expect("control_N10_exclusion_flip_detected", c["pass"], True, c.get("G-0.1"))
            raises("control_N10_on_an_omission_plant_is_a_contract_error",
                   lambda: score_control(o, osha, {"name": "N10", "kind": "plant", "id": idd, "mode": mode, "g0_run": str(tmp / "plant_omission")}, ctx))
        Fn = (F0 * (1.0 + np.random.default_rng(3).choice([-1.0, 1.0], size=F0.shape) * 2.0 ** -23)).astype(np.float32).astype(np.float64)
        run = mkrun("ulp", pd / "traj.trr", good, forces=Fn, proof=pd / "proof.json")
        rr_ = score_g0_arm(o, osha, dict(arm, run=str(run), rep=str(base)), ctx)
        expect("g0_one_ulp_force_noise_passes", rr_["pass"], True, rr_["G-0.1"]["force"]["max_ratio"])
        pe = limit_parts(o, oracle_eval(o, osha, pd / "probe.dump", fx / idd / "system.top", pd / "traj.trr", 0, ctx["cache"])[0], "engine")
        dirs = np.random.default_rng(5).normal(size=F0.shape)
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        noisy = mkrun("noisy_rep", pd / "traj.trr", good, forces=F0 + dirs * (0.2 * pe["L"])[:, None], proof=pd / "proof.json")
        expect("g05_repeat_noise_at_20pct_of_limit_fails", score_g0_arm(o, osha, dict(arm, rep=str(noisy)), ctx)["G-0.5"]["pass"], False)
        def g04_fails(r_):
            g = r_["G-0.4"]
            if "error" in g:
                return ["error"]
            bad = [k for k, v in g["constants"]["checks"].items() if not v]
            bad += [k for k in ("telemetry", "flags") if not g[k]["pass"]]
            return sorted(bad)

        for nm, kw, want_bad in (("epsfac_1ulp", {"epsfac_bump": 1}, ["epsfac_hex"]), ("M_off_by_one", {"m_bump": 1}, ["M"]),
                                 ("beyond_off", {"beyond_bump": 1 + charged_excl_geometry(o, sysm, x, box)["edge"]}, ["telemetry"])):
            run = mkrun(f"tel_{nm}", pd / "traj.trr", charge_text(o, sysm, x, box, "rf", **kw) + summary_text(), proof=pd / "proof.json")
            r4 = score_g0_arm(o, osha, dict(arm, run=str(run)), ctx)
            expect(f"g04_{nm}_fails_on_exactly_{'_'.join(want_bad)}", g04_fails(r4) == want_bad, True,
                   {"failing": g04_fails(r4), "ulps": r4["G-0.4"]["constants"]["ulps"]})
        for nm, text, want_bad in (("failure_flag", charge_text(o, sysm, x, box, "rf") + summary_text(flags=0x1), ["flags"]),
                                   ("engine_tier_mismatch", charge_text(o, sysm, x, box, "direct") + summary_text(), ["telemetry"]),
                                   ("missing_charge_line", summary_text(), ["error"]),
                                   ("no_summary_line", charge_text(o, sysm, x, box, "rf"), ["flags"]),
                                   ("counter_bit_0x40000_is_not_a_failure", charge_text(o, sysm, x, box, "rf") + summary_text(flags=0x40000), [])):
            run = mkrun(f"tel_{nm}", pd / "traj.trr", text, proof=pd / "proof.json")
            r4 = score_g0_arm(o, osha, dict(arm, run=str(run)), ctx)
            expect(f"g04_{nm}" + (f"_fails_on_exactly_{want_bad[0]}" if want_bad else ""), g04_fails(r4) == want_bad, True, g04_fails(r4))
        for nm, code, txt, want in (("ok", 3, "Fatal error:\nGMX5X V73 refuses: types_exceed_32 (33 types)\n", True),
                                    ("wrong_code", 3, "Fatal error:\nGMX5X V73 refuses: charged_site_magnitude\n", False),
                                    ("exit0", 0, "GMX5X V73 refuses: types_exceed_32\n", False)):
            run = mkrun(f"refuse_{nm}", None, txt, code=code)
            r3 = score_g0_arm(o, osha, {"id": "TYPES_33", "mode": "rf", "run": str(run), "expect": {"refuse": "types_exceed_32"}}, ctx)
            expect(f"g03_refusal_{nm}", r3["pass"], want, {k: r3[k] for k in ("exit_code", "codes_found", "step0_output")})
        run = mkrun("refuse_with_output", pd / "traj.trr", "types_exceed_32\n", code=3)
        expect("g03_refusal_after_step0_output_fails", score_g0_arm(o, osha, {"id": "TYPES_33", "mode": "rf", "run": str(run),
                                                                                "expect": {"refuse": "types_exceed_32"}}, ctx)["pass"], False)
        raises("g03_non_sealed_expected_code_refused",
               lambda: score_g0_arm(o, osha, {"id": "TYPES_33", "mode": "rf", "run": str(run), "expect": {"refuse": "wrong"}}, ctx))
        # PME: the stock SPME error must fail the exact-target engine gate; identical forces pass G-0.2
        pdp = g0 / idd / "pme"
        sp = build_sysm(o, pdp / "probe.dump", fx / idd / "system.top")
        frp = frame_at(o, pdp / "traj.trr", 0, ("x", "box"))
        for tier in ("direct", "spme"):
            runp = mkrun(f"pme_{tier}", pdp / "traj.trr", charge_text(o, sp, frp.x.astype(np.float64), frp.box.astype(np.float64), tier)
                         + summary_text(), proof=pdp / "proof.json")
            rp = score_g0_arm(o, osha, {"id": idd, "mode": "pme", "tier": tier, "gpu": "selftest", "run": str(runp), "rep": str(runp)}, ctx)
            expect(f"g01_stock_spme_error_detected_by_exact_target_{tier}", rp["G-0.1"]["pass"], False, rp["G-0.1"]["force"]["max_ratio"])
            expect(f"g02_and_g04_pass_for_identical_forces_{tier}", rp["G-0.2"]["pass"] and rp["G-0.4"]["pass"], True)
        # neutral fixture: tier none
        nid = "MEM_NEUT_SC13"
        pdn = g0 / nid / "rf"
        sn = build_sysm(o, pdn / "probe.dump", fx / nid / "system.top")
        frn = frame_at(o, pdn / "traj.trr", 0, ("x", "box"))
        runn = mkrun("neutral", pdn / "traj.trr", charge_text(o, sn, frn.x.astype(np.float64), frn.box.astype(np.float64), "none") + summary_text(),
                     proof=pdn / "proof.json")
        rn = score_g0_arm(o, osha, {"id": nid, "mode": "rf", "tier": "none", "gpu": "selftest", "run": str(runn), "rep": str(runn)}, ctx)
        expect("g0_neutral_fixture_tier_none_passes", rn["pass"], True, {k: rn[k]["pass"] for k in ("G-0.1", "G-0.2", "G-0.4", "G-0.5")})
        raises("g0_neutral_fixture_with_rf_tier_refused",
               lambda: score_g0_arm(o, osha, {"id": nid, "mode": "rf", "tier": "rf", "gpu": "selftest", "run": str(runn), "rep": str(runn)}, ctx))
        # CHOL PME: no-dd reference
        cid = "MEM_SC13_Q1"
        if ctx["stock_nodd"] is not None and (ctx["stock_nodd"] / cid / "pme" / "traj.trr").exists():
            nd = ctx["stock_nodd"] / cid / "pme"
            sc = build_sysm(o, g0 / cid / "pme" / "probe.dump", fx / cid / "system.top")
            frc = frame_at(o, nd / "traj.trr", 0, ("x", "box"))
            runc = mkrun("chol_nodd", nd / "traj.trr", charge_text(o, sc, frc.x.astype(np.float64), frc.box.astype(np.float64), "direct")
                         + summary_text(), proof=nd / "proof.json")
            armc = {"id": cid, "mode": "pme", "tier": "direct", "gpu": "selftest", "run": str(runc), "rep": str(runc)}
            rc_ = score_g0_arm(o, osha, armc, ctx)
            expect("g02_chol_pme_uses_no_dd_reference", rc_["G-0.2"].get("stock_ref") == "no-dd" and rc_["G-0.2"]["pass"], True,
                   rc_["G-0.2"].get("max_ratio"))
            saved, ctx["stock_nodd"] = ctx["stock_nodd"], None
            raises("g02_a3_affected_g0_reference_refused", lambda: score_g0_arm(o, osha, armc, ctx))
            ctx["stock_nodd"] = saved
        # G-0.2 same-start guard and an explicit stock reference (ASTRA N11 stretched gemini, real stock probe)
        shifted = mkrun("shifted_stock", pd / "traj.trr", good, xs=[x + 1e-3], proof=pd / "proof.json")
        raises("g02_stock_reference_from_a_different_start_refused",
               lambda: score_g0_arm(o, osha, dict(arm, stock_ref=str(shifted)), ctx))
        # C15 (v1.2): an exact orthogonal lattice identity of one atom is the same start; anything else is still refused
        L32 = np.diagonal(np.asarray(box, np.float32)).astype(np.float32) if np.ndim(box) == 2 else np.asarray(box, np.float32)
        x32 = np.asarray(x, np.float32)
        nvs = ~sysm.vsite_mask.astype(bool)
        ka = int(np.flatnonzero(nvs & (x32[:, 2] >= L32[2] / 2) & (x32[:, 2] < L32[2]))[0])
        z_img = np.float32(x32[ka, 2] - L32[2])                     # exact (Sterbenz): x_s - x_e - (-1) L == 0 in FP64
        assert float(z_img) - float(x32[ka, 2]) + float(L32[2]) == 0.0
        def stock_with(atom, z):
            xb = x32.copy()
            xb[atom, 2] = z
            return mkrun(f"image_{atom}_{float(z)!r}".replace(".", "p").replace("-", "m"), pd / "traj.trr", good, xs=[xb], proof=pd / "proof.json")
        ri = score_g0_arm(o, osha, dict(arm, stock_ref=str(stock_with(ka, z_img))), ctx)
        expect("g02_exact_orthogonal_lattice_identity_of_one_atom_is_the_same_start", ri["G-0.2"]["pass"]
               and ri["G-0.2"]["same_start"]["lattice_images"] == 1 and ri["G-0.2"]["same_start"]["image_atoms"] == [ka]
               and not ri["G-0.2"]["same_start"]["x_non_vsite_bitwise"], True, ri["G-0.2"].get("same_start"))
        kr = next(int(i) for i in np.flatnonzero(nvs) if float(np.float32(x32[i, 2] + L32[2])) - float(x32[i, 2]) - float(L32[2]) != 0.0)
        for nm_, atom_, z_ in (("rounded_float32_image", kr, np.float32(x32[kr, 2] + L32[2])),
                               ("off_image_by_1e-3", ka, np.float32(z_img + np.float32(1e-3))),
                               ("two_box_lengths", ka, np.float32(x32[ka, 2] - 2 * L32[2])),
                               ("image_one_ulp_off", ka, np.nextafter(z_img, np.float32(np.inf)))):
            bad_ = stock_with(atom_, z_)
            raises(f"g02_{nm_}_is_not_the_same_start", lambda: score_g0_arm(o, osha, dict(arm, stock_ref=str(bad_)), ctx))
        if a.n11:
            n11 = Path(a.n11).resolve()
            for md_ in ("rf", "pme"):
                xv = n11 / md_ / "xvf"
                sq = build_sysm(o, xv / "probe.dump", fx / "GEMINI_Q4_N3" / "system.top")
                fq = frame_at(o, xv / "traj.trr", 0, ("x", "box"))
                tier_ = "rf" if md_ == "rf" else "direct"
                rq = mkrun(f"n11_{md_}", xv / "traj.trr", charge_text(o, sq, fq.x.astype(np.float64), fq.box.astype(np.float64), tier_)
                           + summary_text(flags=0 if md_ == "rf" else 0x40000), proof=n11 / md_ / "proof.json")
                c11 = {"name": "N11", "kind": "stretched", "id": "GEMINI_Q4_N3", "mode": md_, "tier": tier_, "gpu": "selftest", "run": str(rq),
                       "dump": str(xv / "probe.dump"), "top": str(fx / "GEMINI_Q4_N3" / "system.top"), "stock_ref": str(xv), "counter": 1}
                c = score_control(o, osha, c11, ctx)
                t11 = c.get("telemetry", {})
                if md_ == "rf":
                    expect("control_N11_rf_real_stretched_probe_counter_1_and_G01_pass", c["pass"], True,
                           {k: t11.get(k) for k in ("engine_beyond", "oracle_ge_rc", "edge_ambiguous_C2")})
                else:
                    expect("control_N11_pme_counter_is_1_on_the_real_stretched_probe", t11.get("engine_beyond") == 1 and t11.get("oracle_ge_rc") == 1, True,
                           {k: t11.get(k) for k in ("engine_beyond", "oracle_ge_rc")})
            raises("control_N11_against_the_unstretched_g0_probe_refused_by_same_start_guard",
                   lambda: score_control(o, osha, {k: v for k, v in c11.items() if k != "stock_ref"} | {"mode": "rf", "tier": "rf",
                                                   "run": str(tmp / "n11_rf"), "dump": str(n11 / "rf" / "xvf" / "probe.dump")}, ctx))
        cov = g0_coverage([r], ctx, ["sm_86", "sm_89"])
        expect("g0_coverage_incomplete_detected", cov["complete"], False, cov["n_missing"])
        # ---------- G-1 (exports built from FP64 geometry; MULT rows from the scorer's own counting) ----------
        rc = sysm.ir["rcoulomb"]
        ai, aj, _, _, _ = o.pairs_within(x, box, rc)
        keys_all = o.pair_keys(ai, aj, n)
        lj_m = category_mask(sysm, keys_all, ek, "lj", o.in_sorted)
        re_m = category_mask(sysm, keys_all, ek, "real", o.in_sorted)
        co_m = category_mask(sysm, keys_all, ek, "correction", o.in_sorted)
        full = lambda m_: (np.r_[ai[m_], aj[m_]], np.r_[aj[m_], ai[m_]])  # noqa: E731
        geo = charged_excl_geometry(o, sysm, x, box)
        exg = {"i": geo["pairs"][:, 0], "j": geo["pairs"][:, 1], "cls": np.where(geo["r"] < rc, 0, 1)}

        def mult_row(step, sets_):
            eps = 1e-5
            parts = []
            for cat, (ii, jj) in zip(("lj", "real", "correction"), sets_):
                pi, pj, _, pr2, _ = o.pairs_within(x, box, rc + eps)
                kk = o.pair_keys(pi, pj, n)
                cm = category_mask(sysm, kk, ek, cat, o.in_sorted)
                rr2 = np.sqrt(pr2)[cm]
                I, E = 2 * int(np.sum(rr2 < rc - eps)), 2 * int(np.sum(np.abs(rr2 - rc) <= eps))
                parts.append(f"{cat}={I},{E},{len(ii) - I},{len(ii)},0,0,0")
            return (f"GMX5X_MULT step={step} N={n} M={len(ch)} Ci=4 nTypes={sysm.c6.shape[0]} mode=full format=u32 rcElec={rc} "
                    f"ljEps={eps} realEps={eps} " + " ".join(parts) + " outer=1000,60000,3610000,90,128 inner=1000,40000,1610000,60,96 "
                    "wrongType=0 excludedLJ=0 injected=0 clean=1\n")

        def g1run(name, steps, sets_by_step, *, excl=exg, rows=None, extra="", orient="full", kind="interaction", hdr_extra=None, largest=False,
                  charge_steps=(0, 200)):
            dd = tmp / f"g1_{name}"
            dd.mkdir(parents=True, exist_ok=True)
            (dd / "traj.trr").write_bytes(trr_bytes(pd / "traj.trr", list(steps)))
            text = ""
            for s, sets_ in zip(steps, sets_by_step):
                for (cat, stem), (ii, jj) in zip(SETS, sets_):
                    np.savez(dd / f"{stem}_s{s}.npz", i=np.asarray(ii, np.int64), j=np.asarray(jj, np.int64))
                if excl is not None:
                    np.savez(dd / f"excl_pairs_s{s}.npz", **excl)
                text += (rows or {}).get(s, mult_row(s, sets_))
                if s in charge_steps:
                    text += f"GMX5X_CHARGE step={s} rcElec={float(np.float32(rc)).hex()}\n"
            (dd / "mdrun.out").write_text(text + extra + summary_text(steps=200))
            h = {"steps": list(steps), "nstlist": 100, "nsteps": 200, "orientation": orient, "kind": kind, "radius_nm": rc + 0.1}
            h.update(hdr_extra or {})
            (dd / "nb_pairs.json").write_text(json.dumps(h))
            ctx["largest"] = {idd} if largest else set()
            return score_g1_arm(o, {"id": idd, "mode": mode, "tier": "rf", "run": str(dd)}, ctx), dd

        def g1_defects(r_):
            bad = set(["missing_ns_steps"] if r_["G-1.1"]["missing_ns_steps"] else [])
            bad |= {"charge_rows"} if r_["G-1.1"].get("charge_rows_missing") else set()
            for p_ in r_["steps"]:
                for cat in ("lj", "real", "correction"):
                    c_ = p_[cat]
                    bad |= {f"{cat}.error"} if "error" in c_ else set()
                    bad |= {f"{cat}.{k}" for k in ("missing", "duplicates", "self_pairs", "asymmetric", "wrong_category")
                            if c_.get(k, 0)}
                    bad |= {f"{cat}.beyond"} if c_.get("beyond", 0) and c_.get("beyond_gated") else set()
                e_ = p_["excl"]
                bad |= {f"excl.{k}" for k in ("missing", "extra", "duplicates", "wrong_class") if e_.get(k, 0)}
                bad |= {"excl.error"} if "error" in e_ else set()
                m_ = p_["mult"]
                if "error" in m_:
                    bad.add("mult.error")
                else:
                    bad |= {f"mult.{cat}" for cat in ("lj", "real", "correction") if not m_[cat]["pass"]}
                    bad |= {"mult.row"} if not (m_["clean"] == "1" and all(m_[k] == "0" for k in ("wrongType", "excludedLJ", "injected"))) else set()
                    bad |= {"mult.rcElec"} if not m_["rcElec"]["pass"] else set()
            bad |= {"G-1.4.flags"} if not r_["G-1.4"]["flags"]["pass"] else set()
            bad |= {"G-1.4.capacity"} if not r_["G-1.4"]["capacity"]["pass"] else set()
            return sorted(bad)

        def g1_expect(name, r_, want, allowed=()):
            d_ = g1_defects(r_)
            expect(name, (not r_["pass"]) and set(want) <= set(d_) <= set(want) | set(allowed), True, d_)

        clean = (full(lj_m), full(re_m), full(co_m))
        r1, _ = g1run("clean", (0, 100, 200), [clean] * 3)
        expect("g1_clean_three_ns_steps_passes", r1["pass"], True, {"G-1.1": r1["G-1.1"], "step0": {k: r1["steps"][0][k]["pass"] for k in ("lj", "real", "correction", "excl", "mult")}})
        r1, _ = g1run("missing_ns", (0, 100), [clean] * 2)
        g1_expect("g1_missing_ns_step_fails_as_missing_ns_steps", r1, ["missing_ns_steps"], ["charge_rows"])
        r1, _ = g1run("no_final_charge", (0, 100, 200), [clean] * 3, charge_steps=(0,))
        g1_expect("g1_charged_run_without_final_step_charge_row_fails", r1, ["charge_rows"])
        lj_i, lj_j = full(lj_m)
        mlj = int(lj_m.sum())
        cut = np.ones(len(lj_i), bool)
        cut[[0, mlj]] = False
        r1, _ = g1run("lj_drop", (0, 100, 200), [clean, clean, ((lj_i[cut], lj_j[cut]), clean[1], clean[2])])
        expect("g1_omitted_lj_pair_fails_as_missing", (not r1["pass"]) and r1["steps"][2]["lj"]["missing"] == 1
               and r1["steps"][0]["lj"]["pass"], True, {k: r1["steps"][2]["lj"][k] for k in ("missing", "asymmetric")})
        r1, _ = g1run("lj_dup", (0, 100, 200), [((np.r_[lj_i, lj_i[:1]], np.r_[lj_j, lj_j[:1]]), clean[1], clean[2])] * 3)
        g1_expect("g1_duplicate_lj_hit_fails_as_duplicate", r1, ["lj.duplicates"], ["mult.lj"])
        r1, _ = g1run("lj_excl", (0, 100, 200), [(full(np.ones(len(ai), bool)), clean[1], clean[2])] * 3)
        g1_expect("g1_excluded_pair_in_lj_set_fails_as_wrong_category", r1, ["lj.wrong_category"], ["mult.lj"])
        neu = np.where(~re_m)[0][:1]
        r1, _ = g1run("real_neutral", (0, 100, 200), [(clean[0], (np.r_[clean[1][0], ai[neu], aj[neu]], np.r_[clean[1][1], aj[neu], ai[neu]]), clean[2])] * 3)
        g1_expect("g1_neutral_pair_in_real_set_fails_as_wrong_category", r1, ["real.wrong_category"], ["mult.real"])
        nonex = np.where(re_m & ~co_m)[0][:1]
        r1, _ = g1run("corr_nonexcl", (0, 100, 200), [(clean[0], clean[1], (np.r_[clean[2][0], ai[nonex], aj[nonex]], np.r_[clean[2][1], aj[nonex], ai[nonex]]))] * 3)
        g1_expect("g1_non_excluded_pair_in_correction_set_fails_as_wrong_category", r1, ["correction.wrong_category"], ["mult.correction"])
        bi, bj, _, _, _ = o.pairs_within(x, box, rc + 0.05)
        farm = (np.linalg.norm(o.min_image(x[bi] - x[bj], box), axis=1) > rc + 0.01) & ~o.in_sorted(o.pair_keys(bi, bj, n), ek)
        fi, fj = bi[farm][:1], bj[farm][:1]
        beyond_lj = (np.r_[lj_i, fi, fj], np.r_[lj_j, fj, fi])
        r1, _ = g1run("lj_beyond", (0, 100, 200), [(beyond_lj, clean[1], clean[2])] * 3)
        g1_expect("g1_beyond_rc_pair_in_interaction_set_fails_as_beyond", r1, ["lj.beyond"], ["mult.lj"])
        r1, _ = g1run("lj_beyond_list", (0, 100, 200), [(beyond_lj, clean[1], clean[2])] * 3, kind="list")
        expect("g1_beyond_rc_pair_in_buffered_list_kind_is_reported_C5", r1["steps"][0]["lj"]["pass"], True, r1["steps"][0]["lj"]["beyond"])
        r1, _ = g1run("lj_asym", (0, 100, 200), [((lj_i[1:], lj_j[1:]), clean[1], clean[2])] * 3)
        expect("g1_one_sided_directed_hit_fails_as_asymmetric", (not r1["pass"]) and r1["steps"][0]["lj"]["asymmetric"] == 1
               and r1["steps"][0]["lj"]["missing"] == 0, True, {k: r1["steps"][0]["lj"][k] for k in ("missing", "asymmetric")})
        if geo["n"]:
            bad = dict(exg, cls=exg["cls"].copy())
            bad["cls"][int(np.argmin(geo["r"]))] = 1
            r1, _ = g1run("excl_class", (0, 100, 200), [clean] * 3, excl=bad)
            g1_expect("g12_wrong_exclusion_class_fails_as_wrong_class", r1, ["excl.wrong_class"])
            r1, _ = g1run("excl_missing", (0, 100, 200), [clean] * 3, excl={k: v[1:] for k, v in exg.items()})
            g1_expect("g12_missing_exclusion_record_fails_as_missing", r1, ["excl.missing"])
        r1, _ = g1run("mult_unclean", (0, 100, 200), [clean] * 3, rows={s: mult_row(s, clean).replace("clean=1", "clean=0") for s in (0, 100, 200)})
        g1_expect("c10_mult_row_not_clean_fails_as_row", r1, ["mult.row"])
        r1, _ = g1run("mult_count", (0, 100, 200), [clean] * 3,
                      rows={s: re.sub(r"real=(\d+),", lambda mm: f"real={int(mm.group(1)) + 6},", mult_row(s, clean)) for s in (0, 100, 200)})
        g1_expect("c10_mult_inside_count_off_fails_on_real", r1, ["mult.real"])
        r1, _ = g1run("mult_missing", (0, 100, 200), [clean] * 3, rows={0: "", 100: "", 200: ""})
        g1_expect("c10_missing_mult_row_fails_as_error", r1, ["mult.error"])
        r1, _ = g1run("cap_ok", (0, 100, 200), [clean] * 3, largest=True)
        expect("g14_capacity_headroom_on_largest_passes", r1["G-1.4"]["pass"], True)
        thin = {s: mult_row(s, clean).replace("outer=1000,60000,3610000,90,128", "outer=1000,60000,3640000,70,70") for s in (0, 100, 200)}
        r1, _ = g1run("cap_thin", (0, 100, 200), [clean] * 3, rows=thin, largest=True)
        g1_expect("g14_headroom_below_4sd_on_largest_fails_on_capacity", r1, ["G-1.4.capacity"])
        over = {s: mult_row(s, clean).replace("outer=1000,60000,3610000,90,128", "outer=1000,60000,3610000,130,128") for s in (0, 100, 200)}
        r1, _ = g1run("cap_over", (0, 100, 200), [clean] * 3, rows=over)
        g1_expect("g14_overflow_on_any_arm_fails_on_capacity", r1, ["G-1.4.capacity"])
        # controls N8 / N9 (charged pair plants are detected from the real-hit set)
        kr = np.where(re_m & ~co_m)[0]
        kp = int(kr[0])
        pk = (int(ai[kp]), int(aj[kp]))
        keepm = re_m.copy()
        keepm[kp] = False
        n8_sets = (clean[0], full(keepm), clean[2])
        _, dd8 = g1run("n8", (0, 100, 200), [n8_sets] * 3, extra=f"GMX5X_PLANT kind=omission i={pk[0]} j={pk[1]}\n")
        g0n8 = tmp / "n8_g0"
        g0n8.mkdir()
        Fp = F0.copy()
        dvec = o.min_image(x[pk[0]] - x[pk[1]], box)
        rq = float(np.linalg.norm(dvec))
        fq = cc["epsfac"] * q[pk[0]] * q[pk[1]] * (1.0 / rq ** 3 - 2.0 * cc["krf"]) * dvec
        Fp[pk[0]] -= fq
        Fp[pk[1]] += fq
        (g0n8 / "traj.trr").write_bytes(trr_bytes(pd / "traj.trr", [0], fs=[Fp]))
        (g0n8 / "mdrun.out").write_text(f"GMX5X_PLANT kind=omission i={pk[0]} j={pk[1]}\n" + good)
        (g0n8 / "exit_code").write_text("0\n")
        c = score_control(o, osha, {"name": "N8", "kind": "plant", "id": idd, "mode": mode, "g0_run": str(g0n8), "g1_run": str(dd8)}, ctx)
        expect("control_N8_omission_detected_by_G01_pair_and_G11_real_set", c["pass"], True, {"G-0.1": c.get("G-0.1"), "G-1.1": c.get("G-1.1")})
        dupm = (np.r_[full(re_m)[0], pk[0], pk[1]], np.r_[full(re_m)[1], pk[1], pk[0]])
        _, dd9 = g1run("n9", (0, 100, 200), [(clean[0], dupm, clean[2])] * 3, extra=f"GMX5X_PLANT kind=duplicate i={pk[0]} j={pk[1]}\n")
        c = score_control(o, osha, {"name": "N9", "kind": "plant", "id": idd, "mode": mode, "g1_run": str(dd9)}, ctx)
        expect("control_N9_duplicate_detected", c["pass"], True, c.get("G-1.1"))
        _, dd9b = g1run("n9_undetected", (0, 100, 200), [clean] * 3, extra=f"GMX5X_PLANT kind=duplicate i={pk[0]} j={pk[1]}\n")
        c = score_control(o, osha, {"name": "N9", "kind": "plant", "id": idd, "mode": mode, "g1_run": str(dd9b)}, ctx)
        expect("control_that_does_not_fail_is_itself_a_FAIL", c["pass"], False, c.get("G-1.1"))
        rr1 = mkrun("n1", None, "Fatal error: types_exceed_32\n", code=2)
        c = score_control(o, osha, {"name": "N1", "kind": "refusal", "code": "types_exceed_32", "run": str(rr1)}, ctx)
        expect("control_N1_refusal_detected", c["pass"], True)
        raises("control_N4_with_wrong_code_is_a_contract_error",
               lambda: score_control(o, osha, {"name": "N4", "kind": "refusal", "code": "types_exceed_32", "run": str(rr1)}, ctx))
        expect("control_coverage_incomplete_detected", control_coverage([dict(c, gpu="sm_86")], ["sm_86", "sm_89"])["complete"], False)
        # ---------- G-1 PME: real set at the engine's rcElec, correction at stock rc (ASTRA 1921) ----------
        def pme_case(tag_, pdir, dump_, top_, idd_, rce, *, bits=True, real_r=None, corr_r=None, mutate=None, row_rce=None,
                     charge_rce=None, row_edit=None):
            sp = build_sysm(o, dump_, top_)
            frp = frame_at(o, pdir / "traj.trr", 0, ("x", "box"))
            xp, bp = frp.x.astype(np.float64), frp.box.astype(np.float64)
            npt_, rcp = sp.natoms, sp.ir["rcoulomb"]
            ekp = excl_keys(o, sp)
            li, lj_, _, lr2, _ = o.pairs_within(xp, bp, rcp)
            lk = o.pair_keys(li, lj_, npt_)
            lm = category_mask(sp, lk, ekp, "lj", o.in_sorted)
            chp = np.where(sp.q != 0)[0]
            Mp = len(chp)
            dd_ = o.min_image((xp[chp][None, :, :] - xp[chp][:, None, :]).reshape(-1, 3), bp).reshape(Mp, Mp, 3)
            rmat = np.sqrt(np.einsum("ijk,ijk->ij", dd_, dd_))
            off = ~np.eye(Mp, dtype=bool)
            exmat = np.zeros((Mp, Mp), bool)
            inv = -np.ones(npt_, np.int64)
            inv[chp] = np.arange(Mp)
            for a_, b_ in sp.excl:
                if inv[a_] >= 0 and inv[b_] >= 0:
                    exmat[inv[a_], inv[b_]] = exmat[inv[b_], inv[a_]] = True
            real_m = off & (rmat < (rce if real_r is None else real_r))
            corr_m = off & exmat & (rmat < (rcp if corr_r is None else corr_r))
            if mutate:
                real_m, corr_m = mutate(real_m.copy(), corr_m.copy(), rmat, exmat)
            eps = 1e-5
            wi, wj, _, wr2, _ = o.pairs_within(xp, bp, rcp + eps)
            wr = np.sqrt(wr2)[category_mask(sp, o.pair_keys(wi, wj, npt_), ekp, "lj", o.in_sorted)]
            cnt = {"lj": (2 * int(np.sum(wr < rcp - eps)), 2 * int(np.sum(np.abs(wr - rcp) <= eps)), 2 * int(lm.sum())),
                   "real": (int(np.sum(off & (rmat < rce - eps))), int(np.sum(off & (np.abs(rmat - rce) <= eps))), int(real_m.sum())),
                   "correction": (int(np.sum(off & exmat & (rmat < rcp - eps))), int(np.sum(off & exmat & (np.abs(rmat - rcp) <= eps))),
                                  int(corr_m.sum()))}
            dups = np.zeros(0, np.uint32)
            if bits == "dup":
                a0, b0 = np.argwhere(real_m)[0]
                dups = np.array([a0 * Mp + b0], np.uint32)
            parts = []
            for cat in ("lj", "real", "correction"):
                I, E, A = cnt[cat]
                A += len(dups) if cat == "real" else 0
                parts.append(f"{cat}={I},{E},{A - I},{A},0,0,0")
            row = (f"GMX5X_MULT step=%d N={npt_} M={Mp} Ci=4 nTypes={sp.c6.shape[0]} mode=full format=u32 "
                   f"rcElec={rce if row_rce is None else row_rce} ljEps={eps} realEps={eps} " + " ".join(parts) +
                   " outer=1000,60000,3610000,90,128 inner=1000,40000,1610000,60,96 wrongType=0 excludedLJ=0 injected=0 clean=1\n")
            if row_edit:
                row = row_edit(row)
            dd = tmp / f"g1p_{tag_}"
            dd.mkdir(parents=True, exist_ok=True)
            steps_ = (0, 100, 200)
            (dd / "traj.trr").write_bytes(trr_bytes(pdir / "traj.trr", list(steps_)))
            text = ""
            ra, rb = np.nonzero(real_m)
            ca, cb = np.nonzero(corr_m)
            geo_ = charged_excl_geometry(o, sp, xp, bp)
            for s in steps_:
                np.savez(dd / f"nb_pairs_s{s}.npz", i=np.r_[li[lm], lj_[lm]], j=np.r_[lj_[lm], li[lm]])
                if bits:
                    flat = np.zeros(((Mp * Mp + 31) // 32) * 32, np.uint8)
                    flat[(ra * Mp + rb)] = 1
                    words = np.packbits(flat, bitorder="little").view("<u4")
                    np.savez(dd / f"real_hits_s{s}.npz", real_bits=words, charged=chp.astype(np.int32), duplicates=dups)
                else:
                    np.savez(dd / f"real_hits_s{s}.npz", i=chp[ra], j=chp[rb])
                np.savez(dd / f"corr_hits_s{s}.npz", i=chp[ca], j=chp[cb])
                if geo_["n"]:
                    np.savez(dd / f"excl_pairs_s{s}.npz", i=geo_["pairs"][:, 0], j=geo_["pairs"][:, 1], cls=np.where(geo_["r"] < rcp, 0, 2))
                text += row % s
                if s in (0, 200):
                    text += f"GMX5X_CHARGE step={s} rcElec={float(charge_rce if (charge_rce is not None and s == 0) else rce).hex()}\n"
            (dd / "mdrun.out").write_text(text + summary_text(steps=200))
            (dd / "nb_pairs.json").write_text(json.dumps({"steps": list(steps_), "nstlist": 100, "nsteps": 200, "orientation": "full",
                                                          "kind": "interaction"}))
            ctx["largest"] = set()
            arm_ = {"id": idd_, "mode": "pme", "tier": "direct", "run": str(dd), "dump": str(dump_), "top": str(top_)}
            return score_g1_arm(o, arm_, ctx), {"M": Mp, "rmat": rmat, "exmat": exmat, "chp": chp, "dd": dd}

        pdp = g0 / "GEMINI_Q2_PURE" / "pme"
        dq2, tq2 = pdp / "probe.dump", fx / "GEMINI_Q2_PURE" / "system.top"
        RCE = 1.6
        r1, aux = pme_case("bits_ok", pdp, dq2, tq2, "GEMINI_Q2_PURE", RCE, charge_rce=RCE)
        expect("g1_pme_real_bitset_at_rcElec_passes", r1["pass"], True,
               {"M": aux["M"], "real": {k: r1["steps"][0]["real"].get(k) for k in ("format", "radius_nm", "required_directed", "hits")},
                "mult_real": r1["steps"][0]["mult"]["real"]})
        r1, _ = pme_case("ij_ok", pdp, dq2, tq2, "GEMINI_Q2_PURE", RCE, bits=False)
        expect("g1_pme_real_ij_at_rcElec_passes", r1["pass"], True, {k: r1["steps"][0]["real"].get(k) for k in ("format", "required", "hits")})
        r1, _ = pme_case("cut_at_rc", pdp, dq2, tq2, "GEMINI_Q2_PURE", RCE, real_r=1.1)
        g1_expect("g1_pme_real_set_cut_at_stock_rc_fails_as_missing", r1, ["real.missing"], ["mult.real"])

        def drop_one(rm, cm, rmat, exmat):
            a0, b0 = np.argwhere(rm & (rmat < 1.0))[0]
            rm[a0, b0] = False
            return rm, cm
        r1, _ = pme_case("bit_drop", pdp, dq2, tq2, "GEMINI_Q2_PURE", RCE, mutate=drop_one)
        expect("g1_pme_bitset_one_cleared_directed_bit_fails_as_missing_1", (not r1["pass"]) and r1["steps"][0]["real"]["missing"] == 1,
               True, {k: r1["steps"][0]["real"][k] for k in ("missing", "beyond", "hits")})

        def add_far(rm, cm, rmat, exmat):
            a0, b0 = np.argwhere(rmat > RCE + 0.1)[0]
            rm[a0, b0] = True
            return rm, cm
        r1, _ = pme_case("bit_far", pdp, dq2, tq2, "GEMINI_Q2_PURE", RCE, mutate=add_far)
        g1_expect("g1_pme_bitset_hit_beyond_rcElec_fails_as_beyond", r1, ["real.beyond"], ["mult.real"])

        def add_diag(rm, cm, rmat, exmat):
            rm[0, 0] = True
            return rm, cm
        r1, _ = pme_case("bit_diag", pdp, dq2, tq2, "GEMINI_Q2_PURE", RCE, mutate=add_diag)
        g1_expect("g1_pme_bitset_diagonal_bit_fails_as_self_pair", r1, ["real.self_pairs"], ["mult.real"])
        r1, _ = pme_case("bit_dup", pdp, dq2, tq2, "GEMINI_Q2_PURE", RCE, bits="dup")
        g1_expect("g1_pme_bitset_duplicate_record_fails_as_duplicate", r1, ["real.duplicates"], ["mult.real"])
        r1, _ = pme_case("rce_low", pdp, dq2, tq2, "GEMINI_Q2_PURE", 1.0)
        g1_expect("g1_pme_rcElec_below_stock_rc_fails_on_rcElec", r1, ["mult.rcElec"])
        r1, _ = pme_case("rce_disagree", pdp, dq2, tq2, "GEMINI_Q2_PURE", RCE, charge_rce=1.5)
        g1_expect("g1_pme_mult_and_charge_rcElec_disagree_fails_on_rcElec", r1, ["mult.rcElec"])
        r1, _ = pme_case("corr_ljeps", pdp, dq2, tq2, "GEMINI_Q2_PURE", RCE,
                         row_edit=lambda t: re.sub(r"correction=(\d+),", lambda mm: f"correction={int(mm.group(1)) + 4},", t))
        g1_expect("g1_pme_correction_count_off_fails_on_correction", r1, ["mult.correction"])
        bad_ch = tmp / "g1p_bits_ok"
        zz = dict(np.load(bad_ch / "real_hits_s0.npz"))
        zz["charged"] = zz["charged"][1:]
        np.savez(bad_ch / "real_hits_s0.npz", **zz)
        raises("g1_pme_bitset_with_wrong_charged_list_is_a_contract_error",
               lambda: score_g1_arm(o, {"id": "GEMINI_Q2_PURE", "mode": "pme", "tier": "direct", "run": str(bad_ch), "dump": str(dq2),
                                        "top": str(tq2)}, ctx))
        # RF: rcElec must equal float32(rcoulomb)
        r1, _ = g1run("rf_rce", (0, 100, 200), [clean] * 3, rows={s: mult_row(s, clean).replace(f"rcElec={rc}", f"rcElec={rc + 0.1}")
                                                                   for s in (0, 100, 200)})
        g1_expect("g1_rf_rcElec_not_equal_rc_fails_on_rcElec", r1, ["mult.rcElec", "real.missing"], ["mult.real"])
        if a.n11:
            # stock-parity PME exclusion beyond rc (real data): ASTRA's stretched pair (r = 1.15 nm) must be a real hit, not a correction
            pn = Path(a.n11).resolve() / "pme" / "xvf"
            dn, tn = pn / "probe.dump", fx / "GEMINI_Q4_N3" / "system.top"
            r1, aux = pme_case("n11_ok", pn, dn, tn, "GEMINI_Q4_N3", RCE)
            far_ex = int(np.sum(aux["exmat"] & (aux["rmat"] >= 1.1) & (aux["rmat"] < RCE))) // 2
            expect("g1_pme_stretched_excluded_pair_is_a_real_hit_and_passes", r1["pass"] and far_ex == 1, True,
                   {"excluded_pairs_rc_to_rcElec": far_ex, "excl": r1["steps"][0]["excl"]})

            def corr_far(rm, cm, rmat, exmat):
                return rm, cm | (exmat & (rmat >= 1.1) & (rmat < RCE))
            r1, _ = pme_case("n11_corr_far", pn, dn, tn, "GEMINI_Q4_N3", RCE, mutate=corr_far)
            g1_expect("g1_pme_stretched_excluded_pair_in_correction_set_fails_as_beyond", r1, ["correction.beyond"], ["mult.correction"])

            def real_no_far(rm, cm, rmat, exmat):
                return rm & ~(exmat & (rmat >= 1.1)), cm
            r1, _ = pme_case("n11_real_nofar", pn, dn, tn, "GEMINI_Q4_N3", RCE, mutate=real_no_far)
            g1_expect("g1_pme_stretched_excluded_pair_missing_from_real_set_fails_as_missing", r1, ["real.missing"], ["mult.real"])
        # ---------- G-2 (synthetic TRRs from the real template) ----------
        rng = np.random.default_rng(11)

        def g2_arm(tag_, restart_scale=1.0, state_equal=True, drop_label=False, r1=True, Nn=7, append_frames=None):
            dd = tmp / f"g2_{tag_}"
            dd.mkdir(parents=True, exist_ok=True)
            steps_ = [Nn + 1, Nn + 100, Nn + 1000, Nn + 5000]
            trrs, ens = [], []
            for k in range(21):
                sc = restart_scale if k == 20 else 1.0
                xs = [x + rng.normal(size=x.shape) * s * sc for s in (1e-6, 1e-3, 1e-2, 3e-2)]
                fs = [F0 + rng.normal(size=F0.shape) * 1e-4, None, None, None]
                (dd / f"run{k}.trr").write_bytes(trr_bytes(pd / "traj.trr", steps_, xs=xs, fs=fs))
                e = {"Potential": -1.0e5 + rng.normal() * 1e-3, "Vir-XX": 10.0 + rng.normal() * 1e-3, "Pres-XX": 1.0 + rng.normal() * 1e-4}
                (dd / f"e{k}.json").write_text(json.dumps({"energies": e}))
                trrs.append(str(dd / f"run{k}.trr"))
                ens.append(str(dd / f"e{k}.json"))
            labels = list(G2_LABELS[r1])[: (2 if drop_label else 3)]
            pairs = []
            for lb in labels:
                (dd / f"{lb}.a").write_bytes(b"state-" + lb.encode())
                (dd / f"{lb}.b").write_bytes(b"state-" + lb.encode() + (b"" if state_equal else b"!"))
                pairs.append({"what": lb, "a": str(dd / f"{lb}.a"), "b": str(dd / f"{lb}.b")})
            (dd / "leg1.trr").write_bytes(trr_bytes(pd / "traj.trr", [0]))
            (dd / "leg2.trr").write_bytes(trr_bytes(pd / "traj.trr", append_frames or [10, 20, 30, 40]))
            outs = {"append": {"trr": [str(dd / "leg2.trr")]} if append_frames else {"trr": [str(dd / "leg1.trr"), str(dd / "leg2.trr")]},
                    "noappend": {"trr": [str(dd / "leg1.trr"), str(dd / "leg2.trr")]}}
            if append_frames:
                (dd / "leg2.trr").write_bytes(trr_bytes(pd / "traj.trr", append_frames))
            null = {"trrs": trrs[:20], "energies": ens[:20]} if r1 else None
            # v1.5 (C22a): noappend is its own run (22 distinct runs per seam), drawn from its own RNG so the shared stream
            # that later v1.4 tests read is unchanged
            rng_na = np.random.default_rng([1105, sum(map(ord, tag_)), len(tag_)])
            xs = [x + rng_na.normal(size=x.shape) * s * restart_scale for s in (1e-6, 1e-3, 1e-2, 3e-2)]
            fs = [F0 + rng_na.normal(size=F0.shape) * 1e-4, None, None, None]
            (dd / "run_noappend.trr").write_bytes(trr_bytes(pd / "traj.trr", steps_, xs=xs, fs=fs))
            (dd / "e_noappend.json").write_text(json.dumps({"energies": {"Potential": -1.0e5 + rng_na.normal() * 1e-3,
                                                                         "Vir-XX": 10.0 + rng_na.normal() * 1e-3,
                                                                         "Pres-XX": 1.0 + rng_na.normal() * 1e-4}}))
            rs_ = {"append": (trrs[20], ens[20]), "noappend": (str(dd / "run_noappend.trr"), str(dd / "e_noappend.json"))}
            return {"id": "GEMINI_Q4_PURE", "mode": "rf", "N": Nn, "r1": r1, "state_pairs": pairs, "null": null,
                    "restarts": {w: {"trr": rs_[w][0], "energies": rs_[w][1], "outputs": outs[w]} for w in ("append", "noappend")},
                    "dt": 0.02, "strides": {"trr": 10}, "final_step": 40}

        g2 = score_g2_arm(o, g2_arm("ok"), ctx)
        expect("g2_exchangeable_r1_restarts_pass", g2["pass"], True, {"G-2.1": g2["G-2.1"]["pass"], "append": {k: g2["append"][k]["pass"] for k in ("G-2.2", "G-2.3", "G-2.4")}})
        g2 = score_g2_arm(o, g2_arm("div", restart_scale=30.0), ctx)
        expect("g23_most_divergent_restart_fails", g2["append"]["G-2.3"]["pass"], False, g2["append"]["G-2.3"]["p"])
        g2 = score_g2_arm(o, g2_arm("state", state_equal=False), ctx)
        expect("g21_state_blob_mismatch_fails", g2["G-2.1"]["pass"], False)
        g2 = score_g2_arm(o, g2_arm("label", drop_label=True), ctx)
        expect("g21_missing_required_label_fails", g2["G-2.1"]["pass"], False, g2["G-2.1"]["missing_labels"])
        g2 = score_g2_arm(o, g2_arm("nor1", r1=False, Nn=50), ctx)
        expect("g2_noR1_on_NS_identity_arm_passes_C9", g2["pass"], True, g2["G-2.1"]["missing_labels"])
        a_ = g2_arm("nor1diag", r1=False, Nn=50)
        a_["null"] = g2_arm("nor1diag_null", r1=True, Nn=50)["null"]
        g2d = score_g2_arm(o, a_, ctx)
        lab_ = {w: {k: [g2d[w].get(k, {}).get("label"), g2d[w].get(k, {}).get("gated")] for k in ("G-2.2", "G-2.3")} for w in ("append", "noappend")}
        expect("g2_noR1_with_the_R1_null_reports_G22_G23_as_UNPAIRED_DIAGNOSTIC_ungated",
               g2d["pass"] and all(v == ["UNPAIRED_DIAGNOSTIC", False] for w in lab_.values() for v in w.values()), True, lab_)
        raises("g2_noR1_mid_NS_refused", lambda: score_g2_arm(o, g2_arm("nor1mid", r1=False, Nn=7), ctx))
        a_ = g2_arm("fewnull")
        a_["null"] = {"trrs": a_["null"]["trrs"][:3], "energies": a_["null"]["energies"][:3]}
        raises("g23_null_of_3_refused_C1", lambda: score_g2_arm(o, a_, ctx))
        expect("g24_noappend_seam_and_short_first_leg_pass", continuity_rule([[0], [0, 10, 20, 30, 37]], 10, 7, 37)["pass"], True)
        expect("g24_edr_irregular_N_frame_passes", continuity_rule([[0, 7], [7, 10, 20, 30, 37]], 10, 7, 37)["pass"], True)
        expect("g24_missing_frame_fails", continuity_rule([[0], [10, 30]], 10, 7, 30)["pass"], False)
        expect("g24_duplicate_inside_a_part_fails", continuity_rule([[0, 10, 10, 20]], 10, 7, 20)["pass"], False)
        expect("g24_irregular_frame_not_at_N_or_final_fails", continuity_rule([[0, 10, 15, 20]], 10, 7, 20)["pass"], False)
        expect("g24_truncated_tail_fails", continuity_rule([[0, 10, 20]], 10, 7, 40)["pass"], False)
        expect("g2_coverage_incomplete_detected", g2_coverage([dict(g2, kind="restart")])["complete"], False)
        # ---------- G-3 ----------
        t = np.arange(0.0, 2000.0 + 1e-9, 5.0)
        nat = 20000
        prm = {"pcoupltype": "Semiisotropic", "compress": [3e-4, 3e-4, 3e-4], "tau-p": 12.0, "nstpcouple": 10, "dt": 0.02,
               "ref_t": [310.0], "ref_p": [1.0, 1.0]}
        xi = {k: 5000.0 + rng.normal(size=t.size) * 300.0 for k in ("XX", "YY", "ZZ")}
        P = {k: 1.0 - 0.02 * (xi[k] - 5000.0) + rng.normal(size=t.size) * 5.0 for k in ("XX", "YY", "ZZ")}
        cols = {"Pres-XX": P["XX"], "Pres-YY": P["YY"], "Pres-ZZ": P["ZZ"], "Vir-XX": xi["XX"], "Vir-YY": xi["YY"],
                "Vir-ZZ": xi["ZZ"], "Volume": np.full(t.size, 3000.0)}
        Rp = tool.predict_baros(cols, np.ones(t.size, bool), prm)["rate_pred_kj_mol_ps"]
        ref_s = tmp / "ref_nvt.xvg"
        write_xvg(ref_s, t, {"Conserved En.": -1e6 + 0.0001 * t + rng.normal(size=t.size) * 0.5})
        steps_t = np.rint(t / 0.02).astype(np.int64)
        jump = np.where(t >= 1000.0, 600.0, 0.0)

        def charge_file(path, baros, cj, steps=steps_t):
            path.write_text("".join(charge_text(o, sysm, None, None, "rf", step=int(s), cj=float(c_), cji=float(c_ - cj[0]), baros=float(b_))
                                    for s, b_, c_ in zip(steps, baros, cj)) + summary_text(steps=int(steps[-1])))

        mo0 = tmp / "nvt_zero.out"
        charge_file(mo0, np.zeros(t.size), np.zeros(t.size))
        cref = {"natoms": nat, "series": str(ref_s), "mdrun_out": [str(mo0)], "dt": 0.02, "kind": "V73_neutral_counterpart"}
        for nm_, raw_mult, resid, jump_booked in (("ok", 1.0, 0.0001, True), ("bk_bad", 2.0, 0.0001, True),
                                                   ("resid_bad", 1.0, 0.01, True), ("jump_unbooked", 1.0, 0.0001, False)):
            ser, mo = tmp / f"npt_{nm_}.xvg", tmp / f"npt_{nm_}.out"
            baros = Rp * t
            cons = -1e6 + raw_mult * baros + resid * t + jump + rng.normal(size=t.size) * 0.5
            write_xvg(ser, t, dict(cols, **{"Conserved En.": cons}))
            charge_file(mo, raw_mult * baros if nm_ != "bk_bad" else baros * 2.0, jump if jump_booked else np.zeros(t.size))
            dres = score_drift(o, {"id": nm_, "natoms": nat, "npt": True, "series": str(ser), "mdrun_out": [str(mo)], "dt": 0.02,
                                   "params": prm, "ref": cref}, ctx, tool)
            expect(f"g32_npt_vs_counterpart_{nm_}", dres["pass"], nm_ == "ok",
                   {"R": dres["R"], "lim": dres["limit"], "bk": dres.get("bookkeeping", {}).get("rel_dev"), "decidable": dres["decidable_C13"]})
        dres = score_drift(o, {"id": "nvt", "natoms": nat, "npt": False, "series": str(ref_s), "mdrun_out": [str(mo0)], "dt": 0.02,
                               "ref": cref}, ctx, tool)
        expect("g31_nvt_self_reference_passes", dres["pass"], True, dres["R"])
        nvj = tmp / "nvt_jump.xvg"
        write_xvg(nvj, t, {"Conserved En.": -1e6 + 0.0001 * t + jump + rng.normal(size=t.size) * 0.5})
        moj = tmp / "nvt_jump.out"
        charge_file(moj, np.zeros(t.size), jump)
        dres = score_drift(o, {"id": "nvtj", "natoms": nat, "npt": False, "series": str(nvj), "mdrun_out": [str(moj)], "dt": 0.02,
                               "ref": cref}, ctx, tool)
        expect("g31_booked_cutoff_jump_is_removed_and_passes", dres["pass"] and dres["R_raw_conserved"] > 10 * dres["limit"], True,
               {"R": dres["R"], "R_raw": dres["R_raw_conserved"], "lim": dres["limit"]})
        raises("g31_drift_leg_without_charge_telemetry_refused",
               lambda: score_drift(o, {"id": "nvt", "natoms": nat, "npt": False, "series": str(ref_s), "ref": cref}, ctx, tool))
        raises("g31_counterpart_reference_without_telemetry_refused",
               lambda: score_drift(o, {"id": "nvt", "natoms": nat, "npt": False, "series": str(ref_s), "mdrun_out": [str(mo0)], "dt": 0.02,
                                       "ref": {"natoms": nat, "series": str(ref_s)}}, ctx, tool))
        raises("g31_reference_with_different_N_refused",
               lambda: score_drift(o, {"id": "nvt", "natoms": nat, "npt": False, "series": str(ref_s), "mdrun_out": [str(mo0)], "dt": 0.02,
                                       "ref": dict(cref, natoms=nat - 2)}, ctx, tool))
        short = tmp / "short.xvg"
        write_xvg(short, t[t <= 1500.0], {"Conserved En.": -1e6 + rng.normal(size=int(np.sum(t <= 1500.0))) * 0.5})
        dres = score_drift(o, {"id": "short", "natoms": nat, "npt": False, "series": str(short), "mdrun_out": [str(mo0)], "dt": 0.02,
                               "ref": cref}, ctx, tool)
        expect("g31_leg_shorter_than_2ns_fails", dres["pass"], False, dres["span_ps"])
        sparse = tmp / "sparse.xvg"
        write_xvg(sparse, t[::20], {"Conserved En.": -1e6 + rng.normal(size=t[::20].size) * 0.5})
        dres = score_drift(o, {"id": "sparse", "natoms": nat, "npt": False, "series": str(sparse), "mdrun_out": [str(mo0)], "dt": 0.02,
                               "ref": cref}, ctx, tool)
        expect("g31_leg_with_fewer_than_50_rows_fails_C14", dres["pass"], False, dres["rows"])
        mo2 = tmp / "seam.out"
        charge_file(mo2, Rp * t, jump)
        txt = mo2.read_text().replace(f"step={int(steps_t[200])} ", f"step={int(steps_t[200]) + 1} ", 1)
        mo2.write_text(txt)
        raises("g3_missing_matching_step_charge_line_refused",
               lambda: score_drift(o, {"id": "gap", "natoms": nat, "npt": True, "series": str(tmp / "npt_ok.xvg"), "mdrun_out": [str(mo2)],
                                       "dt": 0.02, "params": prm, "ref": cref}, ctx, tool))
        noisy_s = tmp / "noisy_nvt.xvg"
        write_xvg(noisy_s, t, {"Conserved En.": -1e6 + rng.normal(size=t.size) * 300.0})
        dres = score_drift(o, {"id": "noisy", "natoms": nat, "npt": False, "series": str(noisy_s), "mdrun_out": [str(mo0)], "dt": 0.02,
                               "ref": cref}, ctx, tool)
        expect("c13_noise_dominated_leg_is_reported_undecidable", dres["decidable_C13"], False,
               {"se": dres["se_R_C13"], "lim": dres["limit"], "status": dres.get("status")})
        # ---------- C18 / P1 (NEON-ratified section 8.6): one-shot fresh 4 ns re-measurement ----------
        t4 = np.arange(0.0, 4000.0 + 1e-9, 5.0)
        s4 = np.rint(t4 / 0.02).astype(np.int64)
        mo4, mo4r = tmp / "p1_v73.out", tmp / "p1_ref.out"
        charge_file(mo4, np.zeros(t4.size), np.zeros(t4.size), steps=s4)
        charge_file(mo4r, np.zeros(t4.size), np.zeros(t4.size), steps=s4)
        p1s = {}
        for nm_, slope in (("quiet", 0.0001), ("loud", 0.005), ("ref", 0.0001)):
            p1s[nm_] = tmp / f"p1_{nm_}.xvg"
            write_xvg(p1s[nm_], t4, {"Conserved En.": -1e6 + slope * t4 + rng.normal(size=t4.size) * 0.5})
        p1short = tmp / "p1_short.xvg"
        write_xvg(p1short, t, {"Conserved En.": -1e6 + 0.0001 * t + rng.normal(size=t.size) * 0.5})
        noisy_row = {"id": "noisy", "natoms": nat, "npt": False, "series": str(noisy_s), "mdrun_out": [str(mo0)], "dt": 0.02, "ref": cref}
        rm_ok = {"series": str(p1s["quiet"]), "mdrun_out": [str(mo4)], "dt": 0.02,
                 "ref": {"series": str(p1s["ref"]), "mdrun_out": [str(mo4r)]}}
        dres = score_drift(o, dict(noisy_row, remeasure=rm_ok), ctx, tool)
        expect("p1_undecidable_row_with_passing_4ns_remeasure_passes_and_keeps_2ns_row_verbatim",
               dres["pass"] and dres["row_2ns_verbatim"].get("status") == "FAIL_UNDECIDABLE_C13"
               and min(dres["remeasure_4ns"]["span_ps"]) >= 3998.0, True,
               {"final": dres["pass"], "row_2ns": dres["row_2ns_verbatim"].get("status"), "R4": dres["remeasure_4ns"]["R"],
                "lim4": dres["remeasure_4ns"]["limit"]})
        dres = score_drift(o, dict(noisy_row, remeasure=dict(rm_ok, series=str(p1s["loud"]))), ctx, tool)
        expect("p1_failing_4ns_remeasure_is_a_final_FAIL", (not dres["pass"]) and dres.get("status", "").startswith("FAIL_FINAL_P1"),
               True, {"status": dres.get("status"), "R4": dres["remeasure_4ns"]["R"]})
        dres = score_drift(o, noisy_row, ctx, tool)
        expect("p1_undecidable_row_without_remeasure_stays_FAIL_with_instruction",
               (not dres["pass"]) and dres.get("p1", {}).get("eligible") is True, True, dres.get("p1"))
        bad2 = tmp / "p1_bad2.xvg"
        write_xvg(bad2, t, {"Conserved En.": -1e6 + 0.005 * t + rng.normal(size=t.size) * 0.5})
        dres = score_drift(o, {"id": "bad2", "natoms": nat, "npt": False, "series": str(bad2), "mdrun_out": [str(mo0)], "dt": 0.02,
                               "ref": cref, "remeasure": rm_ok}, ctx, tool)
        expect("p1_remeasure_on_a_decidable_FAIL_is_ignored", (not dres["pass"]) and dres.get("p1", {}).get("remeasure_ignored") is True,
               True, {"R": dres["R"], "lim": dres["limit"], "p1": dres.get("p1")})
        raises("p1_remeasure_shorter_than_4ns_refused",
               lambda: score_drift(o, dict(noisy_row, remeasure=dict(rm_ok, series=str(p1short), mdrun_out=[str(mo0)])), ctx, tool))
        raises("p1_remeasure_reusing_the_2ns_leg_refused",
               lambda: score_drift(o, dict(noisy_row, remeasure=dict(rm_ok, series=str(noisy_s), mdrun_out=[str(mo0)])), ctx, tool))
        raises("p1_remeasure_with_another_reference_kind_refused",
               lambda: score_drift(o, dict(noisy_row, remeasure=dict(rm_ok, ref=dict(rm_ok["ref"], kind="frozen_same_box"))), ctx, tool))
        nbk, mbk = tmp / "npt_bk_noisy.xvg", tmp / "npt_bk_noisy.out"
        write_xvg(nbk, t, dict(cols, **{"Conserved En.": -1e6 + 2.0 * Rp * t + rng.normal(size=t.size) * 300.0}))
        charge_file(mbk, 2.0 * Rp * t, np.zeros(t.size))
        dres = score_drift(o, {"id": "bk_noisy", "natoms": nat, "npt": True, "series": str(nbk), "mdrun_out": [str(mbk)], "dt": 0.02,
                               "params": prm, "ref": cref}, ctx, tool)
        expect("c13_bookkeeping_failure_is_not_P1_eligible", (not dres["pass"]) and dres.get("status") is None
               and not dres["bookkeeping"]["pass"], True, {"status": dres.get("status"), "bk": dres["bookkeeping"]["rel_dev"],
                                                           "decidable": dres["decidable_C13"]})
        # dual anchor: frozen same-box NPT reference (raw slopes; identical box and barostat)
        for nm_, frozen_scale, want in (("same_bookkeeping", 1.0, True), ("frozen_4x_smaller", 0.25, False)):
            fz = tmp / f"frozen_{nm_}.xvg"
            write_xvg(fz, t, dict(cols, **{"Conserved En.": -1e6 + frozen_scale * Rp * t + 0.0001 * t + rng.normal(size=t.size) * 0.5}))
            dres = score_drift(o, {"id": f"fz_{nm_}", "natoms": nat, "npt": True, "series": str(tmp / "npt_ok.xvg"),
                                   "mdrun_out": [str(tmp / "npt_ok.out")], "dt": 0.02, "params": prm,
                                   "ref": {"kind": "frozen_same_box", "natoms": nat, "series": str(fz), "params": prm}}, ctx, tool)
            expect(f"g32_frozen_same_box_anchor_{nm_}", dres["pass"], want,
                   {"R": dres["R"], "R_ref": dres["R_ref"], "bk_pass": dres["bookkeeping"]["pass"], "metric": dres["metric"][:20]})
        raises("g31_frozen_reference_for_nvt_refused",
               lambda: score_drift(o, {"id": "fzn", "natoms": nat, "npt": False, "series": str(ref_s), "mdrun_out": [str(mo0)], "dt": 0.02,
                                       "ref": {"kind": "frozen_same_box", "natoms": nat, "series": str(ref_s)}}, ctx, tool))
        dres = score_drift(o, {"id": "MEM_NEUT_SC13", "natoms": nat, "npt": False, "ref": {"kind": "SELF_NEUTRAL"}}, ctx, tool)
        expect("g31_self_neutral_row_recorded_not_gated", dres["pass"] and not dres["gated"], True, dres)
        an = tmp / "anchor.xvg"
        write_xvg(an, t, dict(cols, **{"Conserved En.": -1e6 + Rp * t + rng.normal(size=t.size) * 0.5}))
        dres = score_drift(o, {"id": "anch", "natoms": nat, "npt": True, "series": str(tmp / "npt_ok.xvg"), "mdrun_out": [str(tmp / "npt_ok.out")],
                               "dt": 0.02, "params": prm, "ref": cref,
                               "anchors": [{"label": "frozen SC13 NPT (semi-iso class)", "natoms": 20540, "series": str(an), "params": prm}]}, ctx, tool)
        expect("g32_frozen_geometry_class_anchor_is_reported_only", dres["pass"] and "frozen_geometry_class_anchors_reported" in dres, True,
               dres.get("frozen_geometry_class_anchors_reported"))
        # GMX5X_THERMO sidecar series (nstcalcenergy) joined to GMX5X_CHARGE, verified against EDR at overlaps

        def thermo_text(steps, cc):
            keys = list(THERMO_MAP)
            return "".join("GMX5X_THERMO step=%d " % s + " ".join(f"{k}={float(cc[THERMO_MAP[k]][i])!r}" for k in keys) + "\n"
                           for i, s in enumerate(steps))

        tc = {"Conserved En.": -1e6 + Rp * t + 0.0001 * t + jump + rng.normal(size=t.size) * 0.5, "Total Energy": np.full(t.size, -1.2e6),
              "Potential": np.full(t.size, -1.4e6), "Kinetic En.": np.full(t.size, 2e5), "Temperature": 310.0 + rng.normal(size=t.size),
              "Pressure": (P["XX"] + P["YY"] + P["ZZ"]) / 3.0, "Box-X": np.full(t.size, 14.0), "Box-Y": np.full(t.size, 14.0),
              "Box-Z": np.full(t.size, 15.3)}
        tc.update(cols)
        th = tmp / "thermo.out"
        th.write_text(thermo_text(steps_t, tc))
        charge_file(tmp / "thermo_charge.out", Rp * t, jump)
        ed = tmp / "edr_overlap.xvg"
        ke = np.arange(0, t.size, 100)
        write_xvg(ed, t[ke], {k: tc[k][ke] for k in ("Conserved En.", "Pressure", "Box-Z", "Vir-XX")})
        spec = {"thermo": [str(th)], "dt": 0.02, "edr_xvg": str(ed)}
        dres = score_drift(o, {"id": "sidecar", "natoms": nat, "npt": True, "series": spec, "mdrun_out": [str(tmp / "thermo_charge.out")],
                               "params": prm, "ref": cref}, ctx, tool)
        expect("g3_sidecar_series_joined_and_edr_verified_passes", dres["pass"], True,
               {"rows": dres["rows"], "overlap": dres["sources"][0].get("edr_overlap"), "bk": dres["bookkeeping"]["rel_dev"]})
        tc2 = dict(tc)
        tc2["Pressure"] = tc["Pressure"].copy()
        tc2["Pressure"][ke[2]] += 0.5
        write_xvg(ed, t[ke], {k: tc2[k][ke] for k in ("Conserved En.", "Pressure", "Box-Z", "Vir-XX")})
        dres = score_drift(o, {"id": "sidecar_bad", "natoms": nat, "npt": True, "series": spec, "mdrun_out": [str(tmp / "thermo_charge.out")],
                               "params": prm, "ref": cref}, ctx, tool)
        expect("g3_sidecar_disagreeing_with_edr_fails", dres["pass"], False, dres["sources"][0].get("edr_overlap", {}).get("mismatches"))
        # section 5.1 v1 stationarity (NEON 1916 ruling 3): since v1.4 through score_start_v1 (C21)
        def start_series(path, *, lz_slope=0.0, pzz_off=0.0, span=2000.0):
            tt = np.arange(0.0, span + 1e-9, 2.0)
            w_ = tt >= tt[-1] - 500.0 - 1e-6
            nz = lambda: rng.normal(size=tt.size) * 20.0  # noqa: E731
            pxx, pyy, pzz = nz(), nz(), nz()
            pxx -= pxx[w_].mean()
            pyy -= pyy[w_].mean()
            pzz -= pzz[w_].mean()
            write_xvg(path, tt, {"Box-X": 14.0 + rng.normal(size=tt.size) * 0.002, "Box-Y": 14.0 + rng.normal(size=tt.size) * 0.002,
                                 "Box-Z": 15.3 + lz_slope * tt + rng.normal(size=tt.size) * 0.002, "Pres-XX": 1.0 + pxx, "Pres-YY": 1.0 + pyy,
                                 "Pres-ZZ": 1.0 + pzz_off + pzz, "Pressure": 1.0 + (pxx + pyy + pzz) / 3.0})
            return str(path)

        sprm = {"pcoupltype": "Semiisotropic", "ref_p": [1.0, 1.0]}
        for nm_, kw, want in (("stationary", {}, True), ("lz_drift_0p3pct", {"lz_slope": 0.0459 / 500.0}, False),
                              ("pzz_offset", {"pzz_off": 15.0}, False), ("extended_4ns_ok", {"span": 4000.0}, True),
                              ("over_4ns_cap", {"span": 6000.0}, False)):
            r_ = score_start_v1(o, {"id": nm_, "model": "rf", "series": start_series(tmp / f"st_{nm_}.xvg", **kw), "params": sprm}, ctx)
            expect(f"g3_start_stationarity_{nm_}", r_["pass"], want,
                   {"dL": {k: round(v["dL_over_L"], 5) for k, v in r_["stationarity"]["dL"].items()},
                    "P": {k: [round(v["mean"], 2), round(v["se_5block"], 2)] for k, v in r_["stationarity"]["pressure"].items()},
                    "len": r_["stationarity"]["length_ps"]})
        for nm_, t_, want in (("0_2000_inclusive", np.arange(101) * 20.0, True), ("0_4000_inclusive", np.arange(201) * 20.0, True),
                              ("0_4020_inclusive", np.arange(202) * 20.0, False), ("20_4000_missing_step_zero", np.arange(1, 201) * 20.0, False)):
            st_s = {"time": t_, "Box-X": np.full(t_.size, 10.0), "Pressure": 1.0 + np.sin(0.8 * np.arange(t_.size))}
            r_ = stationarity(st_s, {"pcoupltype": "Isotropic", "ref_p": [1.0]})
            expect(f"g3_start_length_{nm_}_{'passes' if want else 'fails'}", r_["length_ok"] is want and r_["pass"] is want
                   and all(v["pass"] for v in r_["dL"].values()) and all(v["pass"] for v in r_["pressure"].values()), True,
                   {k: r_[k] for k in ("length_ps", "length_ok", "starts_at_step_zero", "window_rows")})
        raises("g3_start_anisotropic_refused",
               lambda: score_start_v1(o, {"id": "aniso", "series": start_series(tmp / "st_aniso.xvg"), "params": {"pcoupltype": "Anisotropic",
                                                                                                         "ref_p": [1.0] * 6}}, ctx))
        ta = np.arange(0.0, 10000.0, 10.0)
        A = [tmp / f"A{k}.xvg" for k in range(3)]
        B = [tmp / f"B{k}.xvg" for k in range(3)]
        C = [tmp / f"C{k}.xvg" for k in range(3)]
        for k in range(3):
            write_xvg(A[k], ta, {"Temperature": 310.0 + rng.normal(size=ta.size) * 2.0, "Pressure": 1.0 + rng.normal(size=ta.size) * 20.0})
            write_xvg(B[k], ta, {"Temperature": 310.0 + rng.normal(size=ta.size) * 2.0, "Pressure": 1.0 + rng.normal(size=ta.size) * 20.0})
            write_xvg(C[k], ta, {"Temperature": 310.5 + rng.normal(size=ta.size) * 2.0, "Pressure": 1.0 + rng.normal(size=ta.size) * 20.0})
        cr = score_cross(o, {"id": "same", "observables": ["Temperature"], "A": [str(p) for p in A], "B": [str(p) for p in B]}, ctx)
        expect("g33_same_distribution_passes", cr["pass"], True, cr["observables"]["Temperature"]["z"])
        cr = score_cross(o, {"id": "shift", "observables": ["Temperature"], "A": [str(p) for p in A], "B": [str(p) for p in C]}, ctx)
        expect("g33_shifted_mean_fails", cr["pass"], False, cr["observables"]["Temperature"]["z"])
        raises("g33_rf_vs_rf_nvt_pressure_comparison_refused",
               lambda: score_cross(o, {"id": "nvtp", "pair": "rf_vs_rf_nvt", "observables": ["Temperature", "Pressure"],
                                       "A": [str(p) for p in A], "B": [str(p) for p in B]}, ctx))
        cs = tmp / "contact.xvg"
        dmin = np.full(ta.size, 0.45)
        dmin[100:112] = 0.25
        write_xvg(cs, ta, {"mindist": dmin})
        lg = tmp / "ok.out"
        lg.write_text(summary_text(steps=500000))
        sn = score_sanity(o, {"id": "collapse", "series": str(A[0]), "ref_t": 310.0, "contact_series": str(cs), "logs": [str(lg)]}, ctx)
        expect("g34_sustained_charged_contact_fails_C7", sn["pass"], False, sn["checks"]["collapse_C7"])
        dmin[100:112] = 0.45
        dmin[100:105] = 0.25
        write_xvg(cs, ta, {"mindist": dmin})
        sn = score_sanity(o, {"id": "brief", "series": str(A[0]), "ref_t": 310.0, "p_names": ["P"], "ref_p": 1.0, "contact_series": str(cs),
                              "logs": [str(lg)]}, ctx)
        expect("g34_brief_contact_passes", sn["pass"], True, sn["checks"])
        # ---------- C19 census rows (validation spec section 8.4) ----------
        cen = {"id": "GEMINI_Q4_PURE", "model": "rf", "series": [str(p) for p in A], "ref_t": 310.0, "p_names": ["P"], "ref_p": 1.0,
               "contact_series": [str(cs)] * 3, "logs": [str(lg)] * 3}
        sn = score_sanity(o, cen, ctx)
        expect("g34_census_row_three_pooled_replicas_passes", sn["pass"] and sn["census_row"] and sn["replicas"] == 3, True,
               {k: sn["checks"][k]["pass"] for k in sn["checks"]})
        raises("g34_census_charged_row_without_contact_series_refused",
               lambda: score_sanity(o, {k: v for k, v in cen.items() if k != "contact_series"}, ctx))
        raises("g34_census_row_with_two_replicas_refused", lambda: score_sanity(o, dict(cen, series=[str(p) for p in A[:2]]), ctx))
        raises("g34_census_rf_nvt_row_gating_pressure_refused", lambda: score_sanity(o, dict(cen, model="rf_nvt"), ctx))
        raises("g34_census_membrane_row_without_rupture_series_refused",
               lambda: score_sanity(o, dict(cen, id="MEM_POPC_POPG_Q4", p_names=["P_xy", "P_zz"], ref_p={"P_xy": 1.0, "P_zz": 1.0}), ctx))
        E_, N_ = [], []
        for k in range(3):
            E_.append(tmp / f"cenE{k}.xvg")
            N_.append(tmp / f"cenN{k}.xvg")
            write_xvg(E_[-1], ta, {"Temperature": 310.0 + rng.normal(size=ta.size) * 2.0, "Potential": -5e5 + rng.normal(size=ta.size) * 50.0,
                                   "Pressure": 1.0 + rng.normal(size=ta.size) * 20.0, "Density": 1000.0 + rng.normal(size=ta.size)})
            write_xvg(N_[-1], ta[::50], {"Nagg_mean": 60.0 + rng.normal(size=ta[::50].size), "N_micelles": 1.5 + rng.normal(size=ta[::50].size) * 0.1,
                                         "RDF1_height": 3.0 + rng.normal(size=ta[::50].size) * 0.05,
                                         "RDF1_pos": 0.50 + rng.normal(size=ta[::50].size) * 0.002})
        reps_ = [[str(E_[k]), str(N_[k])] for k in range(3)]
        ccen = {"id": "Q1_PURE_PLUS", "pair": "cross_tier", "observables": list(g3_cross_required_obs("Q1_PURE_PLUS", "cross_tier")[0]) + ["Density"],
                "A": reps_, "B": reps_[::-1]}
        cr = score_cross(o, ccen, ctx)
        expect("g33_census_row_with_merged_edr_and_analysis_series_passes", cr["pass"] and cr["census_row"], True,
               {k: round(v["z"], 3) for k, v in cr["observables"].items()})
        raises("g33_census_row_missing_required_observables_refused", lambda: score_cross(o, dict(ccen, observables=["Temperature"]), ctx))
        raises("g33_empty_observables_refused", lambda: score_cross(o, dict(ccen, observables=[]), ctx))
        raises("g35_archived_stock_row_not_labelled_G35_refused",
               lambda: score_cross(o, {"id": "MEM_NEUT_SC13", "pair": "archived_stock", "observables": ["Temperature"],
                                       "A": reps_, "B": reps_[:1]}, ctx))
        raises("g33_observable_supplied_by_two_series_files_refused",
               lambda: score_cross(o, dict(ccen, A=[[str(E_[k]), str(E_[k])] for k in range(3)]), ctx))
        # G-3.6
        bw = {}
        for nm_, fs_ in (("a", None), ("b", None), ("ulp", [None, Fn, None])):
            bw[nm_] = tmp / f"bw_{nm_}.trr"
            bw[nm_].write_bytes(trr_bytes(pd / "traj.trr", [0, 500, 1000], fs=fs_))
        frozen = [str(base / "traj.trr"), str(repd / "traj.trr")]
        z = score_zero_regression(o, {"id": "zr", "v73": [str(base / "traj.trr")], "frozen": frozen,
                                      "bitwise": {"declared": "bitwise", "v73_trr": str(bw["a"]), "frozen_trr": str(bw["b"])}}, ctx)
        expect("g36_identical_engine_passes_and_is_bitwise", z["pass"], True, {"forces": z["forces"], "bitwise": z.get("bitwise")})
        z = score_zero_regression(o, {"id": "zr2", "v73": [str(base / "traj.trr")], "frozen": frozen,
                                      "bitwise": {"declared": "bitwise", "v73_trr": str(bw["ulp"]), "frozen_trr": str(bw["a"])}}, ctx)
        expect("g36_false_bitwise_declaration_fails_on_a_1ulp_force", z["bitwise"]["pass"], False, z["bitwise"])
        z = score_zero_regression(o, {"id": "zr3", "v73": [str(base / "traj.trr")], "frozen": frozen,
                                      "bitwise": {"declared": "bitwise", "v73_trr": str(base / "traj.trr"), "frozen_trr": str(repd / "traj.trr")}}, ctx)
        expect("g36_bitwise_proof_shorter_than_1000_steps_fails", z["bitwise"]["pass"], False, z["bitwise"])
        z = score_zero_regression(o, {"id": "zr4", "v73": [str(noisy / "traj.trr")], "frozen": frozen}, ctx)
        expect("g36_step0_forces_outside_3x_frozen_envelope_fail", z["pass"], False, z["forces"])
        z = score_zero_regression(o, {"id": "zr5", "v73": [str(base / "traj.trr")], "frozen": frozen, "bitwise": {"declared": "deviation"}}, ctx)
        expect("g36_declared_deviation_accepted_ruling4", z["pass"], True, z["bitwise"])
        f32 = F0.astype(np.float32)
        fn32 = pforce_norm32(f32)   # v1.5 (C22b): the frozen FMA order, not einsum
        # C22b stand-in library: an observer-shaped print_large_forces listing behind a stand-in file. Selftest-only seam:
        # manifests cannot set ctx keys, so production scoring always runs objdump and reads the real ELF.
        SYM_ = PLF_SYMBOL

        def plf_listing(ins_, sym_, base_="0000000000001000"):
            return (f"\nlibselftest.so:     file format elf64-x86-64\n\n\nDisassembly of section .text:\n\n{base_} <{sym_}>:\n"
                    + "".join("%8x:\t%s\n" % (a_, t_) for a_, t_ in ins_) + "\n")

        def plf_fake(main_, cold_=None):
            def dis_(_lib, sym_):
                if sym_ == SYM_:
                    return plf_listing(main_, SYM_)
                return plf_listing(cold_, SYM_ + ".cold", "0000000000002c00") if cold_ else "\nDisassembly of section .text:\n"
            return dis_
        PLF_OBS = [(0x1000, "endbr64"), (0x1004, "push   r15"), (0x1006, "mov    r14,QWORD PTR [rbp-0xa8]"),
                   (0x100d, "mov    rbx,QWORD PTR [rbp-0xa0]"), (0x1014, "xor    r15d,r15d"), (0x1017, "vxorps xmm0,xmm0,xmm0"),
                   (0x101b, "nop    WORD PTR cs:[rax+rax*1+0x0]"), (0x1020, "vmovss xmm7,DWORD PTR [r14+0x4]"),
                   (0x1026, "vmovss xmm6,DWORD PTR [r14]"), (0x102b, "xor    edi,edi"), (0x102d, "mov    esi,r15d"),
                   (0x1030, "vmovss xmm8,DWORD PTR [r14+0x8]"), (0x1036, "vcvtss2sd xmm12,xmm0,DWORD PTR [rbx+0x8]"),
                   (0x103b, "vcvtss2sd xmm13,xmm0,DWORD PTR [rbx+0x4]"), (0x1040, "vcvtss2sd xmm14,xmm0,DWORD PTR [rbx]"),
                   (0x1044, "vmulss xmm9,xmm7,xmm7"), (0x1048, "vmovsd QWORD PTR [rbp-0xa8],xmm12"),
                   (0x1050, "vmovsd QWORD PTR [rbp-0xa0],xmm13"), (0x1058, "vmovsd QWORD PTR [rbp-0x98],xmm14"),
                   (0x1060, "vfmadd132ss xmm6,xmm9,xmm6"), (0x1065, "vfmadd132ss xmm8,xmm6,xmm8"),
                   (0x106a, "vsqrtss xmm10,xmm8,xmm8"), (0x106f, "vmovss DWORD PTR [rbp-0xb4],xmm8"),
                   (0x1077, "vcvtss2sd xmm11,xmm10,xmm10"), (0x107c, "vmovsd QWORD PTR [rbp-0xb0],xmm11"),
                   (0x1084, "call   2000 <_Z8ddglatnrPK12gmx_domdec_ti@plt>"), (0x1089, "vmovsd xmm1,QWORD PTR [rbp-0xa0]"),
                   (0x1091, "xor    ecx,ecx"), (0x1093, "vmovsd xmm0,QWORD PTR [rbp-0x98]"),
                   (0x109b, "vmovsd xmm3,QWORD PTR [rbp-0xb0]"), (0x10a3, "vmovsd xmm2,QWORD PTR [rbp-0xa8]"),
                   (0x10ab, "mov    r8d,eax"), (0x10ae, "lea    rdx,[rip+0x3f4b]        # 5000 <fmt_selftest>"),
                   (0x10b5, "mov    rdi,QWORD PTR [rbp-0xc0]"), (0x10bc, "mov    esi,0x2"), (0x10c1, "mov    eax,0x4"),
                   (0x10c6, "call   2010 <__fprintf_chk@plt>"), (0x10cb, "vxorps xmm0,xmm0,xmm0"), (0x10cf, "add    r15d,0x1"),
                   (0x10d3, "add    r14,0xc"), (0x10d7, "add    rbx,0xc"), (0x10db, "cmp    DWORD PTR [r12+0x30],r15d"),
                   (0x10e0, f"jg     1020 <{SYM_}+0x20>"), (0x10e6, "pop    r15"), (0x10e8, "ret")]
        plf_cstr = lambda _lib, va_: PLF_FORMAT if va_ == 0x5000 else b""  # noqa: E731
        plf_lib = tmp / "libplf_selftest.so"
        plf_lib.write_bytes(b"opus-v73-selftest stand-in for a print_large_forces library\n")
        ctx["plf_tools"] = (plf_fake(PLF_OBS), plf_cstr)
        pfb = [str(plf_lib)] * 2
        npzs, pft = [], []
        for k in range(2):
            npzs.append(tmp / f"frozen_{k}.npz")
            np.savez(npzs[-1], x=fr.x.astype(np.float32), f=f32, box=fr.box.astype(np.float32), step=np.int64(0))
            pft.append(tmp / f"pforce_{k}.txt")
            pft[-1].write_text("".join("step 0 atom %6d  x %8.3f %8.3f %8.3f  force %12.5e\n" % (i + 1, *fr.x[i], fn32[i]) for i in range(len(f32))))
        e0 = {"LJ (SR)": -123456.789, "Potential": -110000.25, "Pressure": 1.25, "Vir-XX": 10.5}
        efiles = {}
        for nm_, delta in (("u1", 0.0), ("u2", 2e-3), ("s1", 0.0), ("s2", 1e-3), ("bad", 0.5)):
            efiles[nm_] = tmp / f"edr_{nm_}.json"
            efiles[nm_].write_text(json.dumps({"energies": {k: v + (delta if k == "LJ (SR)" else 0.0) for k, v in e0.items()}}))
        edr_ok = {"sidecar": [str(efiles["s1"]), str(efiles["s2"])], "unmodified": [str(efiles["u1"]), str(efiles["u2"])]}
        z = score_zero_regression(o, {"id": "zr6", "pforce_binary": pfb, "v73": [str(base / "traj.trr")], "frozen": [str(p) for p in npzs],
                                      "pforce": [str(p) for p in pft], "edr_parity": edr_ok}, ctx)
        expect("g36_frozen_force_sidecar_with_pforce_parity_passes", z["pass"], True, {"forces": z["forces"], "parity": z.get("pforce_parity")})
        lines = pft[1].read_text().splitlines()
        lines[7] = lines[7][:-12] + "%12.5e" % (fn32[7] * 1.001)
        pft[1].write_text("\n".join(lines) + "\n")
        z = score_zero_regression(o, {"id": "zr7", "pforce_binary": pfb, "v73": [str(base / "traj.trr")], "frozen": [str(p) for p in npzs],
                                      "pforce": [str(p) for p in pft], "edr_parity": edr_ok}, ctx)
        expect("g36_force_sidecar_disagreeing_with_pforce_text_fails", z["pass"], False, z.get("pforce_parity"))
        z = score_zero_regression(o, {"id": "zr10", "pforce_binary": pfb, "v73": [str(base / "traj.trr")], "frozen": [str(p) for p in npzs],
                                      "pforce": [str(pft[0])] * 2,
                                      "edr_parity": {"sidecar": [str(efiles["s1"]), str(efiles["bad"])], "unmodified": edr_ok["unmodified"]}}, ctx)
        expect("g36_sidecar_step0_edr_off_by_0p5_kj_fails_edr_parity", (not z["pass"]) and not z["edr_parity"]["pass"]
               and z["forces"]["pass"], True, z["edr_parity"]["terms"].get("LJ (SR)"))
        raises("g36_force_sidecar_without_edr_parity_refused",
               lambda: score_zero_regression(o, {"id": "zr11", "pforce_binary": pfb, "v73": [str(base / "traj.trr")], "frozen": [str(p) for p in npzs],
                                                 "pforce": [str(pft[0])] * 2}, ctx))
        raises("g36_edr_parity_with_one_unmodified_run_refused",
               lambda: score_zero_regression(o, {"id": "zr12", "pforce_binary": pfb, "v73": [str(base / "traj.trr")], "frozen": [str(p) for p in npzs],
                                                 "pforce": [str(pft[0])] * 2,
                                                 "edr_parity": {"sidecar": edr_ok["sidecar"], "unmodified": [str(efiles["u1"])]}}, ctx))
        raises("g36_force_sidecar_without_pforce_text_refused",
               lambda: score_zero_regression(o, {"id": "zr8", "v73": [str(base / "traj.trr")], "frozen": [str(p) for p in npzs]}, ctx))
        np.savez(tmp / "frozen_shifted.npz", x=(fr.x + 0.01).astype(np.float32), f=f32, box=fr.box.astype(np.float32), step=np.int64(0))
        raises("g36_frozen_forces_at_a_different_x_refused",
               lambda: score_zero_regression(o, {"id": "zr9", "pforce_binary": pfb, "v73": [str(base / "traj.trr")], "frozen": [str(tmp / "frozen_shifted.npz")] * 2,
                                                 "pforce": [str(pft[0])] * 2}, ctx))
        # ---------- C20 section 8.8 (NEON 2104 ratified pre-data) ----------
        def c20_selftests():
            # nested scope: no v1.2 selftest variable is rebound; own RNG so later v1.2 inputs are unchanged
            rng = np.random.default_rng(20261220)
            from scipy.signal import lfilter as lfilter_
            from types import SimpleNamespace as NS_

            def ou_(n, dt, tau, sd, seed):
                r_ = np.random.default_rng(seed)
                a_ = math.exp(-dt / tau)
                e_ = r_.standard_normal(n) * sd * math.sqrt(1.0 - a_ * a_)
                e_[0] = r_.standard_normal() * sd
                return lfilter_([1.0], [1.0, -a_], e_)

            def wcsv_(path, t_ns, cols):
                keys = list(cols)
                lines = ["times_ns," + ",".join(keys)]
                for i in range(len(t_ns)):
                    lines.append("%.5f," % t_ns[i] + ",".join("" if (cols[k][i] is None) else "%.5f" % cols[k][i] for k in keys))
                path.write_text("\n".join(lines) + "\n")

            def csvspec_(p):
                return {"csv": str(p), "columns": {"d_HH_CER": "d_hh_cer_nm"}, "time_col": "times_ns", "time_scale_ps": 1000.0}

            # (a) G-3.5 empirical null on a slow OU "bilayer" (tau 12.6-16.7 ns, like the archived SC13 stock)
            tB = np.arange(0.0, 1000000.0 + 1.0, 100.0)
            bx = 13.83 + ou_(tB.size, 100.0, 12600.0, 0.0075, 11)
            bz = 10.978 + ou_(tB.size, 100.0, 14200.0, 0.034, 12)
            tBc = np.arange(0.0, 1000000.0 + 1.0, 500.0)
            dh = 4.6808 + ou_(tBc.size, 500.0, 16700.0, 0.018, 13)
            sB, sBc = tmp / "c20_stockB.xvg", tmp / "c20_stockB.csv"
            write_xvg(sB, tB, {"Box-X": bx, "Box-Y": bx, "Box-Z": bz, "Temperature": 303.0 + rng.normal(size=tB.size)})
            wcsv_(sBc, tBc / 1000.0, {"d_hh_cer_nm": dh, "other": dh * 0.0 + 1.0})
            tA = np.arange(0.0, 10000.0 + 1.0, 100.0)
            tAc = np.arange(0.0, 10000.0 + 1.0, 500.0)

            def nat_(tag, seed, dz=0.0, dT=0.0, tmax=10000.0):
                ta_, tac_ = tA[tA <= tmax], tAc[tAc <= tmax]
                xa_ = 13.83 + ou_(ta_.size, 100.0, 12600.0, 0.0075, seed)
                p_, q_ = tmp / f"c20_nat_{tag}.xvg", tmp / f"c20_nat_{tag}.csv"
                write_xvg(p_, ta_, {"Box-X": xa_, "Box-Y": xa_, "Box-Z": 10.978 + dz + ou_(ta_.size, 100.0, 14200.0, 0.034, seed + 1),
                                    "Temperature": 303.0 + dT + rng.normal(size=ta_.size)})
                wcsv_(q_, tac_ / 1000.0, {"d_hh_cer_nm": 4.6808 + ou_(tac_.size, 500.0, 16700.0, 0.018, seed + 2), "other": np.ones(tac_.size)})
                return [str(p_), csvspec_(q_)]

            nat = [nat_(f"ok{k}", 100 + 10 * k) for k in range(3)]
            g35row = {"id": "MEM_SYNTH_SC", "gate": "G-3.5", "pair": "archived_stock", "observables": ["APL", "Box-Z", "d_HH_CER"],
                      "n_lipids": 1152, "A": nat, "B": [[str(sB), csvspec_(sBc)]]}
            cr = score_cross(o, g35row, ctx)
            expect("g35_c20_correct_engine_passes_with_empirical_null", cr["pass"], True,
                   {k: {"z": round(v["z"], 3), "z_10block": round(v["z_10block_descriptive"], 3), "f": round(v["null"]["f_vs_10block"], 2)}
                    for k, v in cr["observables"].items()})
            expect("g35_c20_null_detects_slow_series_10block_understatement",
                   all(cr["observables"][k]["null"]["f_vs_10block"] > 2.0 for k in ("APL", "Box-Z")), True,
                   {k: round(cr["observables"][k]["null"]["f_vs_10block"], 2) for k in ("APL", "Box-Z", "d_HH_CER")})
            shift_z = 4.0 * cr["observables"]["Box-Z"]["band_abs"] / Z_MAX
            nat_bad = [nat_(f"bad{k}", 100 + 10 * k, dz=shift_z) for k in range(3)]
            cr2 = score_cross(o, dict(g35row, A=nat_bad), ctx)
            expect("g35_c20_engine_shifted_by_4_sigma_fails", cr2["pass"], False, round(cr2["observables"]["Box-Z"]["z"], 2))
            ro = dict(g35row, observables=g35row["observables"] + ["Temperature"], report_only=["Temperature"],
                      A=[nat_(f"hotT{k}", 100 + 10 * k, dT=50.0) for k in range(3)])
            cr3 = score_cross(o, ro, ctx)
            expect("g35_c20_report_only_observable_is_not_gated", cr3["pass"] and not cr3["observables"]["Temperature"]["gated"]
                   and cr3["observables"]["Temperature"]["z"] > 3.0, True, round(cr3["observables"]["Temperature"]["z"], 1))
            raises("g35_c20_census_row_requires_the_pinned_stock_files",
                   lambda: score_cross(o, dict(g35row, id="MEM_NEUT_SC13"), ctx))
            raises("g35_c20_census_row_must_gate_exactly_APL_BoxZ_dHH",
                   lambda: score_cross(o, dict(g35row, id="MEM_NEUT_SC13", observables=["APL", "Box-Z"]), ctx))
            raises("g35_c20_native_replica_shorter_than_10ns_refused",
                   lambda: score_cross(o, dict(g35row, A=[nat_(f"short{k}", 300 + k, tmax=9000.0) for k in range(3)]), ctx))
            ecsv = tmp / "c20_empty.csv"
            wcsv_(ecsv, tAc / 1000.0, {"d_hh_cer_nm": [None if i == 3 else 4.68 for i in range(tAc.size)], "other": [1.0] * tAc.size})
            s_, t_, i_ = load_series_t(o, {"csv": str(ecsv), "columns": {"d_HH_CER": "d_hh_cer_nm", "O": "other"},
                                           "time_col": "times_ns", "time_scale_ps": 1000.0}, ctx)
            expect("g35_c20_csv_empty_cell_drops_only_that_column_row", len(s_["d_HH_CER"]) == tAc.size - 1 and len(s_["O"]) == tAc.size
                   and t_["d_HH_CER"][3] == tAc[4], True, i_["rows"])

            # (b) G-3.3 membrane SE factor F, (c) report-only micelle counts
            tm = np.arange(0.0, 10000.0 + 1.0, 10.0)
            base_n = [rng.normal(size=tm.size) * 0.002 for _ in range(3)]
            se_side = math.sqrt(sum(block_se(4.0 + b)[1] ** 2 for b in base_n)) / 3.0

            def memrep_(tag, delta, col="Thickness_PP"):
                ps_ = []
                for k, b in enumerate(base_n):
                    p_ = tmp / f"c20_mem_{tag}{k}.xvg"
                    write_xvg(p_, tm, {col: 4.0 + delta + b})
                    ps_.append(str(p_))
                return ps_

            d1 = 3.5 * math.sqrt(2.0) * se_side
            Bm = memrep_("B", 0.0)
            cm = score_cross(o, {"id": "MEM_POPC_Q2", "pair": "cross_tier", "observables": ["Thickness_PP"], "A": memrep_("A1", d1), "B": Bm}, ctx)
            expect("g33_c20_membrane_thickness_shift_3p5_raw_se_passes_with_F_4p7", cm["pass"] and abs(cm["observables"]["Thickness_PP"]["z_10block_raw"] - 3.5) < 1e-6,
                   True, {k: round(cm["observables"]["Thickness_PP"][k], 4) for k in ("z", "z_10block_raw", "F")})
            cm2 = score_cross(o, {"id": "MEM_POPC_Q2", "pair": "cross_tier", "observables": ["Thickness_PP"], "A": memrep_("A2", d1 * 4.7), "B": Bm}, ctx)
            expect("g33_c20_membrane_shift_3p5_F_scaled_se_fails", cm2["pass"], False, round(cm2["observables"]["Thickness_PP"]["z"], 4))
            raises("g33_c20_membrane_observable_without_preregistered_F_refused",
                   lambda: score_cross(o, {"id": "MEM_POPC_Q2", "pair": "cross_tier", "observables": ["Foo"], "A": memrep_("F1", 0.0, "Foo"),
                                           "B": memrep_("F2", 0.0, "Foo")}, ctx))
            cn = score_cross(o, {"id": "Q1_BINARY_P0", "pair": "cross_tier", "observables": ["Thickness_PP"], "A": memrep_("A1", d1), "B": Bm}, ctx)
            expect("g33_c20_non_membrane_row_keeps_the_sealed_10block_se", cn["pass"], False, round(cn["observables"]["Thickness_PP"]["z"], 4))
            mic = {}
            for side_, nmic, nagg in (("A", 9.0, 60.0), ("B", 10.0, 63.0)):
                mic[side_] = []
                for k in range(3):
                    p_ = tmp / f"c20_mic_{side_}{k}.xvg"
                    write_xvg(p_, tm, {"Temperature": 310.0 + rng.normal(size=tm.size) * 2.0, "N_micelles": np.full(tm.size, nmic),
                                       "Nagg_mean": nagg + rng.normal(size=tm.size) * 0.1})
                    mic[side_].append(str(p_))
            cmi = score_cross(o, {"id": "GEMINI_Q2_PURE", "pair": "cross_tier", "observables": ["Temperature", "N_micelles", "Nagg_mean"],
                                  "A": mic["A"], "B": mic["B"]}, ctx)
            expect("g33_c20_micelle_counts_reported_not_gated", cmi["pass"] and not cmi["observables"]["N_micelles"]["gated"]
                   and cmi["observables"]["N_micelles"]["z"] > 1e100 and cmi["observables"]["N_micelles"]["frames_differing_from_first"]["A"] == [0, 0, 0],
                   True, {k: v["gated"] for k, v in cmi["observables"].items()})

            # (d) G-3.6 50k thermo: EDR-interval blocks, blockwise mean, F, P1-T
            def leg_(tag, t, dT=0.0, dcons=0.0, seed=None, drop=None):
                r_ = np.random.default_rng(seed)
                p_ = tmp / f"c20_leg_{tag}.xvg"
                tt = t if drop is None else np.delete(t, drop)
                write_xvg(p_, tt, {"Temperature": 303.0 + dT + r_.normal(size=tt.size) * 2.0, "Pressure": 1.0 + r_.normal(size=tt.size) * 20.0,
                                   "Volume": 2100.0 + r_.normal(size=tt.size), "Potential": -5e5 + r_.normal(size=tt.size) * 300.0,
                                   "Conserved En.": -4e5 + dcons + 0.01 * tt + r_.normal(size=tt.size)})
                return str(p_)

            t11 = np.arange(0.0, 1000.0 + 1.0, 100.0)
            gz = ["Temperature", "Pressure", "Volume", "Potential", "Conserved En."]
            zbase = {"id": "zr_th", "v73": [str(base / "traj.trr")], "frozen": frozen, "bitwise": {"declared": "deviation"}}
            TH = {"blocks": "edr_frames", "observables": gz, "v73": [leg_("v1", t11, seed=1), leg_("v2", t11, seed=2)],
                  "frozen": [leg_("f1", t11, seed=3), leg_("f2", t11, seed=4)]}
            zt = score_zero_regression(o, dict(zbase, thermo=TH), ctx)
            g_ = zt["thermo"]["gated"]
            expect("g36_c20_eleven_frame_legs_are_scored_with_10_interval_blocks", zt["pass"] and all(v["v73"]["n_blocks"] == 10 for v in g_.values()),
                   True, {k: round(v["k_se"], 3) for k, v in g_.items()})
            same_leg = leg_("same", t11, seed=5)
            zi = score_zero_regression(o, dict(zbase, thermo=dict(TH, v73=[same_leg, same_leg])), ctx)
            y_ = read_xvg(o, same_leg)["Temperature"][1:]
            expect("g36_c20_identical_repeat_legs_do_not_shrink_the_se", abs(zi["thermo"]["gated"]["Temperature"]["v73"]["se"]
                                                                          - float(y_.std(ddof=1) / math.sqrt(len(y_)))) < 1e-12, True,
                   zi["thermo"]["gated"]["Temperature"]["v73"]["se"])
            t17 = np.append(np.arange(16) * 66.66, 1000.0)
            TS = {"blocks": "edr_frames", "observables": gz, "v73": [leg_("sv1", t17, seed=6), leg_("sv2", t17, seed=7)],
                  "frozen": [leg_("sf1", t17, seed=8), leg_("sf2", t17, seed=9)]}
            zs = score_zero_regression(o, dict(zbase, thermo=TS), ctx)
            gs_ = zs["thermo"]["gated"]["Temperature"]
            expect("g36_c20_unscheduled_short_final_frame_is_dropped", gs_["v73"]["n_blocks"] == 15 and all(gs_["v73"]["dropped_short_final"])
                   and all(gs_["frozen"]["dropped_short_final"]), True, {"n_blocks": gs_["v73"]["n_blocks"]})
            raises("g36_c20_irregular_interior_interval_refused",
                   lambda: score_zero_regression(o, dict(zbase, thermo=dict(TH, v73=[leg_("gap1", t11, seed=10, drop=4), leg_("gap2", t11, seed=11, drop=4)],
                                                                            frozen=[leg_("gap3", t11, seed=12, drop=4), leg_("gap4", t11, seed=13, drop=4)])), ctx))
            hot = [leg_("h1", t11, dT=5.0, seed=14), leg_("h2", t11, dT=5.0, seed=15)]
            zh = score_zero_regression(o, dict(zbase, thermo=dict(TH, v73=hot)), ctx)
            expect("g36_c20_temperature_shift_fails", zh["pass"], False, round(zh["thermo"]["gated"]["Temperature"]["k_se"], 2))
            zc = score_zero_regression(o, dict(zbase, thermo=dict(TH, v73=[leg_("c1", t11, dcons=1e4, seed=16), leg_("c2", t11, dcons=1e4, seed=17)])), ctx)
            expect("g36_c20_conserved_energy_reported_not_gated", zc["pass"] and "Conserved En." in zc["thermo"]["reported"], True,
                   [round(x["mean"], 1) for x in zc["thermo"]["reported"]["Conserved En."]["legs"]])
            raises("g36_c20_missing_gated_volume_refused",
                   lambda: score_zero_regression(o, dict(zbase, thermo=dict(TH, observables=["Temperature", "Pressure", "Potential"])), ctx))
            raises("g36_c20_unknown_block_mode_refused", lambda: score_zero_regression(o, dict(zbase, thermo=dict(TH, blocks="frames")), ctx))

            def aver_(tag, t, mean, seed, shift=0.0):
                r_ = np.random.default_rng(seed)
                p_ = tmp / f"c20_aver_{tag}.xvg"
                v_ = mean + r_.normal(size=t.size - 1) * 0.3
                p_.write_text("@ title \"gmx energy -aver\"\n" + "".join("%12.4f %14.6f %14.6f %12.6f\n" % (tt + shift, vv + 1.0, vv, 0.5)
                                                                          for tt, vv in zip(t[1:], v_)))
                return str(p_), v_

            av = {}
            for side_, seeds in (("v73", (21, 22)), ("frozen", (23, 24))):
                av[side_] = {}
                for nm, mu in (("Temperature", 303.0), ("Pressure", 1.0), ("Volume", 2100.0), ("Potential", -5e5)):
                    av[side_][nm] = [aver_(f"{side_}{nm}{j}", t11, mu, s + 7 * j) for j, s in enumerate(seeds)]
            TA = dict(TH, blocks="edr_interval_mean", v73_aver={k: [p for p, _ in v] for k, v in av["v73"].items()},
                      frozen_aver={k: [p for p, _ in v] for k, v in av["frozen"].items()})
            za = score_zero_regression(o, dict(zbase, thermo=TA), ctx)
            want_ = float(np.mean(np.mean([v for _, v in av["v73"]["Potential"]], axis=0)))
            expect("g36_c20_interval_mean_mode_uses_the_aver_interval_means", za["pass"] and abs(za["thermo"]["gated"]["Potential"]["v73"]["mean"] - want_) < 1e-6,
                   True, round(za["thermo"]["gated"]["Potential"]["v73"]["mean"], 3))
            bad_av = dict(TA, v73_aver=dict(TA["v73_aver"], Temperature=[aver_("shifted0", t11, 303.0, 31, shift=50.0)[0],
                                                                         aver_("shifted1", t11, 303.0, 32, shift=50.0)[0]]))
            raises("g36_c20_aver_rows_off_the_frame_intervals_refused", lambda: score_zero_regression(o, dict(zbase, thermo=bad_av), ctx))
            fresh = {"v73": [leg_("r1", t11, seed=41), leg_("r2", t11, seed=42)], "frozen": [leg_("r3", t11, seed=43), leg_("r4", t11, seed=44)]}
            zp = score_zero_regression(o, dict(zbase, thermo=dict(TH, v73=hot, remeasure=fresh)), ctx)
            tp_ = zp["thermo"]["gated"]["Temperature"]
            expect("g36_c20_p1t_fresh_remeasure_pass_is_final", zp["pass"] and tp_["status"] == "PASS_P1T" and "original_verbatim" in tp_, True,
                   tp_["status"])
            hot2 = {"v73": [leg_("r5", t11, dT=5.0, seed=45), leg_("r6", t11, dT=5.0, seed=46)], "frozen": [leg_("r7", t11, seed=47), leg_("r8", t11, seed=48)]}
            zq = score_zero_regression(o, dict(zbase, thermo=dict(TH, v73=hot, remeasure=hot2)), ctx)
            expect("g36_c20_p1t_failing_remeasure_is_final", zq["pass"], False, zq["thermo"]["gated"]["Temperature"]["status"])
            raises("g36_c20_p1t_remeasure_reusing_files_refused",
                   lambda: score_zero_regression(o, dict(zbase, thermo=dict(TH, v73=hot, remeasure={"v73": hot, "frozen": TH["frozen"]})), ctx))
            zn = score_zero_regression(o, dict(zbase, thermo=dict(TH, remeasure=fresh)), ctx)
            expect("g36_c20_p1t_remeasure_ignored_when_nothing_failed", zn["pass"] and "p1t_note" in zn["thermo"], True, zn["thermo"].get("p1t_note"))

            # (e) G-3.6 same-x guard: exact lattice image accepted, anything else refused
            box32 = np.asarray(fr.box, dtype=np.float32)
            Lz = np.float32(box32[2] if box32.ndim == 1 else box32[2, 2])
            x32 = np.asarray(fr.x, dtype=np.float32)
            j_ = int(np.argmax(x32[:, 2]))
            img_ok = x32.copy()
            img_ok[j_, 2] = np.float32(x32[j_, 2] - Lz)
            img_bad = x32.copy()
            img_bad[j_, 2] = np.float32(x32[j_, 2] - Lz + np.float32(1e-3))
            imgz = {}
            for tag_, xx in (("ok", img_ok), ("bad", img_bad)):
                imgz[tag_] = ([], [])
                for k in range(2):
                    pz = tmp / f"c20_img_{tag_}{k}.npz"
                    np.savez(pz, x=xx, f=f32, box=box32, step=np.int64(0))
                    pt = tmp / f"c20_img_{tag_}{k}.txt"
                    pt.write_text("".join("step 0 atom %6d  x %8.3f %8.3f %8.3f  force %12.5e\n" % (i + 1, *xx[i], fn32[i]) for i in range(len(f32))))
                    imgz[tag_][0].append(str(pz))
                    imgz[tag_][1].append(str(pt))
            zl = score_zero_regression(o, {"id": "zr_img", "pforce_binary": pfb, "v73": [str(base / "traj.trr")], "frozen": imgz["ok"][0], "pforce": imgz["ok"][1],
                                           "edr_parity": edr_ok}, ctx)
            expect("g36_c20_exact_lattice_image_accepted_and_reported", zl["pass"] and zl["forces"]["same_x"]["lattice_images"] == 1
                   and float(x32[j_, 2]) >= 0.5 * float(Lz), True, zl["forces"]["same_x"])
            raises("g36_c20_non_exact_image_refused",
                   lambda: score_zero_regression(o, {"id": "zr_img2", "pforce_binary": pfb, "v73": [str(base / "traj.trr")], "frozen": imgz["bad"][0],
                                                     "pforce": imgz["bad"][1], "edr_parity": edr_ok}, ctx))

            # receipt 224c902c reproduction on the archived SC13 stock (optional --sc13-ref)
            if getattr(a, "sc13_ref", None):
                rd = Path(a.sc13_ref).resolve()
                rx, rc = rd / "prod_energy.xvg", rd / "timeseries_Water.csv"
                E = read_xvg(o, rx)
                te_ = E["time"]
                cs_, ct_ = read_csv_series(rc, {"d_HH_CER": "d_hh_cer_nm"}, "times_ns", 1000.0)
                natr = []
                for k, s0 in enumerate((100000.0, 400000.0, 700000.0)):
                    m_ = (te_ >= s0 - 1e-6) & (te_ <= s0 + G35_WINDOW_PS + 1e-6)
                    mc_ = (ct_["d_HH_CER"] >= s0 - 1e-6) & (ct_["d_HH_CER"] <= s0 + G35_WINDOW_PS + 1e-6)
                    p_, q_ = tmp / f"c20_ref_nat{k}.xvg", tmp / f"c20_ref_nat{k}.csv"
                    write_xvg(p_, te_[m_] - s0, {"Box-X": E["Box-X"][m_], "Box-Y": E["Box-Y"][m_], "Box-Z": E["Box-Z"][m_]})
                    wcsv_(q_, (ct_["d_HH_CER"][mc_] - s0) / 1000.0, {"d_hh_cer_nm": cs_["d_HH_CER"][mc_], "other": np.ones(int(mc_.sum()))})
                    natr.append([str(p_), csvspec_(q_)])
                cen35 = {"id": "MEM_NEUT_SC13", "gate": "G-3.5", "pair": "archived_stock", "observables": ["APL", "Box-Z", "d_HH_CER"],
                         "n_lipids": 1152, "A": natr, "B": [[str(rx), csvspec_(rc)]]}
                c35 = score_cross(o, cen35, ctx)
                expect("g35_c20_census_bands_reproduce_receipt_224c902c_and_stock_windows_pass", c35["pass"], True,
                       {k: {"band": round(v["band_abs"], 9), "pin": v.get("band_pin"), "z": round(v["z"], 3)} for k, v in c35["observables"].items()})
                ceil10 = lambda f: math.ceil(f * 10.0 - 1e-9) / 10.0
                vol = E["Box-X"] * E["Box-Y"] * E["Box-Z"]
                apl = E["Box-X"] * E["Box-Y"] / (0.5 * 1152)
                f33 = {nm: window_null(te_, y, G35_WINDOW_PS)["f_vs_10block"] for nm, y in
                       (("Temperature", E["Temperature"]), ("Pressure", E["Pressure"]), ("Potential", E["Potential"]), ("Volume", vol),
                        ("APL", apl), ("Box-X", E["Box-X"]), ("Box-Z", E["Box-Z"]))}
                f33["d_HH_CER"] = window_null(ct_["d_HH_CER"], cs_["d_HH_CER"], G35_WINDOW_PS)["f_vs_10block"]
                ok33 = all(ceil10(f33[nm]) == G33_MEM_F[nm] for nm in ("Temperature", "Pressure", "Potential", "Volume", "APL", "Box-X", "Box-Z")) \
                    and ceil10(f33["d_HH_CER"]) <= G33_MEM_F["d_HH_CER"]
                f36 = {}
                for nm, y in (("Temperature", E["Temperature"]), ("Pressure", E["Pressure"]), ("Volume", vol), ("Potential", E["Potential"])):
                    n_ = (len(y) - 1) // 10
                    W_ = y[1:1 + 10 * n_].reshape(n_, 10)
                    f36[nm] = float(W_.mean(1).std(ddof=1) / (W_.std(1, ddof=1) / math.sqrt(10)).mean())
                ok36 = all(ceil10(f36[nm]) == G36_F[nm] for nm in G36_F)
                expect("c20_F_tables_reproduce_receipt_224c902c", ok33 and ok36, True,
                       {"g33": {k: round(v, 4) for k, v in f33.items()}, "g36": {k: round(v, 4) for k, v in f36.items()}})
            # census rows: a census-required observable cannot be declared report_only (fail-closed)
            for tag_, ro_l in (("required_rdf", ["RDF1_height"]), ("last_density_volume_box", ["Density"])):
                try:
                    score_cross(o, dict(ccen, report_only=ro_l), ctx)
                    msg_ = None
                except ScoreError as ex:
                    msg_ = str(ex)
                expect(f"g33_c20_census_{tag_}_declared_report_only_refused", msg_ is not None and ("report_only" in msg_), True, msg_)
            crp = score_cross(o, dict(ccen, report_only=["Nagg_mean"]), ctx)
            expect("g33_c20_census_row_report_only_nagg_redundant_declaration_accepted", crp["pass"] and not crp["observables"]["Nagg_mean"]["gated"]
                   and crp["observables"]["RDF1_height"]["gated"], True, crp["reported_not_gated"])
        c20_selftests()
        # ---------- C19 G-3 census coverage ----------
        def census_items():
            its = [{"gate": "G-3 5.1 start", "id": a_, "model": b_, "pass": True} for a_, b_ in G3_START_REQUIRED + G2_ONLY_STARTS]
            for idd_, mdls in G3_DRIFT_MODELS.items():
                for mdl in mdls:
                    for ens in ("nvt", "npt"):
                        k_ = g3_ref_kinds(idd_, ens)[0]
                        it = {"gate": "G-3.2" if ens == "npt" else "G-3.1", "id": idd_, "model": mdl, "ensemble": ens, "ref_kind": k_,
                              "pass": True}
                        if k_ == "V73_neutral_counterpart" and ens == "npt":
                            it["frozen_geometry_class_anchors_reported"] = [
                                {"pcoupltype": "Semiisotropic" if idd_ in G3_MEMBRANES else "Isotropic"}]
                        its.append(it)
            its += [{"gate": "G-3.5" if b_ == "archived_stock" else "G-3.3", "id": a_, "pair": b_, "census_row": True, "pass": True}
                    for a_, b_ in G3_CROSS_REQUIRED]
            its += [{"gate": "G-3.4", "id": a_, "model": m_, "census_row": True, "pass": True} for a_, ms in G3_PROD.items() for m_ in ms]
            its += [{"gate": "G-3.6", "frozen_engine": z_, "thermo": {}, "bitwise": {}, "pass": True} for z_ in G3_ZERO_REQUIRED]
            return its

        cov = g3_coverage(census_items())
        expect("c19_g3_census_complete_when_every_row_passes", cov["complete"], True, cov["missing"][:3])
        expect("c19_g3_census_is_9_plus_3_starts_24_drift_6_cross_14_sanity_2_zero",
               (len(G3_START_REQUIRED), len(G2_ONLY_STARTS), sum(2 * len(v) for v in G3_DRIFT_MODELS.values()), len(G3_CROSS_REQUIRED),
                sum(len(v) for v in G3_PROD.values()), len(G3_ZERO_REQUIRED)) == (9, 3, 24, 6, 14, 2), True)

        def cov_after(fn):
            its = census_items()
            fn(its)
            return g3_coverage(its)
        for nm_, fn_ in (("missing_drift_row", lambda its: its.pop(12)),
                         ("sc13_npt_with_counterpart_instead_of_frozen_same_box",
                          lambda its: [it.update(ref_kind="V73_neutral_counterpart") for it in its
                                       if it.get("id") == "MEM_NEUT_SC13" and it.get("ensemble") == "npt"]),
                         ("counterpart_npt_row_without_class_anchor",
                          lambda its: [it.pop("frozen_geometry_class_anchors_reported") for it in its
                                       if it.get("id") == "GEMINI_M16384" and it.get("model") == "rf" and it.get("ensemble") == "npt"]),
                         ("membrane_row_with_iso_anchor_only",
                          lambda its: [it.update(frozen_geometry_class_anchors_reported=[{"pcoupltype": "Isotropic"}]) for it in its
                                       if it.get("id") == "MEM_POPC_POPG_Q4" and it.get("ensemble") == "npt"]),
                         ("zero_regression_without_50k_thermo",
                          lambda its: [it.pop("thermo") for it in its if it.get("frozen_engine") == "V71.5-swarmcg"]),
                         ("failing_start_does_not_count", lambda its: its[0].update(**{"pass": False})),
                         ("missing_G2_only_start", lambda its: [its.remove(it) for it in [i for i in its if i.get("id") == "TYPES_32"]]),
                         ("non_census_sanity_row_does_not_count",
                          lambda its: [it.update(census_row=False) for it in its if it.get("gate") == "G-3.4" and it.get("model") == "rf_nvt"])):
            cv = cov_after(fn_)
            expect(f"c19_{nm_}_detected", cv["complete"], False, cv["missing"][:2])
        # ---------- CLI path: run_gate receipts, fail-closed coverage, contract-error exit code ----------
        def cli(gate_, man_):
            mp = tmp / f"cli_{gate_}.json"
            mp.write_text(json.dumps(dict({"schema": SCHEMA, "engine": {"binary_sha256": "selftest"}}, **man_)))
            ns = argparse.Namespace(oracle=a.oracle, oracle_sha=a.oracle_sha, manifest=str(mp), cache=str(tmp / "cli_cache"),
                                    out=str(tmp / f"cli_out_{gate_}"))
            with contextlib.redirect_stdout(io.StringIO()):
                rc_ = run_gate(gate_, ns)
            return rc_, json.loads((tmp / f"cli_out_{gate_}" / f"{gate_}_receipt.json").read_text())
        stock_ = {"g0": str(g0), "no_dd": str(Path(a.no_dd).resolve()) if a.no_dd else None, "fixtures": str(fx)}
        rc_, rcp = cli("g0", {"gpus": ["selftest"], "stock": stock_,
                              "g0": [{"id": "GEMINI_Q2_PURE", "mode": "rf", "tier": "rf", "gpu": "selftest", "run": str(base), "rep": str(repd)}]})
        expect("cli_g0_receipt_written_arm_passes_and_partial_census_fails_closed",
               rc_ == 1 and rcp["summary"]["n_pass"] == 1 and not rcp["summary"]["complete"] and not rcp["summary"]["gate_pass"]
               and (tmp / "cli_out_g0" / "SHA256SUMS").exists(), True, {"rc": rc_, **{k: rcp["summary"][k] for k in ("n", "n_pass", "complete")}})
        rc_, rcp = cli("g3", {"g3": {"drift": [{"id": "Q1_PURE_PLUS", "model": "rf", "natoms": nat, "npt": False, "series": str(ref_s),
                                                "mdrun_out": [str(mo0)], "dt": 0.02, "ref": cref}]}})
        expect("cli_g3_single_passing_row_is_incomplete_not_a_gate_PASS",
               rc_ == 1 and rcp["summary"]["all_pass"] and not rcp["summary"]["complete"] and rcp["body"]["coverage"]["n_missing"] == 57, True,
               {"rc": rc_, "n_missing": rcp["body"]["coverage"]["n_missing"]})
        badm = tmp / "cli_bad.json"
        badm.write_text(json.dumps({"schema": "wrong"}))
        with contextlib.redirect_stderr(io.StringIO()):
            rc_ = main(["g3", "--manifest", str(badm), "--out", str(tmp / "cli_bad_out")])
        expect("cli_contract_error_exits_2", rc_ == 2, True, rc_)
        # ---------- G-4 ----------
        g4 = score_g4({"pairs": [{"arm": "x", "ns_day": [[100, 150 + k] for k in range(5)], "cap_w": {"before": 285, "after": 285}}],
                       "receipts": []}, {"res": Path})
        expect("g4_without_gate_receipts_fails_preconditions", g4["pass"], False, g4["preconditions"])
        g4 = score_g4({"pairs": [{"arm": "x", "ns_day": [[100, 150]] * 5, "cap_w": {"before": 285, "after": 220}}], "receipts": []}, {"res": Path})
        expect("g4_power_cap_change_invalidates_C8", g4["arms"][0]["pass"], False, g4["arms"][0]["cap_w"])
        # ---------- C21: section 5.1 v2 (validation spec section 8.9, NEON 2323) ----------
        r21 = np.random.default_rng(20261223)
        W21 = STAT_WINDOW_PS
        SEMI21 = {"pcoupltype": "Semiisotropic", "ref_p": [1.0, 1.0]}
        ISO21 = {"pcoupltype": "Isotropic", "ref_p": [1.0]}

        def v2_cols(tt, *, lz_ramp=0.0, lx_ramp=0.0, p_t=None, offgrid_lz=0.0):
            """Noise-free box ramps (relative change per 500 ps, centred on the window: the six-row statistic equals the ramp)
            and window pressures whose 5-block means give exactly t = p_t[term] (SE fixed by a [-2..2] block pattern)."""
            p_t = p_t or {}
            rel = (tt - (tt[-1] - 0.5 * W21)) / W21
            w_ = np.flatnonzero(tt >= tt[-1] - W21 - 1e-6)
            m5 = len(w_) // STAT_BLOCKS * STAT_BLOCKS
            blk = np.repeat(np.arange(STAT_BLOCKS), m5 // STAT_BLOCKS)
            pat = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
            se0 = float(np.std(pat, ddof=1) / math.sqrt(STAT_BLOCKS))

            def pres(term):
                y = 1.0 + r21.normal(size=tt.size) * 5.0
                y[w_[:m5]] = 1.0 + pat[blk] + p_t.get(term, 0.0) * se0
                return y
            off = np.abs(np.mod(tt + 1e-9, STAT_V2_ROWS_PS)) > 1e-6
            bx = 13.8 * (1.0 + lx_ramp * rel)
            pxy = pres("P_xy")
            return {"Box-X": bx, "Box-Y": bx.copy(), "Box-Z": 11.0 * (1.0 + lz_ramp * rel) + offgrid_lz * 11.0 * rel * off,
                    "Pres-XX": pxy, "Pres-YY": pxy.copy(), "Pres-ZZ": pres("P_zz"), "Pressure": pres("P")}

        def v2_start(name, fixture, prm, *, span=2000.0, drop=None, **kw):
            tt = np.arange(0.0, span + 1e-9, 2.0)
            if drop is not None:
                tt = tt[np.abs(tt - drop) > 1e-6]
            p_ = tmp / f"c21_{name}.xvg"
            write_xvg(p_, tt, v2_cols(tt, **kw))
            return {"id": fixture, "model": "rf", "series": str(p_), "params": prm}

        def v2_detail(r_):
            s_ = r_["stationarity"]
            return {"box_class": s_["box_class"], "dL": {k: round(v["dL_over_L"], 6) for k, v in s_["dL"].items()},
                    "t": {k: (round(v["t"], 4) if v["t"] is not None else None) for k, v in s_["pressure"].items()},
                    "len": s_["length_ps"]}

        for nm_, fx_, prm_, kw, want in (
                ("sc13_stationary", "MEM_NEUT_SC13", SEMI21, {}, True),
                ("sc13_Pzz_t4p50_passes", "MEM_NEUT_SC13", SEMI21, {"p_t": {"P_zz": 4.50}}, True),
                ("sc13_Pzz_t4p70_fails", "MEM_NEUT_SC13", SEMI21, {"p_t": {"P_zz": 4.70}}, False),
                ("sc13_Pxy_minus10SE_fails", "MEM_NEUT_SC13", SEMI21, {"p_t": {"P_xy": -10.0}}, False),
                ("sc13_Lz_0p0102_passes", "MEM_NEUT_SC13", SEMI21, {"lz_ramp": 0.0102}, True),
                ("sc13_Lz_0p0104_fails", "MEM_NEUT_SC13", SEMI21, {"lz_ramp": 0.0104}, False),
                ("sc13_Lz_minus0p0104_fails", "MEM_NEUT_SC13", SEMI21, {"lz_ramp": -0.0104}, False),
                ("sc13_Lxy_0p0053_passes", "MEM_NEUT_SC13", SEMI21, {"lx_ramp": 0.0053}, True),
                ("sc13_Lxy_0p0055_fails", "MEM_NEUT_SC13", SEMI21, {"lx_ramp": 0.0055}, False),
                ("sc13_extended_4ns_ok", "MEM_NEUT_SC13", SEMI21, {"span": 4000.0}, True),
                ("sc13_over_4ns_cap_fails", "MEM_NEUT_SC13", SEMI21, {"span": 6000.0}, False),
                ("c3_Lz_0p049_passes", "MEM_POPC_POPG_Q4", SEMI21, {"lz_ramp": 0.049}, True),
                ("c3_Lz_0p051_fails", "MEM_POPC_POPG_Q4", SEMI21, {"lz_ramp": 0.051}, False),
                ("c3_Lxy_0p051_fails", "MEM_POPC_POPG_Q4", SEMI21, {"lx_ramp": 0.051}, False),
                ("c3_Pzz_t4p70_fails", "MEM_POPC_POPG_Q4", SEMI21, {"p_t": {"P_zz": 4.70}}, False),
                ("iso_box_0p0019_passes", "Q1_PURE_PLUS", ISO21, {"lx_ramp": 0.0019}, True),
                ("iso_box_0p0021_fails", "Q1_PURE_PLUS", ISO21, {"lx_ramp": 0.0021}, False),
                ("iso_P_t4p50_passes", "GEMINI_M16384", ISO21, {"p_t": {"P": 4.50}}, True),
                ("iso_P_plus10SE_fails", "GEMINI_M16384", ISO21, {"p_t": {"P": 10.0}}, False)):
            r_ = score_start(o, v2_start(nm_, fx_, prm_, **kw), ctx)
            expect(f"c21_v2_{nm_}", r_["pass"], want, v2_detail(r_))
        r_ = score_start(o, v2_start("sc13_offgrid", "MEM_NEUT_SC13", SEMI21, lz_ramp=0.005, offgrid_lz=0.02), ctx)
        fr_ = r_["stationarity"]["dL"]["L_z"]
        expect("c21_v2_sc13_gate_is_the_six_rows_full_resolution_reported_only",
               r_["pass"] and fr_["full_resolution_dL_over_L"] > 0.0103 and abs(fr_["dL_over_L"] - 0.005) < 1e-9
               and fr_["row_times"] == [1500.0, 1600.0, 1700.0, 1800.0, 1900.0, 2000.0] and fr_["full_resolution_gated"] is False,
               True, {"six_row": fr_["dL_over_L"], "full_resolution": fr_["full_resolution_dL_over_L"]})
        raises("c21_v2_missing_100ps_row_refused", lambda: score_start(o, v2_start("sc13_drop", "MEM_NEUT_SC13", SEMI21, drop=1700.0), ctx))
        raises("c21_v2_semi_iso_fixture_without_preregistered_class_refused",
               lambda: score_start(o, v2_start("popc_neut", "MEM_POPC_NEUT", SEMI21), ctx))
        raises("c21_v2_anisotropic_refused",
               lambda: score_start(o, v2_start("aniso21", "MEM_NEUT_SC13", {"pcoupltype": "Anisotropic", "ref_p": [1.0] * 6}), ctx))
        row_ = v2_start("sc13_t2p5", "MEM_NEUT_SC13", SEMI21, p_t={"P_zz": 2.5})
        r1_, r2_ = score_start_v1(o, row_, ctx), score_start(o, row_, ctx)
        expect("c21_pressure_2p5SE_fails_v1_passes_v2", (not r1_["pass"]) and r2_["pass"], True,
               {"v1_P_zz_pass": r1_["stationarity"]["pressure"]["P_zz"]["pass"], "v2_t": r2_["stationarity"]["pressure"]["P_zz"]["t"]})
        expect("c21_score_start_top_level_keys_unchanged_rule_recorded",
               set(r2_) == set(r1_) == {"tag", "id", "model", "gate", "pass", "stationarity", "source", "attempts_reported"}
               and r2_["gate"] == r1_["gate"] and r2_["stationarity"]["rule"] == STAT_V2_RULE, True, sorted(r2_))
        # iso nesting: identical box statistic and verdict; v1 acceptance implies v2 acceptance (400 random 20 ps series)
        viol, n1, n2 = [], 0, 0
        for k in range(400):
            tt = np.arange(0.0, 2000.0 + 1e-9, 20.0)
            s_ = {"time": tt, "Box-X": 13.8 * (1.0 + float(r21.uniform(-0.003, 0.003)) * (tt - 1750.0) / W21) + r21.normal(size=tt.size) * 0.002,
                  "Pressure": 1.0 + float(r21.uniform(-15.0, 15.0)) + r21.normal(size=tt.size) * 20.0}
            a1, a2 = stationarity(s_, ISO21), stationarity_v2(s_, ISO21, "Q1_PURE_PLUS")
            n1, n2 = n1 + int(a1["pass"]), n2 + int(a2["pass"])
            if (a1["pass"] and not a2["pass"]) or a1["dL"]["L"]["dL_over_L"] != a2["dL"]["L"]["dL_over_L"] \
                    or a1["dL"]["L"]["pass"] != a2["dL"]["L"]["pass"]:
                viol.append(k)
        expect("c21_iso_v1_acceptance_nested_in_v2_400_random_series", not viol and n2 > n1 > 0, True,
               {"v1_pass": n1, "v2_pass": n2, "violations": viol[:5]})

        # held-row guard: a series reproducing a pinned held Scope 2 SC13 row is refused by the v2 entry point
        def held_series(name, bump=0.0):
            tt = np.arange(0.0, 2000.0 + 1e-9, 2.0)
            c_ = v2_cols(tt)
            for nm in THERMO_MAP.values():
                c_.setdefault(nm, np.full(tt.size, 1.0))
            j_ = int(np.flatnonzero(np.abs(tt - 1000.0) < 1e-6)[0])
            for nm, w in STAT_V2_HELD_ROWS[1000.0].items():
                c_[nm] = c_[nm].copy()
                c_[nm][j_] = w
            c_["Box-Z"][j_] += bump
            p_ = tmp / f"c21_{name}.xvg"
            write_xvg(p_, tt, c_)
            return {"id": "MEM_NEUT_SC13", "model": "rf", "series": str(p_), "params": SEMI21}
        raises("c21_series_reproducing_a_held_SC13_row_refused_by_v2", lambda: score_start(o, held_series("held_row"), ctx))
        r_ = score_start(o, held_series("held_row_bumped", 1e-3), ctx)
        expect("c21_held_row_off_by_1e-3_nm_is_not_held", r_["pass"], True, v2_detail(r_))

        # stock pins (receipt 88c269da) through stationarity_v2 on every six-row window of the pinned SC13 stock XVG
        if getattr(a, "sc13_ref", None):
            rx21 = Path(a.sc13_ref).resolve() / "prod_energy.xvg"
            need(sha256(rx21) == G35_STOCK_SHA[0], "C21 stock pins need the pinned SC13 stock EDR XVG")
            E21 = read_xvg(o, rx21)
            Lz_, Lxy_ = np.asarray(E21["Box-Z"], float), np.sqrt(np.asarray(E21["Box-X"], float) * np.asarray(E21["Box-Y"], float))
            tt = np.arange(0.0, 2000.0 + 1e-9, 20.0)
            grid = tt[np.abs(np.mod(tt + 1e-9, STAT_V2_ROWS_PS)) < 1e-6]
            base_ = v2_cols(tt)
            rel6 = (np.arange(6) * STAT_V2_ROWS_PS - 250.0) / W21
            nwin = len(Lz_) - 5
            fz, fxy, fz2 = np.zeros(nwin, bool), np.zeros(nwin, bool), np.zeros(nwin, bool)

            def win(L, e, ramp=0.0):
                g_ = np.full(grid.size, L[e - 5])
                g_[-6:] = L[e - 5:e + 1] * (1.0 + ramp * rel6)
                return np.interp(tt, grid, g_)
            for e in range(5, len(Lz_)):
                s_ = dict(base_, time=tt)
                bx = win(Lxy_, e)
                s_["Box-X"], s_["Box-Y"], s_["Box-Z"] = bx, bx, win(Lz_, e)
                r_ = stationarity_v2(s_, SEMI21, "MEM_NEUT_SC13")
                fz[e - 5], fxy[e - 5] = not r_["dL"]["L_z"]["pass"], not r_["dL"]["L_xy"]["pass"]
                s_["Box-Z"] = win(Lz_, e, 0.02)
                fz2[e - 5] = not stationarity_v2(s_, SEMI21, "MEM_NEUT_SC13")["dL"]["L_z"]["pass"]
            fe = fz | fxy
            i0 = np.arange(0, len(Lz_) - 40)
            A_, B_ = (~fe[i0 + 15]).astype(float), (~fe[i0 + 35]).astype(float)
            q_ = (1.0 - 0.01) ** 2
            proc = float(np.mean(1.0 - A_ * q_ - B_ * q_ + A_ * B_ * q_ * q_))
            got = {"windows": nwin, "fail_L_z": int(fz.sum()), "fail_L_xy": int(fxy.sum()), "fail_either": int(fe.sum()),
                   "ramp_2pct_fail_L_z": int(fz2.sum()), "procedure_SC13": proc}
            expect("c21_stock_six_row_null_and_ramp_pins_reproduced",
                   all(got[k] == STAT_V2_STOCK_PINS[k] for k in ("windows", "fail_L_z", "fail_L_xy", "fail_either", "ramp_2pct_fail_L_z"))
                   and abs(proc - STAT_V2_STOCK_PINS["procedure_SC13"]) < 1e-12, True, got)

        # held Scope 2 receipts (optional --scope2-root): the v1 FAIL is reproduced, the v2 entry point refuses it, and the
        # Q1_BINARY_PM v1 PASSes are v2 PASSes on the same data
        if getattr(a, "scope2_root", None):
            r2root = Path(a.scope2_root).resolve()
            ctx2 = dict(ctx, res=lambda p: Path(p) if Path(p).is_absolute() else r2root / p)
            arm_ = json.loads((r2root / "runs/starts/MEM_NEUT_SC13/none/arm.json").read_text())
            want_fail = {100000: ["P_zz"], 200000: ["L_z"]}
            for at in arm_["attempts"]:
                vm_ = json.loads((r2root / at["path"]).read_text())
                r1_ = score_start_v1(o, dict(arm_, series=at["series"]), ctx2)
                s1_, sv_ = r1_["stationarity"], vm_["stationarity"]
                failing = sorted([k for k, v in s1_["dL"].items() if not v["pass"]] + [k for k, v in s1_["pressure"].items() if not v["pass"]])
                same = (s1_["pressure"] == sv_["pressure"] and all(s1_["dL"][k]["pass"] == sv_["dL"][k]["pass"] and
                        abs(s1_["dL"][k]["dL_over_L"] - sv_["dL"][k]["dL_over_L"]) <= 1e-9 * abs(sv_["dL"][k]["dL_over_L"]) for k in sv_["dL"])
                        and {k: s1_[k] for k in s1_ if k not in ("dL", "pressure")} == {k: sv_[k] for k in sv_ if k not in ("dL", "pressure")})
                expect(f"c21_held_SC13_v1_FAIL_reproduced_end_step_{at['end']}",
                       (not r1_["pass"]) and vm_["pass"] is False and failing == want_fail[at["end"]] and same
                       and sha256(r2root / at["path"]) == at["sha"], True, {"failing": failing, "vm_sha_ok": sha256(r2root / at["path"]) == at["sha"]})
                raises(f"c21_held_SC13_end_step_{at['end']}_refused_by_the_v2_entry_point",
                       lambda at=at: score_start(o, dict(arm_, series=at["series"]), ctx2))
            for tier_ in ("rf", "direct"):
                armq = json.loads((r2root / f"runs/starts/Q1_BINARY_PM/{tier_}/arm.json").read_text())
                q1_, q2_ = score_start_v1(o, armq, ctx2), score_start(o, armq, ctx2)
                expect(f"c21_Q1_BINARY_PM_{tier_}_v1_PASS_is_a_v2_PASS", q1_["pass"] and q2_["pass"]
                       and q1_["stationarity"]["dL"]["L"]["dL_over_L"] == q2_["stationarity"]["dL"]["L"]["dL_over_L"], True,
                       {"dL": q2_["stationarity"]["dL"]["L"]["dL_over_L"], "t": q2_["stationarity"]["pressure"]["P"]["t"]})

        # ---------- C22 section 8.10 (NEON 0046 ratified pre-data): G-2.3 v2 and the exact FMA observer contract ----------
        def c22_selftests():
            # nested scope, own RNGs, run after every v1.4 test: no v1.4 selftest input changes
            from fractions import Fraction
            rng = np.random.default_rng(20261221)
            TOT = G23_V2_RUNS * (G23_V2_RUNS - 1) // 2

            def r32(v):
                """exact round-half-even of a rational to float32 (normal and subnormal range)"""
                if v == 0:
                    return np.float32(0.0)
                sgn, v = (-1, -v) if v < 0 else (1, v)
                e = v.numerator.bit_length() - v.denominator.bit_length()
                while Fraction(2) ** e > v:
                    e -= 1
                while Fraction(2) ** (e + 1) <= v:
                    e += 1
                q = max(e - 23, -149)
                mq = v / Fraction(2) ** q
                fl = mq.numerator // mq.denominator
                rem = mq - fl
                if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2 == 1):
                    fl += 1
                return np.float32(sgn * float(fl * Fraction(2) ** q))

            # ===== (b) C-a arithmetic: fmaf32 and pforce_norm32 against exact rationals =====
            n_ = 4000
            sig = lambda k: (1.0 + rng.random(k)) * rng.choice([-1.0, 1.0], k)  # noqa: E731
            kind = rng.integers(0, 5, n_)
            A = (sig(n_) * 2.0 ** np.where(kind == 4, -70, rng.integers(-40, 40, n_))).astype(np.float32)
            Bv = (sig(n_) * 2.0 ** np.where(kind == 4, -70, rng.integers(-40, 40, n_))).astype(np.float32)
            P64 = A.astype(np.float64) * Bv.astype(np.float64)
            Cv = np.select([kind == 0, kind == 1, kind == 2, kind == 3, kind == 4],
                           [sig(n_) * 2.0 ** rng.integers(-60, 60, n_), -P64 * (1.0 + rng.normal(size=n_) * 2.0 ** -20),
                            P64 * 2.0 ** -30 * sig(n_), sig(n_) * 2.0 ** rng.integers(-149, -126, n_),
                            sig(n_) * 2.0 ** rng.integers(-149, -130, n_)]).astype(np.float32)
            want_ = np.array([r32(Fraction(float(a_)) * Fraction(float(b_)) + Fraction(float(c_))) for a_, b_, c_ in zip(A, Bv, Cv)],
                             dtype=np.float32)
            got_ = fmaf32(A, Bv, Cv)
            naive_ = (P64 + Cv.astype(np.float64)).astype(np.float32)
            sub_ = int(np.sum((np.abs(want_) < np.float32(2.0 ** -126)) & (want_ != 0)))
            expect("c22b_fmaf32_bit_exact_vs_exact_rationals_4000_mixed_cases", np.array_equal(got_.view(np.uint32), want_.view(np.uint32))
                   and sub_ > 0, True, {"mismatch": int(np.sum(got_.view(np.uint32) != want_.view(np.uint32))), "subnormal_results": sub_,
                                        "naive_float64_route_mismatch": int(np.sum(naive_.view(np.uint32) != want_.view(np.uint32)))})
            ta, tb, tc = (np.array([v], np.float32) for v in (1 + 2.0 ** -23, 2.0 ** -24 * (1 - 2.0 ** -23), 1 + 2.0 ** -23))
            ex_ = r32(Fraction(float(ta[0])) * Fraction(float(tb[0])) + Fraction(float(tc[0])))
            nv_ = np.float32(np.float64(ta[0]) * np.float64(tb[0]) + np.float64(tc[0]))
            expect("c22b_fmaf32_round_to_odd_beats_the_double_rounding_trap", fmaf32(ta, tb, tc)[0] == ex_ == np.float32(1 + 2.0 ** -23)
                   and nv_ == np.float32(1 + 2.0 ** -22), True, {"exact": float(ex_), "fmaf32": float(fmaf32(ta, tb, tc)[0]), "naive": float(nv_)})
            # 500 constructed traps: c has an odd 24-bit significand m and a*b = half-ulp32(c) * (1 - 2^-2j), j in [15, 23]. The exact
            # sum sits 2^-2j half-ulps below the float32 midpoint (rounds to c); float64 lands on the midpoint, ties-to-even gives c + ulp
            nt_ = 500
            jj_ = rng.integers(15, 24, nt_)
            ee_ = rng.integers(-100, 100, nt_)
            sg_ = rng.choice([-1.0, 1.0], nt_)
            mm_ = 2 * rng.integers(2 ** 22, 2 ** 23, nt_) + 1
            ct_ = (sg_ * mm_ * 2.0 ** (ee_ - 23)).astype(np.float32)
            at_ = (sg_ * (1.0 + 2.0 ** -jj_)).astype(np.float32)
            bt_ = (2.0 ** (ee_ - 24) * (1.0 - 2.0 ** -jj_)).astype(np.float32)
            wt_ = np.array([r32(Fraction(float(a_)) * Fraction(float(b_)) + Fraction(float(c_))) for a_, b_, c_ in zip(at_, bt_, ct_)], np.float32)
            nvt_ = (at_.astype(np.float64) * bt_.astype(np.float64) + ct_.astype(np.float64)).astype(np.float32)
            gt_ = fmaf32(at_, bt_, ct_)
            expect("c22b_fmaf32_exact_on_500_constructed_double_rounding_traps_where_float64_fails_all", np.array_equal(gt_.view(np.uint32), wt_.view(np.uint32))
                   and np.array_equal(wt_.view(np.uint32), ct_.view(np.uint32)) and bool(np.all(nvt_.view(np.uint32) != wt_.view(np.uint32))), True,
                   {"fmaf32_mismatch": int(np.sum(gt_.view(np.uint32) != wt_.view(np.uint32))),
                    "naive_float64_route_mismatch": int(np.sum(nvt_.view(np.uint32) != wt_.view(np.uint32)))})
            Fv = (rng.normal(size=(2000, 3)) * 10.0 ** rng.uniform(-1.0, 4.0, (2000, 1))).astype(np.float32)
            ref_ = []
            for fx_, fy_, fz_ in Fv.astype(np.float64):
                yy_ = r32(Fraction(fy_) ** 2)
                t1_ = r32(Fraction(fx_) ** 2 + Fraction(float(yy_)))
                t2_ = r32(Fraction(fz_) ** 2 + Fraction(float(t1_)))
                ref_.append(np.float32(math.sqrt(float(t2_))))
            ref_ = np.array(ref_, dtype=np.float32)
            expect("c22b_pforce_norm32_equals_an_independent_exact_rational_path", np.array_equal(pforce_norm32(Fv).view(np.uint32), ref_.view(np.uint32)),
                   True, {"vectors": len(Fv), "mismatch": int(np.sum(pforce_norm32(Fv).view(np.uint32) != ref_.view(np.uint32)))})

            # ===== (b) C-a exact block on a synthetic sidecar =====
            ns_ = 4000
            xs_ = rng.uniform(0.0, 12.0, (ns_, 3)).astype(np.float32)
            fs_ = (rng.normal(size=(ns_, 3)) * 300.0).astype(np.float32)
            fma_ = pforce_norm32(fs_)
            yy2 = (fs_[:, 1].astype(np.float64) ** 2).astype(np.float32)
            unf_ = np.sqrt(((fs_[:, 0].astype(np.float64) ** 2).astype(np.float32) + yy2) + (fs_[:, 2].astype(np.float64) ** 2).astype(np.float32),
                           dtype=np.float32)
            ein_ = np.sqrt(np.einsum("ij,ij->i", fs_, fs_, dtype=np.float32), dtype=np.float32)

            def blk(norm, xx=xs_, step_=0):
                return [PFORCE_FMT % (step_, i + 1, float(xx[i, 0]), float(xx[i, 1]), float(xx[i, 2]), float(norm[i])) for i in range(len(norm))]

            def wtxt(name, lines):
                p_ = tmp / f"c22_{name}.out"
                p_.write_text("header line of an mdrun log\n" + "\n".join(lines[:5]) + "\nGMX5X_SUMMARY steps=0 failure_flags=0x0\n"
                              + "\n".join(lines[5:]) + "\nstep 1 atom      1  x    0.000    0.000    0.000  force  1.00000e+00\nend\n")
                return p_
            L0 = blk(fma_)
            r_ = pforce_parity(wtxt("fma", L0), xs_, fs_, 0)
            expect("c22b_synthetic_exact_block_passes", r_["pass"] and r_["natoms"] == ns_ and r_["block_sha256"] == r_["expected_sha256"],
                   True, {k: r_[k] for k in ("lines", "x_mismatch", "force_mismatch", "format_mismatch", "in_order")})
            Lu_, Le_ = blk(unf_), blk(ein_)
            d_unf = [i + 1 for i in range(ns_) if Lu_[i] != L0[i]]
            r_ = pforce_parity(wtxt("unf", Lu_), xs_, fs_, 0)
            expect("c22b_synthetic_unfused_text_fails_on_exactly_its_differing_lines", (not r_["pass"]) and len(d_unf) >= 1
                   and r_["force_mismatch"] == len(d_unf) and r_["x_mismatch"] == 0 and r_["format_mismatch"] == 0, True,
                   {"differing": len(d_unf), "first": d_unf[:4], "force_mismatch": r_["force_mismatch"]})
            d_ein = [i + 1 for i in range(ns_) if Le_[i] != L0[i]]
            r_ = pforce_parity(wtxt("ein", Le_), xs_, fs_, 0)
            expect("c22b_synthetic_einsum_text_counted_exactly", r_["pass"] == (not d_ein) and r_["force_mismatch"] == len(d_ein), True,
                   {"differing": len(d_ein), "same_as_unfused": d_ein == d_unf, "numpy": np.__version__})
            L1 = list(L0)
            L1[10], L1[11] = L1[11], L1[10]
            r_ = pforce_parity(wtxt("perm", L1), xs_, fs_, 0)
            expect("c22b_two_lines_out_of_order_fail", (not r_["pass"]) and not r_["in_order"] and r_["missing"] == 0 and r_["repeated"] == 0
                   and r_["x_mismatch"] == 0 and r_["force_mismatch"] == 0, True, {k: r_[k] for k in ("in_order", "missing", "repeated")})
            L1 = list(L0)
            L1[20] = PFORCE_FMT % (0, 21, float(xs_[21, 0]), float(xs_[21, 1]), float(xs_[21, 2]), float(fma_[21]))
            L1[21] = PFORCE_FMT % (0, 22, float(xs_[20, 0]), float(xs_[20, 1]), float(xs_[20, 2]), float(fma_[20]))
            r_ = pforce_parity(wtxt("swap", L1), xs_, fs_, 0)
            expect("c22b_two_atoms_with_swapped_contents_fail", (not r_["pass"]) and r_["in_order"] and r_["x_mismatch"] == 2
                   and r_["first_mismatch_atoms"] == [21, 22], True, {k: r_[k] for k in ("x_mismatch", "force_mismatch", "first_mismatch_atoms")})
            r_ = pforce_parity(wtxt("miss", L0[:100] + L0[101:]), xs_, fs_, 0)
            expect("c22b_missing_line_fails", (not r_["pass"]) and r_["missing"] == 1 and r_["repeated"] == 0, True, {k: r_[k] for k in ("missing", "lines")})
            r_ = pforce_parity(wtxt("dup", L0[:201] + [L0[200]] + L0[201:]), xs_, fs_, 0)
            expect("c22b_repeated_line_fails", (not r_["pass"]) and r_["repeated"] == 1 and r_["missing"] == 0, True, {k: r_[k] for k in ("repeated", "lines")})
            L1 = list(L0)
            L1[300] = L1[300].replace("  force", "   force")
            r_ = pforce_parity(wtxt("fmt", L1), xs_, fs_, 0)
            expect("c22b_one_extra_space_fails_as_a_format_mismatch", (not r_["pass"]) and r_["format_mismatch"] == 1 and r_["force_mismatch"] == 0,
                   True, {k: r_[k] for k in ("format_mismatch", "first_mismatch_atoms")})

            def flip_search(f_arr, base_n, want_flip):
                for c_ in range(3):
                    for d_ in (np.inf, -np.inf):
                        g_ = f_arr.copy()
                        g_[:, c_] = np.nextafter(g_[:, c_], np.float32(d_))
                        n2 = pforce_norm32(g_)
                        for j_ in range(len(f_arr)):
                            flip = "%12.5e" % float(n2[j_]) != "%12.5e" % float(base_n[j_])
                            if flip == want_flip and (want_flip or n2[j_] != base_n[j_]):
                                return j_, g_[j_].copy()
                raise ScoreError("no 1-ULP test atom found")
            j_, g_ = flip_search(fs_, fma_, True)
            f2 = fs_.copy()
            f2[j_] = g_
            r_ = pforce_parity(wtxt("fma", L0), xs_, f2, 0)
            expect("c22b_1ulp_sidecar_change_on_a_boundary_atom_fails_exactly_that_atom", (not r_["pass"]) and r_["force_mismatch"] == 1
                   and r_["first_mismatch_atoms"] == [j_ + 1], True, {"atom": j_ + 1, "force_mismatch": r_["force_mismatch"]})
            j_, g_ = flip_search(fs_, fma_, False)
            f2 = fs_.copy()
            f2[j_] = g_
            r_ = pforce_parity(wtxt("fma", L0), xs_, f2, 0)
            expect("c22b_1ulp_change_that_moves_no_printed_digit_is_invisible_by_construction", r_["pass"], True, {"atom": j_ + 1})
            raises("c22b_sidecar_not_float32_refused", lambda: pforce_parity(wtxt("fma", L0), xs_.astype(np.float64) + 1e-9, fs_, 0))
            fnan = fs_.copy()
            fnan[5, 1] = np.nan
            raises("c22b_non_finite_sidecar_force_refused", lambda: pforce_parity(wtxt("fma", L0), xs_, fnan, 0))

            # ===== (b) C-b fingerprint on synthetic listings (observer-shaped and v714-shaped) =====
            V714 = [(0x1000, "endbr64"), (0x1004, "vmulss xmm6,xmm0,xmm0"), (0x1008, "vmovss DWORD PTR [rsp+0x38],xmm6"),
                    (0x100e, f"jmp    1060 <{SYM_}+0x60>"), (0x1010, "nop    DWORD PTR [rax+0x0]"),
                    (0x1018, "vmovss xmm7,DWORD PTR [rip+0x1000]        # 2018 <c_selftest>"), (0x1020, "vucomiss xmm7,xmm4"),
                    (0x1024, f"jae    1050 <{SYM_}+0x50>"), (0x1026, "vsqrtss xmm3,xmm4,xmm4"), (0x102a, "vcvtss2sd xmm8,xmm3,xmm3"),
                    (0x102e, "vmovsd QWORD PTR [rsp+0x30],xmm8"), (0x1034, "call   3000 <_Z8ddglatnrPK12gmx_domdec_ti@plt>"),
                    (0x1039, "vmovsd xmm3,QWORD PTR [rsp+0x30]"), (0x103f, "lea    rdx,[rip+0x3fba]        # 5000 <fmt_selftest>"),
                    (0x1046, "mov    eax,0x4"), (0x104b, "call   3010 <__fprintf_chk@plt>"), (0x1050, "add    r12d,0x1"),
                    (0x1054, "add    rbx,0xc"), (0x1058, "cmp    r12d,eax"), (0x105b, f"jge    10c0 <{SYM_}+0xc0>"),
                    (0x1060, "vmovss xmm1,DWORD PTR [rbx+0x4]"), (0x1065, "vmovss xmm0,DWORD PTR [rbx]"),
                    (0x1069, "vmovss xmm4,DWORD PTR [rbx+0x8]"), (0x106e, "vmulss xmm2,xmm1,xmm1"),
                    (0x1072, "vfmadd132ss xmm0,xmm2,xmm0"), (0x1077, "vfmadd132ss xmm4,xmm0,xmm4"),
                    (0x107c, "vcomiss xmm4,DWORD PTR [rsp+0x38]"), (0x1082, f"jb     1018 <{SYM_}+0x18>"),
                    (0x1088, "vsqrtss xmm11,xmm4,xmm4"), (0x108c, "vcvtss2sd xmm12,xmm11,xmm11"),
                    (0x1091, "vmovsd QWORD PTR [rsp+0x30],xmm12"), (0x1097, "call   3000 <_Z8ddglatnrPK12gmx_domdec_ti@plt>"),
                    (0x109c, "vmovsd xmm3,QWORD PTR [rsp+0x30]"), (0x10a2, "lea    rdx,[rip+0x3f57]        # 5000 <fmt_selftest>"),
                    (0x10a9, "mov    eax,0x4"), (0x10ae, "call   3010 <__fprintf_chk@plt>"), (0x10b3, f"jmp    1050 <{SYM_}+0x50>"),
                    (0x10c0, "ret")]
            COLD = [(0x2c00, "mov    rdi,rbx"), (0x2c03, "call   4000 <_ZNSt10filesystem7__cxx114pathD1Ev@plt>"),
                    (0x2c08, "mov    rdi,r12"), (0x2c0b, "call   4010 <_Unwind_Resume@plt>")]

            def repl(ins_, at_, text_):
                assert sum(1 for a_, _ in ins_ if a_ == at_) == 1
                return [(a_, text_ if a_ == at_ else t_) for a_, t_ in ins_]

            def after(ins_, at_, *new_):
                out_ = []
                for a_, t_ in ins_:
                    out_.append((a_, t_))
                    if a_ == at_:
                        out_.extend(new_)
                return out_
            for nm_, main_, cold_, nsites in (("observer_shaped", PLF_OBS, None, 1), ("v714_shaped_two_sqrt_sites_and_nop_padding", V714, None, 2),
                                              ("observer_shaped_with_a_cleanup_cold_part", PLF_OBS, COLD, 1)):
                fp_ = plf_fingerprint(plf_lib, plf_fake(main_, cold_), plf_cstr)
                expect(f"c22b_fingerprint_{nm_}_passes", fp_["pass"] and len(fp_["sqrt_sites"]) == nsites, True,
                       {"sites": fp_["sqrt_sites"], "chain": fp_["chain"]["at"], "fingerprint": fp_["fingerprint_sha256"][:16]})
            neg = (("unfused_order", after(after(repl(repl(PLF_OBS, 0x1060, "vmulss xmm6,xmm6,xmm6"), 0x1065, "vmulss xmm8,xmm8,xmm8"),
                                                 0x1060, (0x1062, "vaddss xmm6,xmm6,xmm9")), 0x1065, (0x1068, "vaddss xmm8,xmm8,xmm6")), None, plf_cstr),
                   ("fx_squared_first", repl(repl(PLF_OBS, 0x1020, "vmovss xmm7,DWORD PTR [r14]"), 0x1026, "vmovss xmm6,DWORD PTR [r14+0x4]"), None, plf_cstr),
                   ("z_overwritten_between_fma_and_sqrt", after(PLF_OBS, 0x1065, (0x1068, "vmovss xmm8,DWORD PTR [rbp-0x10]")), None, plf_cstr),
                   ("sqrt_of_another_register", repl(PLF_OBS, 0x106a, "vsqrtss xmm10,xmm9,xmm9"), None, plf_cstr),
                   ("call_between_fma_and_sqrt", after(PLF_OBS, 0x1065, (0x1068, "call   2020 <_Z3foov@plt>")), None, plf_cstr),
                   ("double_precision_sqrt_present", after(PLF_OBS, 0x10e6, (0x10e7, "vsqrtsd xmm1,xmm1,xmm1")), None, plf_cstr),
                   ("printf_format_differs", PLF_OBS, None, lambda _l, va_: b"step %ld atom %6d  x %8.3f %8.3f %8.3f  force %12.6e\n"),
                   ("xmm3_not_the_sqrt_value", repl(PLF_OBS, 0x109b, "vmovsd xmm3,QWORD PTR [rbp-0xa8]"), None, plf_cstr),
                   ("untraced_extra_printf", after(PLF_OBS, 0x10e6, (0x10e7, "call   2010 <__fprintf_chk@plt>")), None, plf_cstr),
                   ("jump_into_the_chain_window", repl(PLF_OBS, 0x1017, f"je     1060 <{SYM_}+0x60>"), None, plf_cstr),
                   ("indirect_jump", after(PLF_OBS, 0x10e6, (0x10e7, "jmp    rax")), None, plf_cstr),
                   ("y_rewritten_inside_the_window", after(PLF_OBS, 0x1040, (0x1042, "vxorps xmm7,xmm7,xmm7")), None, plf_cstr),
                   ("base_register_moves_between_loads", after(PLF_OBS, 0x1026, (0x1029, "add    r14,0xc")), None, plf_cstr),
                   ("second_force2_chain", after(PLF_OBS, 0x10e6, (0x10f0, "vmovss xmm1,DWORD PTR [rbx+0x4]"), (0x10f5, "vmovss xmm0,DWORD PTR [rbx]"),
                                                 (0x10f9, "vmovss xmm4,DWORD PTR [rbx+0x8]"), (0x10fe, "vmulss xmm2,xmm1,xmm1"),
                                                 (0x1102, "vfmadd132ss xmm0,xmm2,xmm0"), (0x1107, "vfmadd132ss xmm4,xmm0,xmm4")), None, plf_cstr),
                   ("sqrt_reachable_without_the_chain", repl(V714, 0x100e, f"jmp    1088 <{SYM_}+0x88>"), None, plf_cstr),
                   ("printf_in_the_cold_part", PLF_OBS, COLD + [(0x2c10, "call   4020 <__fprintf_chk@plt>")], plf_cstr),
                   ("cold_part_jumps_back_into_main", PLF_OBS, COLD + [(0x2c10, f"jmp    1020 <{SYM_}+0x20>")], plf_cstr))
            for nm_, main_, cold_, cs_ in neg:
                raises(f"c22b_fingerprint_refuses_{nm_}", lambda m_=main_, c_=cold_, s_=cs_: plf_fingerprint(plf_lib, plf_fake(m_, c_), s_))
            raises("c22b_fingerprint_refuses_a_missing_symbol", lambda: plf_fingerprint(plf_lib, lambda _l, s_: plf_listing(PLF_OBS, "_Z5otherv"), plf_cstr))
            raises("c22b_missing_objdump_refused", lambda: _plf_objdump(plf_lib, SYM_, which=lambda _n: None))
            zb_ = {"id": "zr_c22", "v73": [str(base / "traj.trr")], "frozen": [str(p) for p in npzs], "pforce": [str(p) for p in pft],
                   "edr_parity": edr_ok}
            raises("c22b_pforce_without_pforce_binary_refused", lambda: score_zero_regression(o, zb_, ctx))
            raises("c22b_missing_pforce_binary_file_refused",
                   lambda: score_zero_regression(o, dict(zb_, pforce_binary=[str(tmp / "no_such_lib.so")] * 2), ctx))
            pft[1].write_text("".join(PFORCE_FMT % (0, i + 1, *fr.x[i], fn32[i]) + "\n" for i in range(len(f32))))
            zc_ = score_zero_regression(o, dict(zb_, pforce_binary=pfb), ctx)
            expect("c22b_zero_regression_records_the_library_binding", zc_["pass"] and len(zc_["pforce_binary"]) == 2
                   and zc_["pforce_binary"][0]["sha256"] == sha256(plf_lib) and all(p_["pass"] for p_ in zc_["pforce_parity"]), True,
                   {"binding": {k: zc_["pforce_binary"][0][k] for k in ("library", "sqrt_sites", "fingerprint_sha256")}})

            # real libraries (optional --pforce-lib): objdump on the real file
            for k_, lp_ in enumerate(getattr(a, "pforce_lib", None) or []):
                try:
                    fp_ = plf_fingerprint(Path(lp_).resolve())
                    ws_ = {"9eb4821b": 1, "5accb0b2": 2}.get(fp_["sha256"][:8])
                    expect(f"c22b_real_library_{k_}_fingerprint_passes", fp_["pass"] and (ws_ is None or len(fp_["sqrt_sites"]) == ws_), True,
                           {"sha256": fp_["sha256"], "instructions": fp_["instructions"], "chain": fp_["chain"], "sites": fp_["sqrt_sites"],
                            "fingerprint": fp_["fingerprint_sha256"]})
                except ScoreError as ex:
                    expect(f"c22b_real_library_{k_}_fingerprint_passes", False, True, str(ex)[:300])

            # real data (optional --pforce-ref): the archived SC13 observer-0 pair
            if getattr(a, "pforce_ref", None):
                pr_ = Path(a.pforce_ref).resolve()
                zz_ = np.load(pr_ / "frozen-step0.npz", allow_pickle=False)
                xr_, fr_ = np.asarray(zz_["x"], np.float32), np.asarray(zz_["f"], np.float32)
                st_ = int(zz_["step"])
                r_ = pforce_parity(pr_ / "mdrun.out", xr_, fr_, st_)
                expect("c22b_real_observer0_block_passes_byte_exact", r_["pass"] and r_["natoms"] == 23210 and r_["block_sha256"]
                       == "9ec0e611306f22f481f2601301f49258fbabd0ca2753500d4c73016a3ee8ac39", True,
                       {k: r_[k] for k in ("lines", "x_mismatch", "force_mismatch", "format_mismatch", "block_sha256")})
                fnr_ = pforce_norm32(fr_)
                yyr_ = (fr_[:, 1].astype(np.float64) ** 2).astype(np.float32)
                unr_ = np.sqrt(((fr_[:, 0].astype(np.float64) ** 2).astype(np.float32) + yyr_) + (fr_[:, 2].astype(np.float64) ** 2).astype(np.float32),
                               dtype=np.float32)
                enr_ = np.sqrt(np.einsum("ij,ij->i", fr_, fr_, dtype=np.float32), dtype=np.float32)
                sets_ = {}
                for nm_, nv_ in (("unfused", unr_), ("einsum", enr_)):
                    Lr_ = [PFORCE_FMT % (st_, i + 1, float(xr_[i, 0]), float(xr_[i, 1]), float(xr_[i, 2]), float(nv_[i])) for i in range(len(nv_))]
                    pt_ = tmp / f"c22_real_{nm_}.out"
                    pt_.write_text("\n".join(Lr_) + "\n")
                    rr_ = pforce_parity(pt_, xr_, fr_, st_)
                    sets_[nm_] = [i + 1 for i in range(len(nv_)) if "%12.5e" % float(nv_[i]) != "%12.5e" % float(fnr_[i])]
                    expect(f"c22b_real_{nm_}_text_gives_exactly_64_force_mismatches", (not rr_["pass"]) and rr_["force_mismatch"] == 64
                           and len(sets_[nm_]) == 64 and rr_["x_mismatch"] == 0 and rr_["missing"] == 0 and rr_["repeated"] == 0, True,
                           {"force_mismatch": rr_["force_mismatch"], "first": sets_[nm_][:4], "numpy": np.__version__})
                expect("c22b_real_unfused_and_einsum_miss_the_same_64_atoms", sets_["unfused"] == sets_["einsum"], True, sets_["unfused"][:4])
                j_, g_ = flip_search(fr_, fnr_, True)
                fr2_ = fr_.copy()
                fr2_[j_] = g_
                r_ = pforce_parity(pr_ / "mdrun.out", xr_, fr2_, st_)
                expect("c22b_real_1ulp_change_on_a_boundary_atom_fails_exactly_that_atom", (not r_["pass"]) and r_["force_mismatch"] == 1
                       and r_["first_mismatch_atoms"] == [j_ + 1], True, {"atom": j_ + 1})

            # ===== (a) G-2.3 v2: exact per-seam null, Fisher convolution, size and power =====
            cnt = g23_pairsum_counts()
            cum = np.cumsum(cnt)
            hist, rank_ok = [0] * len(cnt), True
            mdv_ = np.linspace(2.0, 1.0, G23_V2_RUNS)
            for i_ in range(G23_V2_RUNS):
                for j_ in range(i_ + 1, G23_V2_RUNS):
                    rest_ = [k for k in range(G23_V2_RUNS) if k not in (i_, j_)]
                    md_ = np.empty(G23_V2_RUNS)
                    md_[:G23_V2_NULLS] = mdv_[rest_]
                    md_[G23_V2_NULLS], md_[G23_V2_NULLS + 1] = mdv_[i_], mdv_[j_]
                    ra_, rn_ = g23_ranks(md_, (G23_V2_NULLS, G23_V2_NULLS + 1))
                    rank_ok &= (ra_, rn_) == (i_ + 1, j_ + 1)
                    hist[ra_ + rn_] += 1
            expect("c22a_rank_sum_null_exact_over_all_231_restart_placements", hist == cnt and sum(cnt) == TOT == 231 and cnt[3] == 1
                   and cnt[43] == 1 and rank_ok, True, {"cnt_3_to_8": cnt[3:9]})
            pex = [g23_seam_p(t)[0] == cum[t] for t in range(3, 44)]
            expect("c22a_seam_p_is_exact_with_minimum_1_over_231", all(pex) and g23_seam_p(3)[1] == 1 / 231 and g23_seam_p(43)[1] == 1.0
                   and g23_seam_p(23)[0] == 121, True, {"p_3": g23_seam_p(3)[1], "p_23": g23_seam_p(23)[1]})
            md_ = np.ones(G23_V2_RUNS)
            r_all = g23_ranks(md_, (20, 21))
            md_[0] = md_[20] = 5.0
            r_tie = g23_ranks(md_, (20, 21))
            expect("c22a_ties_count_against_the_restarts", r_all == (1, 2) and r_tie == (1, 3), True, {"all_equal": r_all, "null_tied_with_append": r_tie})
            k1 = max(abs(g23_fisher([cum[t] / 231])["p_family"] - cum[t] / 231) for t in range(3, 44))
            expect("c22a_fisher_one_seam_equals_its_exact_p", k1 <= 1e-12, True, k1)
            ts_ = [t for t in range(len(cnt)) if cnt[t]]
            pt_ = np.array([cum[t] / 231 for t in ts_])
            wt_ = np.array([cnt[t] / 231 for t in ts_])
            v_ = -2.0 * np.log(pt_)
            vg_ = v_[:-1] / G23_V2_GRID
            amb_ = float(np.min(np.abs(vg_ - np.round(vg_))))
            expect("c22a_fisher_grid_rounding_is_unambiguous", amb_ > 1e-6 and v_[-1] == 0.0, True, amb_)
            V2_, W2_ = v_[:, None] + v_[None, :], wt_[:, None] * wt_[None, :]
            V3_, W3_ = V2_[:, :, None] + v_[None, None, :], W2_[:, :, None] * wt_[None, None, :]
            okb, worst = True, 0.0
            obs_ = [(a1, a2) for a1 in range(len(ts_)) for a2 in range(a1, len(ts_))] + [tuple(rng.integers(0, len(ts_), 3)) for _ in range(150)]
            for ob in obs_:
                Vk, Wk = (V2_, W2_) if len(ob) == 2 else (V3_, W3_)
                X_ = float(sum(v_[i] for i in ob))
                pe_ = float(Wk[Vk >= X_ - 1e-12].sum())
                pk_ = float(Wk[Vk >= X_ - len(ob) * G23_V2_GRID - 1e-12].sum())
                fr_k = g23_fisher([pt_[i] for i in ob])
                okb &= fr_k["p_family_lower"] <= pe_ + 1e-12 and pe_ <= fr_k["p_family"] + 1e-12 and fr_k["p_family"] <= pk_ + 1e-12
                worst = max(worst, fr_k["p_family"] - pe_)
            expect("c22a_fisher_convolution_brackets_brute_force_k2_all_and_k3_sample", okb, True, {"cases": len(obs_), "max_upper_minus_exact": worst})
            tail16 = np.cumsum(g23_fisher_null(16, True)[::-1])[::-1]

            def pfam(Rs):
                X_ = -2.0 * np.log(cum[Rs] / 231.0).sum(1)
                idx_ = np.ceil(X_ / G23_V2_GRID - 1e-9).astype(np.int64)
                return np.where(idx_ < len(tail16), tail16[np.minimum(idx_, len(tail16) - 1)], 0.0)
            Rs_ = rng.choice(np.arange(len(cnt)), size=(200000, 16), p=np.array(cnt) / 231.0)
            chk_ = max(abs(float(pfam(Rs_[i:i + 1])[0]) - g23_fisher([cum[t] / 231 for t in Rs_[i]])["p_family"]) for i in range(25))
            sz_ = float(np.mean(pfam(Rs_) < G23_V2_ALPHA))
            jst_ = int(np.argmax(tail16 < G23_V2_ALPHA))
            expect("c22a_family_size_at_alpha_0p01_is_at_most_1pct_mc200000", sz_ <= 0.01 + 3 * math.sqrt(0.01 * 0.99 / 200000) and chk_ < 1e-9
                   and tail16[jst_] < G23_V2_ALPHA, True,
                   {"P(FAIL|H0)": sz_, "P(p<0.05|H0)": float(np.mean(pfam(Rs_) < 0.05)), "lookup_vs_g23_fisher": chk_,
                    "largest_attainable_null_tail_below_alpha": float(tail16[jst_])})

            def power(mu, reps=2000):
                md3 = rng.normal(size=(reps, 16, G23_V2_RUNS))
                md3[:, :, G23_V2_NULLS:] += mu
                Rk = sum(1 + (md3 > md3[:, :, w:w + 1]).sum(2) for w in (G23_V2_NULLS, G23_V2_NULLS + 1))
                return float(np.mean(pfam(Rk) < G23_V2_ALPHA)), Rk[0, :3], md3[0, :3]
            p05, Rk_, md3_ = power(0.5)
            vr_ = all(sum(g23_ranks(md3_[s], (20, 21))) == Rk_[s] for s in range(3))
            p10, _, _ = power(1.0)
            expect("c22a_power_reproduces_the_ratified_table_mu0p5_52pct_mu1_99pct", 0.45 <= p05 <= 0.59 and p10 >= 0.98 and vr_, True,
                   {"mu_0.5": p05, "mu_1.0": p10, "vectorized_ranks_match": vr_})

            # retrospective anchor: the Scope 2B seam ranks (information only; 2B stays FAIL under v1) reproduce the ratified p
            r1_ranks = {"100": [(4, 9), (6, 10), (8, 5), (4, 6), (3, 6), (16, 7), (8, 10), (1, 2), (5, 10), (1, 7), (9, 12), (6, 2), (7, 2), (15, 18), (20, 1), (4, 5)],
                        "1000": [(5, 7), (4, 14), (8, 1), (6, 11), (2, 13), (7, 13), (3, 7), (4, 7), (17, 7), (9, 19), (19, 20), (7, 2), (11, 1), (1, 15), (5, 19), (15, 16)],
                        "5000": [(6, 15), (7, 14), (22, 3), (3, 18), (16, 21), (12, 3), (8, 17), (11, 10), (22, 5), (5, 12), (12, 9), (18, 11), (15, 7), (5, 2), (10, 9), (19, 11)]}
            n1_ranks = {"100": [(2, 1), (1, 2), (2, 1), (1, 2), (1, 2), (1, 2), (2, 1), (1, 2)],
                        "1000": [(1, 2), (1, 2), (2, 1), (1, 2), (2, 1), (2, 1), (1, 2), (2, 1)],
                        "5000": [(1, 2), (1, 4), (3, 4), (3, 4), (13, 2), (1, 13), (1, 5), (3, 1)]}

            def fam_items(r1r, n1r, n1=True):
                arms_, its_ = [], []
                for grp_, rr in (("r1", r1r), ("noR1", n1r if n1 else {})):
                    for k in range(len(next(iter(rr.values()))) if rr else 0):
                        arms_.append({"id": f"S{k}", "mode": "rf", "N": 50, "r1": grp_ == "r1"})
                        its_.append({"tag": f"S{k}-rf-N50-{grp_}", "kind": "restart", "G-2.3_v2": {"per_horizon": {
                            h: {"p": g23_seam_p(sum(rr[h][k]))[1]} for h in rr}}})
                return arms_, its_
            fam_ = g23_family(*fam_items(r1_ranks, n1_ranks))
            ph_ = {h: fam_["families"]["R1"]["per_horizon"][h]["p_family"] for h in ("100", "1000", "5000")}
            pn_ = {h: fam_["families"]["noR1"]["per_horizon"][h]["p_family"] for h in ("100", "5000")}
            want_ = {"100": 1.0505676107025266e-04, "1000": 0.04054155611435853, "5000": 0.590123143639735}
            expect("c22a_scope2b_retrospective_family_p_reproduced_information_only",
                   all(abs(ph_[h] - want_[h]) <= 1e-12 * want_[h] for h in want_) and abs(pn_["5000"] - 5.0727107266231e-08) <= 1e-9 * 5.07e-8
                   and abs(pn_["100"] - 1.2334006156360553e-19) <= 1e-9 * 1.23e-19 and fam_["verdict"] == "PASS"
                   and not fam_["families"]["R1"]["per_horizon"]["100"]["gated"] and fam_["families"]["R1"]["per_horizon"]["5000"]["gated"], True,
                   {"R1": ph_, "noR1": pn_, "verdict": fam_["verdict"]})
            worst_ = {h: [(1, 2)] * 16 for h in ("100", "1000", "5000")}
            fam_ = g23_family(*fam_items(worst_, n1_ranks))
            expect("c22a_family_of_most_divergent_restarts_fails", fam_["verdict"] == "FAIL" and not fam_["pass"], True,
                   {"p_family": fam_["p_family"], "verdict": fam_["verdict"]})
            fam_ = g23_family(*fam_items(r1_ranks, {h: r1_ranks[h][:8] for h in r1_ranks}))
            expect("c22a_exchangeable_no_R1_controls_make_it_INCONCLUSIVE", fam_["verdict"] == "INCONCLUSIVE" and not fam_["pass"]
                   and fam_["r1_decision"] == "PASS", True, {"p_power": fam_["p_power"], "verdict": fam_["verdict"]})
            fam_ = g23_family(*fam_items(worst_, {h: r1_ranks[h][:8] for h in r1_ranks}))
            expect("c22a_R1_FAIL_without_power_is_INCONCLUSIVE_with_the_decision_reported", fam_["verdict"] == "INCONCLUSIVE"
                   and fam_["r1_decision"] == "FAIL", True, {"verdict": fam_["verdict"], "r1_decision": fam_["r1_decision"]})
            fam_ = g23_family(*fam_items(r1_ranks, n1_ranks, n1=False))
            expect("c22a_no_no_R1_seams_make_it_INCONCLUSIVE", fam_["verdict"] == "INCONCLUSIVE", True, fam_["verdict"])
            arms_, its_ = fam_items(r1_ranks, n1_ranks)
            its_[-1] = {"tag": its_[-1]["tag"], "pass": False, "error": "selftest"}
            fam_ = g23_family(arms_, its_)
            expect("c22a_no_R1_seam_without_its_statistic_makes_it_INCONCLUSIVE", fam_["verdict"] == "INCONCLUSIVE"
                   and fam_["families"]["noR1"]["missing_statistic"] == [its_[-1]["tag"]], True, fam_["families"]["noR1"]["missing_statistic"])
            arms_, its_ = fam_items(r1_ranks, n1_ranks)
            its_[0] = {"tag": its_[0]["tag"], "pass": False, "error": "selftest"}
            fam_ = g23_family(arms_, its_)
            expect("c22a_R1_seam_without_its_statistic_makes_it_INCOMPLETE", fam_["verdict"] == "INCOMPLETE" and not fam_["pass"], True, fam_["verdict"])
            arms_, its_ = fam_items(r1_ranks, n1_ranks)
            raises("c22a_seam_listed_twice_refused", lambda: g23_family(arms_ + arms_[:1], its_ + its_[:1]))

            # ===== (a) seam statistic end to end on synthetic TRRs (small template) =====
            d0 = (pd / "traj.trr").read_bytes()
            Nt = struct.unpack_from(">i", d0, 64)[0]
            nsm = 400
            need(struct.unpack_from(">3i", d0, 52) == (12 * Nt, 12 * Nt, 12 * Nt), "selftest: unexpected TRR header layout")
            hdr_ = bytearray(d0[:120])
            struct.pack_into(">4i", hdr_, 52, 12 * nsm, 12 * nsm, 12 * nsm, nsm)
            tpl_ = tmp / "c22_tpl.trr"
            tpl_.write_bytes(bytes(hdr_) + d0[120:120 + 12 * nsm] + d0[120 + 12 * Nt:120 + 12 * Nt + 12 * nsm]
                             + d0[120 + 24 * Nt:120 + 24 * Nt + 12 * nsm])
            x0_ = frame_at(o, tpl_, 0, ("x",)).x.astype(np.float64)
            rng2 = np.random.default_rng(20261222)

            def seam(tag_, N_=7, r1=True, scale5000=1.0, k_nulls=20, same_restart=False, drop5000=False):
                dd = tmp / f"c22_{tag_}"
                dd.mkdir()
                steps_ = [N_ + 1, N_ + 100, N_ + 1000, N_ + 5000]
                trrs_, ens_ = [], []
                for k in range(k_nulls + 2):
                    rk = k >= k_nulls
                    x1 = x0_.copy()
                    for at_ in ([100, 101] if k == k_nulls else [100] if k == k_nulls + 1 else [k]):
                        x1[at_, 0] += 1e-3
                    xs = [x1] + [x0_ + rng2.normal(size=x0_.shape) * s_ * (scale5000 if (rk and h_ == 5000) else 1.0)
                                 for s_, h_ in ((1e-3, 100), (1e-2, 1000), (3e-2, 5000))]
                    st_ = steps_[:3] if (drop5000 and k == 0) else steps_
                    (dd / f"run{k}.trr").write_bytes(trr_bytes(tpl_, st_, xs=xs[:len(st_)]))
                    (dd / f"e{k}.json").write_text(json.dumps({"energies": {"Potential": -1.0e3, "Vir-XX": 10.0, "Pres-XX": 1.0}}))
                    trrs_.append(str(dd / f"run{k}.trr"))
                    ens_.append(str(dd / f"e{k}.json"))
                pairs_ = []
                for lb in G2_LABELS[r1]:
                    (dd / f"{lb}.a").write_bytes(b"s-" + lb.encode())
                    (dd / f"{lb}.b").write_bytes(b"s-" + lb.encode())
                    pairs_.append({"what": lb, "a": str(dd / f"{lb}.a"), "b": str(dd / f"{lb}.b")})
                (dd / "leg1.trr").write_bytes(trr_bytes(tpl_, [0]))
                (dd / "leg2.trr").write_bytes(trr_bytes(tpl_, [10, 20, 30, 40, 50, 60]))
                legs_ = {"trr": [str(dd / "leg1.trr"), str(dd / "leg2.trr")]}
                ra_ = trrs_[k_nulls + (0 if same_restart else 1)]
                return {"id": f"C22_{tag_}", "mode": "rf", "N": N_, "r1": r1, "state_pairs": pairs_,
                        "null": {"trrs": trrs_[:k_nulls], "energies": ens_[:k_nulls]},
                        "restarts": {"append": {"trr": trrs_[k_nulls], "energies": ens_[k_nulls], "outputs": legs_},
                                     "noappend": {"trr": ra_, "energies": ens_[k_nulls + 1], "outputs": legs_}},
                        "dt": 0.02, "strides": {"trr": 10}, "final_step": 60}
            arm_ok = seam("ok")
            s_ok = score_g2_arm(o, arm_ok, ctx)
            v2_ = s_ok["G-2.3_v2"]
            Xh = [frame_at(o, Path(p_), 7 + 5000, ("x", "box")) for p_ in arm_ok["null"]["trrs"] + [arm_ok["restarts"][w]["trr"] for w in ("append", "noappend")]]
            Dh = np.array([[rmsd_min_image(Xh[i].x.astype(np.float64), Xh[j].x.astype(np.float64), Xh[0].box.astype(np.float64)) for j in range(22)] for i in range(22)])
            mdh = Dh.sum(1) / 21
            Rind = sum(1 + int(np.sum(mdh > mdh[w])) for w in (20, 21))
            cen_ = v2_["first_step_census"]
            expect("c22a_seam_statistic_matches_an_independent_recomputation", s_ok["pass"] and v2_["R"] == Rind
                   and v2_["p"] == cum[Rind] / 231 and v2_["gated"] and v2_["per_horizon"]["5000"]["gated"]
                   and not v2_["per_horizon"]["100"]["gated"], True, {"R": v2_["R"], "p": v2_["p"], "independent_R": Rind})
            expect("c22a_first_step_bitwise_census_counts_exact", cen_["x"]["null_null"] == {"pairs": 190, "min": 2, "median": 2.0, "max": 2}
                   and cen_["x"]["restart_null"]["append"]["per_null"] == [3] * 20 and cen_["x"]["restart_null"]["noappend"]["per_null"] == [2] * 20
                   and cen_["x"]["append_noappend"] == 1 and cen_["v"]["null_null"]["max"] == 0 and cen_["f"]["append_noappend"] == 0, True,
                   {"x": {k: cen_["x"][k] for k in ("null_null", "append_noappend")}})
            s_div = score_g2_arm(o, seam("div", scale5000=30.0), ctx)
            expect("c22a_divergent_restarts_rank_1_and_2_p_1_over_231", s_div["G-2.3_v2"]["R"] == 3 and s_div["G-2.3_v2"]["p"] == 1 / 231
                   and s_div["pass"], True, {"R": s_div["G-2.3_v2"]["R"], "arm_pass": s_div["pass"]})
            g2v = score_g2_arm(o, g2_arm("c22v1div", restart_scale=30.0), ctx)
            expect("c22a_v1_horizon_test_is_reported_not_gated", g2v["pass"] and not g2v["append"]["G-2.3"]["pass"]
                   and g2v["append"]["G-2.3"]["gated"] is False and g2v["append"]["G-2.3"]["label"] == G23_V1_LABEL
                   and g2v["G-2.3_v2"]["R"] == 3, True, {"v1_p": g2v["append"]["G-2.3"]["p"], "v2_R": g2v["G-2.3_v2"]["R"]})
            raises("c22a_21_nulls_refused_22_runs_exactly", lambda: score_g2_arm(o, seam("n21", k_nulls=21), ctx))
            raises("c22a_append_and_noappend_the_same_file_refused", lambda: score_g2_arm(o, seam("same", same_restart=True), ctx))
            raises("c22a_null_without_the_N_plus_5000_frame_refused", lambda: score_g2_arm(o, seam("no5k", drop5000=True), ctx))
            # CLI: the family is a gate item; a partial census still fails closed
            arm_n = seam("cli_n", N_=50, r1=False, scale5000=30.0)
            rc_, rcp = cli("g2", {"g2": [arm_ok, arm_n]})
            fi_ = [i for i in rcp["items"] if i.get("kind") == "family"]
            want_v = "PASS" if v2_["p"] >= G23_V2_ALPHA else "FAIL"
            expect("cli_g2_v2_family_is_a_gate_item_and_partial_census_fails_closed", rc_ == 1 and len(fi_) == 1
                   and fi_[0]["verdict"] == want_v == rcp["body"]["G-2.3"]["verdict"] and rcp["summary"]["n"] == 3
                   and not rcp["summary"]["complete"] and not rcp["summary"]["gate_pass"]
                   and rcp["body"]["G-2.3"]["p_power"] == 1 / 231, True,
                   {"rc": rc_, "verdict": fi_[0]["verdict"] if fi_ else None, "p_family": rcp["body"]["G-2.3"]["p_family"]})
            rc_, rcp = cli("g2", {"g2": [seam("cli_div", scale5000=30.0), arm_n]})
            expect("cli_g2_divergent_R1_seam_fails_the_family", rc_ == 1 and rcp["body"]["G-2.3"]["verdict"] == "FAIL", True,
                   {"rc": rc_, "verdict": rcp["body"]["G-2.3"]["verdict"], "p_family": rcp["body"]["G-2.3"]["p_family"]})

        c22_selftests()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return bool(st["ok"]), rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--oracle", help="oracle path (default: alongside this file)")
    ap.add_argument("--oracle-sha", default=ORACLE_SHA_SEALED)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for g in ("g0", "g1", "g2", "g3", "g4"):
        p = sub.add_parser(g)
        p.add_argument("--manifest", required=True)
        p.add_argument("--out", required=True, help="receipt directory (receipt JSON + SHA256SUMS)")
        p.add_argument("--cache", help="oracle-evaluation cache (default: a temporary directory, removed)")
    st = sub.add_parser("selftest")
    st.add_argument("--g0", help="sealed stock g0 probe root")
    st.add_argument("--no-dd", dest="no_dd", help="no-dd stock reference root")
    st.add_argument("--fixtures", help="fixtures root")
    st.add_argument("--n11", help="N11 stretched-gemini stock probe root (rf/xvf, pme/xvf); optional")
    st.add_argument("--out", help="selftest receipt JSON")
    st.add_argument("--sc13-ref", dest="sc13_ref", help="archived SC13 reference_1us dir (timeseries_Water.csv, prod_energy.xvg): "
                    "reproduces the section 8.8 receipt and the section 8.9 stock pins (optional)")
    st.add_argument("--scope2-root", dest="scope2_root", help="extracted scope2_s89_g23 root (runs/starts/...): re-verifies the "
                    "held SC13 v1 FAIL, its refusal by the v2 entry point and the Q1_BINARY_PM v1 -> v2 nesting (optional)")
    st.add_argument("--pforce-ref", dest="pforce_ref", help="archived SC13 observer-0 dir (mdrun.out, frozen-step0.npz): the "
                    "section 8.10(b) C-c real-data controls (optional)")
    st.add_argument("--pforce-lib", dest="pforce_lib", action="append", default=[],
                    help="print_large_forces library to fingerprint with objdump (repeatable; optional)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "selftest":
            t0 = time.time()
            ok, rep = selftest(a)
            doc = {"scorer": VERSION, "scorer_sha256": sha256(__file__), "pass": ok, "n": len(rep),
                   "n_ok": sum(1 for r in rep if r["ok"]), "seconds": round(time.time() - t0, 1), "tests": rep}
            if a.out:
                Path(a.out).write_text(json.dumps(doc, indent=1, default=jdefault))
            print(json.dumps({k: doc[k] for k in ("scorer", "pass", "n", "n_ok", "seconds")}))
            for r in rep:
                if not r["ok"]:
                    print("SELFTEST-FAIL", json.dumps(r, default=jdefault)[:700])
            return 0 if ok else 1
        return run_gate(a.cmd, a)
    except ScoreError as ex:
        print(f"SCORER-ERROR: {ex}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
