#!/usr/bin/env python3
"""Runs CG-V79 on the systems of catalog.py and judges what it wrote with FP64 physics that shares no code with it.

    python3 -B suite.py prepare KIT SYSTEMS [NAME ...] [--switches SEED]     one folder: run inputs, PLUMED's scripts and run.sh. SYSTEMS: what systems.py wrote
                                                                SEED: each system gets random switches, so that small systems go the ways of large ones, too (see the function switches)
    O=OUT bash KIT/run.sh PROGRAM [NAME ...]                    on the machine with the card, no Python needed. PROGRAM: a gmx with V79, or tests/v79/orion_v79_md
    python3 -B suite.py judge OUT KIT [NAME ...] [--part K/N] [-v] [--like OTHER] [--dihedrals soft|cut]
                                                                OTHER: results of another card, judged before. The same files have the same verdict
                                                                soft, cut: how the universal loop has to limit dihedrals with an end on their axis, soft as V79.1 or cut as V79.0
                                                                Inputs of options.py: refused with a reason, or right at every step
    python3 -B suite.py receipt OUT CARD FOLDER                 FOLDER/judge/CARD.lyra.json and FOLDER/refusals/CARD.lyra.json for the release gate: every value with its limit (CARD.a, CARD.b for the parts of a card)

The runs of a system:
  energies  every step with forces, energies and virial in the files
  steps     every step with forces, but no energies: the kernels of production, judged step by step, with lists of every age that they reach in production
  repeat    the same again: the same bits
  restart   steps with a stop in between: the same bits, or at least right at every step, also in PLUMED's files
  silent    the first part without any frames, in graphs as in production, then on from its checkpoint with every step in the files: the same state as in steps where it goes on, to the last bit.
            So what is true of steps is true of a run that writes nothing. With a mesh, pulling, PLUMED or a tilted box the last bits may differ; there the state is held against FP64 instead
  takeover  50 steps with V78's loop (GMX5X_LOOP=classic), then on from its checkpoint with the universal loop, every step in the files. With GMX5X_LOOP=auto a restart changes the loop by itself
            once a box has become too small for V78. Only the inputs in TAKEOVER, which V78 has run in its own tests
  quiet     frames far apart, held against FP64 dynamics between the frames with single-precision twins as the measure
  single    the same once more, with GMX5X_NATIVE=direct: the same bits, or, after a force over 8,192 kJ/(mol nm), as close to FP64 as quiet has to be. V78's loop launches every kernel by itself then instead of in a
            graph, and so does orion_v79_md with -nograph. V79's loop in mdrun doesn't read the word: there this is a second run of quiet. What compares its graph with single launches is silent against steps
  room      like steps, but in step 13 a list is said to be full: the engine goes back, makes more room and repeats what it has to; the same bits, or at least right at every step,
            also in PLUMED's files (only orion_v79_md can do that)
  aged      only systems too large for steps: one frame at the start and one after nine steps, whose forces come from lists that are eight steps old
  later     5,000 steps as in production with a few frames on the way. Each of them is judged by itself: forces, energies, pressure, sites, constraints. So the state that a program has after thousands of
            steps with the same plans is looked at, too. Not with PLUMED, whose bias no single frame tells (there it is signal), and not where the box is meant to run away
  files     23 steps in which every kind of output has an interval of its own (OWN), as in production. Compared with energies: the right frames in .trr and .xtc, from the right steps, with the right times and beads;
            the sums in the energy file, from which gmx energy takes its averages; the energies and averages in the log; the last structure. Only with mdrun
  cut       5,000 steps with output as in production; mdrun is killed (SIGKILL) shortly after it has written a checkpoint on the way, as if the machine had lost its power, and goes on from there with -append.
            In the end its files have to be those of a run that went through, byte for byte: every frame, record, sum and average once. Only the systems in CUT, only with mdrun. The inputs in TAKEOVER do
            the same with V78's loop, whose bits may part after a stop: there the files have to hold the same frames, records and sums, and the conserved energy must not jump. With V79's loop the same command
            is then given once more, as in a chain of jobs: the run is over, so no file may change. Three lawful differences: see counted_anew, other_plans and both_stopped
  mesh, direct, patches    like energies, with a switch that makes the program go a way it wouldn't choose itself: the other form of the Ewald sum, constraints of a small molecule in patches.
            It may refuse a way that it can't go, but only before any output, with a message, and with an exit code that is no signal; that counts as "not possible", neither as PASS nor as FAIL
  signal    mdrun gets SIGTERM after a third of a second, some thousand steps, and has to leave a checkpoint and return 1; from there on every step is judged. PLUMED starts from its own files.
            With LAUNCHER=.../gmx5x_hpc_run.sh it is started by that script, which has to return 99 and, called once more, to go on by itself; files of the pulling then have to hold every line once
A run may stop because its system comes apart: right if every step until then is, and if FP64 comes apart there, too (came_apart).
A step that writes x, v or f normally gets new lists. Where every step is written, GMX5X_OUTPUT_KEEPS_LISTS=1 leaves the lists as old as they are.
And inputs that have to be refused (refused.py): with an exit code, a reason, and no frame written.
Environment: GMX a gmx of the 2026 line (its dump reads the .xtc files), BEAD_PLUMED libplumed.so for the systems with a bias, BEAD_BUILD folder of the judge's library, BEAD_THREADS its threads, RUNS="energies steps" only these runs."""
import contextlib
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from beadjudge import bonded, fake, files, follow, judge, plumed as pl, tpr  # noqa: E402
from beadjudge.bonded import PhysicsError, near, rows  # noqa: E402
from beadjudge.judge import Check, Result, yes  # noqa: E402

MEDIUM, LARGE, HUGE = 5000, 20000, 200000                          # beads: from there on fewer steps with energies; fewer steps of any kind; only energies and aged (a million beads: 40 MB a frame)
MODES = {"energies": "energies", "steps": "steps", "repeat": "steps", "restart": "steps", "silent": "steps", "takeover": "second", "room": "steps", "quiet": "quiet", "single": "quiet", "aged": "aged",
         "later": "later", "files": "files", "cut": "cut", "signal": "after"}                       # run -> the input it is judged with
# the run called files: every kind of output at an interval of its own, and a last step that belongs to none of them
CUT = ("chains", "pr_semi", "groups", "skew", "umbrella", "tug", "every_bath", "sites_mesh", "frozen", "ber_aniso", "far_ahead", "melt")         # killed on the way. Not with a bias: PLUMED reads its files as they were in that moment
OWN = {"nstxout": 10, "nstvout": 15, "nstfout": 8, "nstxout-compressed": 7, "nstlog": 9, "nstenergy": 12, "nstcalcenergy": 4, "nsteps": 23}
REFUSED_BY_V79 = ("torsion10", "berendsen_t")                        # systems of the comparison with GROMACS that V79 doesn't take; refused.py asks for the reason
# no long runs. squeeze and stretch change by 1 to 2 % in every coupling step. The others don't last 5,000 steps with GROMACS itself, either (its CPU code on all these systems, 2026-12-25): small_mesh, 233 beads
# of a fluid whose shape drifts, gets narrower than two cutoffs; tension_pr evaporates (455 nm^3 become 1.8 million); the pulling moves a distance beyond 0.49 of the box or its reference below zero
RUNS_AWAY = ("squeeze", "squeeze_energy", "squeeze_tens", "leap_card", "stretch", "small_mesh", "tension_pr", "pull_all", "pull_origin", "pull_plate", "pull_relative", "straight")
SIGNAL = ("chains", "sites_mesh", "pr_semi", "pr_aniso", "groups", "octahedron", "types512", "umbrella", "bias_metad", "bias_walkers", "bias_opes")
ACROSS = ("chains", "sites_mesh", "pr_semi", "groups", "octahedron", "squeeze", "stretch", "bias_metad", "bias_squeeze", "squeeze_energy", "squeeze_tens", "leap_card")       # 130 steps: the engine works in stretches of 100, with new plans in between
BORDER = ("every_bath", "every_step")                                 # 330 steps, stopped after 300: coupling in every step, over the end of a set of 256 random numbers
TAKEOVER = ("small_1375_65", "small_457_75", "small_c10s", "mem18_dope", "mem23_sc")         # from the tests of V78, unchanged
OFF = 1000000
# ways that a small system doesn't go by itself: switches, and how the program's GMX5X_PATH line shows it
WAYS = {"mesh": ("GMX5X_EWALD=mesh", "ewald=mesh"), "direct": ("GMX5X_EWALD=direct", "ewald=direct"), "patches": ("GMX5X_CONSTRAINT_PATCH=8", "patch"),
        "bricks": ("GMX5X_EWALD=mesh GMX5X_CHARGES=bricks", "chargebricks=(?!none)")}
GROUP = 32                                                          # beads in a group of the lists. That many charges or fewer have no other group to look for: then the way "bricks" is closed, and the run is judged as any other
CARDS = ("EMU_ARCH=70 EMU_SM=80", "EMU_ARCH=80 EMU_SM=108", "EMU_ARCH=86 EMU_SM=56", "EMU_ARCH=89 EMU_SM=76", "EMU_ARCH=89 EMU_SM=48", "EMU_ARCH=90 EMU_SM=132")       # V100, A100, A4500, RTX 4080, SFF Ada, H100
FORCED = re.compile(r"\bGMX5X_(?:EWALD|EWALD_RC|CHARGES|PAIRS|CONSTRAINT_PATCH|WAVES)=")                  # in the file env of a system: it asks for a way that may be closed for this system, as WAYS do
PATCHED = ("chains", "cables", "long_cable", "network", "sites_mesh", "triangles", "octahedron", "pr_semi", "frozen")

RUN = r'''#!/bin/bash
# O=OUT [J=4] [PACK=1] bash run.sh PROGRAM [NAME ...]    PROGRAM: a gmx with V79 (mdrun is called) or orion_v79_md. One folder for each run, one line for each run in OUT/runs.txt.
# J: so many systems at a time on the card. RUNS="energies steps": only these, and no signal
# IMAGE=SHA256 of the container (or IMAGE_SHA256), for the receipts. LAUNCHER=.../gmx5x_hpc_run.sh: the runs that get a SIGTERM are started by it
K=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); P=$(realpath "$1"); shift; mkdir -p "${O:?}"; O=$(realpath "$O"); IMAGE=${IMAGE:-$IMAGE_SHA256}; export GMX_MAXBACKUP=-1
for w in EWALD EWALD_RC CHARGES PAIRS TABLE CONSTRAINT_PATCH SEARCH TERMS TWICE WAVES SITES PLAN_LIFE MESH_JOINT MESH_SMALL MESH_ADDS MESH_VIRIAL FIELD_JOINT NUMBERS RESTRAINTS PLUMED_CARD PLUMED_BACK PLUMED_MODEL PLUMED_SEND PULL BUNDLES ROWS STEP_NUMBER OUTPUT_KEEPS_LISTS; do
  w=GMX5X_$w; [ -z "${!w+x}" ] || echo "run.sh: $w=${!w} from outside doesn't count; the switches of a system stand in cases/NAME/env" >&2; unset "$w"
done
if [ -z "$PART" ]; then
  L=$(ldd "$P" 2> /dev/null | awk '/libgromacs/ {print $3}')
  { echo "program $(sha256sum < "$P" | cut -d' ' -f1)"; [ -n "$L" ] && echo "libgromacs $(sha256sum < "$L" | cut -d' ' -f1)"; [ -n "$IMAGE" ] && echo "image $IMAGE"
    echo "card $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2> /dev/null | head -n 1)"; } > "$O/program.txt"; export PART=1
fi
if [ "${J:-1}" -gt 1 ]; then
  all=$#; [ $# -gt 0 ] || set -- $(ls "$K/cases"); j=$J; export J=1 O
  for k in $(seq "$j"); do i=0; part=(); for c in "$@"; do i=$((i + 1)); [ $((i % j + 1)) = "$k" ] && part+=("$c"); done; [ ${#part[@]} -gt 0 ] && bash "$K/run.sh" "$P" "${part[@]}" & done; wait
  [ "$all" -gt 0 ] || REFUSED=only bash "$K/run.sh" "$P"; exit
fi
unset GMX5X_NATIVE GMX5X_LOOP                                       # these runs set them themselves; LOOP=... for GMX5X_LOOP
export GMX5X_REQUIRE_NATIVE=1                                       # from V79.2 on LAUNCHER hands what V79 refuses to GROMACS's own code; here it has to stop
case "$(basename "$P")" in
  gmx*) G=1; X=("$P" mdrun -ntmpi 1 -ntomp "${T:-1}" -pin off -bonded cpu -update cpu -pme cpu -notunepme); "$P" --version 2> /dev/null | grep -q "^GPU support: *disabled" || X+=(-nb gpu)
    export CUDA_DISABLE_PTX_JIT=1 GMX5X_NATIVE=graph GMX5X_LOOP=${LOOP:-auto} GMX5X_FULL=1 GMX_DD_SINGLE_RANK=0 OMP_NUM_THREADS=${T:-1};;
  *) G=0; X=("$P");; esac
go() { # folder, text, options...
  local d=$1 w=$2 t=$SECONDS e; shift 2; mkdir -p "$d"; (cd "$d" && timeout "${LIMIT:-300}" "${X[@]}" "$@" -deffnm run >> out.txt 2>&1); e=$?
  echo "$w exit $e $((SECONDS - t)) s" | tee -a "$O/runs.txt"; return $e; }
keep() { # folder: a copy of what PLUMED has written until the stop
  local f; mkdir "$1/at_stop"; for f in "$1"/*; do case "$f" in *.trr|*.edr|*.log|*.cpt|*.gro|*.xtc|*.meta|*/out.txt|*/again|*/at_stop) ;; *) cp -r "$f" "$1/at_stop/";; esac; done; }
same() { # case, run, trajectory, run to compare with: the same bits up to its end? Then the file isn't needed. The last frame before a stop has old lists, the run without a stop new ones there
  local a=$O/$1/$4/run.trr b=$O/$1/$2/run.trr; [ -s "$3" ] && [ -s "$a" ] || return 0
  if tail -c "$(stat -c %s "$3")" "$a" | cmp -s - "$3" && { [ $2 != restart ] || cmp -s -n $(($(stat -c %s "$b") / (half + 1) * half)) "$b" "$a"; }; then
    echo "$1 $2 same bits" | tee -a "$O/runs.txt"; rm "$3"; case $2 in restart) rm "$b";; silent) ;; *) rm -f "${3%trr}gro" "${3%trr}cpt";; esac
  else echo "$1 $2 other bits" | tee -a "$O/runs.txt"; fi; }
for c in $(if [ $# -gt 0 ]; then echo "$@"; elif [ -z "$REFUSED" ]; then ls "$K/cases"; fi); do
  C=$K/cases/$c; read -r half < "$C/half"; V=$(cat "$C/env" 2> /dev/null); for w in $V; do export "${w?}"; done; [ -e "$C/index.ndx" ] && mkdir -p "$O/$c" && cp "$C/index.ndx" "$C/model.ptc" "$O/$c/"
  for m in ${RUNS:-energies steps repeat restart silent room quiet single aged files later}; do
    s=$m; case $m in cut) continue;; repeat|restart) s=steps;; silent|files) [ $G = 1 ] || continue;; room) s=steps; [ $G = 0 ] || continue;; single) s=quiet;; esac; [ -e "$C/$s.tpr" ] || continue
    unset GMX5X_OUTPUT_KEEPS_LISTS; case $s in quiet|files|later) ;; *) export GMX5X_OUTPUT_KEEPS_LISTS=1;; esac
    d=$O/$c/$m; rm -rf "$d"; mkdir -p "$d"; B=(); [ -e "$C/plumed.dat" ] && { cp -r "$C/plumed_start/." "$d/"; B=(-plumed "$C/plumed.dat"); }
    [ -d "$C/files" ] && { cp "$C/files"/* "$d/"; [ $G = 1 ] && for f in "$C/files"/*.xvg; do [ -e "$f" ] && B+=(-tableb "${f##*/}"); done; }
    [ $G = 1 ] && [ "$half" -le 0 ] && B+=(-noconfout)                # GROMACS then writes no checkpoint at the end, either: only for systems that are not restarted
    if [ $m = restart ] || [ $m = silent ]; then
      if [ $G = 1 ]; then go "$d" "$c $m-1" -s "$C/$s.tpr" -nsteps "$half" "${B[@]}" && { [ $m = restart ] || keep "$d"; go "$d" "$c $m-2" -s "$C/steps.tpr" -cpi run.cpt -noappend "${B[@]}"; }
      else go "$d" "$c $m" -s "$C/$s.tpr" -restart "$half" "${B[@]}"; fi
    elif [ $m = single ]; then
      if [ $G = 1 ]; then export GMX5X_NATIVE=direct; else B+=(-nograph); fi
      go "$d" "$c $m" -s "$C/$s.tpr" "${B[@]}"; [ $G = 1 ] && export GMX5X_NATIVE=graph
    elif [ $m = room ]; then go "$d" "$c $m" -s "$C/$s.tpr" -fail 13 8 "${B[@]}"
    else go "$d" "$c $m" -s "$C/$s.tpr" "${B[@]}"; fi
    case $m in repeat|room) same "$c" $m "$d/run.trr" steps;; single) same "$c" $m "$d/run.trr" quiet;; restart|silent) for f in "$d"/run.part*.trr; do [ -e "$f" ] && same "$c" $m "$f" steps; done;; esac
  done
  export GMX5X_OUTPUT_KEEPS_LISTS=1
  while read -r m k; do
    [ -n "$k" ] || continue; case " ${RUNS:-$m} " in *" $m "*) ;; *) continue;; esac; d=$O/$c/$m; rm -rf "$d"; mkdir -p "$d"; B=(); [ -e "$C/plumed.dat" ] && { cp -r "$C/plumed_start/." "$d/"; B=(-plumed "$C/plumed.dat"); }
    for w in $k; do export "${w?}"; done; go "$d" "$c $m" -s "$C/energies.tpr" "${B[@]}"; for w in $k; do unset "${w%%=*}"; done
  done < "$C/ways"
  if [ $G = 1 ] && [ -e "$C/first.tpr" ]; then case " ${RUNS:-takeover} " in *" takeover "*)
    d=$O/$c/takeover; rm -rf "$d"; mkdir -p "$d"; export GMX5X_LOOP=${FIRST:-classic}                              # FIRST=universal: a rehearsal with a program that lacks V78's loop
    go "$d" "$c takeover-1" -s "$C/first.tpr" -nsteps 50 && { GMX5X_LOOP=$(cat "$C/takeover"); go "$d" "$c takeover-2" -s "$C/second.tpr" -cpi run.cpt -noappend; }
    export GMX5X_LOOP=${LOOP:-auto};; esac; fi
  if [ $G = 1 ] && [ -e "$C/cut.tpr" ]; then case " ${RUNS:-cut} " in *" cut "*)
    d=$O/$c/cut; rm -rf "$d"; w=${AFTER:-0.15}; unset GMX5X_OUTPUT_KEEPS_LISTS; [ -e "$C/takeover" ] && export GMX5X_LOOP=${FIRST:-classic}; go "$d/through" "$c cut-0" -s "$C/cut.tpr" -cpt -1
    B=(); [ -e "$d/through/run_pullx.xvg" ] && B=(-px run_pullx.xvg -pf run_pullf.xvg)     # with -deffnm alone GROMACS doesn't find them again and refuses to append
    for i in 1 2 3 4; do                                              # SIGKILL shortly after its first checkpoint (AFTER); if it was over before that, once more and sooner
      rm -f "$d"/run.* "$d"/run_* "$d/out.txt"; (cd "$d" && exec "${X[@]}" -s "$C/cut.tpr" -deffnm run -cpt 0 "${B[@]}" >> out.txt 2>&1) & p=$!
      for k in $(seq 9000); do [ -e "$d/run.cpt" ] && break; kill -0 $p 2> /dev/null || break; sleep 0.02; done; sleep "$w"; kill -9 $p 2> /dev/null; wait $p 2> /dev/null; e=$?
      [ $e = 137 ] && break; w=$(awk "BEGIN {print $w / 3}")
    done; echo "$c cut-1 exit $e want 137" | tee -a "$O/runs.txt"
    go "$d" "$c cut-2" -s "$C/cut.tpr" -cpi run.cpt -append -cpt 0 "${B[@]}"; e=same
    for k in trr xtc edr gro; do [ ! -e "$d/through/run.$k" ] || cmp -s "$d/through/run.$k" "$d/run.$k" || { e=other; echo "$k" >> "$d/other.txt"; }; done
    for k in pullx pullf; do [ ! -e "$d/through/run_$k.xvg" ] || cmp -s <(grep -v '^[#@]' "$d/through/run_$k.xvg") <(grep -v '^[#@]' "$d/run_$k.xvg") || { e=other; echo "$k" >> "$d/other.txt"; }; done
    if [ ! -e "$C/takeover" ] && [ -e "$d/run.gro" ]; then             # and the same command once more, as in a chain of jobs: the run is over, so no file may change. Not with V78's loop, which stays as it is
      sums() { (cd "$d" && sha256sum run.{trr,xtc,edr,gro,cpt} run_pull?.xvg 2> /dev/null); }; b=$(sums); cp "$d/run.log" "$d/first.log"
      go "$d" "$c cut-3" -s "$C/cut.tpr" -cpi run.cpt -append -cpt 0 "${B[@]}"; diff <(echo "$b") <(sums) | awk '/^</ {print $3}' > "$d/ended.txt"; mv "$d/run.log" "$d/ended.log"; mv "$d/first.log" "$d/run.log"; fi
    echo "$c cut $e bits" | tee -a "$O/runs.txt"; [ $e = same ] && rm -f "$d"/{.,through}/run.{trr,xtc}; export GMX5X_LOOP=${LOOP:-auto} GMX5X_OUTPUT_KEEPS_LISTS=1;; esac; fi
  if [ $G = 1 ] && [ -e "$C/long.tpr" ] && [ -z "$RUNS" ]; then
    d=$O/$c/signal; rm -rf "$d"; mkdir -p "$d"; B=(); [ -e "$C/plumed.dat" ] && { cp -r "$C/plumed_start/." "$d/"; B=(-plumed "$C/plumed.dat"); }
    Y=("${X[@]}"); want=1; [ -n "$LAUNCHER" ] && { Y=(bash "$LAUNCHER" mdrun --cpt-file run.cpt); want=99; }
    stop() { # folder, run: a SIGTERM shortly after the engine has begun (S); timeout hands it on and ends the run if it isn't over 120 s later (PATIENCE)
      local n p; n=$(cat "$1/run.log" 2> /dev/null | grep -c "GMX5X_PATH "); (cd "$1" && exec timeout --foreground -k "${PATIENCE:-120}" "${LIMIT:-300}" "${Y[@]}" -s "$C/long.tpr" -deffnm run "${B[@]}" >> out.txt 2>&1) & p=$!
      for i in $(seq 300); do [ "$(cat "$1/run.log" 2> /dev/null | grep -c "GMX5X_PATH ")" -gt "$n" ] && break; sleep 0.1; done; sleep "${S:-0.3}"; kill -TERM $p; wait $p; echo "$c $2 exit $? want $want" | tee -a "$O/runs.txt"; }
    stop "$d" signal-1; [ -n "$LAUNCHER" ] && { cp -r "$d" "$O/$c/again"; stop "$O/$c/again" signal-again; mv "$O/$c/again" "$d/again"; }       # beside the first one, because PLUMED looks for files one folder up
    rm -f "$d/run.trr" "$d/again/run.trr"                              # not earlier: the launcher goes on with -append, and GROMACS refuses that if a file of the first part is missing
    keep "$d"
    go "$d" "$c signal-2" -s "$C/after.tpr" -cpi run.cpt -noappend -nsteps 24 "${B[@]}"
  fi
  for w in $V; do unset "${w%%=*}"; done                                # switches of this system alone
  [ -n "$PACK" ] && tar -C "$O" -czf "$O/$c.tar.gz" "$c" && rm -r "${O:?}/$c"
done
if [ $# -eq 0 ]; then
  for t in "$K"/refused/*.tpr; do
    [ -e "$t" ] || continue; c=$(basename "$t" .tpr); d=$O/refused/$c; rm -rf "$d"; mkdir -p "$d"
    (cd "$d" && timeout 60 "${X[@]}" -s "$t" -deffnm run > out.txt 2>&1); echo "refused $c exit $? files $(ls "$d" | tr '\n' ' ')" | tee -a "$O/runs.txt"
  done
fi
echo done | tee -a "$O/runs.txt"
'''


def switches(name, t, seed):
    """Random switches for all runs of a system, one line: ways of the engine that a system of this size doesn't take by itself, and ways that only tests ask for. The same seed and name always give the same line.
    What the engine has made of it stands in its log, and the judge goes by that. EMU_ and CUDA_ON_CPU_ choose a card and the order of blocks and threads on the CPU emulator; on a card they do nothing."""
    g, line = np.random.default_rng([int(seed), *name.encode()]), []
    charges = sum(int(np.count_nonzero(t.moltypes[k.type].charge)) * k.n for k in t.blocks)
    height = 1 / np.linalg.norm(np.linalg.inv(np.asarray(t.box, float).reshape(3, 3) if np.size(t.box) == 9 else np.diag(t.box)), axis=0).max()

    def some(odds, *a):
        k, i = g.random(), g.integers(len(a))                      # both numbers in any case: then a new switch at the end changes nothing for the others
        if k < odds:
            line.append(a[i])
    radius, order = g.uniform(0.25, 0.42) * height, g.integers(1, 1000)
    ewald = charges > 0 and t.ir.coulombtype in (3, 4, 5)
    some(0.75 * ewald, "GMX5X_EWALD=mesh", "GMX5X_EWALD=mesh", "GMX5X_EWALD=direct" if charges < 1000 else "GMX5X_EWALD=mesh")
    some(0.25 * ewald, f"GMX5X_EWALD_RC={radius:.3f}")
    some(0.75 * (charges > 0), "GMX5X_CHARGES=bricks", "GMX5X_CHARGES=bricks", "GMX5X_CHARGES=all")
    some(0.2, "GMX5X_PAIRS=all" if t.natoms < 4000 else "GMX5X_PAIRS=bricks", "GMX5X_PAIRS=bricks")
    some(0.4, "GMX5X_SEARCH=10", "GMX5X_SEARCH=20", "GMX5X_SEARCH=30")
    some(0.3, "GMX5X_CONSTRAINT_PATCH=8", "GMX5X_CONSTRAINT_PATCH=16", "GMX5X_CONSTRAINT_PATCH=64", "GMX5X_CONSTRAINT_PATCH=512")
    some(0.4, "GMX5X_TERMS=ride", "GMX5X_TERMS=apart")
    for k in ("GMX5X_TABLE=wide", "GMX5X_MESH_JOINT=0", "GMX5X_MESH_SMALL=0", "GMX5X_MESH_ADDS=0", "GMX5X_FIELD_JOINT=0", "GMX5X_NUMBERS=now", "GMX5X_RESTRAINTS=apart", "GMX5X_PLUMED_CARD=0",
              "GMX5X_PLUMED_BACK=apart"):
        some(0.15, k)
    some(0.2, "GMX5X_TWICE=1")                                     # every stretch twice, compared bit by bit
    some(0.5, f"CUDA_ON_CPU_SCATTER={order}")
    some(0.8, *CARDS)
    some(0.2, "GMX5X_MESH_VIRIAL=0")
    some(0.15 * bool(t.ir.pull), "GMX5X_PULL=apart")               # from here on for V79.1's third state
    for k in ("GMX5X_BUNDLES=kinds", "GMX5X_ROWS=long", "GMX5X_PLUMED_SEND=apart", "GMX5X_STEP_NUMBER=now"):
        some(0.15, k)
    if not any(k.startswith("GMX5X_PLUMED_BACK") for k in line):
        some(0.15, "GMX5X_PLUMED_BACK=launch")
    return " ".join(line)


def prepare(kit, source, names, seed=None):
    kit, have = Path(kit), {p.parent.name: p for p in sorted(Path(source).glob("*/run.tpr"))} | {p.stem: p for p in sorted(Path(source).glob("*.tpr"))}
    for name in names or [k for k in have if k not in REFUSED_BY_V79]:
        run, c = have[name], kit / "cases" / name
        d = run.parent
        shutil.rmtree(c, ignore_errors=True)
        c.mkdir(parents=True)
        if run.name == "run.tpr" and (d / "expect").exists():                                # from options.py: one run as it is, and what has to happen
            shutil.copyfile(d / "expect", c / "expect")
            if (d / "expect").read_text().strip() == "loud":
                tpr.edit(run, c / "energies.tpr", {"nstxout": 1, "nstvout": 1, "nstfout": 1, "nstxout-compressed": 0, "nstlog": 0, "nsteps": 24, "nstenergy": 1, "nstcalcenergy": 1})
            else:
                shutil.copyfile(run, c / "energies.tpr")
            (c / "ways").write_text("")
            (c / "half").write_text("0\n")
            if (d / "files").exists():                                                        # what mdrun reads besides the run input
                shutil.copytree(d / "files", c / "files")
            print(name, flush=True)
            continue
        t, biased = tpr.read(run), run.name == "run.tpr" and (d / "plumed.dat").exists()
        env = [(d / "env").read_text().strip()] if run.name == "run.tpr" and (d / "env").exists() else []
        env += [switches(name, t, seed)] if seed is not None else []
        if any(env):
            (c / "env").write_text(" ".join(env) + "\n")
        size, ewald = t.natoms, t.ir.coulombtype in (3, 4, 5) and any((m.charge != 0).any() for m in t.moltypes)
        edge = min(np.diag(np.reshape(t.box, (3, 3))) if np.size(t.box) == 9 else t.box)
        charges = sum(b.n * np.count_nonzero(t.moltypes[b.type].charge) for b in t.blocks)
        ways = [m for m in WAYS if seed is None and run.name == "run.tpr" and (name in PATCHED if m == "patches" else ewald and size < HUGE) and (m != "bricks" or edge > 4 and charges > GROUP)]     # a plain .tpr goes the way that the program chooses
        (c / "ways").write_text("".join(f"{m} {WAYS[m][0]}\n" for m in ways))
        long = name in BORDER or name[:7] == "gather_"
        e, n, q = (2, 0, 9) if size > HUGE else (4, 24, 10) if size > LARGE else (4, 60, 10) if size > MEDIUM and not long else (24, 330 if long else 130 if name in ACROSS else 60, 20)
        rare = n == 60 and bool(re.search(r"\bGMX5X_SEARCH=(20|30)\b", " ".join(env)))         # new lists every 20 or 30 steps: stopped after 60 steps instead of 50, with 20 more to come
        n = 80 if rare else n
        every = {"nstxout": 1, "nstvout": 1, "nstfout": 1, "nstxout-compressed": 0, "nstlog": 0}
        tpr.edit(run, c / "energies.tpr", {**every, "nsteps": e, "nstenergy": 1, "nstcalcenergy": 1})
        if e > OWN["nsteps"] and not (biased and re.search(r"\bNOPBC\b", (d / "plumed.dat").read_text())):          # NOPBC: PLUMED sees in which image a bead is, and that depends on the steps with output
            tpr.edit(run, c / "files.tpr", OWN)
        if n:
            tpr.edit(run, c / "steps.tpr", {**every, "nsteps": n, "nstenergy": OFF, "nstcalcenergy": OFF})
        if n:
            tpr.edit(run, c / "silent.tpr", {**dict.fromkeys(every, 0), "nsteps": n, "nstenergy": OFF, "nstcalcenergy": OFF})
        if not biased:
            tpr.edit(run, c / f"{'quiet' if n else 'aged'}.tpr", {"nstxout": q, "nstvout": q, "nstfout": 0 if n else q, "nstxout-compressed": 0, "nstlog": 0, "nsteps": 2 * q if n else q,
                                                                 "nstenergy": OFF, "nstcalcenergy": OFF})
            if name not in RUNS_AWAY:
                k = 5000 if size > HUGE else 2500 if size > LARGE else 500
                tpr.edit(run, c / "later.tpr", {**dict.fromkeys(every, k), "nstxout-compressed": 0, "nstlog": 0, "nsteps": 5000, "nstenergy": k, "nstcalcenergy": k})
        else:
            for k in ("plumed.dat", "index.ndx", "model.ptc"):
                shutil.copyfile(d / k, c / k)
            shutil.copytree(d / "plumed_start", c / "plumed_start")
        if name in TAKEOVER:
            tpr.edit(run, c / "cut.tpr", {"nstxout": 0, "nstvout": 0, "nstfout": 0, "nstxout-compressed": 500, "nstlog": 900, "nstenergy": 600, "nstcalcenergy": 100, "nsteps": 5000})
            shutil.copyfile(run, c / "first.tpr")
            tpr.edit(run, c / "second.tpr", {**every, "nsteps": 74, "nstenergy": 1, "nstcalcenergy": 1})
            (c / "takeover").write_text("auto\n" if edge < 8.0 else "universal\n")      # auto: the box is below V78's floor on every card
        if name in CUT and not biased:                                                       # sums of energies and frames on both sides of any checkpoint
            # the last step has to write velocities: otherwise those of virtual sites in the last structure are from the last step that needed them, and a checkpoint needs them, too
            tpr.edit(run, c / "cut.tpr", {"nstxout": 1500, "nstvout": 1250, "nstfout": 1750, "nstxout-compressed": 350, "nstlog": 450, "nstenergy": 600, "nstcalcenergy": 100, "nsteps": 5000})
        if name in SIGNAL:
            # an output now and then: between two of them mdrun may take 100,000 steps before it looks for a signal. With Parrinello-Rahman the free shape of a fluid's box gathers speed and
            # blows up GROMACS itself after 30,000 steps (pr_semi, pr_aniso): ten times slower there
            slow = {"tau-p": 10 * t.ir.tau_p} if t.ir.epc == 2 and t.ir.epct in (1, 2) else {}
            tpr.edit(run, c / "long.tpr", {"nstxout": 500, "nstvout": 0, "nstfout": 0, "nstxout-compressed": 0, "nstlog": 0, "nsteps": 10 ** 8, "nstenergy": 0, "nstcalcenergy": 100, **slow})
            tpr.edit(run, c / "after.tpr", {**every, "nsteps": 10 ** 8, "nstenergy": 1, "nstcalcenergy": 1, **slow})
        (c / "half").write_text(f"{4 if name == 'bias_stop' else 300 if long else 60 if rare else 50 if n >= 60 else n // 2 - 7}\n")            # at 50 the lists are made anew anyway: then all bits can be the same
        print(name, flush=True)
    (kit / "run.sh").write_text(RUN)
    if not names and seed is None and os.environ.get("GMX") and (Path(source) / "chains/conf.gro").exists():      # the inputs to refuse are made from the systems of catalog.py
        import refused
        with tempfile.TemporaryDirectory(dir=os.environ.get("BEAD_TMP")) as tmp:
            lost = refused.write(source, kit / "refused", tmp)
        print("\n".join([f"{len(refused.REFUSED) - len(lost)} inputs that must be refused", *(f"  grompp didn't take {k}" for k in lost)]))


def frames_equal(a, b):
    """None if two trajectories hold the same bits at the steps that both have, else a text."""
    fa, count = {f["step"]: f for f in a}, 0
    for g in b:
        f = fa.get(g["step"])
        if f is None:
            continue
        count += 1
        for k in ("x", "v", "f", "box"):
            if f[k] is not None and g[k] is not None and not (f[k] == g[k]).all():
                d, more = np.asarray(f[k], float) - g[k], ""
                if k == "x":                                               # a bead that only sits in another image of the box isn't somewhere else
                    n = np.rint(d @ np.linalg.inv(rows(np.asarray(f["box"], float))))
                    d, more = d - n @ rows(np.asarray(f["box"], float)), f" and {int(n.any(axis=1).sum())} beads in another image of the box" if n.any() else ""
                return f"{k} differs first at step {g['step']}, by up to {abs(d).max():.2g}{more}"
    return None if count else "no common step"


def other_steps(a, b):
    """Two files whose common steps have the same bits: does one of them lack frames?"""
    a, b = ([f["step"] for f in files.read_trr(k)] for k in (a, b))
    return None if a == b else f"{len(a)} and {len(b)} frames, up to the steps {a[-1]} and {b[-1]}"


EXACT, BLOCKS = 8192.0, 8                                          # up to here the engine's sums of forces are exact; so many blocks may add their share of Coulomb to one charge (V79.2)


def partial_sums(s, f, beads, together=False):
    """How large can a sum get on the way to the whole force on a bead, in each component? The Lennard-Jones force counts as one number, because one thread adds it up, always in the same order. Other threads add the
    Coulomb pairs and the bonded terms, in any order: so all positive ones count, or all negative ones. What the frame's force holds beyond these (mesh, bias, exclusions) is one share more. The Lennard-Jones force is
    there first; only if the path line says `together` it can come at any time, so sums without it count as well (ATLAS, who wrote these kernels, 27 December 2026).
    Yields for every bead: Lennard-Jones force, largest partial sum, number of additions (three components, three components, one number)."""
    S, P, x, L = s.S, s.P, f["x"].astype(float), np.asarray(f["box"], float)
    L, S_ = L if L.ndim == 1 else rows(L), bonded.Shares
    whole = np.zeros((S["n"], 3))
    S_.up, S_.down, S_.n = np.zeros_like(whole), np.zeros_like(whole), np.zeros(S["n"], int)
    try:
        for key, (_, fun) in bonded.TERMS.items():
            if key in S:
                fun(S, x, L, whole)
        if "LJ14" in S or "LJC14_Q" in S:
            bonded.pairs14(S, x, L, P, whole)
        up, down, n = S_.up, S_.down, S_.n
    finally:
        S_.up = S_.down = S_.n = None
    for i in beads:
        d = near(x - x[i], L)
        r = np.sqrt((d * d).sum(axis=1))
        j = np.setdiff1d(np.flatnonzero(r < max(P["rc"], P["rq"])), [i, *S["ex_j"][S["ex_start"][i] : S["ex_start"][i + 1]]])
        lj, both = (fake.pair_force(S, p, j, np.full(len(j), i), x, L) for p in ({**P, "fel": 0.0}, P))
        coul, lj = (both - lj) * (r[j] < P["rq"])[:, None], (lj * (r[j] < P["rc"])[:, None]).sum(axis=0)
        rest = f["f"][i].astype(float) - lj - coul.sum(axis=0) - whole[i]
        more, less = np.maximum(coul, 0).sum(axis=0) + up[i] + np.maximum(rest, 0), np.minimum(coul, 0).sum(axis=0) + down[i] + np.minimum(rest, 0)
        most = np.abs([lj, lj + more, lj + less, *([more, less] if together else [])]).max(axis=0)
        yield lj, most, BLOCKS + int(n[i])


def too_strong(s, a, b, together=False):
    """Forces are added up exactly unless a sum passes 8,192 kJ/(mol nm); beyond that the last bit may depend on the order of the threads (contract, section 8.6). Is that how two runs part? In the first step with other
    forces everything else still has the same bits, and in each component that differs a partial sum can pass the limit, and the difference is no larger than rounding makes it: half of the last place of that sum for every
    addition, in both runs. The whole force may be smaller than the limit: V79.2 adds the shares of Coulomb in any order to the Lennard-Jones force that is there already. In no_charge_5 on an RTX 4080 a bead with 7,601
    differed whose Lennard-Jones force alone was 9,189 (27 December 2026). Gives the numbers for the receipt, or None."""
    for f, g in zip(a, b):
        k = f["f"] != g["f"]
        if frames_equal([{**f, "f": None}], [g]):
            return None
        if k.any():
            beads, found = np.flatnonzero(k.any(axis=1)), []
            for i, (lj, most, n) in zip(beads, partial_sums(s, f, beads, together)):
                for c in np.flatnonzero(k[i]):
                    by, may = abs(float(f["f"][i, c]) - float(g["f"][i, c])), n * float(np.spacing(np.float32(most[c])))
                    if not (most[c] > EXACT and by <= may):
                        return None
                    found.append({"bead": int(i), "component": "xyz"[c], "whole_force": float(f["f"][i, c]), "lennard_jones": round(float(lj[c]), 1), "largest_partial_sum": round(float(most[c]), 1), "difference": by, "rounding_allows": may})
            return {"first_other_step": f["step"], "beads_that_differ": len(beads), "of_beads": len(k), "forces": sorted(found, key=lambda w: w["largest_partial_sum"])[:20]}
    return None


OTHER_BITS = {}                                                    # run -> what order_of_threads() found, for the receipt


def order_of_threads(folder):
    """The same question for the runs quiet and single, whose frames are 10 steps or more apart and hold no forces. The run called steps has the same start and writes them. Other bits are lawful only if at least one frame
    after the start is the same in both, and if a component passes 8,192 kJ/(mol nm) in between: from the last frame that is the same up to the step before the first one that isn't. Gives the reason, or None. The run
    then still has to pass the measure of quiet. no_charge_5 with V79.2 RC1: the same bits in step 10, forces of up to 14,453 in the steps 11 to 19, and 36 of 90,238 velocities that differ by up to 9.5e-7 nm/ps in step
    20. There several blocks add the forces on a charge; with one block for each brick of charges (GMX5X_DIVIDE=no) six of six runs have the same bits. Gives a dict for the receipt, or None."""
    if not all((folder / k / "run.trr").exists() for k in ("quiet", "single", "steps")):
        return None
    a, b, c = (list(files.read_trr(folder / k / "run.trr")) for k in ("quiet", "single", "steps"))
    new = next((i for i, (f, g) in enumerate(zip(a, b)) if frames_equal([f], [g])), 0)
    if [f["step"] for f in a] != [g["step"] for g in b] or new < 2 or not c or c[0]["step"] != a[0]["step"] or frames_equal([{**c[0], "f": None}], [{**a[0], "f": None}]):
        return None
    most = max(((float(np.abs(f["f"]).max()), f["step"]) for f in c if f["f"] is not None and a[new - 1]["step"] <= f["step"] < a[new]["step"]), default=(0.0, 0))
    f, g = a[new], b[new]
    far = {k: np.abs(np.asarray(f[k], float) - g[k]) for k in ("x", "v")}
    H = rows(np.asarray(f["box"], float))
    far["x"] = np.abs((d := np.asarray(f["x"], float) - g["x"]) - np.rint(d @ np.linalg.inv(H)) @ H)
    return {"same_until_step": a[new - 1]["step"], "largest_force": most[0], "in_step": most[1], "first_other_step": f["step"], "beads_that_differ": int(((f["x"] != g["x"]) | (f["v"] != g["v"])).any(axis=1).sum()),
            "of_beads": len(f["x"]), "largest_difference_nm": float(far["x"].max()), "largest_difference_nm_per_ps": float(far["v"].max())} if most[0] > 8192 else None


def same_state(a, b):
    """Is state b state a to the last bit, except that beads have been put into the box? Every part of a run ends with that; the run that goes on does it at its next search. Then x is rounded once more."""
    w = frames_equal([{**a, "x": None, "f": None}], [b])
    if w is None:
        H = rows(np.asarray(a["box"], float))
        d, u = b["x"].astype(float) - a["x"], float(judge.ulp(np.float32(max(np.abs(a["x"]).max(), np.abs(b["x"]).max()))))
        n = np.rint(d @ np.linalg.inv(H))
        moved, off = n.any(axis=1), np.abs(d - n @ H)
        bad = np.where(moved[:, None], off > 1.01 * u, d != 0).any(axis=1)
        if bad.any():
            w = f"x differs in {int(bad.sum())} beads that are where they were, by up to {off[bad].max():.2g}"
        else:
            return None, f"to the last bit; {int(moved.sum())} beads were put into the box"
    return w, ""


def lost(name, mode, why, what="files"):
    return Result(f"{name} {mode}", "", [Check(what, why, yes(False))])


AFTER_SILENCE = "the state after the first part, which wrote nothing"


def silent_part(s, tpr_, steps_, first, lists, biased, v78=""):
    """The state after a part of the run that wrote nothing. If it has other bits than the run that writes every step, it has to be as close to FP64 as after any other stretch, or, with a bias, as close
    to the run that wrote every step. Contract, section 6: a step has the same bits with and without output if all its forces are on the engine's grid. So other bits are an error, unless there are
      a mesh, pulling or PLUMED: forces off the grid;
      a barostat: the virial is added up in single precision, block by block, and by another kernel on steps without output. In VES_1 the box was scaled by 1 + 8.5e-9 more, and all beads with it;
      pairs that a list may lack: the frame of step 0 has lists of its own, so the lists of the two runs are one step apart until step 10.
    In tilted boxes the bits differ on a card, too, though the contract promises them: in a*b + c*d the compiler may fuse either product, and it chose differently in the two kernels that calculate
    bonded terms, one for steps with output and one for those without (KIRA, 25 December 2026; V79.1 is to write the fused forms out). Such a run gets a NOTE.
    v78: the line GMX5X_PATH of V78's loop if that has done this part. V79.1 gives it runs without frames that it can do. Then the bits are others by right, and what counts are the lists and the rules of that loop.
    Returns the check, how far apart (nm) the beads of pull groups may be in the two runs, and how far each bead really is, but no more than it may be."""
    what, at = AFTER_SILENCE, first["step"]
    zero, same = None, None
    for f in files.read_trr(steps_):
        zero = zero or f
        if f["step"] == at:
            same = f
            break
    if zero is None or same is None:
        return Check(what, f"no frame of step {at} in the run that writes every step", yes(False)), 0.0, 0.0
    w, good = same_state(same, first)
    tilted = np.size(first["box"]) == 9 and bool(np.abs(first["box"] - np.diag(np.diag(first["box"]))).max() > 0)
    if w is None:
        return Check(what, f"step {at}, {good}", yes(True)), 0.0, 0.0
    apart = np.abs(near(first["x"].astype(float) - same["x"], rows(np.asarray(first["box"], float)))).max(1)
    t = system(None, tpr_, v78) if v78 else judge.System(tpr_, order=s.step.order, iterations=s.step.iterations)
    t.axis = t.axis if v78 else s.axis                              # the same run
    k = follow.Stretch(t, zero, at, judge.Lists.read(v78) if v78 else lists)
    if not (v78 or biased or s.P["kind"] == "ewald" or s.step.extras or tilted or s.step.epc != "no" or k.lost):
        return Check(what, w, yes(False)), 0.0, 0.0
    c = k.pair(first, same) if biased else k.check(first)
    alone = tilted and not (v78 or biased or s.P["kind"] == "ewald" or s.step.extras or s.step.epc != "no")
    held = np.concatenate([g.atoms for g in t.t.ir.pull.groups[1:]]) if t.t.ir.pull else []
    who = ", by V78's loop" if v78 else ", tilted box, other bits" if alone else ""
    return c._replace(name=what, text=f"step {at}{who}: {c.text}"), 2 * follow.FACTOR * k.two[1] + float(k.room[0][held].max(initial=0.0)), np.minimum(apart, 2 * follow.FACTOR * k.two[1] + k.room[0])


def columns(tpr_, fr):
    """What the pull files hold, column by column (judge.pull_record), or None if nothing is pulled. fr: any frame."""
    q = judge.System(tpr_).step
    if not q.extras:
        return None
    q.forces(fr["step"], fr["x"].astype(float), np.asarray(fr["box"], float))
    return judge.pull_record(q, fr["step"])


def on_card(d):
    """The allowance for sums that the card adds up for PLUMED: V79.1 says so if it does; mdrun wraps its lines."""
    return pl.CARD if any("PLUMED leaves to the card: " in " ".join(p.read_text(errors="replace").split()) for p in d.glob("run*.log")) else 0.0


def shaken(case, run, whole, upto, apart):
    """For judge.without_frames: how the numbers of PLUMED answer to positions that are off by one unit in the last place and by what each bead was really apart in the two runs (nm), from the frames of the run in the
    folder whole."""
    def do():
        E = {int(e["step"]): e.get("Potential", 0.0) for e in files.read_edr(whole / "run.edr")} if (whole / "run.edr").exists() else {}
        frames = [(f["step"], f["x"], f["box"], E.get(f["step"], 0.0)) for f in files.read_trr(whole / "run.trr") if f["step"] <= upto and f["x"] is not None]
        off = np.asarray(apart) + float(judge.ulp(np.max(frames[0][2])))
        return pl.loose(judge.System(case / run).S, (case / "plumed.dat").resolve(), case / "plumed_start", whole.with_name(f"{whole.name}_shaken"), frames, off)
    return do


def unseen(case, folder, upto, room, apart, stopped=False):
    """The mode silent: what the pulling and PLUMED have written in its first part, up to the step upto, against the run called steps. stopped: nothing came after that part, so there is no copy."""
    d, whole = folder / "silent", folder / "steps"
    heard = (d if stopped else d / "at_stop") if (case / "plumed.dat").exists() else None
    if heard and not heard.is_dir():
        return [Check("PLUMED in steps without a frame", "no copy of its files from the stop", yes(False))]
    t = tpr.read(case / "silent.tpr")
    return judge.without_frames(t, columns(case / "steps.tpr", next(files.read_trr(whole / "run.trr"))) if t.ir.pull else None, whole, d, heard, upto, room, card=on_card(d),
                                loose=shaken(case, "silent.tpr", whole, upto, apart) if heard else None) if t.ir.pull or heard else []


def lines_of(p, word="GMX5X_PATH "):
    return [w[w.index(word) + len(word) :].strip() for w in p.read_text(errors="replace").split("\n") if word in w] if p.exists() else []


def by_v78(d):
    """Has V78's loop done the first part of the run in folder d? Then its line GMX5X_PATH, else nothing. It writes that line on the screen, and it has no word loop= in it; the universal loop writes into the log."""
    said = next(iter(lines_of(d / "run.log") + lines_of(d / "out.txt")), "")
    return "" if "loop=" in said else said


def handed_over(s, c, folder, first):
    """Takeover: V78's loop has done the first part without a frame. The state in its checkpoint has to be as close to FP64 as after any other stretch, and the conserved energy has to go on where it was."""
    d, at, start = folder / "takeover", first["step"], folder / "energies/run.trr"
    said, lists = by_v78(d), judge.Lists.read(by_v78(d))
    out = [Check("V78's loop did the first part", said[:160] or "no line GMX5X_PATH of that loop", yes(lists))]
    zero = next(files.read_trr(start), None) if start.exists() else None
    if zero is None:
        out.append(Check("the state that the first loop hands over", "no run energies, whose first frame is the start", yes(False)))
    else:
        k = follow.Stretch(system(d, c / "second.tpr", said), zero, at, lists).check(first)
        out.append(k._replace(name="the state that the first loop hands over", text=f"step {at}: {k.text}"))
    return [*out, *goes_on_from(d, s.t.ir, at)]


def goes_on_from(d, ir, at, due=True):
    """The conserved energy at the step in which one loop takes over from the other, as both have written it. due: the second one has to write energies in that step."""
    a, b = (files.read_edr(d / k) if (d / k).exists() else [] for k in ("run.edr", "run.part0002.edr"))
    a, b = [e for e in a if e["step"] == at], [e for e in b if e["step"] == at]
    if a and b:
        a, b = a[-1]["Conserved En."], b[0]["Conserved En."]
        return [Check("the conserved energy goes on", f"{a:.6g} and {b:.6g} kJ/mol at step {at}", {"kJ/mol": (a - b, 2 * judge.energy_limit(ir) + 4 * float(judge.ulp(b)))})]
    return [Check("the conserved energy goes on", f"not compared: {'the first loop' if b else 'the second loop'} wrote no energies at step {at}", yes(bool(b)))] if due else []


def remembered(s, d, first):
    """With pull-pbc-ref-prev-step-com a run that goes on takes the centres of the pull groups from the checkpoint. After some thousand steps the beads of a loose group may be more than half a box away from
    pbcatom, and no frame tells how the centre came to be where it is (umbrella on a V100: 12 of 196 beads after 142 ps, 0.05 nm). So the judge takes them from there, too, and looks whether they can be
    right: the positions one step earlier are x - dt v, but for what the pressure coupling has done, and their centre, with every bead next to it, has to be the one in the checkpoint. A bead half a box away
    from the centre may be on either side of it."""
    q, at, L = s.step, first["step"], np.asarray(first["box"], float)
    found = [(k, c) for k in ("run_prev.cpt", "run.cpt") if (d / k).exists() for step, c in [files.read_centres(d / k)] if step == at and c is not None]
    if not found:
        return []
    p, (k, c) = q.extras[0], found[0]
    x, H, off = first["x"].astype(float) - q.dt * first["v"], rows(L), (0.0, 5e-4)
    p.seen = {at - 1: {g: c[g] for g in range(len(c)) if len(p.p.groups[g].atoms)}}
    for g, now in enumerate(p.centres(at, x, L)):
        if now is not None:
            i, w = p.p.groups[g].atoms, p.w[g] / p.w[g].sum()
            away = np.abs(np.abs((near(x[i] - c[g], L) @ np.linalg.inv(H))) - 0.5) * np.diag(H) < 0.03
            off = max(off, (float(np.abs(now - c[g]).max()), 5e-4 + float((w[:, None] * away * np.diag(H)).sum())), key=lambda a: a[0] / a[1])
    return [Check("centres of the pull groups in the checkpoint", f"{off[0]:.1e} nm from those that the step before must have had ({k})", {"nm": off})]


def one_run(name, kit, folder, mode, until=None):
    """Judges a run with all steps. until: the stop of a run that has ended by itself (came_apart)."""
    c, biased = kit / "cases" / name, (kit / "cases" / name / "plumed.dat").exists()
    d, mine = folder / mode, folder / f"{mode}_judge"
    parts = [d / "run.trr"] if (d / "run.trr").exists() else sorted(d.glob("run.part*.trr"))
    if mode in ("restart", "silent"):
        parts = [k for k in [d / "run.trr", *sorted(d.glob("run.part*.trr"))] if k.exists()]
    if mode in ("signal", "takeover"):
        parts = sorted(d.glob("run.part*.trr"))
    if not parts:
        return lost(name, mode, "no trajectory")
    if biased:
        shutil.rmtree(mine, ignore_errors=True)
        if mode in ("signal", "silent") and not (d / "at_stop").is_dir():
            return lost(name, mode, "no copy of PLUMED's files from the stop")
        shutil.copytree(d / "at_stop" if mode in ("signal", "silent") else c / "plumed_start", mine, ignore=shutil.ignore_patterns("*.xvg"))          # the files of the pulling aren't PLUMED's
    s = system(d, c / f"{MODES.get(mode, 'energies')}.tpr", plumed=(lambda S: pl.Plumed(S, c / "plumed.dat", mine, restart=mode in ("signal", "silent"), shadow=judge.energy_limit(S["tpr"].ir), program=d)) if biased else None)
    want, extra = until.last - s.t.ir.init_step if until else 24 if mode == "signal" else s.t.ir.nsteps, []
    mdrun = (d / "run.log").exists() or bool(list(d.glob("run.part*.log")))                  # orion_v79_md writes none
    try:
        first = next(files.read_trr(parts[0]), None)
        if first is None:
            return lost(name, mode, "the trajectory is empty")
        if first["step"] == s.t.ir.init_step:
            extra.append(judge.start(s, first, mdrun))
        elif mode == "silent":
            want -= first["step"] - s.t.ir.init_step
            state, room, apart = silent_part(s, c / "steps.tpr", folder / "steps/run.trr", first, pair_lists(d), biased, by_v78(d))
            extra += [state, *unseen(c, folder, first["step"], room, apart)]
            if by_v78(d):
                extra += goes_on_from(d, s.t.ir, first["step"], (n := s.t.ir.out.get("nstenergy", 0)) > 0 and first["step"] % n == 0)
        elif mode == "takeover":
            want -= first["step"] - s.t.ir.init_step
            extra += handed_over(s, c, folder, first)
        if first["step"] > s.t.ir.init_step and s.t.ir.pull and s.t.ir.pull.prev_step:
            extra += remembered(s, d, first)
        plans = [pair_lists(d, k.with_suffix(".log")) for k in parts]                                       # with another run input a second part makes new plans: judge each part by its own
        extra += told(d, [k.with_suffix(".log") for k in parts])
        recs = list(judge.steps(s, parts, [k.with_suffix(".edr") for k in parts] if mode not in ("steps", "restart", "silent") else None, lists=plans, last=until.last - 1 if until else None))
        if until:                                                  # PLUMED has seen all steps but the last good one, so FP64 goes on with its hills
            end, state = list(files.read_trr(parts[-1]))[-1], last_good(d)
            real = lambda f: {**f, "v": f["v"] * s.step.has[:, None]}                                    # the velocities of virtual sites are those of an older step there, as in a checkpoint of GROMACS
            good = state and state["step"] == until.last == end["step"] and same_state(real(end), real(state))[0] is None
            extra += [Check("last good state", f"step {state['step']}, " + ("as in the last frame" if good else f"not the last frame, that of step {end['step']}") if state else "none written", yes(good)),
                      fp64_ends(s, end, until, follow.APART)]
            if biased:
                with contextlib.suppress(pl.PlumedError):          # it may have given up as well
                    s.step.plumed.close()
        if mode == "signal" and recs:
            extra.append(Check("stopped by the signal", f"at step {recs[0]['step']}", yes(recs[0]["step"] > 0)))
            if (d / "again").is_dir():                             # the launcher once more, with the same command
                log = (d / "again/run.log").read_text(errors="replace")
                at = [int(w.split("step")[1].split()[0]) for w in log.split("\n") if w.startswith("Writing checkpoint, step")]
                extra.append(Check("the launcher goes on by itself", f"checkpoints at {', '.join(map(str, at[-3:]))}", yes(at and at[-1] > recs[0]["step"] and "Restarting from checkpoint" in log)))
                extra += appended(d / "again", s.t.ir, at[-1] if at else None)
    except (judge.JudgeError, files.FileError) as err:
        return lost(name, mode, str(err))
    extra.append(judge.length(s, recs, want))
    extra += crowded(s, parts) + done_again(s, c / f"{MODES.get(mode, 'energies')}.tpr", parts, plans, recs)
    said = path_line(d)
    if mdrun:                                                      # was it the engine at all?
        extra.append(Check("the engine did the run", said[:160] or "no line GMX5X_PATH in the log: GROMACS itself did it", yes("loop=" in said)))
    if own := judge.own_lincs(said):
        extra.append(Check("LINCS as fine as it has to be", f"order {own[0]}, {own[1]} iterations; the input needs {s.step.least[0]} and {s.step.least[1]}", yes(own[0] >= s.step.least[0] and own[1] >= s.step.least[1])))
    if mdrun and not until:
        end = path_line(d, "GMX5X_PATH_END ", last=True)
        n, more = re.search(r"searches=(\d+)", end), sum(map(int, re.findall(r"new_(?:plans|boxes)=(\d+)", end)))      # new plans come with a search of their own
        # as many searches as planned, and some more where a box shrinks fast (one in 20 steps at most); far more of them mean that the judge has misread the plan and takes the lists for older than they are
        extra.append(Check("lists as old as in production", f"{n[1]} searches in {len(recs)} steps" + f", {more} new plans" * (more > 0) if n else "no line GMX5X_PATH_END",
                           {"searches": (int(n[1]), len(recs) // (judge.searches(said) or 10) + len(recs) // 20 + 4 + more)} if n else yes(False)))
    if mode in WAYS and (mode != "bricks" or np.count_nonzero(s.S["charge"]) > GROUP):
        extra.append(Check("goes the way it was told to", said or "no line GMX5X_PATH", yes(re.search(WAYS[mode][1], said))))
    if s.split is not None and " beta=" in said:
        beta = float(said.split(" beta=")[1].split()[0])
        extra.append(Check("split of the Ewald sum", f"beta {beta} by the log, {s.split:.5f} by the energies", {"1/nm": (beta - s.split, 2e-4 * beta)}))
    last = d / (parts[-1].stem + ".gro")
    if mdrun and not until and (last.exists() or mode in ("energies", "steps", "restart", "silent") and int((c / "half").read_text()) > 0):
        extra.append(last_structure(last, list(files.read_trr(parts[-1]))[-1]))
    extra.append(clocks(s.t.ir, parts, [k.with_suffix(".edr") for k in parts if k.with_suffix(".edr").exists()]))
    if biased:
        extra += judge.plumed_files(mine, d, s.ends, card=on_card(d), until=until and until.last * s.t.ir.dt)
    if recs and recs[0].get("pull"):                               # orion_v79_md needn't write them
        px, pf = ([p.with_name(f"{p.stem}_{k}.xvg") for p in parts] for k in ("pullx", "pullf"))
        if all(p.exists() for p in (*px, *pf)):
            extra += judge.pull_files(recs, px, pf, s.t.ir.pull, s.t.box, s.t.ir.init_step)
        elif mdrun:
            extra.append(Check("files of the pulling", f"missing: {', '.join(p.name for p in (*px, *pf) if not p.exists())}", yes(False)))
    return judge.report(s, recs, f"{name} {mode}", extra=extra)


def clocks(ir, trr, edr):
    """The time that stands with a frame is tinit plus the number of its step times dt, in the energy file, too. A .trr file holds it in single precision."""
    worst, n = (0.0, 0), 0
    for step, t, size in [(f["step"], f["t"], 4) for p in trr for f in files.read_trr(p)] + [(int(e["step"]), e["t"], 8) for p in edr for e in files.read_edr(p)]:
        want, n = ir.init_t + step * ir.dt, n + 1
        worst = max(worst, (abs(t - want) / (1e-9 + abs(want) * (2.0 ** -23 if size == 4 else 1e-12)), step))
    return Check("times", f"{n} times; largest error {100 * worst[0]:.0f} % of the limit (step {worst[1]})", {"share of the limit": (worst[0], 1)})


def last_structure(gro, f, v_of=slice(None), room=(0.0, 0.0, 0.0)):
    """mdrun's confout.gro: the state of the last step, f. v_of: beads whose velocities count. room: added to the limits if f comes from another run."""
    if not gro.exists():
        return Check("last structure", "none written", yes(False))
    x, v, L = files.read_gro(gro)
    if len(x) != len(f["x"]):
        return Check("last structure", f"{len(x)} beads instead of {len(f['x'])}", yes(False))
    off = [np.abs(a).max() for a in (near(x - f["x"], f["box"]), (v - f["v"])[v_of], L - f["box"])]
    return Check("last structure", f"off by {off[0]:.1e} nm, {off[1]:.1e} nm/ps, box {off[2]:.1e}", {"nm": (off[0], 6e-4 + room[0]), "nm/ps": (off[1], 6e-5 + room[1]), "box": (off[2], 6e-6 + room[2])})


UNIVERSAL = ["cut", "soft"]                                        # --dihedrals takes away one of them


def system(d, tpr_, said=None, **more):
    """judge.System for the run in folder d, or for one whose line GMX5X_PATH is said. What it may do with dihedrals that have an end on their axis (judge.AXIS) depends on the loop: the universal loop cuts them off
    in every step (V79.0) or has the soft limit in every step (V79.1); V78's loop, which V79 calls classic, does as GROMACS on a CPU. LINCS is as fine as that line says."""
    said = path_line(d) if said is None else said
    order, iterations = judge.own_lincs(said) or (None, None)      # whether that is fine enough: one_run
    s = judge.System(tpr_, order=order, iterations=iterations, **more)
    s.axis[:] = UNIVERSAL if "loop=universal" in said else ["stock"]
    return s


def path_line(d, word="GMX5X_PATH ", last=False):
    """What the program says about its choices, in its log or on the screen. last: the last line of that kind, not the first one."""
    if d.name == "takeover":                                       # two loops: the second one is the one to judge
        return next(iter(lines_of(d / "run.part0002.log", word)[:: -1 if last else 1]), "")
    found = ""
    for p in (d / "run.log", *sorted(d.glob("run.part*.log")), d / "out.txt"):
        if found and p.name == "out.txt":                          # the logs have said it. On the screen there may be the line of V78's loop, which has done an earlier part (silent)
            break
        for w in p.read_text(errors="replace").split("\n") if p.exists() else ():
            if word in w:
                found = w[w.index(word) + len(word) :].strip()
                if not last:
                    return found
    return found


# Two repeats that V79.1 only notes in its log, without counting them (VERA, 2026-12-26): a flag that was gone although forces above 8,192 kJ/(mol nm) forbid an exact repetition, and a launch whose blocks
# have waited for each other in vain
UNCOUNTED = re.compile(r"^GMX5X_V79 step \d+: .*(?: didn't come again when the same steps were repeated, but |The same steps again, and the mesh gets separate launches)", re.M)

# A third one, from V79.2's second release candidate on: the flag came from a step that was given up after its launch, because the box had left the range of the plans. That explains the flag of the box and no other: before the
# loop goes back it also looks whether all beads are in the box and in order, and that covers older steps, too (ORION, 2026-12-27). So any other flag with this message counts until somebody has looked at it
GIVEN_UP = re.compile(r"^GMX5X_V79 step \d+: \"(.*)\" didn't come again\. It came up when step \d+ had begun in a box that the plans weren't made for", re.M)
BOX_FLAG = "the box has become too small or too large for the lists or the mesh"


def card_faults(d):
    """After a flag V79 runs the same steps once more, and a flag that doesn't come again counts as a short fault of the card. In a test it may as well be a race in our own kernels.
    None: this program doesn't count them."""
    found = []
    for p in (*d.rglob("*.log"), *d.rglob("out.txt")):
        said = p.read_text(errors="replace")
        counted, noted = [int(k) for k in re.findall(r"card_faults=(\d+)", said)], len(UNCOUNTED.findall(said)) + sum(w != BOX_FLAG for w in GIVEN_UP.findall(said))
        found += [max(counted, default=0) + noted] if counted or noted or GIVEN_UP.search(said) else []
    return max(found, default=None)


def no_fault(d):
    faults = card_faults(d)
    excused = max((GIVEN_UP.findall(p.read_text(errors="replace")).count(BOX_FLAG) for p in (*d.rglob("*.log"), *d.rglob("out.txt"))), default=0)
    more = f"; {excused} more: the flag of the box, from a step that was given up because of its box" if excused else ""
    return [] if faults is None else [Check("no flag that was gone when the steps were repeated", f"{faults} in the log{more}", {"card faults": (faults, 0)})]


def pair_lists(d, log=None):
    """The lists that the program names for one part of a run (the first one): in the line GMX5X_PATH of its log, and in a line GMX5X_PLANS for each new plan on the way."""
    log = log or d / "run.log"
    own = lines_of(log)
    return judge.Plans.read(own[0] if own else path_line(d), new_plans(d, log if own else d / "out.txt")[0])


def new_plans(d, log):
    """The plans that the program made on the way in one part of a run: a line GMX5X_PLANS for each of them, and the steps of those that it doesn't name. V79.1 writes these lines into its log. RC1 says there only in
    which step it has made new plans and for which box, but the last ones stand in the checkpoint that the run leaves behind. For a plan that nothing names the judge goes on with the one before it.
    How a line can name an earlier step than the one before it: judge.told_plans."""
    text = log.read_text(errors="replace") if log.exists() else ""
    named = judge.told_plans(text)
    made = judge.in_order((int(n), float(z)) for n, z in re.findall(r"GMX5X_V79 step (\d+): new plans for a box of [\d.]+ x [\d.]+ x ([\d.]+) nm", text))
    if made.keys() - named.keys():
        for p in sorted(d.rglob("*.cpt")):
            k = files.read_plan(p)
            if k and k["step"] in made and k["step"] not in named:
                if abs(k["height"] - made[k["step"]]) > 2e-6:
                    raise files.FileError(f"{p.name}: the plan of step {k['step']} is for a box of {k['height']:.6f} nm along z, and the log says {made[k['step']]:.6f} nm")
                named[k["step"]] = k["line"]
    return [named[n] for n in sorted(named)], sorted(made.keys() - named.keys())


def told(d, logs):
    """A line in the verdict about the plans that were made on the way."""
    both = [new_plans(d, p) for p in logs]
    said, unknown = [re.sub(r" written=(\d+)$", r" (the first frame that comes from it: step \1)", w) for a, _ in both for w in a], [n for _, b in both for n in b]
    return [Check("new plans on the way", "; ".join(said + ([f"not named: those of step {', '.join(map(str, unknown))}"] if unknown else [])), yes(True))] if said or unknown else []


def done_again(s, tpr_, parts, plans, recs):
    """Where the program has gone back and done steps again that stood in the file already (judge.Plans), the last frame of the pass before and the first one of the new pass don't follow from each other. The new pass
    is judged like any stretch without frames: from the last frame at or in front of its first step whose thermostat needs no history, to its first frame. The box velocity of Parrinello-Rahman and what the pulling
    remembers stand in no frame, so there it begins with the first frame. A bias is the one of the pass before, since PLUMED sees every step only once."""
    out = []
    for r in (k for k in recs if "seam" in k):
        end = r["step"] + 1
        path, k = next((p, k) for p, k in zip(parts, plans) if k.written(end) is not k.written(end - 1) and k.written(end)[0] < end)
        begin, t = k.written(end)[0], judge.System(tpr_, order=s.step.order, iterations=s.step.iterations)
        t.axis = s.axis                                            # the same run
        t.step.plumed = pl.Heard(t.S["sites"], s.biases, s.step.plumed.scaled) if s.step.plumed is not None else None
        fr = {f["step"]: f for f in files.read_trr(path) if f["step"] <= end}
        at = min(fr) if t.step.epc == "parrinello-rahman" or t.step.extras else max(n for n in fr if n <= begin and not judge.no_history(t.step, n, None))
        made = [fr[max((n for n in fr if n <= at and k.due(n, k.written(at))[j]), default=min(fr))] for j in (0, 1)]
        w = follow.Stretch(t, fr[at], end, k, made=made)
        c = w.check(fr[end])
        if t.step.extras:                                          # the lines of the pulling for these steps are those of the new pass; the frames are those of the pass before
            held = np.concatenate([g.atoms for g in t.t.ir.pull.groups[1:]])
            for q in (q for q in recs if begin <= q["step"] < end):
                q["pull"], q["pull_room"] = [q["pull"][0], *w.pulls[q["step"]]], follow.FACTOR * w.two[1] + float(w.room[0][held].max())
        out.append(c._replace(name="steps that were done again with new plans", text=f"the program went back from step {end} to {begin}; the new pass, from step {at} on: {c.text}. "
                              f"The energies of steps {begin} to {end - 1} belong to it and aren't compared with the frames of the pass before"))
    return out


def crowded(s, parts):
    """When a list has become full, the program says how many partners one bead or charge had at most within the old radius, then and when the old plans were made (line GMX5X_NEW_PLAN; contract, section 8).
    Counted here once more, from the frames of these two steps, if the trajectory has them. parts: the trajectories."""
    asked, out = [], []
    for p in parts:
        plans = [0]
        for w in p.with_suffix(".log").read_text(errors="replace").split("\n") if p.with_suffix(".log").exists() else ():
            k = dict(re.findall(r"(\w+)=(\S+)", w))
            if "GMX5X_PLANS " in w:
                plans.append(int(k["step"]))
            elif "GMX5X_NEW_PLAN " in w and "radius_old" in k:
                n = int(k["step"])
                old = plans[-2] if plans[-1] == n and len(plans) > 1 else plans[-1]                 # the line about the new plans themselves stands in front of this one
                asked += [(n if word == "partners" else old, k["full"], float(k["radius_old"]), int(k[word])) for word in ("partners", "partners_old") if word in k]
    steps = {k[0] for k in asked}
    frames = {f["step"]: f for p in parts for f in files.read_trr(p) if f["step"] in steps and f["x"] is not None} if asked else {}
    for step, full, r, said in asked:
        some = np.flatnonzero(s.S["charge"] != 0) if full.startswith("charge") else np.arange(s.S["n"])
        if step not in frames or len(some) > 6000:
            continue
        y, L = frames[step]["x"][some].astype(float), frames[step]["box"]
        most = [0, 0]
        for i in range(0, len(y), 200):
            d = (near(y[i : i + 200, None] - y[None], L) ** 2).sum(2)
            most = [max(m, int((d < (r + e) ** 2).sum(1).max()) - 1) for m, e in zip(most, (-5.1e-4, 5.1e-4))]          # the radius is written with three digits
        out.append(Check("a full list, as the program tells it", f"step {step}: {said} partners within {r:.3f} nm, counted {most[0]} to {most[1]}", yes(most[0] <= said <= most[1])))
    return out


def quiet(name, kit, folder, mode="quiet"):
    s, lists = system(folder / mode, kit / "cases" / name / f"{MODES[mode]}.tpr"), pair_lists(folder / mode)
    s.planned(lists)
    fr, out = [f for f in files.read_trr(folder / mode / "run.trr") if f["x"] is not None], told(folder / mode, [folder / mode / "run.log"])
    if not fr:
        return lost(name, mode, "the trajectory is empty")
    for a, b in zip(fr[:-1], fr[1:]):
        w = follow.Stretch(s, a, b["step"], lists)
        out.append(w.check(b))
        if mode == "aged":
            out += judge.verdict(s, [judge.frame(s, a), judge.frame(s, b, w.made, lists.at(b["step"]))])
    out.append(Check("comes to its last step", f"{fr[-1]['step']} of {s.t.ir.nsteps}", {"steps missing": (s.t.ir.nsteps - fr[-1]["step"], 0)}))
    return Result(f"{name} {mode}", f"{len(fr)} frames, {s.S['n']} beads", out)


# Runs that can't come to their end, the reason, and the engine's flags that go with it. pull_prints: a constant force pulls two molecules apart, until they are farther apart than GROMACS allows, 0.98 times half the
# shortest length of the box that counts. no_atom_reference: a spring pulls two molecules to a distance that the box doesn't have, and the box shrinks. no_charge_5: one bead has 5 charges, and a constraint next
# to it bursts after 49 steps. The engine has one flag and one sentence for three causes (0x4: a site without a place, pull groups too far apart, a FENE bond too long); FP64 says which one it is. A burst
# constraint (0x2) may bring its warning (0x40000) and numbers that aren't finite (0x1) with it
REASONS = {follow.PULL: (0x4,), follow.HELD: (0x2, 0x3, 0x40002, 0x40003), follow.APART: (0x1, 0x3, 0x40001, 0x40003)}
FAR, BURST = ((k, REASONS[k]) for k in (follow.PULL, follow.HELD))
STOPS = {("pull_prints", "later"): FAR, ("no_atom_reference", "later"): FAR, ("no_charge_5", "later"): BURST}


class Stop(NamedTuple):
    why: str                                                       # the program's own words
    step: int                                                      # the step that it can't make
    last: int                                                      # the last good one
    flags: int


def gave_up(d):
    """The stop of a run that V79 has ended by itself, or None. mdrun breaks its messages into lines."""
    said = " ".join((d / "out.txt").read_text(errors="replace").split()) if (d / "out.txt").exists() else ""
    at, flags = re.search(r"The run can't go on: (.*?) in step (\d+)", said), re.search(r"GMX5X_V79 STOP step=(\d+) failure_flags=0x([0-9a-f]+)", said)
    return Stop(at[1], int(at[2]), int(flags[1]), int(flags[2], 16)) if at and flags else None


def last_good(d):
    """The state that a run leaves behind when it stops, or None."""
    end = list(files.read_trr(d / "run_stop.trr")) if (d / "run_stop.trr").exists() else []
    return end[0] if len(end) == 1 and all(end[0][k] is not None and np.isfinite(end[0][k]).all() for k in ("x", "v")) else None


def fp64_ends(sys_, state, stop, why):
    """FP64 goes on from the last good state of a run. It has to end within 10 steps of the program, and for the same reason. A fixed step won't do: after some hundred steps each card has a path of its own."""
    far = stop.step - state["step"]
    there, because = follow.end(sys_, state, far + 11) if 0 <= far <= 300 else (None, "")
    return Check("FP64 from that state ends there, too", f"in step {there}: {because}" if there is not None else f"no: it goes on for {far + 11} steps" if 0 <= far <= 300 else f"that state is {far} steps away",
                 yes(there is not None and because == why and abs(stop.step - there) <= 10))


def ends_early(folder, mode, codes):
    """The stop of a run that isn't in STOPS, if the judge can look into its reason: the system has come apart, or both runs of the mode cut have ended by themselves, or in a long run the pull groups are too far
    apart. The last can happen to any system that is pulled and to one card only, since each has a path of its own after some hundred steps (pull_turns with V79.2 RC1 on a V100: step 4341; FP64 ends in the same step
    from the last good state, and the run of V79.1 got as far as 0.96 of that distance). stopped() asks for all of this."""
    stop = gave_up(folder / mode) if any(codes) else None
    if stop and mode == "cut":
        return stop if codes == [1, 0, 1] and gave_up(folder / "cut/through") else None
    if stop and mode == "later" and follow.PULL in stop.why:
        return stop
    return stop if stop and codes in ([1], [0, 1]) and follow.APART in stop.why and mode in ("energies", "steps", "repeat", "restart", "silent", *WAYS) else None


def came_apart(name, kit, folder, mode, same, stop):
    """A system that comes apart on the way, so that the program stops because a number isn't finite. That is right if every step until then was right and if FP64, which goes on from the last good state, comes apart within
    10 steps, too. In cv_72 a random script of PLUMED does it: a stiff ABMD on a variable that jumps whenever a bead changes its image. On a V100 it stopped in step 32, and FP64 comes apart in the same step.
    repeat and silent are compared with the run called steps, which has to have stopped as well."""
    d, case, out = folder / mode, kit / "cases" / name, [Check("stops because a number isn't finite", f"in step {stop.step}, after step {stop.last}; flags 0x{stop.flags:x}", yes(stop.flags in REASONS[follow.APART] and 0 < stop.step - stop.last <= 100))]
    if mode not in ("repeat", "silent"):
        r = one_run(name, kit, folder, mode, until=stop)
        return Result(f"{name} {mode}", f"stops after step {stop.last}, judged until then", out + r.checks)
    twin, state, biased = gave_up(folder / "steps"), last_good(d), (case / "plumed.dat").exists()
    if mode == "repeat":
        a, b = (folder / k / "run_stop.trr" for k in ("steps", mode))
        out += [Check("same bits", "yes" if same == "same" else "other bits, or run.sh hasn't compared them", yes(same == "same")),
                Check("stops as the first run did", f"after step {twin.last}, flags 0x{twin.flags:x}" if twin else "that one goes on", yes(twin == stop and b.exists() and a.exists() and a.read_bytes() == b.read_bytes()))]
        if biased:
            a, b = (texts(folder / k) for k in ("steps", mode))
            out.append(Check("same files of PLUMED", f"{len(a)} files", yes(a and a == b)))
        return Result(f"{name} {mode}", f"stops after step {stop.last}", out)
    out.append(Check("stops where the run does that writes every step", f"that one in step {twin.step}" if twin else "that one goes on", {"steps": (stop.step - twin.step, 10)} if twin else yes(False)))
    room = apart = 0.0
    if state is not None:
        s = system(d, case / "steps.tpr")
        c, room, apart = silent_part(s, case / "steps.tpr", folder / "steps/run.trr", state, pair_lists(d), biased)
        out.append(c)
    else:                                                          # V79.1 opens its files for good with the first output; a run that stops before that leaves none, whatever its message says about run_stop.trr
        left = sorted(p.name for p in d.glob("run*"))
        out.append(Check("last good state", f"none, though there are {' '.join(left)}" if left else "none: the run has stopped before its first output, and V79.1 leaves no files then", yes(not left)))
    return Result(f"{name} {mode}", f"stops after step {stop.last}, without a frame", out + unseen(case, folder, stop.last, room, apart, stopped=True))


def reach_of(path, frame):
    """How far apart the pull groups are in a frame, as shares of the distance at which GROMACS ends the run."""
    s = judge.System(path)
    judge.frame(s, frame)
    return [k for p in s.step.extras for k in getattr(p, "reach", ())]


def ends_before(state, ir):
    """The steps of the frames that a run has to have written before it stops with this last good state. One of the very step of this state may be there or not: it needs forces that perhaps can't be calculated."""
    return list(range(ir.init_step, state["step"], ir.out["nstxout"])) if state else []


def stopped(name, kit, folder, mode, codes):
    """A run that has to stop (STOPS): for that reason and no other, with exit code 1, and with its last good state on the disk. FP64 goes on from this state and has to end within 10 steps of the program and
    for the same reason. A fixed step won't do: after some hundred steps each card has a path of its own (no_atom_reference on 25 December 2026: step 571 on one card, 2599 on another, and FP64 ends in the
    same two steps from their states). The state may be the one of the very step that can't be made, but then the limit was not passed one step earlier (follow.late).
    What the program wrote until then is judged as usual, and in none of these frames the pull groups may be too far apart already."""
    d, (why, allowed), at = folder / mode, STOPS.get((name, mode), FAR), gave_up(folder / mode)
    checks = [Check("stops for the reason that it has to", f"in step {at.step}: {at.why}; exit code {codes}, flags 0x{at.flags:x}" if at else f"no reason given, exit code {codes}", yes(at and why in at.why and codes == [1] and at.flags in allowed))]
    s = system(d, kit / "cases" / name / f"{MODES[mode]}.tpr")
    s.planned(pair_lists(d))
    fr = [f for f in files.read_trr(d / "run.trr") if f["x"] is not None] if (d / "run.trr").exists() else []
    en = {int(e["step"]): e for e in files.read_edr(d / "run.edr")} if (d / "run.edr").exists() else {}
    end = last_good(d)
    over = follow.late(judge.System(kit / "cases" / name / f"{MODES[mode]}.tpr"), end) if end else ""
    checks.append(Check("last good state", f"step {end['step']}" + (f"; the run should have ended before: {over}" if over else "") if end else "none written", yes(end and not over)))
    if end and at:
        checks.append(fp64_ends(judge.System(kit / "cases" / name / f"{MODES[mode]}.tpr"), end, at, why))
    if not fr:
        return Result(f"{name} {mode}", "stops", [*checks, Check("frames until then", "none", yes(False))])
    recs, reach = [], [0.0]
    if (name, mode) not in STOPS:                                  # a run that should have gone on: nothing may be missing until then
        n, want, got = s.t.ir.out["nstxout"], ends_before(end, s.t.ir), [f["step"] for f in fr]
        checks.append(Check("all frames until then", f"{sum(k in want for k in got)} of {len(want)}, each {n} steps, and energies for {sum(k in en for k in want)}", yes(bool(want) and [k for k in got if k != end["step"]] == want and all(k in en for k in want))))
    for f in fr:
        recs.append(judge.frame(s, f, energies=en.get(f["step"])))
        reach += [k for p in s.step.extras for k in getattr(p, "reach", ())]
    if len(reach) > 1:
        checks.append(Check("pull groups in the frames", f"at most {max(reach):.3f} of the distance at which GROMACS ends the run", {"distance": (max(reach), 1.0)}))
    return Result(f"{name} {mode}", "stops as it has to", checks + judge.verdict(s, recs))


def later(name, kit, folder):
    """The frames of a long run, each by itself."""
    d = folder / "later"
    s = system(d, kit / "cases" / name / "later.tpr")
    s.planned(pair_lists(d))
    fr, en = [f for f in files.read_trr(d / "run.trr") if f["x"] is not None], {int(e["step"]): e for e in files.read_edr(d / "run.edr")}
    if not fr or any(f[k] is None or not np.isfinite(f[k]).all() for f in fr for k in ("x", "v", "f")):
        return lost(name, "later", "no frames, or numbers that aren't finite")
    recs = [judge.frame(s, f, energies=en.get(f["step"])) for f in fr]
    said, gaps = path_line(d, "GMX5X_PATH_END ", last=True), {b["step"] - a["step"] for a, b in zip(fr[:-1], fr[1:])}
    more = [Check("all frames are there", f"{len(fr)}, the last one at step {fr[-1]['step']} of {s.t.ir.nsteps}", {"steps missing": (s.t.ir.nsteps - fr[-1]["step"], 0), "different gaps": (len(gaps), 1)}),
            Check("energies of each frame", f"{sum('energy' in r for r in recs)} of {len(fr)}", {"missing": (sum(f["step"] not in en for f in fr), 0)})]
    if (d / "run.log").exists():
        more.append(Check("came to its end", said[:200] or "no line GMX5X_PATH_END", yes("flags=0x0" in said.split())))
    return judge.report(s, recs, f"{name} later", extra=more)


def compressed(path):
    """The frames of an .xtc file, as gmx dump shows them: [(step, time, precision, box, positions)]."""
    if not os.environ.get("GMX"):
        raise files.FileError(f"{path}: the judge needs GMX=.../gmx to read it")
    r, out = subprocess.run([os.environ["GMX"], "-quiet", "dump", "-f", str(path)], capture_output=True, text=True), []
    for part in re.split(r"\n.* frame \d+:\n", "\n" + r.stdout)[1:]:
        m = re.search(r"natoms=\s*(\d+)\s+step=\s*(-?\d+)\s+time=\s*(\S+)\s+prec=\s*(\S+)", part)
        L, x = (np.array([w.split(",") for w in re.findall(r"^ *" + k + r"\[ *\d+\]=\{([^}]*)\}", part, re.M)], dtype=float) for k in ("box", "x"))
        if not m or len(x) != int(m[1]) or L.shape != (3, 3):
            raise files.FileError(f"{path}: gmx dump shows a frame that the judge can't read")
        out.append((files.whole(int(m[2])), float(m[3]), float(m[4]), L, x))
    if r.returncode:
        raise files.FileError(f"{path}: gmx dump says {r.stderr.strip()[-200:]}")
    return out


def printed(log):
    """The energies in mdrun's log: [(step, {name: value})], and for the averages at the end (steps, steps in the averages, {name: value})."""
    text, out = log.read_text(errors="replace"), []
    for m in re.finditer(r"\n +Step +Time\n +(\d+) +\S+\n\n   Energies \(kJ/mol\)\n((?:.+\n)+)|\n\tStatistics over (\d+) steps using (\d+) frames\n\n   Energies \(kJ/mol\)\n((?:.+\n)+)", text):
        rows = (m[2] or m[5]).split("\n")
        cut = [[w[k : k + 15].strip() for k in range(0, len(w), 15)] for w in rows if w]
        have = {{"Pressure (bar)": "Pressure", "Pres. DC (bar)": "Pres. DC"}.get(k, k): float(v) for a, b in zip(cut[::2], cut[1::2]) for k, v in zip(a, b)}
        out.append((int(m[1]), have) if m[1] else (int(m[3]), int(m[4]), have))
    return out


def appended(d, ir, last):
    """The files of the pulling after the launcher's second start: a line for every multiple of their interval up to the last checkpoint, each of them once and in order."""
    out = []
    for k, every in (("pullx", ir.pull.nstxout), ("pullf", ir.pull.nstfout)) if ir.pull else ():
        if not (d / f"run_{k}.xvg").exists():
            out.append(Check(f"its file {k}", "missing", yes(False)))
            continue
        have = [round((r[0] - ir.init_t) / ir.dt) for r in files.read_xvg(d / f"run_{k}.xvg")[1]]
        want = [s for s in range(ir.init_step, (last or 0) + 1) if s % every == 0]
        first = next((i for i, (a, b) in enumerate(zip(have, want)) if a != b), min(len(have), len(want)))
        out.append(Check(f"its file {k}", f"{len(have)} lines" if have == want else f"{len(have)} lines instead of {len(want)}, line {first + 1} is the first wrong one", yes(have == want)))
    return out


def both_stopped(name, kit, folder, d, ends, blocks):
    """cut with a system that can't make 5,000 steps: in tug a constant force pulls two groups beyond 0.49 of the box, on a V100 in step 1209. Both runs have to stop there with the same last state, and FP64 has to end
    from that state as well (follow.end), but not before it (follow.late)."""
    system_ = lambda: judge.System(kit / "cases" / name / "cut.tpr")
    a, b = ends
    why, (p, q), state = next((k for k, flags in REASONS.items() if k in a.why and a.flags in flags), None), (k / "run_stop.trr" for k in (d / "through", d)), last_good(d)
    out = [Check("both runs stop by themselves", f"in steps {a.step} and {b.step}: {a.why}", yes(why and a == b)),
           Check("the same last good state", f"step {state['step']}" if state else "none written", yes(state and state["step"] == a.last and p.exists() and p.read_bytes() == q.read_bytes()))]
    if state and why:
        over = follow.late(system_(), state)
        out += [Check("and not later than they have to", over or "the state is still a good one", yes(not over)), fp64_ends(system_(), state, a, why)]
    first, second = blocks
    return out + [Check("the same energies in the log", f"{len(first)} and {len(second)} blocks", yes(first and first == second and all(len(k) == 2 and k[0] <= a.last for k in first)))]


def counted_anew(a, b, ir, at):
    """GROMACS writes the history of the energies into a checkpoint only if it holds a sum (fileio/checkpoint.cpp). A run that goes on from a checkpoint in front of the first step with energies has forgotten how many
    steps it had made by then, so the first record after it says so many steps less (far_ahead on a V100: 301 instead of 354), and so does the line above the averages in the log (4948 instead of 5001). The averages
    themselves are the same, as is everything else in the two files. Returns the number of steps and a text if that is all, or None."""
    S, gone = ([], []), at - ir.init_step
    if not all((k / "run.edr").exists() for k in (a, b)) or any(k % ir.out["nstcalcenergy"] == 0 for k in range(ir.init_step, at)):
        return None
    p, q = (files.read_edr(k / "run.edr", s) for k, s in zip((a, b), S))
    i = next((i for i, k in enumerate(S[0]) if k[0] > at), None)
    if i is None or repr(p) != repr(q) or repr([(*k[:2], k[2] - gone * (j == i), *k[3:]) for j, k in enumerate(S[0])]) != repr(S[1]):
        return None
    return gone, f"only the number of steps in the record of step {S[0][i][0]}, {S[1][i][2]} instead of {S[0][i][2]}: the {gone} steps in front of the checkpoint, which has no step with energies before it"


def other_plans(a, b, ir):
    """After it has written a checkpoint the loop also looks at the box at the next end of an epoch. So if the box changes by more than 2 %, the steps in which a run makes new plans depend on the steps at which it has
    written checkpoints, and mdrun writes these by the clock. From the first step on in which only one of two runs has new plans they have other lists and other last bits (pr_semi and skew on a V100, which wrote none
    in one run and many in the other; on the emulator a run that is cut off has the bits of one that wrote the same checkpoints). Up to that step everything has to be the same. Returns checks."""
    A, B = ({int(n) for n in re.findall(r"^GMX5X_V79 step (\d+): new plans for a box of ", (k / "run.log").read_text(errors="replace"), re.M)} for k in (a, b))
    if not ir.epc or A == B:                                       # a box that doesn't change gives no reason for new plans
        return []
    s0, bad, n = min(A ^ B), [], 0
    F, G = ({f["step"]: f for f in files.read_trr(k / "run.trr")} for k in (a, b))
    for s in sorted(k for k in F if k <= s0):                      # the forces of that step are the first ones with the new plans
        n += 1
        if s not in G or any((F[s][k] is None) != (G[s][k] is None) or F[s][k] is not None and not np.array_equal(F[s][k], G[s][k]) for k in ("x", "v", "box", *["f"] * (s < s0))):
            bad.append(f"frame {s}")
    for what, p, q in ([("compressed frame", *(compressed(k / "run.xtc") for k in (a, b)))] if (a / "run.xtc").exists() else []) + [("record", *([(k["step"], k) for k in files.read_edr(d / "run.edr")] for d in (a, b)))]:
        p, q = ([k for k in w if k[0] < s0 + (what != "record")] for w in (p, q))
        n += len(p)
        bad += [f"{what} {int(k[0])}" for k, m in zip(p, q) if repr(k) != repr(m)] + ["other numbers of them"] * (len(p) != len(q))
    return [Check("the same until the box got other plans", f"new plans in step{'s' * (len(A) != 1)} {', '.join(map(str, sorted(A))) or 'none'} without, {', '.join(map(str, sorted(B))) or 'none'} with checkpoints; {n} frames and records up to step {s0}"
                  + (f", other ones: {', '.join(bad[:4])}" if bad else " have the same bits"), yes(n and not bad))]


def cut_off(name, kit, folder, same):
    """The run called cut: killed on the way and gone on from its last checkpoint. run.sh has compared its files with those of the run that went through; the logs hold other times, so their energies are compared here."""
    d, ir = folder / "cut", tpr.read(kit / "cases" / name / "cut.tpr").ir
    if gone := [str(p.relative_to(folder)) for p in (d / "run.log", d / "through/run.log") if not p.exists()]:
        return lost(name, "cut", f"missing: {', '.join(gone)}")
    log, a, b = (d / "run.log").read_text(errors="replace"), printed(d / "through/run.log"), printed(d / "run.log")
    before, last, again = log.partition("Restarting from checkpoint")[0], ir.init_step + ir.nsteps, log.count("Restarting from checkpoint")
    at = [int(w) for w in re.findall(r"^Writing checkpoint, step (-?\d+)", before, re.M)]
    others = " ".join((d / "other.txt").read_text().split()) if (d / "other.txt").exists() else "run.sh hasn't compared them"
    first = next((f"block {i + 1}: {p[0]} and {q[0]}" for i, (p, q) in enumerate(zip(a, b)) if p != q), f"{len(a)} and {len(b)} blocks") if a != b else f"{len(a)} blocks"
    end, old, said = [k for k in a if len(k) == 3], (kit / "cases" / name / "takeover").exists(), path_line(d)
    ends, begun = (gave_up(d / "through"), gave_up(d)), at[-1] if at else ir.init_step
    if any(ends) and not old:
        last = min(k.step for k in ends if k)
    plans = other_plans(d / "through", d, ir) if same == "other" and not old and "trr" in others.split() else []
    changed = (d / "ended.txt").read_text().split() if (d / "ended.txt").exists() else None
    out = [Check("killed on the way", f"went on from the checkpoint of step {at[-1] if at else '?'}; first step {ir.init_step}, last step {last}", yes(at and again == 1 and ir.init_step < at[-1] < last)),
           Check("V78's loop did the run" if old else "the engine did the run", said[:160] or "no line GMX5X_PATH in the log: GROMACS itself did it", yes(said and ("loop=" in said) != old))]
    if all(ends) and not old:
        return Result(f"{name} cut", f"stops after step {ends[0].last}", out + [Check("the same files as without the interruption", "same bytes" if same == "same" else f"other bytes: {others}", yes(same == "same"))]
                      + both_stopped(name, kit, folder, d, ends, (a, b)))
    if (old or plans) and same != "same":
        out += plans + same_places(d / "through", d, begun)
        a, b = ([(*k[:-1], sorted(k[-1])) for k in w] for w in (a, b))
        first = f"{len(a)} and {len(b)} blocks"
    else:
        less = counted_anew(d / "through", d, ir, begun) if others == "edr" and same == "other" else None
        out.append(Check("the same files as without the interruption", "same bytes" if same == "same" else f"other bytes: {others}" + (f", {less[1]}" if less else ""), yes(same == "same" or less)))
        if less and end and a[:-1] == b[:-1] and b[-1] == (a[-1][0] - less[0], *a[-1][1:]):
            a, first = b, f"{len(b)} blocks, the averages over {less[0]} steps less"
    if not old:
        out.append(Check("started once more after its end", "run.sh hasn't tried it" if changed is None else f"changed: {' '.join(changed)}" if changed else "no file changes", yes(changed == [])))
    return Result(f"{name} cut", f"{ir.nsteps} steps", out + [Check("the same blocks in the log" if (old or plans) and same != "same" else "the same energies and averages in the log", first, yes(a == b and len(end) == 1 and end[0][0] == ir.nsteps + 1)), *last_step(name, kit, d)])


def last_step(name, kit, d):
    """The last step of a run with thousands of them, against FP64. Nothing else in the mode cut looks at the forces so late: its frames hold positions, velocities and forces of different steps. But the last checkpoint has the
    positions, velocities and box of the last step, and the last record the energies and the pressure that the program has found for them, after all the new plans that it has made on the way. Returns checks."""
    what = "the last step against FP64"
    if gone := [k for k in ("run.cpt", "run.edr") if not (d / k).exists()]:
        return [Check(what, f"missing: {', '.join(gone)}", yes(False))]
    c, e = files.read_state(d / "run.cpt"), files.read_edr(d / "run.edr")[-1]
    if c["step"] != e["step"]:
        return [Check(what, f"the last checkpoint is of step {c['step']}, the last record of step {e['step']}", yes(False))]
    s = system(d, kit / "cases" / name / "cut.tpr")
    q = s.step
    if q.epc == "parrinello-rahman":
        q.bv, q.pprev = (c[k].astype(float) for k in ("box_v", "pres_prev"))
    if q.extras and c.get("pull_com_prev_step") is not None:
        p = q.extras[0]
        p.seen = {c["step"] - 1: {g: a for g, a in enumerate(c["pull_com_prev_step"]) if len(p.p.groups[g].atoms)}}
    L = c["box"].astype(float)
    rec = judge.frame(s, {"step": c["step"], "t": c["t"], "x": c["x"].astype(float), "v": c["v"].astype(float), "box": np.diag(L) if np.ndim(s.S["box"]) == 1 else L, "f": None}, energies=e, ek=c["ekinh"].astype(float) if "ekinh" in c else None)
    if "energy" not in rec:
        return [Check(what, f"step {c['step']}: the checkpoint doesn't tell the kinetic energy that the thermostat needs", yes(False))]
    return [k._replace(name=f"{what}: {k.name}") for k in judge.verdict(s, [rec])]


def same_places(a, b, at):
    """Two runs whose bits have parted, b with an interruption in step at. The files have to hold the same frames, records and sums, each of them once, and the conserved energy must not jump where b went on."""
    out, S = [], ([], [])
    if (a / "run.xtc").exists():
        p, q = ([(*f[:3], f[4].shape) for f in compressed(d / "run.xtc")] if (d / "run.xtc").exists() else None for d in (a, b))
        out.append(Check("the same compressed frames", f"{len(p)} and {len(q or ())}, steps {', '.join(str(k[0]) for k in (q or ())[-2:])} at the end", yes(p == q)))
    if any((d / "run.trr").exists() for d in (a, b)):              # V78's loop writes none
        p, q = ([(f["step"], f["t"], *(f[k] is not None for k in ("x", "v", "f"))) for f in files.read_trr(d / "run.trr")] if (d / "run.trr").exists() else [] for d in (a, b))
        out.append(Check("the same frames", f"{len(p)} and {len(q)}" + (f", first other one: step {next(iter({k[0] for k in set(p) ^ set(q)}), '?')}" if p != q else ""), yes(p == q)))
    p, q = (files.read_edr(d / "run.edr", s) for d, s in zip((a, b), S))
    out.append(Check("the same records of the energies", f"{len(p)} and {len(q)}", yes([(r["step"], r["t"], sorted(r)) for r in p] == [(r["step"], r["t"], sorted(r)) for r in q])))
    out.append(Check("sums over the same steps", f"{sum(k[1] for k in S[1])} values in {sum(k[2] for k in S[1])} steps", yes([k[:3] for k in S[0]] == [k[:3] for k in S[1]])))
    if len(p) < 3 or len(q) < 3 or any("Conserved En." not in r for r in p + q):
        return out + [Check("the conserved energy goes on", f"{len(p)} and {len(q)} records", yes(False))]
    E, F = (np.array([r["Conserved En."] for r in w]) for w in (p, q))
    j = max(1, int(np.searchsorted([r["step"] for r in q], at + 1)))                       # the first record after the stop
    return out + [Check("the conserved energy goes on", f"changes by {F[min(j, len(F) - 1)] - F[min(j, len(F) - 1) - 1]:.2f} kJ/mol over the stop, by {np.abs(np.diff(E)).max():.2f} at most from record to record without one",
                        {"kJ/mol": (F[min(j, len(F) - 1)] - F[min(j, len(F) - 1) - 1], 3 * np.abs(np.diff(E)).max())})]


def own_intervals(name, kit, folder):
    """The run called files. In production each kind of output has an interval of its own, and most steps have none. Do the right steps stand in each file, with the right times, and in the compressed one the right
    beads? Do the sums in the energy file, from which gmx energy takes its averages, hold the steps that nstcalcenergy asks for, and no others? Compared with the run called energies, which has everything in every
    step and is judged by itself. The two don't round alike, so a number may be off by 5 % of what a single step changes in it at most; a frame of the step before is off by all of that."""
    d, e, case = folder / "files", folder / "energies", kit / "cases" / name
    if gone := [f"{p.parent.name}/{p.name}" for p in (e / "run.trr", e / "run.edr", *(d / f"run.{k}" for k in ("trr", "edr", "xtc", "log"))) if not p.exists()]:
        return lost(name, "files", f"missing: {', '.join(gone)}")
    s = system(e, case / "energies.tpr")
    t, sums, kinds = tpr.read(case / "files.tpr"), [], ("x", "v", "f")
    ir, o = t.ir, t.ir.out
    whole, every, last_ = {f["step"]: f for f in files.read_trr(e / "run.trr")}, {int(r["step"]): r for r in files.read_edr(e / "run.edr")}, ir.init_step + ir.nsteps
    steps = range(ir.init_step, (min(last_, max(whole, default=last_)) if (case / "plumed.dat").exists() else last_) + 1)         # PLUMED may end a run early; whether it was right to do so shows in energies
    if any(k not in whole or k not in every for k in steps):
        return lost(name, "files", "the run called energies has other steps")
    near_ = lambda a, L: near(a, rows(L))
    change = {k: max(np.abs(near_(whole[a + 1][k] - whole[a][k], whole[a]["box"]) if k == "x" else whole[a + 1][k] - whole[a][k]).max() for a in steps[:-1]) for k in kinds}
    out, share, apart = [], dict.fromkeys(kinds, 0.0), 0.0

    def due(key):
        return [k for k in steps if o[key] > 0 and k % o[key] == 0]

    def add(what, text, wrong, **more):
        out.append(Check(what, text + (f"; wrong: {'; '.join(wrong[:3])}" if wrong else ""), {"wrong": (len(wrong), 0), **more}))
    # frames
    have, want = [(f["step"], "".join(k for k in kinds if f[k] is not None)) for f in files.read_trr(d / "run.trr")], {}
    for key, k in (("nstxout", "x"), ("nstvout", "v"), ("nstfout", "f")):
        for a in due(key):
            want[a] = want.get(a, "") + k
    wrong, boxes = [f"step {a} has {b or 'nothing'}" for a, b in have if (a, b) not in want.items()] + [f"step {a} lacks {b}" for a, b in sorted(want.items()) if (a, b) not in have], 0.0
    wrong += ["the steps aren't in order"] if [a for a, _ in have] != sorted({a for a, _ in have}) else []
    for f in files.read_trr(d / "run.trr"):
        a = whole.get(f["step"])
        for k in kinds if a else ():
            if f[k] is not None:
                off = float(np.abs(near_(f[k] - a[k], a["box"]) if k == "x" else f[k] - a[k]).max())
                share[k] = max(share[k], off and (off / (0.05 * float(change[k])) if change[k] else np.inf))          # a lone bead: nothing changes, and nothing may be off
                apart = np.maximum(apart, np.minimum(np.abs(near_(f[k] - a[k], a["box"])).max(1), 0.05 * change[k])) if k == "x" else apart
        boxes = max(boxes, float((np.abs(np.asarray(f["box"]) - a["box"]) / np.max(a["box"])).max()) if a else 0.0)
    add("frames at intervals of their own", f"{len(have)} frames, x v f off by {', '.join(f'{100 * share[k]:.2g}' for k in kinds)} % of the limit", wrong, **{k: (share[k], 1) for k in kinds}, box=(boxes, 2e-6))
    # the pulling and PLUMED
    far = 2 * 0.05 * share["x"] * change["x"]
    out += judge.without_frames(t, columns(case / "energies.tpr", whole[steps[0]]) if ir.pull else None, e, d, d if (case / "plumed.dat").exists() else None, steps[-1], far, share=0.05, card=on_card(d),
                                loose=shaken(case, "energies.tpr", e, steps[-1], apart))
    # compressed frames
    beads, fr, worst, wrong = np.flatnonzero(t.group["xtc"] == 0), compressed(d / "run.xtc"), 0.0, []
    fine = o["x-compression-precision"] if len(beads) > 9 else -1                                  # the format compresses nothing below ten beads and says so with -1
    if [f[0] for f in fr] != due("nstxout-compressed"):
        wrong.append(f"steps {[f[0] for f in fr]} instead of {due('nstxout-compressed')}")
    for a, time_, prec, L, x in fr:
        if len(x) != len(beads) or a not in whole or prec != fine:
            wrong.append(f"step {a}: {len(x)} beads instead of {len(beads)}, 1/{prec:g} nm instead of 1/{fine:g} nm")
            continue
        w, now = whole[a], ir.init_t + a * ir.dt
        worst = max(worst, float(np.abs(near_(x - w["x"][beads], w["box"])).max() / (max(0.0, 0.5 / prec) + 0.05 * change["x"] + 1e-5 * max(1.0, np.abs(x).max()))), float(np.abs(L - rows(w["box"])).max() / (1e-5 * np.max(w["box"]))),
                    abs(time_ - now) / (1e-6 * abs(now) + 1e-9))
    add("compressed frames", f"{len(fr)} frames of {len(beads)} beads, {100 * worst:.0f} % of the limit", wrong, **{"share of the limit": (worst, 1)})
    # energies
    terms = [k for k in every[steps[0]] if k not in ("step", "t")]
    jump, V = {k: 0.05 * max(abs(every[a + 1][k] - every[a][k]) for a in steps[:-1]) for k in terms}, abs(np.linalg.det(rows(whole[steps[0]]["box"])))
    room = {k: jump[k] + judge.room_for(s, k, max((every[a][k] for a in steps), key=abs), *s.limits(V), V) for k in terms}
    room = {k: v + (2e-6 * max(abs(every[a][k]) for a in steps) if k.startswith("Box-") or k in ("Volume", "Density") else 0.0) for k, v in room.items()}
    got, wrong, worst, means, before = files.read_edr(d / "run.edr", sums), [], (0.0, ""), (0.0, ""), steps[0] - 1
    want = sorted({*due("nstenergy"), steps[-1]})
    if [int(r["step"]) for r in got] != want:
        wrong.append(f"records of steps {[int(r['step']) for r in got]} instead of {want}")
    for r, (a, n, count, S) in zip(got, sums):
        if a not in every or set(r) != {*terms, "step", "t"}:
            wrong.append(f"step {a}: other terms than in the other run")
            continue
        worst = max(worst, max((abs(r[k] - every[a][k]) / room[k], k) for k in terms))
        at = [k for k in range(before + 1, a + 1) if k % o["nstcalcenergy"] == 0]
        if n != (len(at) if len(at) > 1 else 0) or count != a - before:
            wrong.append(f"step {a}: sums over {n} of {count} steps instead of {len(at)} of {a - before}")
        elif n:
            T = {k: np.array([every[b][k] for b in at]) for k in terms}
            for k in terms:
                m = T[k].mean()
                means = max(means, (abs(S[k][0] / n - m) / (room[k] + 1e-6 * abs(m)), f"mean of {k}, step {a}"),
                            (abs(S[k][1] - ((T[k] - m) ** 2).sum()) / (2 * room[k] * np.abs(T[k] - m).sum() + n * (room[k] + 1e-6 * abs(m)) ** 2 + 1e-6 * S[k][1] + 1e-30), f"deviations of {k}, step {a}"))
        before = a
    add("energies at an interval of their own", f"{len(got)} records, {100 * worst[0]:.0f} % of the limit ({worst[1]}); sums over the steps since the last one: {100 * means[0]:.0f} % ({means[1]})", wrong,
        **{"share of the limit": (worst[0], 1), "sums": (means[0], 1)})
    # the log
    blocks, wrong, worst, last = printed(d / "run.log"), [], (0.0, ""), None
    want = sorted({steps[0], *due("nstlog"), steps[-1]})
    if [b[0] for b in blocks if len(b) == 2] != want:
        wrong.append(f"steps {[b[0] for b in blocks if len(b) == 2]} instead of {want}")
    for b in blocks:
        at = [b[0]] if len(b) == 2 else due("nstcalcenergy")
        if len(b) == 3:
            last = b
            if b[:2] != (len(steps), len(at)):
                wrong.append(f"averages of {b[1]} in {b[0]} steps instead of {len(at)} in {len(steps)}")
        for k in b[-1] if all(a in every for a in at) else ():
            if k in terms:
                m = np.mean([every[a][k] for a in at])
                worst = max(worst, (abs(b[-1][k] - m) / (room[k] + 1e-5 * abs(m)), f"{k}, {'averages' if len(b) == 3 else f'step {b[0]}'}"))
    if last is None or "Potential" not in last[-1]:
        wrong.append("no averages")
    add("energies in the log", f"{len(blocks)} blocks, {100 * worst[0]:.0f} % of the limit ({worst[1]})", wrong, **{"share of the limit": (worst[0], 1)})
    out.append(clocks(ir, [d / "run.trr"], [d / "run.edr"]))
    if (d / "run.gro").exists():                                   # velocities of virtual sites are up to date only in steps that write velocities, in GROMACS as well (STOCK_FACTS.md, 35)
        out.append(last_structure(d / "run.gro", whole[steps[-1]], slice(None) if steps[-1] in due("nstvout") or not s.S["sites"].any else ~s.S["sites"].is_site, (0.05 * change["x"], 0.05 * change["v"], 2e-6 * np.max(whole[steps[-1]]["box"]))))
    said = path_line(d)
    out.append(Check("the engine did the run", said[:160] or "no line GMX5X_PATH in the log: GROMACS itself did it", yes("loop=" in said)))
    return Result(f"{name} files", f"{len(steps) - 1} steps, {t.natoms} beads", out)


def same_pulling(a, b):
    """The pull files of a run (b, perhaps in parts) with the same trajectory as another one (a): every line of a has to be there, and no other one. None if the program wrote none."""
    n, bad = 0, []
    for k in ("pullx", "pullf"):
        parts = [p for p in [b / f"run_{k}.xvg", *sorted(b.glob(f"run.part*_{k}.xvg"))] if p.exists()]
        if not (a / f"run_{k}.xvg").exists():
            if parts:
                bad.append(f"run_{k}.xvg: only in one of the runs")
            continue
        whole, mine = ([w for p in q for w in p.read_text().split("\n") if w and w[0] not in "#@"] for q in ([a / f"run_{k}.xvg"], parts))
        n += len(whole)
        bad += [f"{k}: {w[:60]!r} in one run only" for w in sorted(set(whole) ^ set(mine))]
    return Check("same files of the pulling", f"{n} lines" + (f"; {len(bad)} differ, first: {bad[0]}" if bad else ""), {"lines that differ": (len(bad), 0)}) if n or bad else None


def why_other_bits(case, d):
    """Reasons for which a run that was stopped may lawfully have other last bits than one that wasn't (contract, section 8.6; V79.1's user guide). "" means that somebody has to look."""
    script, every, at = (case / "plumed.dat").read_text() if (case / "plumed.dat").exists() else "", judge.searches(path_line(d)), tpr.read(case / "steps.tpr").ir.init_step + int((case / "half").read_text())
    return "; ".join([f"step {at} lies between two searches, which come every {every} steps"] * bool(every and at % every) + ["PLUMED reads its hills from files with rounded digits"] * bool(re.search(r"\b(PB)?METAD\b|\bOPES_", script))
                     + ["PLUMED makes its lists of contacts anew after the stop"] * ("NL_STRIDE" in script))


@functools.lru_cache(maxsize=32)
def first_step(path):
    return tpr.read(path).ir.init_step


def by_mode(name, kit, folder, m, same, expect):
    """The verdict on one run. same: what run.sh found when it compared the files with those of the run called steps."""
    files.FIRST = first_step(kit / "cases" / name / f"{MODES.get(m, 'energies')}.tpr")            # frames are read before a System is made, or without any. Up to version 16 the runs before had to set it
    if m in ("quiet", "aged", "later"):
        if not (folder / m / "run.trr").exists():
            return lost(name, m, "no trajectory")
        return later(name, kit, folder) if m == "later" else quiet(name, kit, folder, m)
    if m == "files":
        return own_intervals(name, kit, folder)
    if m == "cut":
        return cut_off(name, kit, folder, same)
    if m in ("repeat", "single") or (m in ("restart", "silent", "room") and same == "same"):
        a, b = (folder / k / "run.trr" for k in ("quiet" if m == "single" else "steps", m))
        w = None if same == "same" else frames_equal(files.read_trr(a), files.read_trr(b)) or other_steps(a, b) if a.exists() and b.exists() else "no trajectory"
        if w and m == "repeat" and a.exists() and b.exists() and (big := too_strong(judge.System(kit / "cases" / name / "steps.tpr"), files.read_trr(a), files.read_trr(b), ",together" in path_line(a.parent) + path_line(b.parent))):
            OTHER_BITS[f"{name}-{m}"] = big
            print(f"NOTE {name} repeat: other bits than in the first run, as the contract allows (section 8.6): in step {big['first_other_step']} the forces on {big['beads_that_differ']} of {big['of_beads']} beads: "
                  + "; ".join(f"bead {w['bead']} {w['component']} {w['whole_force']:.0f} kJ/mol/nm in all, Lennard-Jones {w['lennard_jones']:.0f}, a partial sum can reach {w['largest_partial_sum']:.0f}, difference {w['difference']:.2g} "
                              f"(rounding allows {w['rounding_allows']:.2g})" for w in big["forces"][:3]) + ". So every step of it was judged")
            return one_run(name, kit, folder, m)
        lawful = order_of_threads(folder) if w and m == "single" else None
        if lawful:
            OTHER_BITS[f"{name}-{m}"] = lawful
            print(f"NOTE {name} single: other bits than quiet, as the contract allows (section 8.6): the same until step {lawful['same_until_step']}, a force of {lawful['largest_force']:.0f} kJ/mol/nm in step {lawful['in_step']}, and in step "
                  f"{lawful['first_other_step']} {lawful['beads_that_differ']} of {lawful['of_beads']} beads differ, by up to {lawful['largest_difference_nm']:.2g} nm and {lawful['largest_difference_nm_per_ps']:.2g} nm/ps. So it was judged like quiet")
        r = quiet(name, kit, folder, m) if lawful else Result(f"{name} {m}", w or "the same bits", [Check("same bits", w or "yes", yes(w is None))])
        if m == "room":
            r.checks.append(went_back(folder / m))
        if m == "silent":
            case = kit / "cases" / name
            r.checks.extend(unseen(case, folder, tpr.read(case / "silent.tpr").ir.init_step + int((case / "half").read_text()), 0.0, 0.0))
        elif m != "restart" and (kit / "cases" / name / "plumed.dat").exists():
            a, b = (texts(folder / k) for k in ("steps", m))
            w = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
            r.checks.append(Check("same files of PLUMED", f"other lines in {' '.join(w)}" if w else f"{len(a)} files", yes(a and not w)))
        pulls = same_pulling(folder / ("quiet" if m == "single" else "steps"), folder / m) if (w is None or lawful) and m != "silent" else None          # silent: its first part may have had other settings
        r.checks.extend([pulls] if pulls else [])
        return r
    r = one_run(name, kit, folder, m)
    if m == "room":
        r.checks.append(went_back(folder / m))
    if m == "silent" and r.ok and any(c.name == AFTER_SILENCE and "tilted box" in c.text for c in r.checks):
        print(f"NOTE {name} silent: right, but not the same bits as with output, which the contract promises where all forces are on the grid")
    if m in ("restart", "room") and r.ok:                          # right, but the contract asks for the same bits; new plans for a box that has changed may use another mesh, though
        more = sorted((folder / m).glob("run.part*.trr")) or [folder / m / "run.trr"]
        w = frames_equal(files.read_trr(folder / "steps/run.trr"), files.read_trr(more[-1])) if more[-1].exists() else None
        if w:
            why = why_other_bits(kit / "cases" / name, folder / m) if m == "restart" else "new plans"
            print(f"NOTE {name} {m}: right at every step, but not the same bits as {'without a stop' if m == 'restart' else 'without a full list'}: {w}. {f'As it may be: {why}' if why else 'NOT EXPLAINED'}")
    return r


def last_words(d):
    w = [v.strip() for v in (d / "out.txt").read_text(errors="replace").split("\n") if v.strip()] if (d / "out.txt").exists() else []
    return next((v for v in w if v.startswith(("stopped:", "refused:")) or "GMX5X_V79 STOP" in v or "GMX5X_V79 REFUSE" in v or "Fatal error" in v), w[-1] if w else "none")[:300]


def refusals_in(d):
    """What a run said when it refused its input, each message in one line: mdrun breaks them into lines."""
    text = (d / "out.txt").read_text(errors="replace") if (d / "out.txt").exists() else ""
    return [" ".join(text[m.start():].split("For more information")[0].split("\n\n")[0].split()) for m in re.finditer(r"(?mi)^.*refus.*$", text) if "refus" in re.sub(r"\S*/\S*", "", m[0]).lower()]      # not in the name of a file


def written(d):
    return [p.name for p in d.iterdir() if p.suffix in (".trr", ".xtc", ".cpt", ".edr", ".gro") and p.stat().st_size]


CRASH = (124, 134, 137, 139)                                         # out of time, or killed by a signal: no refusal, whatever it wrote
MINIMIZERS = ("steep",)      # refused by orion_v79_md; gmx mdrun hands them to GROMACS' own code, as V79's user guide says


def refusal(out, name):
    """An input that must be refused: an exit code other than 0, the reason in a line of the engine, no trajectory and no checkpoint. If GROMACS breaks off by itself, nobody knows what the engine would have done."""
    d = out / "refused" / name
    line = [w for w in (out / "runs.txt").read_text().split("\n") if w.startswith(f"refused {name} exit ")]
    if not line or not (d / "out.txt").exists():
        return False, f"refused {name}: FAIL no such run", {"exit_code": None, "reason": "", "files_written": 0}
    code = int(line[-1].split(" exit ")[1].split()[0])
    left = written(d)
    said = [w for w in refusals_in(d) or [w.strip() for w in (d / "out.txt").read_text(errors="replace").split("\n")] if re.search(r"\bGMX5X_|^refused: ", w)]                 # mdrun; orion_v79_md
    crash = code in CRASH
    ok = code != 0 and not crash and not left and bool(said)
    return ok, f"refused {name}: {'PASS' if ok else 'FAIL'} exit {code}, {'files ' + ' '.join(left) if left else 'no files'}, says: {said[-1][:200] if said else 'nothing that names the reason'}", {
        "exit_code": code, "reason": "" if crash or not said else said[-1][:300], "files_written": len(left)}


def loud(name, case, folder, code):
    """A box that may be too dense for the lists: it may stop, but not without a word, and what it has written until then has to be right."""
    d = folder / "energies"
    text = "\n".join((d / k).read_text(errors="replace") for k in ("out.txt", "run.log") if (d / k).exists())
    said = refusals_in(d) or [w.strip() for w in text.split("\n") if re.search(r"STOP.*failure_flags=0x0*[1-9a-fA-F]", w)]
    checks = [Check("stops with a word about it", said[-1][:300] if said else f"exit code {code}, {last_words(d)}", yes(bool(said) and code not in CRASH))]
    if (d / "run.trr").exists() and (d / "run.trr").stat().st_size:
        s = judge.System(case / "energies.tpr")
        checks += judge.verdict(s, [judge.frame(s, f) for f in files.read_trr(d / "run.trr")])
    return judge.Result(f"{name} energies", "stops", checks)


def option(name, folder, expect, code):
    """An input of options.py that the program doesn't run: None if it ran, else whether that is right, the words, and what goes into the receipts."""
    text = (folder / "energies/out.txt").read_text(errors="replace") if (folder / "energies/out.txt").exists() else ""
    said = refusals_in(folder / "energies")
    left = [p.name for p in (folder / "energies").glob("run*") if p.suffix in (".trr", ".edr", ".xtc", ".cpt", ".gro") and p.stat().st_size]
    why = None
    if code == 0:
        return None
    if not said or code in CRASH or left:
        why = f"exit code {code}, no clean refusal, stops" + (f" and leaves {' '.join(left)}" if left else "") + f": {' '.join(text.strip().split(chr(10))[-2:])[-300:]}"
    elif expect == "right":
        why = f"refused, although it has to run: {said[-1][:300]}"
    elif expect != "either" and not re.search(expect, said[-1]):
        why = f"refused for another reason? {said[-1][:300]}"
    if why:
        r = lost(name, "energies", why, "runs or says why not")
        return False, r.text, {"name": f"{name}-energies", "ok": False, "checks": r.receipt(), "text": r.text}
    return True, f"{name}: PASS   refused: {said[-1][:300]}", {"name": f"refused {name}", "ok": True, "exit_code": code, "reason": said[-1][:300], "files_written": 0}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


FRAMES = (".trr", ".edr", ".xtc", ".bin")


def texts(d):
    """The files of the pulling and of PLUMED in a folder: {name: numbers and words, without comments and wall time}."""
    out = {}
    for p in sorted(Path(d).rglob("*")):
        if not p.is_file() or p.suffix in (*FRAMES, ".log", ".cpt", ".gro", ".meta", ".tpr") or p.name in ("out.txt", "PLUMED.OUT") or p.name.startswith("bck."):
            continue
        text, clock = [], None
        for w in p.read_text(errors="replace").split("\n"):
            if w.startswith("#! FIELDS"):
                clock = w.split()[2:].index("clock") if "clock" in w.split() else None
            if not w.startswith(("#", "@")):
                text.append([a for i, a in enumerate(w.split()) if i != clock])
        out[str(p.relative_to(d))] = text
    return out


def print_of(d):
    """Checksum of everything a run wrote that has to do with physics: frames, energies, files of the pulling and of PLUMED. None if it left no frames."""
    frames = [p for p in sorted(Path(d).rglob("*")) if p.is_file() and p.suffix in FRAMES]
    h = hashlib.sha256(json.dumps(texts(d)).encode())
    for p in frames:
        h.update(f"{p.relative_to(d)} {sha256(p)}".encode())
    return h.hexdigest() if frames else None


def went_back(d):
    """Did orion_v79_md go back from step 13, where a list was said to be full?"""
    at = [int(k) for k in re.findall(r"step (\d+): .*back to this step", (d / "out.txt").read_text(errors="replace"))] if (d / "out.txt").exists() else []
    return Check("went back and made new plans", f"to step {', '.join(map(str, at))}" if at else "never", yes(at and at[0] <= 13))


def judge_all(out, kit, names, part, verbose, like=None):
    out, kit, (k0, n) = Path(out), Path(kit).resolve(), part
    everything, only = not names and k0 == 1, os.environ.get("RUNS", "").split()              # RUNS as for run.sh: only these runs
    names = names or sorted({p.name.split(".")[0] for p in out.iterdir() if (p.is_dir() and p.name != "refused") or p.name.endswith(".tar.gz")})
    good, bad, log, book, known = 0, 0, (out / "runs.txt").read_text().split("\n"), out / "verdicts.jsonl", {}
    if like:                                                       # verdicts on the same bits of the same input
        for v in map(json.loads, (Path(like) / "verdicts.jsonl").read_text().splitlines()):
            if v.get("bits") and v["ok"]:
                known[v["name"], v["tpr_sha256"], v["bits"]] = v
    for name in names[k0 - 1 :: n]:
        files.room(kit / "cases" / name / "energies.tpr")
        t, results = time.time(), []
        rows = [w.split() for w in log if w.startswith(f"{name} ")]                          # NAME RUN exit CODE SECONDS s; NAME RUN same bits
        codes, same = {w[1]: int(w[3]) - (int(w[w.index("want") + 1]) if "want" in w else 0) for w in rows if w[2] == "exit"}, {w[1]: w[2] for w in rows if w[3] == "bits"}
        with tempfile.TemporaryDirectory(dir=os.environ.get("BEAD_TMP")) as tmp:
            folder = out / name
            if (out / f"{name}.tar.gz").exists():
                with open(out / f"{name}.tar.gz", "rb", buffering=4 << 20) as f, tarfile.open(fileobj=f) as z:          # with its own small pieces a network drive is 16 times slower
                    z.extractall(tmp, filter="data")
                folder = Path(tmp) / name
            folder = folder.resolve()
            ways, expect = [w.split()[0] for w in (kit / "cases" / name / "ways").read_text().split("\n") if w.strip()], None
            forced = (kit / "cases" / name / "env").exists() and FORCED.search((kit / "cases" / name / "env").read_text())
            if (kit / "cases" / name / "expect").exists():
                expect = (kit / "cases" / name / "expect").read_text().strip()
                sha = sha256(kit / "cases" / name / "energies.tpr")
                if expect == "loud" and codes.get("energies", 1):
                    r = loud(name, kit / "cases" / name, folder, codes.get("energies", 1))
                    results.append((r.ok, r.text, {"name": f"stops {name}", "ok": r.ok, "tpr_sha256": sha, "checks": r.receipt(), "text": r.text}))
                no = option(name, folder, expect, codes.get("energies", 1)) if expect != "loud" else None
                if no:
                    results.append((no[0], no[1], {**no[2], "tpr_sha256": sha}))
            for m, needs in {**MODES, **dict.fromkeys(ways, "energies")}.items():
                if not all((kit / "cases" / name / f"{k}.tpr").exists() for k in (needs, *(["silent"] if m == "silent" else []))) or (expect and results) or (only and m not in only):
                    continue
                if not (folder / m).is_dir():
                    if m in ("signal", "silent", "takeover", "room"):          # the last only with orion_v79_md, the others only with mdrun
                        print(f"{name} {m}: not run")
                    else:
                        r = lost(name, m, "no such run")
                        results.append((False, r.text, {"name": f"{name}-{m}", "ok": False, "tpr_sha256": sha256(kit / "cases" / name / f"{needs}.tpr"), "checks": r.receipt(), "text": r.text}))
                    continue
                mine = [v for k, v in codes.items() if k.split("-")[0] == m]
                said = refusals_in(folder / m) if m in WAYS or forced else []
                if said and any(mine) and not set(mine) & set(CRASH) and not written(folder / m):          # it may say that a way is closed for this system, not stay silent about it
                    print(f"{name} {m}: not possible, {said[-1][:300]}")
                    continue
                tpr_sha, bits = sha256(kit / "cases" / name / f"{needs}.tpr"), print_of(folder / m)
                early = ends_early(folder, m, mine) if (name, m) not in STOPS else None
                if (name, m) in STOPS:
                    r = stopped(name, kit, folder, m, mine)
                    results.append((r.ok, r.text, {"name": f"stops {name}-{m}", "ok": r.ok, "tpr_sha256": tpr_sha, "bits": bits, "checks": r.receipt(), "text": r.text}))
                    continue
                old = known.get((f"{name}-{m}", tpr_sha, bits)) if not early else None
                if old and mine and not any(mine):
                    text = f"{name} {m}: PASS   (the same bits as in {Path(like).name}, judged there)"
                    results.append((True, text, {**old, "text": text, "path_end": path_line(folder / m, "GMX5X_PATH_END "), "same_bits_as": Path(like).name}))
                    continue
                try:
                    r = stopped(name, kit, folder, m, mine) if early and m == "later" else came_apart(name, kit, folder, m, same.get(m), early) if early and m != "cut" else by_mode(name, kit, folder, m, same.get(m), expect)
                except (tpr.TprError, PhysicsError, judge.JudgeError, files.FileError) as err:
                    r = lost(name, m, f"runs, and the judge doesn't know this physics: {err}" if expect and isinstance(err, (tpr.TprError, PhysicsError)) else str(err))
                except Exception as err:                           # one run that the judge can't take doesn't keep it from the others
                    traceback.print_exc()
                    r = lost(name, m, f"the judge itself stopped: {type(err).__name__}: {err}")
                if early:                                          # no closing line, so its row is one of those that stop
                    print(f"NOTE {name} {m}: stops in step {early.step}, " + ("as it has to" if r.ok else "and not all of it is right"))
                    r.checks.extend(no_fault(folder / m))
                    results.append((r.ok, r.text, {"name": f"stops {name}-{m}", "ok": r.ok, "tpr_sha256": tpr_sha, "bits": bits, "checks": r.receipt(), "text": r.text}))
                    continue
                if any(mine) and not r.ok:
                    r.checks.append(Check("last words of the program", last_words(folder / m), yes(False)))
                if expect not in (None, "right", "either", "loud"):
                    print(f"NOTE {name}: runs, although it is on the list of inputs to refuse")
                r.checks.append(Check("exit code", "as it has to be" if mine and not any(mine) else f"off by {mine}", {"exit code": (max(mine, key=abs), 0)} if mine else yes(False)))
                r.checks.extend(no_fault(folder / m))
                results.append((r.ok, r.text, {"name": f"{name}-{m}", "ok": r.ok, "tpr_sha256": tpr_sha, "bits": bits, "path_end": path_line(folder / m, "GMX5X_PATH_END "), "checks": r.receipt(), "text": r.text,
                                                **({"other_bits": OTHER_BITS[k]} if (k := f"{name}-{m}") in OTHER_BITS else {})}))
        for ok, text, data in results:
            good, bad = good + ok, bad + (not ok)
            print(text if verbose or not ok else text.split("\n")[0], flush=True)
            with book.open("a") as f:
                f.write(json.dumps(data) + "\n")
        print(f"     ({time.time() - t:.0f} s)", flush=True)
    for t in sorted((kit / "refused").glob("*.tpr")) if everything and not only else ():
        said = out / "refused" / t.stem / "out.txt"
        if t.stem in MINIMIZERS and said.exists() and "gmx mdrun" in said.read_text(errors="replace"):
            print(f"refused {t.stem}: not counted, a minimization is done by GROMACS' own code")
            continue
        ok, text, data = refusal(out, t.stem)
        good, bad = good + ok, bad + (not ok)
        with book.open("a") as f:
            f.write(json.dumps({"name": f"refused {t.stem}", "ok": ok, "tpr_sha256": sha256(t), **data}) + "\n")
        print(text, flush=True)
    print(f"{good} of {good + bad} runs pass", flush=True)
    return 1 if bad else 0


def receipt(out, card, to):
    """Receipts for the release gate from verdicts.jsonl; the last verdict on a run counts. Which program and image it was: from program.txt, which run.sh wrote.
    A run that stopped as it had to has no closing line. It stands in "stopped" beside "cases", with its name, input, verdict and checks, so that the gate can tell it from one that never ran (VERA, 27 December 2026)."""
    out, to, last = Path(out), Path(to), {}
    ran = dict(w.split(None, 1) for w in (out / "program.txt").read_text().splitlines() if len(w.split()) > 1)
    head = {f"{k}_sha256": ran[k].strip() for k in ("image", "libgromacs") if k in ran} | {"card": ran.get("card", "").strip()}
    if len(head) < 2:
        raise SystemExit("program.txt names neither an image nor a libgromacs: run.sh needs IMAGE=SHA256 or a gmx")
    for w in (out / "verdicts.jsonl").read_text().splitlines():
        v = json.loads(w)
        last[v["name"]] = v
    if stops := [k for k in last if k.startswith("stops ") and last[k]["ok"]]:            # one that should have stopped and didn't, or for another reason, stays in and fails the gate
        print("in the list stopped, not among the cases, as these runs stopped as they had to and have no closing line:", "; ".join(stops))
    stopped = {k.removeprefix("stops "): {"tpr_sha256": last[k]["tpr_sha256"], "verdict": "PASS", "checks": last[k]["checks"]} for k in stops}
    last = {k: v for k, v in last.items() if k not in stops}
    for kind, keep in (("judge", lambda k: not k.startswith("refused ")), ("refusals", lambda k: k.startswith("refused "))):
        rows = {k.removeprefix("refused "): {a: b for a, b in v.items() if a not in ("name", "ok", "text", "bits") and b != ""} | {"verdict": "PASS" if v["ok"] else "FAIL"} for k, v in last.items() if keep(k)}
        more = {"stopped": stopped} if stopped and kind == "judge" else {}
        if rows or more:
            (to / kind).mkdir(parents=True, exist_ok=True)
            if (to / kind / f"{card}.lyra.json").exists():
                raise SystemExit(f"{to / kind / card}.lyra.json exists. Give each part of a card a name of its own, for example a4500.b instead of a4500")
            (to / kind / f"{card}.lyra.json").write_text(json.dumps({**head, "cases": rows, **more}, indent=1))
            print(f"{kind}/{card}.lyra.json: {len(rows)} cases, {sum(v['verdict'] == 'PASS' for v in rows.values())} PASS" + f"; {len(stopped)} stopped as they had to" * bool(more))


def main():
    a = [k for k in sys.argv[1:] if not k.startswith("-")]
    part, like, seed = (1, 1), None, None
    if "--switches" in sys.argv:
        seed = sys.argv[sys.argv.index("--switches") + 1]
        a.remove(seed)
    if "--like" in sys.argv:
        like = sys.argv[sys.argv.index("--like") + 1]
        a.remove(like)
    if "--dihedrals" in sys.argv:                                   # what the universal loop has to do with dihedrals that have an end on their axis; without it both ways are possible, but only one in a run
        way = sys.argv[sys.argv.index("--dihedrals") + 1]
        a.remove(way)
        if way not in UNIVERSAL:
            raise SystemExit(f"--dihedrals {' or '.join(UNIVERSAL)}")
        UNIVERSAL[:] = [way]
    if "--part" in sys.argv:
        p = sys.argv[sys.argv.index("--part") + 1]
        part = tuple(map(int, p.split("/")))
        a.remove(p)
    if len(a) >= 3 and a[0] == "prepare":
        return prepare(a[1], a[2], a[3:], seed)
    if len(a) >= 3 and a[0] == "judge":
        return judge_all(a[1], a[2], a[3:], part, "-v" in sys.argv, like)
    if len(a) == 4 and a[0] == "receipt":
        return receipt(*a[1:])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
