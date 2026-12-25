#!/usr/bin/env bash
# CG-V79 on a real card (ORION): the universal loop alone and inside gmx mdrun, which is built like the release: GROMACS 05a553da8a and one patch.
# Container nvidia/cuda:12.2.2-devel-ubuntu22.04 as root, network for apt and CMake, a CPU with AVX2, better 16 GB and 8 cores. Made by orion_v79_kit.sh.
#
#   run.sh [STEP...]     setup units gmx loop parity plumed mdrun suite stress seeds held spills       all of them, in this order, if none is given; one more step is cutoffs
#
# No test may repeat steps because of a fault of the card (card_faults=0): a race in our own kernels would look the same.
# Results: results.txt, logs/. "units" compiles the two programs of the loop first; with an error there the script ends, so a bad kit costs minutes only.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"; export here=$PWD; mkdir -p logs bin work
[ $# -gt 0 ] || set -- setup units gmx loop parity plumed mdrun suite stress seeds held spills
export DEBIAN_FRONTEND=noninteractive PLUMED_KERNEL=$here/plumed/lib/libplumedKernel.so MODEL=$here/model.ptc GMX_D=$here/stock/gmx_d/bin/gmx_d GMX_NEW=$here/stock/new/bin/gmx
[ -x "$GMX_NEW" ] || export GMX_NEW=$here/obj/bin/gmx # stock as long as GMX5X_NATIVE isn't set
export LD_LIBRARY_PATH=$here/plumed/lib:${LD_LIBRARY_PATH:-} PYTHONDONTWRITEBYTECODE=1
# compilers at a time: 2 GB for each, never more than 12, because a rented container often sees the cores and the memory of the whole host
kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo); for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
  l=$(cat $f 2> /dev/null); case $l in ''|max) ;; *) [ ${#l} -gt 15 ] || [ $((l / 1024)) -ge $kb ] || kb=$((l / 1024)) ;; esac; done
jobs=$(nproc); for n in $((kb / 2097152)) 12; do [ $jobs -le $n ] || jobs=$n; done; [ $jobs -ge 1 ] || jobs=1; jobs=${JOBS:-$jobs}
export card=${CARD:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')}
export flags="-std=c++17 -O3 -lineinfo --expt-relaxed-constexpr -Xcompiler=-fPIC,-Wall,-Wextra -Isrc/v79 -Itests/v79"
say() { echo "$*" | tee -a results.txt; }
say "=== $(date -u +%FT%TZ) $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1), sm_$card, $(nvcc --version | grep -o 'V[0-9.]*' | tail -1), $jobs compilers at a time"
compile() { # NAME COMMAND...: time, memory of the largest compiler process and exit code, also in logs/NAME.log
  local l=logs/$1.log t=$SECONDS; shift
  python3 -c 'import resource, subprocess, sys; x = subprocess.call(sys.argv[1:]); print("peak", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024, "MB"); sys.exit(x)' "$@" > "$l" 2>&1; local x=$?
  echo "exit code $x" >> "$l"; echo "$(date -u +%T) $(basename "$l" .log): exit code $x, $((SECONDS - t)) s, $(grep -o '^peak .*' "$l" | tail -1), $(grep -c 'warning' "$l") warnings"
}
export -f compile
check() { # NAME COMMAND...: a test script; its last line and everything that failed go to the results
  local name=$1 t=$SECONDS; shift
  timeout ${LIMIT:-1500} "$@" > "logs/$name.txt" 2>&1; local x=$?
  say "$name: exit code $x, $((SECONDS - t)) s, $(grep -cE '^ok' "logs/$name.txt") good, $(grep -cE '^FAIL' "logs/$name.txt") not; $(tail -1 "logs/$name.txt" | cut -c1-200)"
  grep -E '^FAIL|Error' "logs/$name.txt" | cut -c1-260 | head -40 | sed 's/^/    /' | tee -a results.txt
}
table() { # LOG TITLE: what ptxas says about the kernels
  awk -v t="$2" '/Compiling entry function/ {k++} /bytes spill stores/ {if ($0 !~ /[^0-9]0 bytes spill stores, 0 bytes spill loads/) s++; next}
    /Used [0-9]+ registers/ {r = $0; sub(/.*Used /, "", r); if (r + 0 > most) most = r + 0; next} /^exit code/ {x = $3; next}
    END {printf "%s: %d kernels, %d with spills, at most %d registers, exit code %s\n", t, k, s, most, x}' "$1" | tee -a results.txt
}

for step in "$@"; do case $step in
setup)
  python3 -c 'import numpy' 2> /dev/null && command -v ninja > /dev/null || {
    apt-get update -qq && apt-get install -y -qq --no-install-recommends python3-numpy ninja-build libfftw3-dev libgomp1 pkg-config zstd patch curl ca-certificates; } > logs/apt.log 2>&1
  [ -x cmake/bin/cmake ] || { mkdir -p cmake; curl -fsSL https://github.com/Kitware/CMake/releases/download/v3.30.9/cmake-3.30.9-linux-x86_64.tar.gz | tar -xz -C cmake --strip-components=1; }
  python3 -c 'import numpy; print("numpy", numpy.__version__)' && cmake/bin/cmake --version | head -1 && { [ ! -x "$GMX_NEW" ] || "$GMX_NEW" --version 2>&1 | grep -m1 'GROMACS version'; } && "$GMX_D" --version 2>&1 | grep -m1 'GROMACS version' \
    && ldd "$PLUMED_KERNEL" | grep 'not found' ; [ -d gromacs ] || { mkdir gromacs && tar --zstd -xf gromacs-05a553da8a.tar.zst -C gromacs --strip-components=1 && mv gromacs/cmake/CheckCompilerFlag.cmake work/ \
    && patch -d gromacs --batch --forward -p1 --fuzz=0 -s < v79.patch && echo "patched: $(sha256sum v79.patch | cut -c1-16)"; } ;;
units)
  all="-DREAL_MESH -DREAL_TERMS -DREAL_UPDATE" bias="-DWITH_PLUMED tests/v79/orion_v79_plumed.cpp -Igromacs/src/external/plumed -ldl -lcufft"
  (compile engine_$card nvcc $flags -arch=sm_$card -c -o work/engine.o src/v79/orion_v79_engine.cu | tee -a results.txt) &
  compile md_$card nvcc $flags -arch=sm_$card $all -DREAL_PAIRS -o bin/md tests/v79/orion_v79_md.cu $bias &
  compile md_plain_$card nvcc $flags -arch=sm_$card $all -o bin/md_plain tests/v79/orion_v79_md.cu $bias &
  wait
  for n in engine md md_plain; do
    if ! grep -q '^exit code 0' logs/${n}_$card.log; then say "FAIL $n doesn't compile"; grep -E 'error|Error' logs/${n}_$card.log | cut -c1-300 | head -30 | tee -a results.txt; bad=1; fi
    grep -h 'warning' logs/${n}_$card.log | sort | uniq -c | cut -c1-260 | head -10 | tee -a results.txt
  done
  [ -z "${bad:-}" ] || { say "=== stopped $(date -u +%FT%TZ)"; exit 1; } ;;
gmx)
  t=$SECONDS
  cmake/bin/cmake -S gromacs -B obj -G Ninja -DCMAKE_BUILD_TYPE=Release -DGMX_GPU=CUDA -DCMAKE_CUDA_ARCHITECTURES="$card-real" -DGMX_SIMD=AVX2_256 -DGMX_FFT_LIBRARY=fftw3 -DGMX_MPI=OFF -DGMX_THREAD_MPI=ON \
    -DGMX_OPENMP=ON -DGMX_DOUBLE=OFF -DGMX_BUILD_OWN_FFTW=OFF -DGMX_BUILD_UNITTESTS=OFF -DREGRESSIONTEST_DOWNLOAD=OFF -DGMX_INSTALL_LEGACY_API=OFF > logs/cmake.log 2>&1 \
    && cmake/bin/cmake --build obj -j $jobs --target gmx > logs/gmx.log 2>&1
  x=$?; say "gmx: exit code $x, $((SECONDS - t)) s; $(grep -v '^ *$' obj/src/gromacs/gmx5x-native-flags.txt 2> /dev/null | tr '\n' ' ' | cut -c1-200)"
  [ $x = 0 ] || { grep -E 'error|Error|FAILED' logs/cmake.log logs/gmx.log 2> /dev/null | cut -c1-300 | head -30 | tee -a results.txt; say "=== stopped $(date -u +%FT%TZ)"; exit 1; } ;;
loop)   check loop_real python3 tests/v79/orion_v79_loop_test.py bin/md work/loop_real; check loop_plain python3 tests/v79/orion_v79_loop_test.py bin/md_plain work/loop_plain ;;
parity) check parity python3 tests/v79/orion_v79_stock_parity.py bin/md work/parity ;;
plumed) check plumed python3 tests/v79/orion_v79_plumed_test.py bin/md work/plumed ;;
mdrun)  export V79_SUITE=$here/suite V79_STRESS=$here/stress V79_HELD=$here/held; check mdrun python3 tests/v79/orion_v79_mdrun_test.py obj/bin/gmx work/mdrun ;;
suite)  # VERA's boxes as a user runs them: no flags, and the speed of both loops where V78 takes the input
  nvidia-smi --query-gpu=pstate,clocks.sm,clocks.max.sm,power.draw,enforced.power.limit --format=csv | tee -a results.txt
  for tpr in suite/*.tpr; do
    n=$(basename "$tpr" .tpr) line="" beads=$(grep -om1 '"beads": [0-9]*' "suite/$(basename "$tpr" .tpr).json" | grep -o '[0-9]*$')
    steps=$((4000000000 / ${beads:-1})); [ $steps -le 20000 ] || steps=20000; [ $steps -ge 2000 ] || steps=2000; steps=${STEPS:-$steps}
    for how in universal classic universal; do
      [ $how = universal ] || grep -A1 '"v78"' "suite/$n.json" 2> /dev/null | grep -q accept || continue
      d=work/suite/$n; mkdir -p "$d"
      (cd "$d" && GMX5X_NATIVE=graph GMX5X_FULL=1 GMX5X_LOOP=$how timeout 300 "$here/obj/bin/gmx" -quiet -nobackup mdrun -s "$here/$tpr" -deffnm $how -nsteps $steps -resethway -nb gpu -pme cpu -bonded cpu -update cpu \
        -notunepme -ntmpi 1 -ntomp 4 -pin on > $how.txt 2>&1); x=$?
      speed=$(awk '/^Performance:/ {print $2}' "$d/$how.log" 2> /dev/null); flag=$(grep -o 'failure_flags=[0-9a-fx]*' "$d/$how.txt" | tail -1)
      line="$line | $how ${speed:-none} ns/day exit $x ${flag#failure_}"; [ $x = 0 ] || line="$line $(grep -E 'REFUSE|STOP|rror' "$d/$how.txt" | head -2 | tr '\n' ' ' | cut -c1-200)"
      [ $how != universal ] || [ $x != 0 ] || grep -q 'GMX5X_PATH_END .* card_faults=0 ' "$d/$how.log" || line="$line FAIL steps repeated: $(grep -m2 'the same steps once more\|CARD FAULT' "$d/$how.log" | tr '\n' ' ' | cut -c1-300)"
    done
    say "suite $n $beads beads $line | $(grep -o 'GMX5X_PATH loop=.*' "work/suite/$n/universal.log" 2> /dev/null | head -1 | cut -c12-300)"
  done ;;
stress) DT10=$here/stress_dt10 LIMIT=3600 check stress python3 tests/v79/orion_v79_stress_test.py obj/bin/gmx stress work/stress ;; # 166 inputs, all features
seeds)  # T24 at 20 fs, where its chains have one torsion kick per 27 ps: do both loops stop equally often?
  for tpr in seeds/*.tpr; do for how in classic universal; do
    n=$(basename "$tpr" .tpr); d=work/seeds/$n.$how; mkdir -p "$d"
    (cd "$d" && GMX5X_NATIVE=graph GMX5X_FULL=1 GMX5X_LOOP=$how timeout 60 "$here/obj/bin/gmx" -quiet -nobackup mdrun -s "$here/$tpr" -deffnm md -nsteps ${STEPS:-100000} -nb gpu -pme cpu -bonded cpu -update cpu \
      -notunepme -ntmpi 1 -ntomp 1 -pin on > out.txt 2>&1); x=$?
    say "seeds $(printf '%-18s %-9s exit %d' "$n" "$how" $x)  $(grep -ohE 'STOP step=[0-9]+ failure_flags=[0-9a-fx]+|failure_flags=[0-9a-fx]+|step=[0-9]+ [a-z_]*flags=[0-9a-fx]+' "$d/out.txt" | sort -u | tail -2 | tr '\n' ' ')$(awk '/^Performance:/ {print $2, "ns/day"}' "$d/md.log")"
  done; done ;;
spills) # the engine as in the release, for all cards
  for a in 70 75 80 86 89 90; do echo $a; done | xargs -P $jobs -I{} bash -c 'compile spill_{} nvcc $flags -arch=sm_{} -Xptxas -v -c -o work/spill_{}.o src/v79/orion_v79_engine.cu'
  for a in 70 75 80 86 89 90; do table logs/spill_$a.log "engine sm_$a"; awk '/Compiling entry function/ {k = $0} /bytes spill stores/ && !/[^0-9]0 bytes spill stores, 0 bytes spill loads/ {print "    " k; print "    " $0}' logs/spill_$a.log | cut -c1-260 | tee -a results.txt; done ;;
cutoffs) # is the planner's choice for the Ewald sum the fastest one? about 10 min (SOLIS)
  timeout 1500 bash tests/v79/solis_cutoffs.sh logs/cutoffs bin/md suite/{TINY_1,FILM_1,NET_1,SLAB_1,BRANCH_1,CHARGED_1,EWALD_1,ION_1,SLAB_157K}.tpr > logs/cutoffs.txt 2>&1; say "cutoffs: exit code $?"
  cat logs/cutoffs/table.txt | tee -a results.txt ;;
held) # HOURS=1 for the long run that VERA's gate wants: 1,734 charges, an excluded pair of them on a constraint in every ring. No stop, no repeated step. Three minutes show how many sorts an hour gives
  HOURS=${HOURS:-0.05} bash tests/v79/orion_v79_held.sh obj/bin/gmx held "${HELD_OUT:-work/held}" ${RUNS:-HELD_15:universal:1 HELD_15:universal:2 HELD_22:universal:3} > logs/held.txt 2>&1; say "held: exit code $?"
  tee -a results.txt < "${HELD_OUT:-work/held}/summary.txt"
  ! grep -E ' [1-9][0-9]* stops|card_faults=[1-9]|failed' "${HELD_OUT:-work/held}/summary.txt" > /dev/null || say "FAIL held: a stop or a repeated step" ;;
*) say "unknown step $step" ;;
esac; done
say "=== finished $(date -u +%FT%TZ)"
