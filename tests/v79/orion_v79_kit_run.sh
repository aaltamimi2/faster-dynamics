#!/usr/bin/env bash
# CG-V79 on a real card (ORION): the universal loop alone and inside gmx mdrun, which is built like the release: GROMACS 05a553da8a and one patch.
# Container nvidia/cuda:12.2.2-devel-ubuntu22.04 as root, network for apt and CMake, a CPU with AVX2, better 16 GB and 8 cores. Made by orion_v79_kit.sh.
#
#   run.sh [STEP...]     setup plumedlib units gmx loop parity field virial plumed cards mdrun suite stress seeds held bias turns timeline small mps spills       all of them, in this order, if none is given; one more step is cutoffs
#   the sums for PLUMED on the card (PL-8) alone:  run.sh setup plumedlib units gmx plumed cards bias turns timeline mps spills
#
# No test may repeat steps because of a fault of the card (card_faults=0): a race in our own kernels would look the same.
# Results: report.txt (a summary), results.txt, logs/. "units" compiles the two programs of the loop first; with an error there the script ends, so a bad kit costs minutes only.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"; export here=$PWD; mkdir -p logs bin work
[ $# -gt 0 ] || set -- setup plumedlib units gmx loop parity field virial plumed cards mdrun suite stress seeds held bias turns timeline small mps spills
export DEBIAN_FRONTEND=noninteractive PLUMED_KERNEL=$here/plumed/lib/libplumedKernel.so MODEL=$here/model.ptc GMX_D=$here/stock/gmx_d/bin/gmx_d GMX_NEW=$here/stock/new/bin/gmx
[ -x "$GMX_NEW" ] || export GMX_NEW=$here/obj/bin/gmx # stock as long as GMX5X_NATIVE isn't set
export LD_LIBRARY_PATH=$here/plumed/lib:${LD_LIBRARY_PATH:-} PYTHONDONTWRITEBYTECODE=1; unset OMP_NUM_THREADS # mdrun refuses -ntomp next to another number there
plumed_of_ours() { [ ! -e plumed_card/lib/libplumedKernel.so ] || export PLUMED_KERNEL=$here/plumed_card/lib/libplumedKernel.so LD_LIBRARY_PATH=$here/work/libtorch/lib:$LD_LIBRARY_PATH; }; plumed_of_ours
# compilers at a time: 2 GB for each, never more than 12, because a rented container often sees the cores and the memory of the whole host
kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo); for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
  l=$(cat $f 2> /dev/null); case $l in ''|max) ;; *) [ ${#l} -gt 15 ] || [ $((l / 1024)) -ge $kb ] || kb=$((l / 1024)) ;; esac; done
jobs=$(nproc); for n in $((kb / 2097152)) 12; do [ $jobs -le $n ] || jobs=$n; done; [ $jobs -ge 1 ] || jobs=1; jobs=${JOBS:-$jobs}
export card=${CARD:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')}
export flags="-std=c++17 -O3 -lineinfo --expt-relaxed-constexpr -Xcompiler=-fPIC,-Wall,-Wextra -Isrc/v79 -Itests/v79"
sums="orion_v79_contacts_test atlas_v79_contacts_check kira_centres_test back_test" # the sums for PLUMED and its forces, each against plain loops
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
plumedlib) # PLUMED 2.9.0 as in the image (Dockerfile.v79_multiarch: all modules, libtorch 1.13.1, no MPI, -O3) with the patches in plumed_patches/. The steps after it use it. 4 to 8 min
  t=$SECONDS; if [ ! -e plumed_card/lib/libplumedKernel.so ]; then (set -e
    apt-get install -y -qq --no-install-recommends build-essential unzip gawk zlib1g-dev libblas-dev liblapack-dev; cd work
    unset PLUMED_KERNEL LD_LIBRARY_PATH # its own programs must not load the kit's other PLUMED while it is built
    [ -d libtorch ] || { curl -fsSL "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-1.13.1%2Bcpu.zip" -o libtorch.zip; unzip -q libtorch.zip; }
    [ -d plumed-2.9.0 ] || { new=$(mktemp -d -p .); curl -fsSL https://github.com/plumed/plumed2/releases/download/v2.9.0/plumed-2.9.0.tgz | tar -xz -C "$new"
      for p in ../plumed_patches/*.patch; do patch -d "$new/plumed-2.9.0" --batch --forward -p1 --fuzz=0 < "$p"; done; mv "$new/plumed-2.9.0" .; }
    cd plumed-2.9.0; T=$here/work/libtorch
    ./configure --prefix="$here/plumed_card" --enable-modules=all --enable-asmjit --enable-libtorch --disable-mpi CXXFLAGS=-O3 \
      CPPFLAGS="-I$T/include/torch/csrc/api/include -I$T/include -I$T/include/torch" LDFLAGS="-L$T/lib -Wl,-rpath,$T/lib"
    make -j $jobs; make install) > logs/plumedlib.log 2>&1; fi; x=$?
  say "plumedlib: exit code $x, $((SECONDS - t)) s"; [ $x = 0 ] || { tail -5 logs/plumedlib.log | cut -c1-300 | tee -a results.txt; say "=== stopped $(date -u +%FT%TZ)"; exit 1; }
  plumed_of_ours
  for t in plumed_patches/*/run.sh; do nets=(); [[ $t != */models/* ]] || for f in lab/*/*.ptc; do [ ! -e "$f" ] || nets+=("$here/$f"); done
    bash "$t" "$here/plumed_card" "${nets[@]}" > "logs/plumed_$(basename "$(dirname "$t")").txt" 2>&1; x=$?; say "plumedlib $(basename "$(dirname "$t")"): exit code $x, $(tail -1 "logs/plumed_$(basename "$(dirname "$t")").txt" | cut -c1-200)"; done ;;
units)
  all="-DREAL_MESH -DREAL_TERMS -DREAL_UPDATE" bias="-DWITH_PLUMED tests/v79/orion_v79_plumed.cpp -Igromacs/src/external/plumed -ldl -lcufft"
  (compile engine_$card nvcc $flags -arch=sm_$card -c -o work/engine.o src/v79/orion_v79_engine.cu | tee -a results.txt) &
  compile md_$card nvcc $flags -arch=sm_$card $all -DREAL_PAIRS -o bin/md tests/v79/orion_v79_md.cu $bias &
  compile md_plain_$card nvcc $flags -arch=sm_$card $all -o bin/md_plain tests/v79/orion_v79_md.cu $bias &
  wait
  compile bench_$card nvcc $flags -arch=sm_$card -o bin/bench tests/v79/orion_v79_plumed_bench.cu $bias &
  for t in $sums; do compile ${t}_$card nvcc $flags -arch=sm_$card -o bin/$t tests/v79/$t.cu; done &
  compile steps_$card nvcc $flags -arch=sm_$card $all -DREAL_PAIRS -o bin/steps tests/v79/kira_steps.cu $bias &
  compile turns_$card nvcc $flags -arch=sm_$card $all -DREAL_PAIRS -o bin/turns tests/v79/orion_v79_plumed_turns.cu $bias &
  wait
  for n in engine md md_plain bench steps turns $sums; do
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
loop)   check loop_real python3 tests/v79/orion_v79_loop_test.py bin/md work/loop_real; check loop_plain python3 tests/v79/orion_v79_loop_test.py bin/md_plain work/loop_plain
  check asks bash tests/v79/orion_v79_asks.sh bin/md work/asks suite/{FILM_1,NET_1,SLAB_1,BRANCH_1,CHARGED_1,EWALD_1,ION_1}.tpr $(ls held/HELD_22*.tpr small/W3_*.tpr 2> /dev/null) ;; # what a full list is said to need
parity) check parity python3 tests/v79/orion_v79_stock_parity.py bin/md work/parity
  mkdir -p work/straight && cp straight/* work/straight/ && RULE=soft check straight python3 tests/v79/kira_v79_straight_test.py work/straight bin/md ;; # dihedrals over nearly straight angles (KIRA)
field)  # reaction field and few charges: their forces and the excluded pairs in the launch of the bonded terms (KIRA with ATLAS). The same bits as in launches of their own, and what it saves. 4 min
  WAYS=GMX5X_CHARGES=all PROCESSES=1 SCATTERS=1 STEPS=300 FRAMES=100 ONLY=ride_apart,off_apart,ride_single,restart_apart check field python3 -B -I tests/v79/kira_v79_field_test.py bin/md work/field field/*/
  for what in GMX5X_FIELD_JOINT=1,0 GMX5X_TERMS=auto,ride,apart; do
    timeout 900 bin/steps -rounds 4 $what stress/{T05_lj14_native_pairs/tpr/nvt_rf_pairs,T06_vsites_complete/tpr/nvt_rf,T12_flexible_lincs_8tcgroups/tpr/nvt_lincs_o8_i2}.tpr \
      stress/{T13_pull_general/tpr/umbrella_cylinder,T13_pull_general/tpr/umbrella_distance_z,T20_site_types_sparse/tpr/nvt_rf}.tpr > logs/field_${what%%=*}.txt 2>&1; x=$?
    say "field times ${what%%=*}: exit code $x"; grep -E ' beads$|us per step|rror|STOP|REFUSE|FAIL' logs/field_${what%%=*}.txt | sed 's/^/  field /' | cut -c1-200 | tee -a results.txt
  done ;;
virial) # the direct Ewald sum on steps with virial: SOLIS's kernel of 2026-12-26 and, with GMX5X_MESH_VIRIAL=0, the one before it. Alone against FP64, whole boxes both ways, times in turns. 5 min
  for t in solis_waves_test solis_mesh_test; do compile ${t}_$card nvcc $flags -arch=sm_$card -o bin/$t tests/v79/$t.cu -lcufft
    if grep -q '^exit code 0' logs/${t}_$card.log; then check $t bin/$t; else say "FAIL $t doesn't compile"; grep -E 'error|Error' logs/${t}_$card.log | cut -c1-300 | head -10 | tee -a results.txt; fi; done
  mkdir -p work/virial_boxes; for b in suite/{TINY_1,NET_1}.tpr small/W3_POPG_pme.tpr small/ONE_{58,90}_PME/eq.tpr stress/T24_control_v78/tpr/{nvt_pme,npt_pme_semiiso}.tpr; do # not more than 2,300 charges each
    [ -e $b ] || { say "FAIL virial: no $b"; continue; }; n=$(basename $b .tpr); case $b in */eq.tpr) n=$(basename "$(dirname $b)") ;; stress/*) n=T24_$n ;; esac; cp $b work/virial_boxes/$n.tpr; done
  boxes=$(ls work/virial_boxes/*.tpr)
  check virial_ways python3 -B -I tests/v79/solis_virial_ways.py bin/md work/virial_ways $boxes
  timeout 900 bin/steps -rounds 6 GMX5X_MESH_VIRIAL=1,0 $(grep -v T24_ <<< "$boxes") > logs/virial_times.txt 2>&1; say "virial times: exit code $?" # T24 at 20 fs stops by chance after some 10,000 steps, with every engine
  grep -E ' beads$|us per step|rror|STOP|REFUSE|FAIL' logs/virial_times.txt | sed 's/^/  virial /' | cut -c1-200 | tee -a results.txt ;;
plumed) check plumed python3 tests/v79/orion_v79_plumed_test.py bin/md work/plumed
  check ways python3 tests/v79/orion_v79_plumed_ways_test.py bin/md work/ways # the sums for PLUMED, with other ways of launching: the same bits
  # PLUMED's forces on centres in the update or in a launch of their own (KIRA): the same bits
  runs=launch,ride,full,restart,twice; [ -e push/coupled ] || say "FAIL plumed: no push/coupled"
  RUNS=$runs ONLY=two,strong,bent,contacts,pause,third,many PROCESSES=1 check push python3 tests/v79/kira_v79_push_test.py bin/md work/push push/molecules
  RUNS=$runs ONLY=two,strong PROCESSES=1 EVERY=2 A=1-3,6-15,17,19,21-25 B=33,35,37-48,50-54,56 check push_thermostat python3 tests/v79/kira_v79_push_test.py bin/md work/push_thermostat push/coupled
  RUNS=$runs ONLY=two,strong PROCESSES=1 EVERY=2 A=2-3,6-13,18-21,23-24,26-29 B=38-40,42,44-59 check push_barostat python3 tests/v79/kira_v79_push_test.py bin/md work/push_barostat push/pressed ;;
cards)  # sums over many beads for PLUMED on the card: alone, every variable in the loop, then gmx mdrun with restarts
  for t in $sums; do check $t bin/$t; done
  check cards python3 tests/v79/orion_v79_plumed_card_test.py bin/md work/cards
  check back python3 tests/v79/solis_v79_plumed_back_test.py bin/md work/back # both ways of the forces give the same files
  check riders python3 tests/v79/biased_riders.py bin/md work/riders riders/*/ # bonded terms that ride in the update on steps with a bias
  [ ! -x obj/bin/gmx ] || check cards_mdrun python3 tests/v79/orion_v79_plumed_card_mdrun.py obj/bin/gmx work/cards_mdrun ;;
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
small)  # small boxes: V78's loop with GMX5X_NB=i16, V78's loop with bricks, V79's loop. For the choice that GMX5X_LOOP=auto makes. 5 to 10 min
  bash tests/v79/orion_v79_small_boxes.sh "$here" small work/small > logs/small.txt 2>&1; x=$?; say "small: exit code $x"; tee -a results.txt < work/small/results_small.txt ;;
bias)   # what a step with PLUMED costs, with scripts of the lab: PLUMED and the sums alone, then the whole run: without PLUMED, all of PLUMED on the CPU, sums on the card
  nvidia-smi --query-gpu=pstate,clocks.sm,clocks.max.sm,power.draw,enforced.power.limit --format=csv | tee -a results.txt; grep -m1 'model name' /proc/cpuinfo | tee -a results.txt
  for lab in lab/*/; do
    n=$(basename "$lab")
    torch=; [ -z "$(ls "$lab"/*.ptc 2> /dev/null)" ] || torch=torch:1 # a script with a network: also with LibTorch in every step, as in RC1
    for how in 0:1 1:1 1:8 $torch; do
      d=work/bias/$n/bench_$how; mkdir -p "$d/walkers"; cp "$lab"/* "$d/"; on=${how%:*} more=(); case $on in torch) on=1; more=(GMX5X_PLUMED_MODEL=0) ;; esac
      (cd "$d" && GMX5X_PLUMED_CARD=$on PLUMED_NUM_THREADS=${how#*:} timeout 300 env "${more[@]}" "$here/bin/bench" run.tpr plumed.dat ${STEPS:-2000} > bench.txt 2>&1); x=$?
      say "bias $n alone, card=${how%:*}, ${how#*:} threads: exit $x"; grep -E 'median|error' "$d/bench.txt" | cut -c1-160 | tee -a results.txt
    done
    for how in none:1 0:1 0:8 1:1 $torch 1:8 $torch 1:1 none:1; do # the ways of the sums and forces: see turns
      d=work/bias/$n/run_$how; [ ! -e "$d" ] || d=${d}_again; mkdir -p "$d/walkers"; cp "$lab"/* "$d/"; steps=${STEPS:-20000}; on=1; more=(); biased=(-plumed plumed.dat)
      case ${how%:*} in none) biased=(); steps=$((steps * 5)) ;; torch) more=(GMX5X_PLUMED_MODEL=0) ;; 0) on=0; steps=$((steps / 5)) ;; esac
      (cd "$d" && GMX5X_NATIVE=graph GMX5X_LOOP=universal GMX5X_PLUMED_CARD=$on timeout 600 env "${more[@]}" "$here/obj/bin/gmx" -quiet -nobackup mdrun -s run.tpr -deffnm md "${biased[@]}" -nsteps $steps -resethway ${NB:--nb gpu} \
        -pme cpu -bonded cpu -update cpu -notunepme -ntmpi 1 -ntomp ${how#*:} -pin on > out.txt 2>&1); x=$?
      say "bias $n run, PLUMED ${how%:*} (none: without it, 0: all on the CPU, 1: sums on the card, torch: the network by LibTorch), ${how#*:} threads: exit $x, $(awk '/^ +dt +=/ {dt = $3} /^Performance:/ {printf "%s ns/day, %.1f us per step", $2, dt * 86400e3 / $2}' "$d/md.log")$(
        grep -o ' flags=0x[0-9a-f]*\| card_faults=[0-9]*' "$d/md.log" | tr -d '\n')"
      grep -E 'REFUSE|STOP|rror' "$d/out.txt" | head -3 | cut -c1-200 | tee -a results.txt
    done
    python3 tests/v79/orion_v79_plumed_card_mdrun.py --compare work/bias/$n/run_0:1/COLVAR* work/bias/$n/run_1:1/COLVAR* 2>&1 | tail -1 | tee -a results.txt
    grep -q 'WALKERS_N=4' "$lab/plumed.dat" || continue
    for on in 1; do # four walkers at once on this card, which read each other's hills. How fast several of them are: see mps
      d=work/bias/$n/walkers_$on steps=${STEPS:-20000}; [ $on = 1 ] || steps=$((steps / 5)); mkdir -p "$d/walkers"; t=$SECONDS
      for w in 0 1 2 3; do
        mkdir -p "$d/w$w"; cp "$lab"/* "$d/w$w/"; sed -i "s/WALKERS_ID=0/WALKERS_ID=$w/; s,WALKERS_DIR=walkers,WALKERS_DIR=../walkers," "$d/w$w/plumed.dat"
        (cd "$d/w$w" && GMX5X_NATIVE=graph GMX5X_LOOP=universal GMX5X_PLUMED_CARD=$on timeout 900 "$here/obj/bin/gmx" -quiet -nobackup mdrun -s run.tpr -deffnm md -plumed plumed.dat -nsteps $steps -resethway ${NB:--nb gpu} \
          -pme cpu -bonded cpu -update cpu -notunepme -ntmpi 1 -ntomp 1 -pin on -pinoffset $w -pinstride 1 > out.txt 2>&1; echo $? > exit.txt) &
      done; wait
      say "walkers $n, four at once, PLUMED $on: exit $(cat "$d"/w?/exit.txt | tr '\n' ' ')ns/day $(for w in 0 1 2 3; do awk '/^Performance:/ {print $2}' "$d/w$w/md.log" 2> /dev/null; done | tr '\n' ' ')hills $(for w in 0 1 2 3; do grep -vc '^#' "$d"/walkers/HILLS*.$w; done 2> /dev/null | tr '\n' ' ')read from others $(cat "$d"/w?/*.OUT "$d"/w?/md.log 2> /dev/null | awk '/Gaussians read/ {for (i = 1; i < NF; ++i) if ($(i + 1) == "Gaussians") n += $i} END {print n + 0}'), $((SECONDS - t)) s"
      grep -hE 'REFUSE|STOP|rror' "$d"/w?/out.txt | head -3 | cut -c1-200 | tee -a results.txt
    done
  done ;;
turns)  # what a step costs with PLUMED, and ways to bring its forces back, in turns inside one program: the clock of a card changes by up to 20 % under load, and so do times from one program to the next. 3 min
  printf '%s\n' 'UNITS LENGTH=nm ENERGY=kj/mol TIME=ps' 'WHOLEMOLECULES ENTITY0=1-60' 'a: COM ATOMS=1-60' 'b: COM ATOMS=101-1100' 'd: DISTANCE ATOMS=a,b COMPONENTS' 'g: GYRATION ATOMS=1-60' \
    'c: COORDINATION GROUPA=1-60 GROUPB=101-1100 R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.5 NL_STRIDE=10' 'r: RESTRAINT ARG=d.z,g,c AT=0,0,0 KAPPA=0,0,0 SLOPE=1,1,0.01' 'PRINT ARG=* STRIDE=500 FILE=COLVAR' > work/small.dat
  for tpr in lab/*/run.tpr small/W3_{POPG,DOPE}_rf.tpr small/ONE_{90,58}_RF/eq.tpr; do
    [ -e "$tpr" ] || { say "FAIL turns: no $tpr"; continue; }; n=$(basename "$tpr" .tpr); case $n in run | eq) n=$(basename "$(dirname "$tpr")") ;; esac; d=work/turns/$n; args=()
    for way in none:none little:- usual:- send:GMX5X_PLUMED_SEND=apart launch:GMX5X_PLUMED_BACK=launch number:GMX5X_STEP_NUMBER=now back:GMX5X_PLUMED_BACK=apart; do
      w=$d/${way%%:*}; mkdir -p "$w/walkers"; cp work/small.dat "$w/plumed.dat"
      [[ $tpr != lab/* ]] || for f in "$(dirname "$tpr")"/*; do [[ $f == *.tpr ]] || cp "$f" "$w/"; done
      [ ${way%%:*} != little ] || printf 'UNITS LENGTH=nm ENERGY=kj/mol TIME=ps\np: POSITION ATOM=1\nr: RESTRAINT ARG=p.x AT=0 KAPPA=0 SLOPE=0\n' > "$w/plumed.dat"; args+=("$w:${way#*:}")
    done
    GMX5X_NATIVE=graph timeout 600 bin/turns -rounds ${ROUNDS:-12} -steps 1000 -s "$tpr" "${args[@]}" > "logs/turns_$n.txt" 2>&1; say "turns $n: exit $?"; grep -E 'TURNS|FAIL|STOP|rror' "logs/turns_$n.txt" | cut -c1-230 | tee -a results.txt
  done ;;
timeline) # where the time of a step goes: all kernels by the card's own clock, for each way of `turns` in a program of its own. The trace makes a step longer, but not its kernels. 1 min
  for tpr in lab/*/run.tpr; do
    [ -e "$tpr" ] && [ -e trace/libsolis_cupti.so ] || { say "timeline: no lab box or no trace library"; break; }; n=$(basename "$(dirname "$tpr")")
    for way in none:none little:- usual:-; do
      w=work/timeline/$n/${way%%:*}; mkdir -p "$w/walkers"; for f in "$(dirname "$tpr")"/*; do [[ $f == *.tpr ]] || cp "$f" "$w/"; done
      [ ${way%%:*} != little ] || printf 'UNITS LENGTH=nm ENERGY=kj/mol TIME=ps\np: POSITION ATOM=1\nr: RESTRAINT ARG=p.x AT=0 KAPPA=0 SLOPE=0\n' > "$w/plumed.dat"
      LD_LIBRARY_PATH=$here/trace:$LD_LIBRARY_PATH CUDA_INJECTION64_PATH=$here/trace/libsolis_cupti.so SOLIS_TRACE=$here/$w.tsv GMX5X_NATIVE=graph timeout 120 bin/turns -rounds 2 -steps 500 -s "$tpr" "$w:${way#*:}" > "logs/timeline_${n}_${way%%:*}.txt" 2>&1
      say "timeline $n ${way%%:*}: exit $?"; python3 tests/v79/orion_v79_timeline.py "$w.tsv" 2>&1 | cut -c1-400 | tee -a results.txt; zstd -q -f "$w.tsv" -o "logs/timeline_${n}_${way%%:*}.tsv.zst"
    done
  done ;;
mps)    # several walkers of a lab script at once on this card, each one a process: as they are, when they take turns on the card, and with NVIDIA's MPS, through which they share it
  for lab in lab/*/; do
    n=$(basename "$lab"); grep -q 'WALKERS_N=4' "$lab/plumed.dat" || continue
    for how in plain:1 plain:2 plain:4 mps:1 mps:2 mps:4 mps:4 plain:4; do
      many=${how#*:} d=work/mps/$n/$how; [ ! -e "$d" ] || d=${d}_again; mkdir -p "$d/walkers"
      if [ ${how%:*} = mps ]; then
        command -v nvidia-cuda-mps-control > /dev/null || { say "mps $n: this container has no nvidia-cuda-mps-control"; break; }
        export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$$ CUDA_MPS_LOG_DIRECTORY=$here/work/mps/log; mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
        nvidia-cuda-mps-control -d || { say "mps $n: MPS doesn't start"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; break; }
      fi
      for ((w = 0; w < many; ++w)); do
        mkdir -p "$d/w$w"; cp "$lab"/* "$d/w$w/"; sed -i "s/WALKERS_ID=0/WALKERS_ID=$w/; s,WALKERS_DIR=walkers,WALKERS_DIR=../walkers," "$d/w$w/plumed.dat"
        (cd "$d/w$w" && GMX5X_NATIVE=graph GMX5X_LOOP=universal timeout 600 "$here/obj/bin/gmx" -quiet -nobackup mdrun -s run.tpr -deffnm md -plumed plumed.dat -nsteps ${STEPS:-20000} -resethway ${NB:--nb gpu} \
          -pme cpu -bonded cpu -update cpu -notunepme -ntmpi 1 -ntomp 1 -pin on -pinoffset $w -pinstride 1 > out.txt 2>&1; echo $? > exit.txt) &
      done; wait
      if [ ${how%:*} = mps ]; then echo quit | nvidia-cuda-mps-control > /dev/null; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
      say "$(cat "$d"/w?/md.log | awk -v n="mps $n $how" '/^Performance:/ {s += $2; k += 1; each = each " " $2} END {printf "%-22s together %8.0f ns/day (%d runs:%s)", n, s, k, each}'), exit $(cat "$d"/w?/exit.txt | tr '\n' ' ')$(cat "$d"/w?/md.log | grep -oE ' flags=0x[0-9a-f]+' | sort | uniq -c | tr '\n' ' ')"
      grep -hE 'REFUSE|STOP|rror' "$d"/w?/out.txt | head -3 | cut -c1-200 | tee -a results.txt
    done
  done ;;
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
say "=== finished $(date -u +%FT%TZ)"; python3 tests/v79/orion_v79_kit_report.py results.txt | tee report.txt
