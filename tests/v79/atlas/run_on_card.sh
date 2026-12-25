#!/usr/bin/env bash
# CG-V79, pair forces (ATLAS). Run it in the unpacked folder on a machine with one NVIDIA card and nvcc 12.x (image nvidia/cuda:12.2.2-devel-ubuntu22.04):
#   ./run.sh            all three parts, 15 to 20 minutes, results in out/ (send back that folder)
#   ./run.sh compile    kernels for sm_70 to sm_90: registers and spills      ./run.sh test    lists and forces against FP64      ./run.sh time    times
#   ./run.sh variants   other ways to write the kernels that spill, if there is a folder var/
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")" && mkdir -p out bin; what=${1:-all}; bad=0; export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm --format=csv > out/card.txt 2>&1; nvcc --version | tail -2 >> out/card.txt; cat out/card.txt
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. '); arch=${arch:-89}; [ "$arch" -gt 90 ] && arch=90
F="-std=c++17 -O3 -Isrc -Ilab"
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
if [ $what = all ] || [ $what = compile ]; then
  for a in 70 75 80 86 89 90; do
    while [ "$(jobs -rp | wc -l)" -ge "$(nproc)" ] || [ "$(free_gb)" -lt 3 ]; do sleep 1; done
    (nvcc $F -gencode arch=compute_$a,code=sm_$a -Xptxas -v -c lab/k_pairs.cu -o bin/k_$a.o > out/kernels_$a.txt 2>&1; echo "exit $?" >> out/kernels_$a.txt) &
  done
  (nvcc $F -ptx -arch=compute_89 lab/k_pairs.cu -o bin/k_89.ptx 2> out/ptx.txt; gzip -c bin/k_89.ptx > out/k_89.ptx.gz) &
fi
if [ $what = all ] || [ $what = test ] || [ $what = time ]; then
  [ -d old ] && (nvcc -std=c++17 -O3 -w --expt-relaxed-constexpr --expt-extended-lambda -DGMX5X_OPUS_NB -DGMX5X_OPUS_BONDED -DGMX5X_OPUS_LINCS -DGMX5X_EWALD -gencode arch=compute_$arch,code=sm_$arch -Iold -Ilab old/old_time.cu -o bin/old_time -lcufft > out/build_old_time.txt 2>&1; echo "exit $?" >> out/build_old_time.txt) &
  for p in t_pairs t_time; do (nvcc $F -gencode arch=compute_$arch,code=sm_$arch lab/$p.cu -o bin/$p > out/build_$p.txt 2>&1; echo "exit $?" >> out/build_$p.txt) & done
fi
if [ -d var ] && { [ $what = all ] || [ $what = variants ]; }; then # other ways to write the kernels that spill, one set of flags per line of var/flags.txt
  i=0; while IFS= read -r v; do
    for a in 70 75 80 86 89 90; do
      while [ "$(jobs -rp | wc -l)" -ge "$(nproc)" ] || [ "$(free_gb)" -lt 3 ]; do sleep 1; done
      (nvcc -std=c++17 -O3 -Ivar -Isrc $v -gencode arch=compute_$a,code=sm_$a -Xptxas -v -c var/k_wide.cu -o bin/v_${a}_$i.o > out/var_${a}_$i.txt 2>&1; echo "exit $? flags $v" >> out/var_${a}_$i.txt) &
    done; i=$((i + 1))
  done < var/flags.txt
  i=0; while IFS= read -r v; do # whole programs with some of them
    rm -rf "bin/src_$i"; cp -r src "bin/src_$i"; cp var/atlas_v79_nb.cuh "bin/src_$i/"
    for p in t_pairs t_time; do
      while [ "$(jobs -rp | wc -l)" -ge "$(nproc)" ] || [ "$(free_gb)" -lt 3 ]; do sleep 1; done
      (nvcc -std=c++17 -O3 -Ibin/src_$i -Ilab $v -gencode arch=compute_$arch,code=sm_$arch lab/$p.cu -o bin/${p}_$i > out/build_${p}_$i.txt 2>&1; echo "exit $? flags $v" >> out/build_${p}_$i.txt) &
    done; i=$((i + 1))
  done < var/runs.txt
fi
wait
for a in 70 75 80 86 89 90; do
  [ -f out/kernels_$a.txt ] && echo "sm_$a: $(grep -c 'Compiling entry function' out/kernels_$a.txt) kernels, $(grep -cE '[1-9][0-9]* bytes spill' out/kernels_$a.txt) with spills, $(grep -ciE 'warning|error' out/kernels_$a.txt) messages, $(tail -1 out/kernels_$a.txt)"
done | tee out/spills.txt
grep -hE 'error|warning' out/build_*.txt | head -20
if [ $what = all ] || [ $what = test ]; then
  ./bin/t_pairs lists lab/cases_lists.txt > out/lists.txt 2>&1 || bad=1; tail -1 out/lists.txt
  ./bin/t_pairs lab/cases_pairs.txt > out/pairs.txt 2>&1 || bad=1; tail -1 out/pairs.txt; grep -B 8 FAIL out/pairs.txt | head -60
  for v in PAIRS=bricks PAIRS=all CHARGES=bricks CHARGES=all TABLE=wide; do # ways that these small systems would not take by themselves
    env GMX5X_$v ./bin/t_pairs lab/cases_ways.txt > "out/ways_${v/=/_}.txt" 2>&1 || bad=1; echo "GMX5X_$v: $(tail -1 "out/ways_${v/=/_}.txt")"; grep -B 8 FAIL "out/ways_${v/=/_}.txt" | head -30
  done
  ./bin/t_pairs lab/cases_big.txt > out/big.txt 2>&1 || bad=1; tail -1 out/big.txt; grep -B 8 FAIL out/big.txt | head -40 # up to 2,097,152 beads, the most there may be
  if [ -d tpr ]; then ./bin/t_pairs lab/cases_tpr.txt > out/tpr.txt 2>&1 || bad=1; tail -1 out/tpr.txt; grep -B 8 FAIL out/tpr.txt | head -60; fi
fi
if [ $what = all ] || [ $what = time ]; then
  ./bin/t_time lab/cases_time.txt > out/times.txt 2>&1 || bad=1; cat out/times.txt
  if [ -x bin/old_time ]; then # V78's kernels on the same neutral systems, at the same radius
    for f in out/*.cgl; do [ -f "$f" ] && ./bin/old_time "$f" "$(cat "$f.radius")" 0 0 2>&1; done > out/times78.txt; cat out/times78.txt; rm -f out/*.cgl
  fi
fi
if [ -d var ] && { [ $what = all ] || [ $what = variants ]; }; then
  for p in bin/t_pairs_*; do [ -x "$p" ] || continue; i=${p##*_}
    ./bin/t_pairs_$i lab/cases_wide.txt > out/varpairs_$i.txt 2>&1 || bad=1; echo "variant $(sed -n $((i + 1))p var/runs.txt): $(tail -1 out/varpairs_$i.txt)"
    ./bin/t_time_$i lab/cases_widetime.txt > out/vartimes_$i.txt 2>&1 || bad=1; cat out/vartimes_$i.txt
  done
fi
echo "done, exit $bad"; exit $bad
