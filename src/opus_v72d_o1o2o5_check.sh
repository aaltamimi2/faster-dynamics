#!/bin/sh
# [OPUS] S3-4-OPUS-01 part B.2: O1 (splitCap 144 -> 192, one host line) and O2/O5 (src/opus_o2_o5_patch.py) applied to
# extracted copies of the frozen V72D-slim RF patch, compile-only at sm_86 (CUDA_VISIBLE_DEVICES="", no GPU use).
# Also the V72D-only O5 addendum: the two V72A prune launches (N < 32768 only) pass the inner word.
# Checks: anchors, -Werror RC 0 and 0 warnings, per-function SASS identity of every existing function (allowed
# additions: the 3 new prune instances), identical ptxas blocks, new kernels 0 stack / 0 spill, ptxas table of C04-D.
# Usage: sh src/opus_v72d_o1o2o5_check.sh OUTDIR   (run from the repository root; OUTDIR must not exist)
set -u
OUT=$1
test ! -e "$OUT" || { echo "refusing: $OUT exists"; exit 2; }
mkdir -p "$OUT/obj"
V72D=patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch
FAIL=0
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }
check() { [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ] && pass "pin $1" || fail "pin $1"; }
check "$V72D" 5d4edd425261cd37d367f1cec3a80fac3a05b7c36e1a91ebc29da9bfc8da2836
check src/opus_c04_patchmap.py 9fa0daa8d4706fc5db0c1712baea084d38be7b50dfa31afa49512d2f88238b21
check src/opus_o2_o5_patch.py c85dd9f00190ec8d91d3d40c5ff40d4f62db9519c522dc712bf7d161114c5819
check src/opus_o2_o5_split_cap.hpp 29d0d96e8fccf7b0c9d9f784e2078b1a113b180b119c0eed2569f65bba29058d
check src/opus_row_overflow_sass.py 4c144b445269aee2533b976bad1e9b4ab033608c8a8c61a4d59f6f9f5ffa082d
check src/opus_ptxas_table.py 5b812664c3e337512afd63ad267a8108cd9e9e3d83d383119205b6821877b60a
G() { echo "$OUT/$1/src/gromacs/gmx5x"; }

NEW=$(awk '/^diff --git /{q=$3; sub("^a/","",q)} /^new file mode/{print q}' "$V72D")
python3 -I src/opus_c04_patchmap.py extract "$V72D" $NEW --out "$OUT/v72d" > "$OUT/extract.log" 2>&1 \
    || { cat "$OUT/extract.log"; fail "extract V72D-slim"; exit 1; }
for t in v72d_o1 v72d_o1o2o5; do mkdir -p "$(G $t)" && cp "$(G v72d)"/* "$(G $t)/"; done
for t in v72d_o1 v72d_o1o2o5; do
python3 -I - "$(G $t)/astra_device_list.cu" <<'O1'
import sys
from pathlib import Path
p = Path(sys.argv[1]); s = p.read_text()
old = "            if(c.nAtoms>=32768 && c.inner<=1.27f) splitCap=144;\n"
if s.count(old) != 1:
    sys.exit("O1 anchor found %d times" % s.count(old))
p.write_text(s.replace(old, old.replace("splitCap=144;", "splitCap=192;")))
O1
done && pass "O1 applies (one host line, astra_device_list.cu)" || fail "O1 anchor"
python3 -I src/opus_o2_o5_patch.py apply "$OUT/v72d_o1o2o5" --header src/opus_o2_o5_split_cap.hpp > "$OUT/apply.log" 2>&1 \
    && pass "O2/O5 applies to V72D-slim + O1: $(grep -c '^edited' "$OUT/apply.log") files, $(awk '/^edited/{s+=$3} END{print s}' "$OUT/apply.log") anchors" \
    || { cat "$OUT/apply.log"; fail "O2/O5 does not apply"; }
mkdir -p "$(G v72d_o1o2o5a)" && cp "$(G v72d_o1o2o5)"/* "$(G v72d_o1o2o5a)/"
python3 -I - "$(G v72d_o1o2o5a)/astra_device_list.cu" <<'ADD' && pass "V72A O5 addendum applies (2 launches)" || fail "V72A addendum"
import sys
from pathlib import Path
p = Path(sys.argv[1]); s = p.read_text()
for mode in ("2", "0"):
    old = "a_prune::launch<2,4,%s,128>(x,box,cfg,outer.list,target,splitCap,rows.error,stream);" % mode
    if s.count(old) != 1:
        sys.exit("addendum anchor found %d times" % s.count(old))
    s = s.replace(old, old.replace("rows.error,stream", "rows.error+1,stream"))
p.write_text(s)
ADD
python3 -I src/opus_o2_o5_patch.py diff "$OUT/v72d" "$OUT/v72d_o1" > "$OUT/o1_v72d.diff"
python3 -I src/opus_o2_o5_patch.py diff "$OUT/v72d_o1" "$OUT/v72d_o1o2o5" > "$OUT/o2o5_v72d.diff"
python3 -I src/opus_o2_o5_patch.py diff "$OUT/v72d_o1o2o5" "$OUT/v72d_o1o2o5a" > "$OUT/o5_v72a_addendum.diff"
cmp -s "$(G v72d)/astra_md_gpu.cu" "$(G v72d_o1)/astra_md_gpu.cu" && pass "O1 leaves astra_md_gpu.cu unchanged" || fail "O1 md_gpu"

NVF="-std=c++17 -O3 -arch=sm_86 -lineinfo --expt-relaxed-constexpr -Xcompiler=-fPIC,-Wall,-Wextra,-Werror"
NVF="$NVF -DGMX5X_OPUS_NB -DGMX5X_OPUS_BONDED -DGMX5X_OPUS_LINCS"
build() { tag=$1; d=$(G "$2"); s=$3
    if (cd "$d" && CUDA_VISIBLE_DEVICES="" nvcc $NVF -Xptxas=-v -c "$s" -o "$OUT/obj/$tag.o") > "$OUT/obj/$tag.log" 2>&1
    then echo 0 > "$OUT/obj/$tag.rc"; else echo 1 > "$OUT/obj/$tag.rc"; fi; }
build v72d_md_gpu v72d astra_md_gpu.cu &
build v72d_device_list v72d astra_device_list.cu &
build v72d_o1_device_list v72d_o1 astra_device_list.cu &
build v72d_o1o2o5_md_gpu v72d_o1o2o5 astra_md_gpu.cu &
build v72d_o1o2o5_device_list v72d_o1o2o5 astra_device_list.cu &
build v72d_o1o2o5a_device_list v72d_o1o2o5a astra_device_list.cu &
wait
UNITS="v72d_md_gpu v72d_device_list v72d_o1_device_list v72d_o1o2o5_md_gpu v72d_o1o2o5_device_list v72d_o1o2o5a_device_list"
for u in $UNITS; do
    rc=$(cat "$OUT/obj/$u.rc"); w=$(grep -ci "warning" "$OUT/obj/$u.log" || true)
    [ "$rc" = 0 ] && [ "$w" = 0 ] && pass "sm_86 $u: RC 0, 0 warnings" || fail "sm_86 $u: RC $rc, warnings $w"
done
S="python3 -I src/opus_row_overflow_sass.py"
same() { # base patched label expected-added
    $S same "$OUT/obj/$1.o" "$OUT/obj/$2.o" "$3" --allow-added Prune > "$OUT/r.tmp" 2>&1 || FAIL=1
    cat "$OUT/r.tmp"
    got=$(grep -c "^  added" "$OUT/r.tmp" || true)
    [ "$got" = "$4" ] && pass "$3: exactly $4 added" || fail "$3: $got added, expected $4"
}
same v72d_device_list v72d_o1_device_list "SASS device_list V72D-slim vs +O1" 0
same v72d_md_gpu v72d_o1o2o5_md_gpu "SASS md_gpu V72D-slim vs +O1+O2/O5" 3
same v72d_device_list v72d_o1o2o5_device_list "SASS device_list V72D-slim vs +O1+O2/O5" 3
same v72d_o1o2o5_device_list v72d_o1o2o5a_device_list "SASS device_list +O1+O2/O5 vs +V72A addendum" 0
T="python3 -I src/opus_ptxas_table.py"
for u in md_gpu device_list; do
    $T "$OUT/obj/v72d_$u.log" | sort > "$OUT/ptxas_v72d_$u.txt"
    $T "$OUT/obj/v72d_o1o2o5_$u.log" | sort > "$OUT/ptxas_v72d_o1o2o5_$u.txt"
    lost=$(comm -23 "$OUT/ptxas_v72d_$u.txt" "$OUT/ptxas_v72d_o1o2o5_$u.txt" | wc -l)
    new=$(comm -13 "$OUT/ptxas_v72d_$u.txt" "$OUT/ptxas_v72d_o1o2o5_$u.txt")
    nz=$(printf '%s\n' "$new" | awk 'NF && ($3>0||$4>0||$5>0)' | wc -l)
    [ "$lost" = 0 ] && [ "$nz" = 0 ] && pass "ptxas $u: $(wc -l < "$OUT/ptxas_v72d_$u.txt") pre-existing blocks identical, $(printf '%s\n' "$new" | awk 'NF' | wc -l) new, 0 stack/spill" \
        || fail "ptxas $u: $lost pre-existing blocks changed, $nz new with stack/spill"
done
spill=$(cat "$OUT"/ptxas_v72d_o1o2o5_*.txt | awk '$3>0||$4>0||$5>0' | wc -l)
[ "$spill" = 0 ] && pass "sm_86: no kernel in the patched objects has stack or spill" || echo "INFO $spill kernels with stack/spill"
rm -f "$OUT/r.tmp" "$OUT"/obj/*.o
[ $FAIL = 0 ] && echo "V72D-SLIM O1/O2/O5 OFFLINE CHECK PASSED (sm_86)" || echo "V72D-SLIM O1/O2/O5 OFFLINE CHECK FAILED"
exit $FAIL
