#!/bin/sh
# opus_o2_o5_check.sh OUTDIR [86|80]  (S3-3-OPUS-06, OPUS)
#
# Offline evidence for notes/opus_o2_o5_capacity_spec.md: O2 (inner split-row capacities 256 / 320 / 384 and a setup
# demand probe) and O5 (OuterRowOverflow / InnerRowOverflow attribution), applied by src/opus_o2_o5_patch.py to
# copies of V71.4 (RF) and C04-D (EWALD). Compiles only (CUDA_VISIBLE_DEVICES="", no GPU use); the host tests and the
# scans run on the CPU. ASTRA's patches and every frozen file are only read.
#   Q1 pins; trees extracted from the V71.4 and C04-D patches; the five list files the patch edits are byte-identical
#      in both trees; the patch applies (each anchor exactly once) to both; its +/- lines are identical for both;
#   Q2 compile -Werror -Xptxas=-v, astra_md_gpu.cu and astra_device_list.cu of V71.4 and C04-D, base and patched
#      (RF flags as the gmx5x CMake; EWALD adds GMX5X_C04_HANDSHAKE GMX5X_EWALD, md_gpu GMX5X_C04_BUILD_IMPL), and the
#      inactive variants GMX5X_LIST_V40 (initial-mask prune, md_gpu) and GMX5X_LIST_V21 (rolling prune, device
#      list), base and patched: RC 0, 0 warnings;
#   Q3 SASS: every function of each base object is identical in the patched object, which adds exactly the Cap 256 /
#      320 / 384 instances of shortPruneKernel (md_gpu), fastPruneV10Kernel (device list), initialShortPruneKernel
#      (V40);
#   Q4 SASS: each new instance keeps the floating-point opcode multiset of its Cap 192 instance (order reported);
#      PTX: its floating-point instruction sequence equals the Cap 192 one in program order (src/opus_o2_o5_ptx_fp.py;
#      Cap 144, compiled since V71.3, as the control), so a different SASS order is ptxas scheduling only;
#   Q5 ptxas: each pre-existing entry keeps its resource lines; new instances: 0 stack, 0 spill; nonzero stack/spill
#      entries listed (pre-existing, unchanged);
#   Q6 static_assert negative tests (header bits; ListFailure mirror; C04 disjointness in the EWALD md_gpu);
#   Q7 host tests (g++ -Werror -Wpedantic -Wshadow -Wconversion): policy, environment, decode, probe against an O(n^2)
#      reference and against src/opus_row_overflow_demand.py on the System B and C frames, atom by atom;
#   Q8 C04 ghost span: inner slot-delta scan n 40k..75k, rho 8.5..14, Lz/Lx 0.5 / 1 / 2 against 12288 and 16384;
#   Q9 inner-row memory per capacity.
# Run from the repo root. Writes only under OUTDIR (must not exist). Exit 0 all pass, 1 a check failed, 2 usage.
set -eu
[ $# -ge 1 ] && [ $# -le 2 ] || { echo "usage: $0 OUTDIR [86|80]" >&2; exit 2; }
OUT=$1
ARCH=${2:-86}
case "$ARCH" in 80|86) ;; *) echo "unsupported arch $ARCH" >&2; exit 2 ;; esac
[ -e "$OUT" ] && { echo "refusing existing $OUT" >&2; exit 2; }
[ -f src/opus_o2_o5_patch.py ] || { echo "run from the repo root" >&2; exit 2; }
for t in nvcc g++ python3 cuobjdump c++filt sha256sum awk cmp diff; do
    command -v "$t" > /dev/null 2>&1 || { echo "missing tool: $t" >&2; exit 2; }
done
V714=.work/astra/s2a/v714/rf/gromacs-05a553da8a-gmx5x-v71.4-rf.patch
C04D=.work/astra/s2a/v714/c04d/gromacs-05a553da8a-gmx5x-c04d-sparse-ewald.patch
REF75=.work/opus/row_overflow/demand/poisson_rho8.5_n75000_inner1.28_outer1.84899998.json
check() { # file sha256
    have=$(sha256sum "$1" | cut -d' ' -f1)
    [ "$have" = "$2" ] || { echo "digest mismatch: $1 $have != $2" >&2; exit 2; }
}
check "$V714" 253249e93db1810c8692bd7171981f2e14032f0e73eed72965e99e765a2dcc26
check "$C04D" b20cfb885d15993f5322cd96968f560150ca419709a51c9f771e93783e2b665c
check src/opus_c04_patchmap.py 9fa0daa8d4706fc5db0c1712baea084d38be7b50dfa31afa49512d2f88238b21
check src/opus_row_overflow_demand.py 376c21ec20304eb47f2a91407fe35013519932f9696b671fb1b42541d01c58e0
check src/opus_row_overflow_sass.py 4c144b445269aee2533b976bad1e9b4ab033608c8a8c61a4d59f6f9f5ffa082d
check benchmarks/sp2_surf1268_rf/prod.gro da6b91b6fd5d36dd1d7f1c1f3c0b37e8f7554ebde907b4d8af168d5ec4a43fa5
check benchmarks/sp2_surf762_pme/prod.gro 7b88fc868f413a63382ece77450e09a484403ce917bf0245464baf7ba781e1b5
# PINS-BEGIN
check src/opus_o2_o5_split_cap.hpp 29d0d96e8fccf7b0c9d9f784e2078b1a113b180b119c0eed2569f65bba29058d
check src/opus_o2_o5_patch.py c85dd9f00190ec8d91d3d40c5ff40d4f62db9519c522dc712bf7d161114c5819
check src/opus_o2_o5_frames.py 8a1ae8d1635c9ebd23d701e6a3ebaad5f32d4425f4f577ed069dd47171870aed
check src/opus_o2_o5_ptx_fp.py 7ffcb8f0d35c5fcb8157a860a56315e602c011fa3a36ea4a58a0658afc43c1bb
check src/opus_o2_o5_host_test.cpp 5fccff8d0103df89c35451c57a04da8f908e9e3eab34932c955310afd6bcd862
check "$REF75" 11643bc0590d069ceae106f867759a4746ab5c67a527caed208a7e752af7b04e
check benchmarks/sp2_surf1268_rf/system.top 20f519f952515304cea3525b15fb93b1bc0c714bf022c07b71407721193131bb
check benchmarks/sp2_surf762_pme/system.top c314506948238cfe85e765bb5d5141fab3f71965b69b950e4508d1eb61281111
# PINS-END
FAIL=0
pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; FAIL=1; }
r() { "$@" > "$OUT/r.tmp" 2>&1 && cat "$OUT/r.tmp" || { cat "$OUT/r.tmp"; FAIL=1; }; }
SASS="python3 -I src/opus_row_overflow_sass.py"
mkdir -p "$OUT/obj" "$OUT/fx" "$OUT/neg"
G() { echo "$OUT/$1/src/gromacs/gmx5x"; }

# ---- Q1 trees ----------------------------------------------------------------------------------------------------
for t in v714 c04d; do
    case $t in v714) p=$V714 ;; c04d) p=$C04D ;; esac
    NEW=$(awk '/^diff --git /{p=$3; sub("^a/","",p)} /^new file mode/{print p}' "$p")
    python3 -I src/opus_c04_patchmap.py extract "$p" $NEW --out "$OUT/$t" > "$OUT/extract_$t.log"
    mkdir -p "$(G ${t}_o2o5)"
    cp "$(G $t)"/* "$(G ${t}_o2o5)/"
    python3 -I src/opus_o2_o5_patch.py apply "$OUT/${t}_o2o5" --header src/opus_o2_o5_split_cap.hpp \
        > "$OUT/apply_$t.log" 2>&1 && pass "Q1 patch applies to $t: $(grep -c '^edited' "$OUT/apply_$t.log") files, $(awk '/^edited/{s+=$3} END{print s}' "$OUT/apply_$t.log") anchors, header installed" \
        || { cat "$OUT/apply_$t.log"; fail "Q1 patch does not apply to $t"; }
    python3 -I src/opus_o2_o5_patch.py diff "$OUT/$t" "$OUT/${t}_o2o5" > "$OUT/o2o5_$t.diff"
done
for f in astra_device_list.cu astra_device_list.cuh opus_short_prune.cuh opus_fast_prune.cuh opus_initial_prune.cuh \
         astra_pair_audit.cuh; do
    cmp -s "$(G v714)/$f" "$(G c04d)/$f" && pass "Q1 $f identical in V71.4 and C04-D" || fail "Q1 $f differs"
done
pm() { awk '/^\+\+\+ /{h=($2 ~ /opus_o2_o5_split_cap.hpp$/)} /^[-+]/ && !/^(\+\+\+|---) / && !h' "$1"; }
pm "$OUT/o2o5_v714.diff" > "$OUT/pm_v714.txt"
pm "$OUT/o2o5_c04d.diff" > "$OUT/pm_c04d.txt"
cmp -s "$OUT/pm_v714.txt" "$OUT/pm_c04d.txt" \
    && pass "Q1 O2/O5 edits identical for V71.4 and C04-D: +$(grep -c '^+' "$OUT/pm_v714.txt") -$(grep -c '^-' "$OUT/pm_v714.txt") lines in 6 files, new header $(wc -l < src/opus_o2_o5_split_cap.hpp) lines" \
    || fail "Q1 O2/O5 edits differ between V71.4 and C04-D"
cmp -s src/opus_o2_o5_split_cap.hpp "$(G v714_o2o5)/opus_o2_o5_split_cap.hpp" \
    && cmp -s src/opus_o2_o5_split_cap.hpp "$(G c04d_o2o5)/opus_o2_o5_split_cap.hpp" \
    && pass "Q1 header installed unchanged in both trees" || fail "Q1 installed header differs"
rm -f "$OUT/pm_v714.txt" "$OUT/pm_c04d.txt"
# C04 ghost-span alternative (Q8): ghostSpan = max(kPad, padFor(n)) in C04-D (kPad 16384 under GMX5X_EWALD)
mkdir -p "$(G c04d_padmax)"
cp "$(G c04d)"/* "$(G c04d_padmax)/"
python3 -I - "$(G c04d_padmax)/astra_md_gpu.cu" <<'PADMAX'
import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
old = "            ghostSpan=padFor(n);\n"
if s.count(old) != 1:
    sys.exit("padmax anchor found %d times" % s.count(old))
p.write_text(s.replace(old, "            ghostSpan=std::max(kPad,padFor(n)); // never below kPad (16384 under GMX5X_EWALD)\n"))
PADMAX

# ---- Q2 compiles ---------------------------------------------------------------------------------------------------
NVF="-std=c++17 -O3 -arch=sm_$ARCH -lineinfo --expt-relaxed-constexpr -Xcompiler=-fPIC,-Wall,-Wextra,-Werror"
NVF="$NVF -DGMX5X_OPUS_NB -DGMX5X_OPUS_BONDED -DGMX5X_OPUS_LINCS"
EW="-DGMX5X_C04_HANDSHAKE -DGMX5X_EWALD"
build() { # tag tree source flags...
    tag=$1; d=$(G "$2"); s=$3; shift 3
    if (cd "$d" && CUDA_VISIBLE_DEVICES="" nvcc $NVF "$@" -Xptxas=-v -c "$s" -o "$OUT/obj/$tag.o") \
        > "$OUT/obj/$tag.log" 2>&1; then echo 0 > "$OUT/obj/$tag.rc"; else echo 1 > "$OUT/obj/$tag.rc"; fi
}
UNITS=""
for t in v714 v714_o2o5; do # wave 1, at most 8 concurrent nvcc
    build ${t}_md_gpu $t astra_md_gpu.cu & build ${t}_device_list $t astra_device_list.cu &
    UNITS="$UNITS ${t}_md_gpu ${t}_device_list"
done
for t in c04d c04d_o2o5; do
    build ${t}_md_gpu $t astra_md_gpu.cu $EW -DGMX5X_C04_BUILD_IMPL & build ${t}_device_list $t astra_device_list.cu $EW &
    UNITS="$UNITS ${t}_md_gpu ${t}_device_list"
done
wait
for t in v714 v714_o2o5; do # wave 2: inactive variants, C04-D ghost-span alternative
    build ${t}_v40_md_gpu $t astra_md_gpu.cu -DGMX5X_LIST_V40 & build ${t}_v21_device_list $t astra_device_list.cu -DGMX5X_LIST_V21 &
    UNITS="$UNITS ${t}_v40_md_gpu ${t}_v21_device_list"
done
build c04d_padmax_md_gpu c04d_padmax astra_md_gpu.cu $EW -DGMX5X_C04_BUILD_IMPL &
UNITS="$UNITS c04d_padmax_md_gpu"
wait
for u in $UNITS; do
    rc=$(cat "$OUT/obj/$u.rc"); w=$(grep -ci "warning" "$OUT/obj/$u.log" || true)
    [ "$rc" = 0 ] && [ "$w" = 0 ] && pass "Q2 sm_$ARCH $u: RC 0, 0 warnings" || fail "Q2 sm_$ARCH $u: RC $rc, warnings $w"
done
for u in $UNITS; do cuobjdump -sass "$OUT/obj/$u.o" > "$OUT/obj/$u.o.sass" & done
wait

# ---- Q3 SASS identity ----------------------------------------------------------------------------------------------
same() { # base patched label expected-added-heads
    b=$1; p=$2; label=$3; want=$4
    $SASS same "$OUT/obj/$b.o" "$OUT/obj/$p.o" "$label" --allow-added Prune > "$OUT/r.tmp" 2>&1 || FAIL=1
    cat "$OUT/r.tmp"
    got=$(sed -n 's/^  added void gmx5x::[a-z_]*::\([A-Za-z0-9]*<[^>]*>\).*/\1/p' "$OUT/r.tmp" | sort | tr '\n' ' ')
    [ "$got" = "$want" ] && pass "$label: added set is exactly [ $got]" || fail "$label: added [ $got] != [ $want]"
}
heads() { for c in 256 320 384; do echo "$1<$c, $2>"; done; }
SHORT=$(heads shortPruneKernel '1, 12' | sort | tr '\n' ' ')
FAST=$(heads fastPruneV10Kernel '1, 2, 0' | sort | tr '\n' ' ')
BOTH=$({ heads initialShortPruneKernel 16; heads shortPruneKernel '1, 12'; } | sort | tr '\n' ' ')
same v714_md_gpu v714_o2o5_md_gpu "Q3 sm_$ARCH md_gpu V71.4 vs +O2/O5 (RF)" "$SHORT"
same v714_device_list v714_o2o5_device_list "Q3 sm_$ARCH device_list V71.4 vs +O2/O5 (RF)" "$FAST"
same c04d_md_gpu c04d_o2o5_md_gpu "Q3 sm_$ARCH md_gpu C04-D vs +O2/O5 (EWALD)" "$SHORT"
same c04d_device_list c04d_o2o5_device_list "Q3 sm_$ARCH device_list C04-D vs +O2/O5 (EWALD)" "$FAST"
same v714_v40_md_gpu v714_o2o5_v40_md_gpu "Q3 sm_$ARCH md_gpu V40 variant vs +O2/O5" "$BOTH"
same v714_v21_device_list v714_o2o5_v21_device_list "Q3 sm_$ARCH device_list V21 variant vs +O2/O5" "$FAST"

# ---- Q4 new instances keep the FP opcodes of Cap 192 ---------------------------------------------------------------
for c in 256 320 384; do
    for t in v714_o2o5 c04d_o2o5; do
        r $SASS immed "$OUT/obj/${t}_md_gpu.o" "shortPruneKernel<192" "shortPruneKernel<$c" "Q4 sm_$ARCH $t short prune 192 vs $c" --fp
        r $SASS immed "$OUT/obj/${t}_device_list.o" "fastPruneV10Kernel<192" "fastPruneV10Kernel<$c" "Q4 sm_$ARCH $t fast prune 192 vs $c" --fp
    done
    r $SASS immed "$OUT/obj/v714_o2o5_v40_md_gpu.o" "initialShortPruneKernel<192" "initialShortPruneKernel<$c" \
        "Q4 sm_$ARCH V40 initial prune 192 vs $c" --fp
done

PTXFP="python3 -I src/opus_o2_o5_ptx_fp.py"
for c in 144 256 320 384; do
    for t in v714_o2o5 c04d_o2o5; do
        r $PTXFP "$OUT/obj/${t}_md_gpu.o" shortPruneKernelILi192E "shortPruneKernelILi${c}E" "Q4 sm_$ARCH $t PTX short prune 192 vs $c"
        r $PTXFP "$OUT/obj/${t}_device_list.o" fastPruneV10KernelILi192E "fastPruneV10KernelILi${c}E" "Q4 sm_$ARCH $t PTX fast prune 192 vs $c"
    done
    r $PTXFP "$OUT/obj/v714_o2o5_v40_md_gpu.o" initialShortPruneKernelILi192E "initialShortPruneKernelILi${c}E" \
        "Q4 sm_$ARCH V40 PTX initial prune 192 vs $c"
done

# ---- Q5 ptxas resources --------------------------------------------------------------------------------------------
r $SASS ptxas "$OUT/obj/v714_o2o5_md_gpu.log" "$ARCH" "Q5 V71.4+O2/O5 md_gpu" shortPruneKernel
r $SASS ptxas "$OUT/obj/v714_o2o5_device_list.log" "$ARCH" "Q5 V71.4+O2/O5 device_list" fastPruneV10Kernel
r $SASS ptxas "$OUT/obj/c04d_o2o5_md_gpu.log" "$ARCH" "Q5 C04-D+O2/O5 md_gpu" shortPruneKernel
r $SASS ptxas "$OUT/obj/v714_o2o5_v40_md_gpu.log" "$ARCH" "Q5 V40+O2/O5 md_gpu" initialShortPruneKernel
python3 -I - "$OUT/obj" "$ARCH" > "$OUT/r.tmp" 2>&1 <<'EOF' || FAIL=1
import re, subprocess, sys
from pathlib import Path
obj, arch = Path(sys.argv[1]), sys.argv[2]
ZERO = " 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
def entries(log):
    """{name: resource lines}: entries (registers, smem) and every 'Function properties' block (stack, spill)."""
    out, kernels, entry, props = {}, set(), None, None
    for line in Path(log).read_text().splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            entry = props = m.group(1); kernels.add(entry); out.setdefault(entry, []); continue
        m = re.search(r"Function properties for (\S+)", line)
        if m:
            props = m.group(1); out.setdefault(props, []); continue
        text = re.sub(r"^ptxas info\s*:\s*", "", line.strip())
        if "bytes stack frame" in line and props:
            out[props].append(text)
        elif re.search(r"Used \d+ registers", line) and entry:
            out[entry].append(text)
    return out, kernels
def dem(n):
    return subprocess.run(["c++filt"], input=n, capture_output=True, text=True).stdout.strip()
bad = 0
for base, pat in (("v714", "v714_o2o5"), ("c04d", "c04d_o2o5")):
    for unit in ("md_gpu", "device_list"):
        (b, bk), (p, pk) = entries(obj / f"{base}_{unit}.log"), entries(obj / f"{pat}_{unit}.log")
        same = [k for k in b if p.get(k) == b[k]]
        missing = [k for k in b if k not in p]
        changed = [k for k in b if k in p and p[k] != b[k]]
        added = [k for k in p if k not in b]
        stacked = [k for k in added if any("stack frame" in s for s in p[k])]
        zero = [k for k in stacked if all(ZERO in " " + s for s in p[k] if "stack frame" in s)]
        ok = not missing and not changed and len(pk - bk) == 3 and len(zero) == len(stacked) >= 3
        bad += not ok
        print("%s Q5 sm_%s %s %s: %d pre-existing ptxas blocks identical, %d changed, %d missing; %d new kernels, "
              "%d/%d new blocks 0 stack / 0 spill" % ("PASS" if ok else "FAIL", arch, pat, unit, len(same),
                                                      len(changed), len(missing), len(pk - bk), len(zero), len(stacked)))
        for k in changed + missing:
            print("    changed/missing: %s" % dem(k)[:140])
        for k in sorted(b):
            nz = [s for s in b[k] if "stack frame" in s and ZERO not in " " + s]
            if nz:
                print("    pre-existing nonzero (identical in %s): %s | %s" % (pat, dem(k)[:100], nz[0]))
sys.exit(1 if bad else 0)
EOF
cat "$OUT/r.tmp"

# ---- Q6 static_assert negative tests -------------------------------------------------------------------------------
neg_host() { # label sed-expression expected-message
    mkdir -p "$OUT/neg/$1"
    sed "$2" src/opus_o2_o5_split_cap.hpp > "$OUT/neg/$1/opus_o2_o5_split_cap.hpp"
    cmp -s src/opus_o2_o5_split_cap.hpp "$OUT/neg/$1/opus_o2_o5_split_cap.hpp" && { fail "Q6 $1: edit did not apply"; return; }
    printf '#include "opus_o2_o5_split_cap.hpp"\nint main(){return 0;}\n' > "$OUT/neg/$1/t.cpp"
    if g++ -std=c++17 -fsyntax-only -I"$OUT/neg/$1" "$OUT/neg/$1/t.cpp" > "$OUT/neg/$1.log" 2>&1; then
        fail "Q6 $1: compiled"
    else
        grep -q "$3" "$OUT/neg/$1.log" && pass "Q6 $1: refused with \"$3\"" || fail "Q6 $1: wrong error"
    fi
}
neg_host outer_overlaps_pair_audit 's/kOuterRowOverflow = 0x100;/kOuterRowOverflow = 0x80;/' "O5 bits overlap a failure bit in use"
neg_host inner_equals_outer 's/kInnerRowOverflow = 0x200;/kInnerRowOverflow = 0x100;/' "O5 bits are distinct"
neg_host inner_two_bits 's/kInnerRowOverflow = 0x200;/kInnerRowOverflow = 0x600;/' "O5 bits are single bits"
neg_nvcc() { # label tree file sed-expression source expected-message flags...
    label=$1; tree=$2; file=$3; expr=$4; src=$5; msg=$6; shift 6
    mkdir -p "$OUT/neg/$label"
    cp -r "$OUT/$tree/src" "$OUT/neg/$label/"
    sed "$expr" "$(G "$tree")/$file" > "$OUT/neg/$label/src/gromacs/gmx5x/$file"
    cmp -s "$(G "$tree")/$file" "$OUT/neg/$label/src/gromacs/gmx5x/$file" && { fail "Q6 $label: edit did not apply"; return; }
    if (cd "$OUT/neg/$label/src/gromacs/gmx5x" && CUDA_VISIBLE_DEVICES="" nvcc $NVF "$@" -c "$src" -o /dev/null) \
        > "$OUT/neg/$label.log" 2>&1; then
        fail "Q6 $label: compiled"
    else
        grep -q "$msg" "$OUT/neg/$label.log" && pass "Q6 $label: refused with \"$msg\"" || fail "Q6 $label: wrong error"
    fi
    rm -r "$OUT/neg/$label/src"
}
neg_nvcc enum_mirror v714_o2o5 opus_o2_o5_split_cap.hpp 's/kDeltaOverflow = 0x8;/kDeltaOverflow = 0x40;/' \
    astra_device_list.cu "o2 decoder mirrors the device list failure bits"
neg_nvcc c04_disjoint c04d_o2o5 opus_c04_ewald_host.hpp \
    's/^constexpr int kFailEwaldMask *= kFailEwaldBoxShrink/constexpr int kFailEwaldMask = 0x200 | kFailEwaldBoxShrink/' \
    astra_md_gpu.cu "O5 bits collide with the C04 failure bits" $EW -DGMX5X_C04_BUILD_IMPL

# ---- Q7 host tests -------------------------------------------------------------------------------------------------
HF="-std=c++17 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror"
if g++ $HF -Isrc src/opus_o2_o5_host_test.cpp -o "$OUT/host_test" > "$OUT/host_build.log" 2>&1; then
    pass "Q7 host test build: g++ $(g++ -dumpversion) $HF, 0 warnings"
else
    cat "$OUT/host_build.log"; fail "Q7 host test build"
fi
r python3 -I src/opus_o2_o5_frames.py export --gro benchmarks/sp2_surf1268_rf/prod.gro \
    --top benchmarks/sp2_surf1268_rf/system.top --inner 1.25699997 --outer 1.84300005 --label B_surf1268 --out "$OUT/fx/B.bin"
r python3 -I src/opus_o2_o5_frames.py export --gro benchmarks/sp2_surf762_pme/prod.gro \
    --top benchmarks/sp2_surf762_pme/system.top --inner 1.27999997 --outer 1.84899998 --label C_surf762 --out "$OUT/fx/C.bin"
if [ -x "$OUT/host_test" ]; then
    (cd "$OUT" && ./host_test fx/B.bin fx/C.bin) > "$OUT/host_test.log" 2>&1 || FAIL=1
    cat "$OUT/host_test.log"
    grep -q "^T7 B_surf1268 .*probe max 114 .*67566/67566 atoms equal" "$OUT/host_test.log" \
        && grep -q "^T7 C_surf762 .*probe max 124 .*90483/90483 atoms equal" "$OUT/host_test.log" \
        && grep -q "^O2/O5 HOST TESTS PASSED" "$OUT/host_test.log" \
        && pass "Q7 host tests: probe = demand tool on every atom of B (max 114) and C (max 124)" || fail "Q7 host tests"
fi
rm -f "$OUT"/fx/*.bin

# ---- Q8 C04 ghost span -----------------------------------------------------------------------------------------------
r $SASS same "$OUT/obj/c04d_md_gpu.o" "$OUT/obj/c04d_padmax_md_gpu.o" "Q8 sm_$ARCH md_gpu C04-D vs max(kPad, padFor(n)) (EWALD)"
PP="-std=c++17 -E -Xcompiler -P -x cu -DGMX5X_OPUS_NB -DGMX5X_OPUS_BONDED -DGMX5X_OPUS_LINCS $EW -DGMX5X_C04_BUILD_IMPL"
for t in c04d c04d_padmax; do
    (cd "$(G $t)" && nvcc $PP astra_md_gpu.cu > "$OUT/pp_ew_$t.i" 2> "$OUT/pp_ew_$t.log") || fail "Q8 EWALD preprocess $t"
done
diff "$OUT/pp_ew_c04d.i" "$OUT/pp_ew_c04d_padmax.i" > "$OUT/pp_ew_padmax.diff" || true
added=$(grep -c '^>' "$OUT/pp_ew_padmax.diff" || true); removed=$(grep -c '^<' "$OUT/pp_ew_padmax.diff" || true)
[ "$added" = 1 ] && [ "$removed" = 1 ] \
    && pass "Q8 EWALD translation unit: one line differs: $(grep '^<' "$OUT/pp_ew_padmax.diff" | sed 's/^< *//') -> $(grep '^>' "$OUT/pp_ew_padmax.diff" | sed 's/^> *//')" \
    || fail "Q8 EWALD translation unit +$added/-$removed lines"
rm -f "$OUT"/pp_ew_*.i
r python3 -I src/opus_o2_o5_frames.py padscan --n 40000 50000 60000 75000 --rho 8.5 10 12 14 --aspect 1 0.5 2 \
    --inner 1.28 --outer 1.84899998 --json "$OUT/padscan_c04.json" --check-json "$REF75"
python3 -I - "$OUT/padscan_c04.json" <<'SUMMARY'
import json, sys
rows = json.load(open(sys.argv[1]))["rows"]
for aspect in sorted({r["aspect"] for r in rows}):
    sel = [r for r in rows if r["aspect"] == aspect]
    for span in ("12288", "16384"):
        over = ["n=%d rho=%g (%.3f)" % (r["n"], r["rho"], r["ratio"][span]) for r in sel if r["max"] > int(span)]
        print("Q8 Lz/Lx %.1f span %s: max ratio %.3f; overflow (max inner slot delta > span) in %d/%d cases%s"
              % (aspect, span, max(r["ratio"][span] for r in sel), len(over), len(sel),
                 (": " + ", ".join(over)) if over else ""))
SUMMARY

# ---- Q9 memory -----------------------------------------------------------------------------------------------------
python3 -I - <<'EOF'
for label, n in (("System B", 67566), ("System C", 90483), ("kMaxListAtoms", 131072)):
    padded = (n + 7) // 8 * 8
    print("Q9 %s N=%d inner rows (uint32 slots): %s" % (label, n, "  ".join(
        "cap %d %.1f MB" % (c, padded * c * 4 / 1e6) for c in (192, 256, 320, 384))))
print("Q9 O5: one more int per list (error[1]) and one pinned host int")
EOF
echo "toolkit: nvcc $(nvcc --version | awk '/release/{print $5}' | tr -d ,), sm_$ARCH; g++ $(g++ -dumpversion)"
rm -f "$OUT/r.tmp"
if [ $FAIL = 0 ]; then echo "O2/O5 OFFLINE CHECK PASSED (sm_$ARCH)"; else echo "O2/O5 OFFLINE CHECK FAILED (sm_$ARCH)"; fi
exit $FAIL
