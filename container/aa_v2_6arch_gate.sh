#!/usr/bin/env bash
# 6-Arch CUDA 12.2.2 Strict Gatekeeper for gmx5x AA-V2 (owned by NOVA 0.5).
# Verifies across sm_70, sm_75, sm_80, sm_86, sm_89, sm_90:
#   1. ZERO -use_fast_math in AA-V2 container/build definitions
#   2. ZERO compiler warnings (-Xcompiler=-Wall,-Wextra -Werror all-warnings)
#   3. ZERO register spills across ALL compiled kernels on ALL 6 architectures
#   4. Optional static 32-bit index guard (--strict-32bit) for 500k-1M readiness
#
# Usage:
#   ./container/aa_v2_6arch_gate.sh [--targets "aa_md_cli.cu"] [--out-dir <dir>] [--strict-32bit] [--allow-warnings] [--allow-spills]

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGETS="aa_md_cli.cu"
OUT_DIR="${ROOT}/.work/nova_v2/gate_6arch"
STRICT_32BIT=0
LINT_ONLY=0
ALLOW_WARNINGS=0
ALLOW_SPILLS=0
CUDA_IMAGE="${AA_V2_CUDA_IMAGE:-nvidia/cuda:12.2.2-devel-ubuntu22.04}"
ARCHES="${AA_V2_ARCHES:-sm_70 sm_75 sm_80 sm_86 sm_89 sm_90}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --targets)        TARGETS="$2"; shift 2 ;;
        --out-dir)        OUT_DIR="$2"; shift 2 ;;
        --strict-32bit)   STRICT_32BIT=1; shift ;;
        --lint-only)      LINT_ONLY=1; shift ;;
        --allow-warnings) ALLOW_WARNINGS=1; shift ;;
        --allow-spills)   ALLOW_SPILLS=1; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "${OUT_DIR}"

# 1. Fail closed on any -use_fast_math in non-comment lines of AA-V2 container build files
for f in "${ROOT}/container/Dockerfile.aa_v2_multiarch" "${ROOT}/container/build_and_publish_aa_v2_sif.sh"; do
    [[ -f "${f}" ]] || continue
    if grep -n -v '^[[:space:]]*#' "${f}" | grep -E -- '(^|[^[:alnum:]_])-?-use_fast_math'; then
        echo "FAIL-CLOSED: -use_fast_math is forbidden in AA-V2 Track-A builds (${f})!" >&2
        exit 10
    fi
done

# Deterministic hash matching BUILD_MANIFEST.txt in build_and_publish_aa_v2_sif.sh
SRC_TREE_SHA256="$(
    cd "${ROOT}"
    {
        find src -maxdepth 1 -type f \( -name '*.cuh' -o -name '*.hpp' -o -name '*.cu' -o -name 'aa_hmr_top.py' \)
        [[ -f container/Dockerfile.aa_v2_multiarch ]] && echo "container/Dockerfile.aa_v2_multiarch"
        [[ -f container/gmx5x_aa_hpc_run.sh ]] && echo "container/gmx5x_aa_hpc_run.sh"
    } | sort -u | xargs sha256sum | sha256sum | awk '{print $1}'
)"

# 2. Optional strict 32-bit index-width audit across ALL active AA-V2 & list sources (ORION lint_widths rules)
if (( STRICT_32BIT == 1 )); then
    python3 - "${ROOT}/src" <<'PY'
import pathlib, re, sys

folder = pathlib.Path(sys.argv[1])
NARROW = re.compile(r"\b(u?int(?:8|16)_t|unsigned short|u?short[234]?|u?char[234]?|USHRT_MAX)\b")
PACKED = re.compile(r"<<\s*(?:8|16|24)\b|>>\s*(?:8|16|24)\b|0x[Ff]{2}(?:[Ff]{2})?[Uu]?\b|\b(?:65535|32767)\b")
STRIDE = re.compile(r"\bint\s+\w+\s*=\s*[^;=]*\b(?!size_t)\w+\s*\*\s*(?:cfg\.\w+|[mM]ax\w+|kMax\w+|\w+PerRow\w*)\s*;")
ROW    = re.compile(r"\[\s*\w+\s*\*\s*(?:[\w.]*[mM]ax\w+|kMax\w+|[\w.]*PerRow\w*)\s*[\]+]")
PAIRS  = re.compile(r"(\w+)\s*\*\s*\(\s*\1\s*[-+]\s*1\s*\)")
LATE   = re.compile(r"size_t\(\s*[\w.]+\s*\*\s*[\w.]+\s*\)")
RULES  = (
    ("narrow type", NARROW),
    ("packed bits", PACKED),
    ("32-bit row start", STRIDE),
    ("32-bit row start", ROW),
    ("32-bit n*(n-1)", PAIRS),
    ("size_t after an int product", LATE),
)
# Documented safe local exceptions (synced with ORION .work/orion/tests/lint_widths.py)
ALLOWED = [
    ("*", r"Warp >> \((subId|halfW) \* (8|16)\)\) & 0xFF", "lanes of one water in warp mask"),
    ("*", r"\bchar\b|solHydrogen", "text, file bytes or one flag per atom"),
    ("aa_list.cuh", r"s_shell|s_mid|s_far|kMaxRowPosition", "local outer-row position < 65535"),
    ("aa_water_cluster_nb.cuh", r".", "legacy cluster mode refused >65536 waters"),
    ("aa_water_quad_nb.cuh", r".", "legacy quad mode refused >65536 waters"),
    ("aa_water_nb.cuh", r"uint8_t.*code|s_code", "retired two-zone per-pair code"),
    ("aa_list_audit.cuh", r"(ci|qi|ti) \* kMax|pk (>> 16|& 0xFFFF)", "legacy modes <=65536 waters"),
    ("aa_md_cli.cu", r"pk (>> 16|& 0xFFFF)", "cellslot local slot packing"),
    ("aa_water_tile16_nb.cuh", r"uint8_t|ti \* kMaxTile16Inner", "tile-local slots <=65536 waters"),
    ("aa_water_cellslot_nb.cuh", r".", "retired cellslot local slots"),
    ("aa_standalone_bench.cu", r"[cC]luster|hCInner|hCOuter|cInner|cOuter|expandC", "host copy of legacy cluster rows"),
    ("aa_integrator.cuh", r"int8_t|uint8_t", "per-step flag"),
    ("aa_xtc_io.hpp", r".", "XTC byte stream"),
    ("aa_trr_io.hpp", r".", "TRR byte stream"),
    ("aa_v2_checkpoint.hpp", r"uint8_t|p\[0\]\)<<24", "checkpoint bytes & checksum"),
    ("aa_pme.cuh", r"d_brickG|\bgp\b", "unused legacy M5t 4x4x4 brick spread (not called in AA-V2)"),
    ("aa_v2_shd_list.cuh", r"__shared__.*uint16_t|static_assert|\bouterJ\b|\bcols\b|\bs_col\b|\bhead\b|h >> 16|h & 0xffffu|x >> 16|uint32_t\(i\) << 16|kShdRow|\b(?:m\.)?(?:pair|to|test|from)\b|0xffffu|q\[2 \* k|&cell\[|\* 37\) >> 8", "brick-local slot <1024 / head <=16 / Murmur3 hash / v2-v3 local rows (audited 0 global IDs)"),
    ("aa_v2_water_half_nb.cuh", r"__shared__.*uint16_t|static_assert|h & 0xffffu|h >> 16|\bjs\.|two >> 16|two & 0xffffu|\bpart[012]?\b.*(?:<< 16|>> 16|& 0xffffu)", "brick-local slot <1024 / pair header & part unpack (audited 0 global IDs)"),
]

def code_lines(text):
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    for num, line in enumerate(text.split("\n"), 1):
        line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
        yield num, re.sub(r"//.*", "", line).rstrip()

bad = []
checked_files = 0
for path in sorted(p for p in folder.iterdir() if re.fullmatch(r"aa_.*\.(cuh|hpp|cu)", p.name)):
    checked_files += 1
    for num, line in code_lines(path.read_text(errors="replace")):
        for rule, pat in RULES:
            if pat.search(line) and not (rule == "narrow type" and re.search(r"\bconst char\s*\*|\bchar\s*\*+\s*argv|std::string", line)):
                ok = any(name in ("*", path.name) and re.search(code, line) for name, code, _ in ALLOWED)
                if not ok:
                    bad.append(f"{path.name}:{num}: [{rule}] {line.strip()[:120]}")

if bad:
    print("FAIL-CLOSED (--strict-32bit): unsafe index-width trap(s) found:", file=sys.stderr)
    for item in bad[:40]:
        print(" ", item, file=sys.stderr)
    sys.exit(11)
print(f"[aa_v2_6arch_gate] --strict-32bit PASS ({checked_files} aa_*.{{cuh,hpp,cu}} files checked, 0 unsafe traps)")
PY
fi

if (( LINT_ONLY == 1 )); then
    exit 0
fi

WERROR_FLAG="-Werror all-warnings"
if (( ALLOW_WARNINGS == 1 )); then
    WERROR_FLAG=""
fi

echo "[aa_v2_6arch_gate] image=${CUDA_IMAGE} arches=(${ARCHES}) targets=(${TARGETS}) werror=${WERROR_FLAG:-OFF}"

docker run --rm --cpus=2 \
    -v "${ROOT}/src:/src:ro" \
    -v "${OUT_DIR}:/out" \
    -e TARGETS="${TARGETS}" \
    -e ARCHES="${ARCHES}" \
    -e WERROR_FLAG="${WERROR_FLAG}" \
    "${CUDA_IMAGE}" bash -c '
set -euo pipefail
mkdir -p /tmp/obj
BASE_FLAGS="-std=c++17 -O3 -lineinfo -Xcompiler=-Wall,-Wextra -Xptxas -v -I/src"
for tgt in ${TARGETS}; do
    stem="$(basename "${tgt}" .cu)"
    for sm in ${ARCHES}; do
        log="/out/${stem}_${sm}.log"
        nvcc ${BASE_FLAGS} ${WERROR_FLAG} -arch="${sm}" -c "/src/${tgt}" -o "/tmp/obj/${stem}_${sm}.o" 2> "${log}"
        echo "  OK ${tgt} ${sm}"
    done
done
chown -R '"$(id -u):$(id -g)"' /out
'

python3 - "${OUT_DIR}" "${TARGETS}" "${ARCHES}" "${ALLOW_SPILLS}" "${SRC_TREE_SHA256}" "${CUDA_IMAGE}" "${STRICT_32BIT}" <<'PY'
import json, os, re, sys

out_dir, targets_s, arches_s, allow_spills_s, src_tree_sha, cuda_image, strict_32_s = sys.argv[1:8]
targets = targets_s.split()
arches = arches_s.split()
allow_spills = int(allow_spills_s)

report = {
    "src_tree_sha256": src_tree_sha,
    "cuda_image": cuda_image,
    "arches": arches,
    "strict_32bit": bool(int(strict_32_s)),
    "targets": {},
    "total_spills": 0,
    "total_warnings": 0,
    "pass": True,
}

for tgt in targets:
    stem = os.path.splitext(os.path.basename(tgt))[0]
    t_entry = {}
    for sm in arches:
        log_path = os.path.join(out_dir, f"{stem}_{sm}.log")
        txt = open(log_path).read()
        warns = [l for l in txt.splitlines() if "warning:" in l.lower() or "warning #" in l.lower()]
        kernels = 0
        max_regs = 0
        max_smem = 0
        spills = []
        cur = None
        for line in txt.splitlines():
            m = re.search(r"Compiling entry function '([^']+)'", line)
            if m:
                cur = m.group(1)
                kernels += 1
            mr = re.search(r"Used (\d+) registers", line)
            if mr:
                max_regs = max(max_regs, int(mr.group(1)))
            ms = re.search(r"(\d+) bytes smem", line)
            if ms:
                max_smem = max(max_smem, int(ms.group(1)))
            m2 = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if m2:
                st, ld = int(m2.group(1)), int(m2.group(2))
                if st or ld:
                    spills.append({"kernel": cur, "store_bytes": st, "load_bytes": ld})
        t_entry[sm] = {
            "kernels": kernels,
            "warnings": len(warns),
            "spills": len(spills),
            "max_regs": max_regs,
            "max_smem_bytes": max_smem,
            "spill_details": spills,
        }
        report["total_spills"] += len(spills)
        report["total_warnings"] += len(warns)
        print(f"{tgt} {sm}: kernels={kernels} warns={len(warns)} spills={len(spills)} max_regs={max_regs} max_smem={max_smem}B")
        for sp in spills:
            print(f"  SPILL {tgt} {sm}: {sp['kernel']} ({sp['store_bytes']}B st, {sp['load_bytes']}B ld)")
    report["targets"][tgt] = t_entry

if report["total_spills"] > 0 and not allow_spills:
    report["pass"] = False

rep_path = os.path.join(out_dir, "gate_6arch_report.json")
with open(rep_path, "w") as f:
    json.dump(report, f, indent=2)
print(f"REPORT={rep_path} PASS={report['pass']} TOTAL_WARNS={report['total_warnings']} TOTAL_SPILLS={report['total_spills']}")
sys.exit(0 if report["pass"] else 1)
PY
