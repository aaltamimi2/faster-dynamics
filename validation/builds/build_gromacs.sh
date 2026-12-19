#!/usr/bin/env bash
# Build GROMACS arms S (2026.4), T (05a553da8a), P (V71.3 RF), CPU_DOUBLE, or C03 (R3 SM89 only)
# per GROMACS-validation.md section 09 & 26.
# NEVER run on the local WSL workstation; run on an authorized remote GPU host only.
# NEVER stack V71.3 and C03 patches.
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: build_gromacs.sh --host <HOST> --arm <S|T|P|CPU_DOUBLE|C03> \
  --gmx-git <CLONE_DIR> --repo <FD_REPO> --work <BUILD_ROOT> \
  --sm <89|90|120|86> [--simd AVX2_256] [--jobs 8] [--container-digest <DIGEST>] \
  [--regtests-dir <DIR>] [--dry-run]
EOF
  exit 2
}

HOST=""
ARM=""
GMX_GIT=""
FD_REPO=""
WORK=""
SM=""
SIMD="AVX2_256"
JOBS="8"
CONTAINER_DIGEST=""
REGTESTS_DIR=""
DRY_RUN="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --arm) ARM="$2"; shift 2 ;;
    --gmx-git) GMX_GIT="$2"; shift 2 ;;
    --repo) FD_REPO="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --sm) SM="$2"; shift 2 ;;
    --simd) SIMD="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --container-digest) CONTAINER_DIGEST="$2"; shift 2 ;;
    --regtests-dir) REGTESTS_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN="1"; shift ;;
    *) usage ;;
  esac
done

[[ -n "$HOST" && -n "$ARM" && -n "$FD_REPO" && -n "$WORK" ]] || usage

# Guard against accidental local WSL compilation.
if [[ "$DRY_RUN" != "1" ]] && grep -qi microsoft /proc/version 2>/dev/null; then
  echo "ERROR: Refusing to compile GROMACS inside local WSL (use an authorized remote host)." >&2
  exit 1
fi

STABLE_SHA="6c69f720aa7378fddfee67f99d51aff21ccfb0a2"
BASE_SHA="05a553da8ab70cec2657bb669adbc3927ba42d64"
V713_PATCH="$FD_REPO/patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch"
V713_SHA="bcbe3416bb76c370110caa9ee150eb266e9bd6abe0895e97ba2f5d4517e0ea7e"
C03_PATCH="$FD_REPO/patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch"
C03_SHA="3010ae2f02ffeb8d776232279cb86fcfb1e588b1e2b6c68ab748ade84cdbb763"

PATCH_PATH=""
PATCH_EXPECTED_SHA=""
SRC_COMMIT=""
SRC_RELEASE=""
PRECISION="mixed"

case "$ARM" in
  S)
    SRC_COMMIT="$STABLE_SHA"
    SRC_RELEASE="2026.4"
    [[ -n "$SM" ]] || usage
    CMAKE_GPU_ARGS=(-DGMX_GPU=CUDA -DGMX_DOUBLE=OFF "-DCMAKE_CUDA_ARCHITECTURES=${SM}-real")
    ;;
  T)
    SRC_COMMIT="$BASE_SHA"
    SRC_RELEASE="05a553da8a-diagnostic"
    [[ -n "$SM" ]] || usage
    CMAKE_GPU_ARGS=(-DGMX_GPU=CUDA -DGMX_DOUBLE=OFF "-DCMAKE_CUDA_ARCHITECTURES=${SM}-real")
    ;;
  P)
    SRC_COMMIT="$BASE_SHA"
    SRC_RELEASE="05a553da8a+v71.3"
    PATCH_PATH="$V713_PATCH"
    PATCH_EXPECTED_SHA="$V713_SHA"
    [[ -n "$SM" ]] || usage
    CMAKE_GPU_ARGS=(-DGMX_GPU=CUDA -DGMX_DOUBLE=OFF "-DCMAKE_CUDA_ARCHITECTURES=${SM}-real")
    ;;
  C03)
    if [[ "$HOST" != "R3" || "$SM" != "89" ]]; then
      echo "ERROR: C03 historical replay build is restricted to host=R3 and SM=89 (got host=$HOST sm=$SM)." >&2
      exit 1
    fi
    SRC_COMMIT="$BASE_SHA"
    SRC_RELEASE="05a553da8a+c03-historical"
    PATCH_PATH="$C03_PATCH"
    PATCH_EXPECTED_SHA="$C03_SHA"
    CMAKE_GPU_ARGS=(-DGMX_GPU=CUDA -DGMX_DOUBLE=OFF -DCMAKE_CUDA_ARCHITECTURES=89-real)
    ;;
  CPU_DOUBLE)
    SRC_COMMIT="$BASE_SHA"
    SRC_RELEASE="05a553da8a-double"
    PRECISION="double"
    CMAKE_GPU_ARGS=(-DGMX_GPU=OFF -DGMX_DOUBLE=ON)
    ;;
  *)
    echo "ERROR: Unknown arm '$ARM'" >&2
    exit 2
    ;;
esac

SRC_DIR="$WORK/src_$ARM"
BLD_DIR="$WORK/build_$ARM"
INST_DIR="$WORK/install_$ARM"
CMAKE_ARGS=(
  -S "$SRC_DIR" -B "$BLD_DIR"
  "${CMAKE_GPU_ARGS[@]}"
  -DGMX_MPI=OFF
  -DGMX_THREAD_MPI=ON
  -DGMX_BUILD_OWN_FFTW=ON
  "-DGMX_SIMD=${SIMD}"
  -DCMAKE_BUILD_TYPE=Release
  "-DCMAKE_INSTALL_PREFIX=${INST_DIR}"
)

if [[ -n "$REGTESTS_DIR" ]]; then
  CMAKE_ARGS+=("-DREGRESSIONTEST_PATH=${REGTESTS_DIR}")
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY-RUN host=$HOST arm=$ARM commit=$SRC_COMMIT patch=${PATCH_PATH:-none}"
  echo "cmake ${CMAKE_ARGS[*]}"
  exit 0
fi

[[ -d "$GMX_GIT" ]] || { echo "ERROR: --gmx-git missing: $GMX_GIT" >&2; exit 1; }
mkdir -p "$WORK"

if [[ "$ARM" == "S" ]]; then
  RESOLVED="$(git -C "$GMX_GIT" rev-parse 'v2026.4^{commit}')"
  if [[ "$RESOLVED" != "$STABLE_SHA" ]]; then
    echo "ERROR: v2026.4 tag commit $RESOLVED != $STABLE_SHA" >&2
    exit 1
  fi
fi

# Fresh detached worktree (never stack patches).
rm -rf "$SRC_DIR" "$BLD_DIR"
git -C "$GMX_GIT" worktree prune
git -C "$GMX_GIT" worktree add --detach "$SRC_DIR" "$SRC_COMMIT"

if [[ -n "$PATCH_PATH" ]]; then
  ACTUAL_PSHA="$(sha256sum "$PATCH_PATH" | awk '{print $1}')"
  if [[ "$ACTUAL_PSHA" != "$PATCH_EXPECTED_SHA" ]]; then
    echo "ERROR: Patch SHA mismatch for $PATCH_PATH: $ACTUAL_PSHA != $PATCH_EXPECTED_SHA" >&2
    exit 1
  fi
  git -C "$SRC_DIR" apply --check "$PATCH_PATH"
  git -C "$SRC_DIR" apply "$PATCH_PATH"
fi

cmake "${CMAKE_ARGS[@]}" 2>&1 | tee "$WORK/cmake_${ARM}.log"
cmake --build "$BLD_DIR" --parallel "$JOBS" 2>&1 | tee "$WORK/build_${ARM}.log"
cmake --install "$BLD_DIR" 2>&1 | tee "$WORK/install_${ARM}.log"

GMX_BIN="$INST_DIR/bin/gmx"
[[ "$PRECISION" == "double" && -x "$INST_DIR/bin/gmx_d" ]] && GMX_BIN="$INST_DIR/bin/gmx_d"
LIB_GMX="$(find "$INST_DIR/lib" "$INST_DIR/lib64" -maxdepth 1 -type f -name 'libgromacs*.so.*' 2>/dev/null | head -n 1 || true)"

"$GMX_BIN" --version | tee "$WORK/version_${ARM}.txt"

REGTEST_RAN="false"
REGTEST_PASSED="null"
REGTEST_LOG_SHA="null"
if [[ -n "$REGTESTS_DIR" && ( "$ARM" == "S" || "$ARM" == "P" ) ]]; then
  REGTEST_RAN="true"
  if env -u GMX5X_NATIVE ctest --test-dir "$BLD_DIR" --output-on-failure > "$WORK/regtest_${ARM}.log" 2>&1; then
    REGTEST_PASSED="true"
  else
    REGTEST_PASSED="false"
  fi
  REGTEST_LOG_SHA="\"$(sha256sum "$WORK/regtest_${ARM}.log" | awk '{print $1}')\""
fi

python3 -B - "$WORK/build_record_${ARM}.json" "$HOST" "$ARM" "$CONTAINER_DIGEST" "$SRC_COMMIT" "$SRC_RELEASE" \
  "$PATCH_PATH" "$PATCH_EXPECTED_SHA" "$SM" "$SIMD" "$PRECISION" "$GMX_BIN" "$LIB_GMX" "$WORK/version_${ARM}.txt" \
  "$REGTEST_RAN" "$REGTEST_PASSED" "$REGTEST_LOG_SHA" "${CMAKE_ARGS[@]}" <<'PY'
import datetime, hashlib, json, os, pathlib, subprocess, sys
out, host, arm, cdig, commit, rel, ppath, psha, sm, simd, prec, gbin, lbin, vfile, rran, rpass, rsha, *cargs = sys.argv[1:]
def s256(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() if p and pathlib.Path(p).is_file() else None
def cmd(c):
    try:
        return subprocess.check_output(c, stderr=subprocess.STDOUT, text=True).strip().splitlines()[0]
    except Exception:
        return None
banner = pathlib.Path(vfile).read_text(errors="replace")
rec = {
    "schema": "nova.build_record.1",
    "host": host,
    "arm": arm,
    "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "container_image_digest": cdig or None,
    "source_commit": commit,
    "source_release": rel,
    "patch_path": pathlib.Path(ppath).name if ppath else None,
    "patch_sha256": psha or None,
    "cmake_args": cargs,
    "cxx_compiler": cmd(["c++", "--version"]) or "unknown",
    "cuda_compiler": cmd(["nvcc", "--version"]) if prec == "mixed" else None,
    "cuda_toolkit_version": cmd(["bash", "-lc", "nvcc --version | grep -oE 'release [0-9.]+'"]) if prec == "mixed" else None,
    "driver_version": cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]) if prec == "mixed" else None,
    "cuda_arch": f"{sm}-real" if sm and prec == "mixed" else None,
    "simd": simd,
    "fft_library": "fftw3 (GMX_BUILD_OWN_FFTW=ON)",
    "precision": prec,
    "gmx_binary_sha256": s256(gbin),
    "libgromacs_sha256": s256(lbin),
    "gmx_version_banner": banner[:2000],
    "regression_tests": {
        "ran": rran == "true",
        "passed": None if rpass == "null" else (rpass == "true"),
        "pack_md5": "7098c9e520c3ba3654a7bb5cc4e8adf5" if arm == "S" and rran == "true" else None,
        "log_sha256": None if rsha == "null" else rsha.strip('"'),
    },
}
p = pathlib.Path(out)
tmp = p.with_suffix(".json.part")
tmp.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
os.replace(tmp, p)
print(f"BUILD_RECORD_WRITTEN {p} gmx={rec['gmx_binary_sha256'][:12] if rec['gmx_binary_sha256'] else None}")
PY
