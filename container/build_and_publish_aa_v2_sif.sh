#!/usr/bin/env bash
# Single-command multi-arch sm_70..90 .sif build, 6-arch zero-spill gate, SHA-256 verification,
# and atomic multi-site publish (R:, Euler, Expanse) for gmx5x AA-V2 (owned by NOVA 0.5).
#
# Usage:
#   ./container/build_and_publish_aa_v2_sif.sh <tag> [--publish-r] [--publish-euler] [--publish-expanse] [--skip-gate] [--no-bench]
# Example:
#   ./container/build_and_publish_aa_v2_sif.sh aa_v2_abcd1234 --publish-r --publish-euler --publish-expanse

set -euo pipefail

TAG="${1:?Usage: build_and_publish_aa_v2_sif.sh <tag> [--publish-r] [--publish-euler] [--publish-expanse] [--skip-gate] [--no-bench]}"
shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PUB_R=0
PUB_EULER=0
PUB_EXPANSE=0
RUN_GATE=1
BUILD_BENCH=1
STRICT_32BIT=1

for arg in "$@"; do
    case "${arg}" in
        --publish-r)       PUB_R=1 ;;
        --publish-euler)   PUB_EULER=1 ;;
        --publish-expanse) PUB_EXPANSE=1 ;;
        --skip-gate)       RUN_GATE=0 ;;
        --no-bench)        BUILD_BENCH=0 ;;
        --strict-32bit)    STRICT_32BIT=1 ;;
        --no-strict-32bit) STRICT_32BIT=0 ;;
        *) echo "Unknown flag: ${arg}" >&2; exit 2 ;;
    esac
done

[[ -f "${ROOT}/container/Dockerfile.aa_v2_multiarch" ]] || { echo "Missing container/Dockerfile.aa_v2_multiarch" >&2; exit 2; }
[[ -f "${ROOT}/container/gmx5x_aa_hpc_run.sh" ]] || { echo "Missing container/gmx5x_aa_hpc_run.sh (ASTRA entrypoint)" >&2; exit 2; }

OUT="${ROOT}/.work/sif_build/releases/${TAG}"
mkdir -p "${OUT}"

GIT_SHA="$(git -C "${ROOT}" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
if [[ -n "$(git -C "${ROOT}" status --porcelain src/ container/ 2>/dev/null || true)" ]]; then
    GIT_SHA="${GIT_SHA}-dirty"
fi

# Deterministic hash of all AA-V2 C++/CUDA sources and container build inputs (matches aa_v2_6arch_gate.sh)
SRC_TREE_SHA256="$(
    cd "${ROOT}"
    {
        find src -maxdepth 1 -type f \( -name '*.cuh' -o -name '*.hpp' -o -name '*.cu' -o -name 'aa_hmr_top.py' \)
        echo "container/Dockerfile.aa_v2_multiarch"
        echo "container/gmx5x_aa_hpc_run.sh"
    } | sort -u | xargs sha256sum | sha256sum | awk '{print $1}'
)"

echo "[aa_v2_sif] tag=${TAG} git=${GIT_SHA} src_tree_sha=${SRC_TREE_SHA256:0:12}"

if (( RUN_GATE == 1 )); then
    GATE_ARGS=(--targets "aa_md_cli.cu" --out-dir "${OUT}/gate_6arch")
    if (( STRICT_32BIT == 1 )); then
        GATE_ARGS+=(--strict-32bit)
    fi
    echo "[aa_v2_sif] Running 6-arch CUDA 12.2.2 -Werror 0-warning / 0-spill gate..."
    "${ROOT}/container/aa_v2_6arch_gate.sh" "${GATE_ARGS[@]}"
fi

SIF="${OUT}/gmx5x_${TAG}_sm70-90.sif"
IMG="gmx5x-aa-v2:${TAG}"

# Stage minimal clean Docker build context (only src/ + container/) to avoid copying .work/ or results/
CTX_TMP="$(mktemp -d /tmp/aa_v2_sif_ctx_XXXXXX)"
trap 'rm -rf "${CTX_TMP}"' EXIT
mkdir -p "${CTX_TMP}/src" "${CTX_TMP}/container"
cp -a "${ROOT}"/src/*.cuh "${ROOT}"/src/*.hpp "${ROOT}"/src/*.cu "${CTX_TMP}/src/" 2>/dev/null || true
if [[ -f "${ROOT}/src/aa_hmr_top.py" ]]; then
    cp -a "${ROOT}/src/aa_hmr_top.py" "${CTX_TMP}/src/"
fi
cp -a "${ROOT}/container/Dockerfile.aa_v2_multiarch" "${CTX_TMP}/container/"
cp -a "${ROOT}/container/gmx5x_aa_hpc_run.sh" "${CTX_TMP}/container/"

echo "[aa_v2_sif] Building multi-arch Docker image ${IMG} (strict -Werror & 0-spill, cpus=2)..."
docker build \
    --cpu-quota=200000 --cpu-period=100000 \
    -f "${CTX_TMP}/container/Dockerfile.aa_v2_multiarch" \
    --build-arg BUILD_TAG="${TAG}" \
    --build-arg GIT_SHA="${GIT_SHA}" \
    --build-arg SRC_TREE_SHA256="${SRC_TREE_SHA256}" \
    --build-arg BUILD_BENCH="${BUILD_BENCH}" \
    --build-arg STRICT_WERROR=1 \
    --build-arg STRICT_ZERO_SPILLS=1 \
    -t "${IMG}" \
    "${CTX_TMP}"

echo "[aa_v2_sif] Exporting thin multi-arch .sif -> ${SIF}"
apptainer build --force "${SIF}" "docker-daemon://${IMG}"

# Extract BUILD_MANIFEST.txt and compiled_sms.txt alongside the .sif for release provenance
docker run --rm --entrypoint /bin/bash "${IMG}" -c 'cat /opt/gmx5x_aa/BUILD_MANIFEST.txt' > "${OUT}/BUILD_MANIFEST.txt"
docker run --rm --entrypoint /bin/bash "${IMG}" -c 'cat /opt/gmx5x_aa/compiled_sms.txt' > "${OUT}/compiled_sms.txt"

(cd "${OUT}" && sha256sum "$(basename "${SIF}")" BUILD_MANIFEST.txt > SHA256SUMS.txt)
cat "${OUT}/SHA256SUMS.txt"
ls -lh "${SIF}"

echo "[hygiene] Pruning dangling Docker images to protect local / free space..."
docker image prune -f >/dev/null 2>&1 || true
df -h / | tail -n 1

if (( PUB_R == 1 )); then
    mountpoint -q /mnt/r
    RDEST="/mnt/r/gmx5x-lab/releases/${TAG}"
    mkdir -p "${RDEST}"
    for f in "$(basename "${SIF}")" BUILD_MANIFEST.txt compiled_sms.txt SHA256SUMS.txt; do
        cp "${OUT}/${f}" "${RDEST}/${f}.part" && mv -f "${RDEST}/${f}.part" "${RDEST}/${f}"
    done
    (cd "${RDEST}" && sha256sum -c SHA256SUMS.txt)
    echo "[publish] R: verified -> ${RDEST}"
fi

if (( PUB_EULER == 1 )); then
    ssh euler "mkdir -p ~/gmx5x_sif/${TAG}"
    scp -q "${SIF}" "euler:~/gmx5x_sif/${TAG}/$(basename "${SIF}").part"
    scp -q "${OUT}/BUILD_MANIFEST.txt" "euler:~/gmx5x_sif/${TAG}/BUILD_MANIFEST.txt.part"
    scp -q "${OUT}/SHA256SUMS.txt" "euler:~/gmx5x_sif/${TAG}/SHA256SUMS.txt.part"
    ssh euler "cd ~/gmx5x_sif/${TAG} && mv -f $(basename "${SIF}").part $(basename "${SIF}") && mv -f BUILD_MANIFEST.txt.part BUILD_MANIFEST.txt && mv -f SHA256SUMS.txt.part SHA256SUMS.txt && sha256sum -c SHA256SUMS.txt"
    echo "[publish] Euler verified -> ~/gmx5x_sif/${TAG}/"
fi

if (( PUB_EXPANSE == 1 )); then
    EXP_DIR="$(ssh expanse 'echo /expanse/lustre/scratch/$USER/temp_project/gmx5x_sif')/${TAG}"
    ssh expanse "mkdir -p '${EXP_DIR}'"
    scp -q "${SIF}" "expanse:${EXP_DIR}/$(basename "${SIF}").part"
    scp -q "${OUT}/BUILD_MANIFEST.txt" "expanse:${EXP_DIR}/BUILD_MANIFEST.txt.part"
    scp -q "${OUT}/SHA256SUMS.txt" "expanse:${EXP_DIR}/SHA256SUMS.txt.part"
    ssh expanse "cd '${EXP_DIR}' && mv -f $(basename "${SIF}").part $(basename "${SIF}") && mv -f BUILD_MANIFEST.txt.part BUILD_MANIFEST.txt && mv -f SHA256SUMS.txt.part SHA256SUMS.txt && sha256sum -c SHA256SUMS.txt"
    echo "[publish] Expanse verified -> ${EXP_DIR}/"
fi

echo "[aa_v2_sif] DONE: ${SIF}"
