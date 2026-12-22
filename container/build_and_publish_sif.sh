#!/usr/bin/env bash
# Fast 1-command incremental .sif rebuild, versioned tagging, disk auto-prune, and multi-site publish.
#
# Usage:
#   ./container/build_and_publish_sif.sh <tag> [patch_path] [--publish-r] [--publish-euler] [--publish-delta] [--publish-chtc]
# Example:
#   ./container/build_and_publish_sif.sh v73_b89ec619 .work/astra/v73_charged_mem/dist/gromacs-05a553da8a-gmx5x-v73.patch --publish-r --publish-euler --publish-delta

set -euo pipefail

TAG="${1:?Usage: build_and_publish_sif.sh <tag> [patch_path] [--publish-r] [--publish-euler] [--publish-delta] [--publish-chtc]}"
shift
PATCH_PATH="/home/aaltamimi2/gmx5x-lab/.work/astra/v73_charged_mem/dist/gromacs-05a553da8a-gmx5x-v73.patch"
if [[ $# -gt 0 && "$1" != --* ]]; then
    PATCH_PATH="$1"
    shift
fi
[[ -f "${PATCH_PATH}" ]] || { echo "Patch not found: ${PATCH_PATH}" >&2; exit 2; }

PUB_R=0; PUB_EULER=0; PUB_DELTA=0; PUB_CHTC=0
for arg in "$@"; do
    case "${arg}" in
        --publish-r)     PUB_R=1 ;;
        --publish-euler) PUB_EULER=1 ;;
        --publish-delta) PUB_DELTA=1 ;;
        --publish-chtc)  PUB_CHTC=1 ;;
        *) echo "Unknown flag: ${arg}" >&2; exit 2 ;;
    esac
done

ROOT="/home/aaltamimi2/gmx5x-lab"
CTX="${ROOT}/.work/sif_build/ctx"
OUT="${ROOT}/.work/sif_build/releases/${TAG}"
mkdir -p "${CTX}" "${OUT}"

PATCH_SHA="$(sha256sum "${PATCH_PATH}" | awk '{print $1}')"
SIF="${OUT}/gmx5x_${TAG}_sm70-90.sif"
TAR="${OUT}/gmx5x_${TAG}_colab_portable.tar.zst"
IMG="gmx5x-multiarch:${TAG}"

sync_ctx() {
    local src="$1" dst="$2"
    if [[ ! -f "${dst}" ]] || ! cmp -s "${src}" "${dst}"; then
        cp "${src}" "${dst}"
    fi
}

sync_ctx "${PATCH_PATH}" "${CTX}/gromacs-05a553da8a-gmx5x-v73.patch"
sync_ctx "${ROOT}/container/Dockerfile.v73_multiarch" "${CTX}/Dockerfile"
sync_ctx "${ROOT}/container/gmx5x_hpc_run.sh" "${CTX}/gmx5x_hpc_run.sh"

echo "[build] Building cached multi-stage Docker image ${IMG} (patch=${PATCH_SHA:0:12}, jobs=${BUILD_JOBS:-2})..."
# Preserve builder stage under a stable cache tag so `docker image prune -f` never invalidates GROMACS compilation!
docker build --build-arg BUILD_JOBS="${BUILD_JOBS:-2}" --target builder -t "gmx5x-multiarch:builder-cache" "${CTX}"
docker build --build-arg BUILD_JOBS="${BUILD_JOBS:-2}" --build-arg PATCH_TAG="${TAG}" --build-arg PATCH_SHA="${PATCH_SHA}" -t "${IMG}" "${CTX}"

echo "[build] Exporting lightweight .sif -> ${SIF}"
apptainer build --force "${SIF}" "docker-daemon://${IMG}"

echo "[build] Exporting Colab portable tarball -> ${TAR}"
docker run --rm --entrypoint /bin/bash "${IMG}" \
    -c 'tar --zstd -cf - -C /opt gmx5x/v73 gmx5x/cuda_libs gmx5x/bin gmx5x/BUILD_MANIFEST.txt' > "${TAR}"

(cd "${OUT}" && sha256sum "$(basename "${SIF}")" "$(basename "${TAR}")" > SHA256SUMS.txt)
cat "${OUT}/SHA256SUMS.txt"

echo "[hygiene] Pruning dangling Docker images to protect WSL / free space..."
docker image prune -f >/dev/null 2>&1 || true
df -h / | tail -n 1

if (( PUB_R == 1 )); then
    mountpoint -q /mnt/r
    RDEST="/mnt/r/gmx5x-lab/releases/${TAG}"
    mkdir -p "${RDEST}"
    for f in "$(basename "${SIF}")" "$(basename "${TAR}")" SHA256SUMS.txt; do
        cp "${OUT}/${f}" "${RDEST}/${f}.part" && mv -f "${RDEST}/${f}.part" "${RDEST}/${f}"
    done
    (cd "${RDEST}" && sha256sum -c SHA256SUMS.txt)
    echo "[publish] R: verified -> ${RDEST}"
fi

if (( PUB_EULER == 1 )); then
    ssh euler "mkdir -p ~/gmx5x_sif/${TAG}"
    scp -q "${SIF}" "euler:~/gmx5x_sif/${TAG}/$(basename "${SIF}").part"
    scp -q "${OUT}/SHA256SUMS.txt" "euler:~/gmx5x_sif/${TAG}/SHA256SUMS.txt.part"
    ssh euler "cd ~/gmx5x_sif/${TAG} && mv -f $(basename "${SIF}").part $(basename "${SIF}") && mv -f SHA256SUMS.txt.part SHA256SUMS.txt && sha256sum -c <(grep '\.sif' SHA256SUMS.txt)"
    echo "[publish] Euler verified -> ~/gmx5x_sif/${TAG}/"
fi

if (( PUB_DELTA == 1 )); then
    ssh delta "mkdir -p /work/nvme/bkld/\$USER/gmx5x_sif/${TAG}"
    scp -q "${SIF}" "delta:/work/nvme/bkld/aaltamimi/gmx5x_sif/${TAG}/$(basename "${SIF}").part"
    scp -q "${OUT}/SHA256SUMS.txt" "delta:/work/nvme/bkld/aaltamimi/gmx5x_sif/${TAG}/SHA256SUMS.txt.part"
    ssh delta "cd /work/nvme/bkld/\$USER/gmx5x_sif/${TAG} && mv -f $(basename "${SIF}").part $(basename "${SIF}") && mv -f SHA256SUMS.txt.part SHA256SUMS.txt && sha256sum -c <(grep '\.sif' SHA256SUMS.txt)"
    echo "[publish] Delta verified -> /work/nvme/bkld/aaltamimi/gmx5x_sif/${TAG}/"
fi

if (( PUB_CHTC == 1 )); then
    ssh -O check -S ~/.ssh/sockets/htc htc
    ssh -S ~/.ssh/sockets/htc htc "mkdir -p /staging/a/aaltamimi2/gmx5x_sif/${TAG}"
    scp -q -o ControlPath=~/.ssh/sockets/htc "${SIF}" "htc:/staging/a/aaltamimi2/gmx5x_sif/${TAG}/$(basename "${SIF}").part"
    scp -q -o ControlPath=~/.ssh/sockets/htc "${OUT}/SHA256SUMS.txt" "htc:/staging/a/aaltamimi2/gmx5x_sif/${TAG}/SHA256SUMS.txt.part"
    ssh -S ~/.ssh/sockets/htc htc "cd /staging/a/aaltamimi2/gmx5x_sif/${TAG} && mv -f $(basename "${SIF}").part $(basename "${SIF}") && mv -f SHA256SUMS.txt.part SHA256SUMS.txt && sha256sum -c <(grep '\.sif' SHA256SUMS.txt)"
    echo "[publish] CHTC OSDF staged -> osdf:///chtc/staging/a/aaltamimi2/gmx5x_sif/${TAG}/$(basename "${SIF}")"
fi
