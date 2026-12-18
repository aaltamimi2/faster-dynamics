#!/usr/bin/env bash
# Strict, single-simulation GROMACS runner. No user-supplied mdrun argument string.
# Each run gets an exclusive output directory. No writes to the input snapshots.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
umask 077
case "${1-}" in
    check|inputs)
        shift
        exec python3 -B "$here/verify_equiv.py" inputs "$@" ;;
    verify)
        shift
        exec python3 -B "$here/verify_equiv.py" "$@" ;;
    *)
        exec python3 -B "$here/astra_bench.py" "$@" ;;
esac
