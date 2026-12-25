#!/usr/bin/env bash
# Runs one compiler command under the rules of this computer (NEON, 2026-12-24): one compiler at a time, g++ or nvcc, low priority, and only with
# BUILD_FREE_MB of free memory (default 4608; 4.0 GiB have to stay, so more for a large program).          usage: compile.sh COMMAND...
set -euo pipefail
lock=/tmp/gmx5x_v75_nvcc.lock; mine=0
[[ $(ls -l /proc/$$/fd) == *"$lock"* ]] || { mine=1; exec 9>> "$lock"; } # a caller that holds the lock has passed its open file on to this process
enough() { [ "$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)" -ge "${BUILD_FREE_MB:-4608}" ]; }
while :; do # first the queue, then the memory; after two minutes without enough of it others may try
  [ $mine = 0 ] || flock 9
  enough || echo "compile.sh waits for memory" >&2
  for ((i = 0; i < 60 || mine == 0; i++)); do ! enough || break 2; sleep 2; done
  flock -u 9; sleep 5
done
nice -n 10 "$@"
