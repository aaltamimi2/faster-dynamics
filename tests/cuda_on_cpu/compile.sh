#!/usr/bin/env bash
# Runs one compiler command under the rules of this computer (NEON, 2026-12-24): one compiler at a time, g++ or nvcc, low priority, and only with
# BUILD_FREE_MB of free memory (default 4608; 4.0 GiB have to stay, so more for a large program).          usage: compile.sh COMMAND...
set -euo pipefail
lock=/tmp/gmx5x_v75_nvcc.lock; mine=0
[[ $(ls -l /proc/$$/fd) == *"$lock"* ]] || { mine=1; exec 9>> "$lock"; } # a caller that holds the lock has passed its open file on to this process
enough() { [ "$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)" -ge "${BUILD_FREE_MB:-4608}" ]; }
said=0
while :; do # first the memory, then the queue: a program that can't start yet keeps nobody from the lock
  until [ $mine = 0 ] || enough; do [ $said = 1 ] || echo "compile.sh waits for memory" >&2; said=1; sleep 3; done
  [ $mine = 0 ] || flock 9
  for ((i = 0; i < 5 || mine == 0; i++)); do ! enough || break 2; sleep 1; done
  flock -u 9; sleep 3
done
nice -n 10 "$@"
