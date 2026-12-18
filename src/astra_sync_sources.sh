#!/usr/bin/env bash
# Prepare an additional shallow checkout while the primary stock build runs.
set -euo pipefail
cd /workspace/gmx5x-lab
for which in main v2025.6; do
    case "$which" in
        main) pin=05a553da8ab70cec2657bb669adbc3927ba42d64;;
        v2025.6) pin=d8cca27fcb47c0932bcada3e3df9a25fda22654d;;
    esac
    path=upstream/$which
    if [[ ! -e $path ]]; then
        git init -q "$path"
        git -C "$path" remote add origin https://github.com/gromacs/gromacs.git
        git -C "$path" fetch -q --depth 1 --no-tags origin "$pin"
        git -C "$path" checkout -q --detach "$pin"
    fi
    [[ "$(git -C "$path" rev-parse HEAD)" == "$pin" ]]
    git -C "$path" log -1 --format='%H %s'
done
