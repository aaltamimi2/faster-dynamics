#!/usr/bin/env bash
# Restore an iteration beside the active build, retaining its $ORIGIN runpath.
# Invoke from the lease workspace. No relinking or LD_LIBRARY_PATH changes.
set -euo pipefail
[[ "$(pwd -P)" == /workspace/gmx5x-lab && $# == 2 ]]
[[ $1 =~ ^native[0-9]+$ && $2 =~ ^native-[ab]$ ]]
receipt=provenance/iterations/$1
dst=build/$2
[[ "$(realpath "$receipt/frozen")" == "$PWD/$receipt/frozen" ]]
[[ "$(realpath -m "$dst")" == "$PWD/$dst" ]]
digest() {
    local hash
    hash=$(awk -v file="build/native/$1" '$2==file {print $1}' "$receipt/sha256")
    [[ $hash =~ ^[0-9a-f]{64}$ ]]
    printf '%s  %s\n' "$hash" "$2" | sha256sum --check -
}
digest bin/gmx "$receipt/frozen/gmx"
digest lib/libgromacs.so "$receipt/frozen/libgromacs.so"
readelf -d "$receipt/frozen/gmx" | grep -F 'Library runpath: [$ORIGIN/../lib]'
soname=$(readelf -d "$receipt/frozen/libgromacs.so" | awk -F'[][]' '/SONAME/ {print $2}')
[[ $soname =~ ^libgromacs[.]so[.][0-9]+$ ]]
if [[ ! -e $dst ]]; then
    mkdir "$dst" "$dst/bin" "$dst/lib"
    cp "$receipt/frozen/gmx" "$dst/bin/gmx"
    cp "$receipt/frozen/libgromacs.so" "$dst/lib/$soname"
    ln -s "$soname" "$dst/lib/libgromacs.so"
fi
[[ "$(realpath "$dst/bin/gmx")" == "$PWD/$dst/bin/gmx" ]]
[[ "$(realpath "$dst/lib/libgromacs.so")" == "$PWD/$dst/lib/$soname" ]]
digest bin/gmx "$dst/bin/gmx"
digest lib/libgromacs.so "$dst/lib/$soname"
linked=$(ldd "$dst/bin/gmx" | awk -v lib="$soname" '$1==lib {print $3}')
[[ "$(realpath "$linked")" == "$PWD/$dst/lib/$soname" ]]
echo "$dst ready with $soname from $1"
