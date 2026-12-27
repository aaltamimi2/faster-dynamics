#!/usr/bin/env bash
# The patch for GROMACS 05a553da8a that makes CG-V79: V78's patch, charge_parts32.patch (V79.2: up to 32 parts of a charge brick instead of 4, the cure for the stop 0x80000 in V78's loop, ATLAS), the files of src/v79 as
# src/gromacs/gmx5x/v79, and hooks.patch on top of all. V78's own patch stays as it was sealed. (ORION)
#
#   make_patch.sh STOCK WORK OUT.patch
#
# STOCK: the source of GROMACS at 05a553da8a, only read. WORK: a new folder; the changed files stay there, stock and patched, about 6 MB. V79_SRC: another folder than src/v79.
# Apply it like V78's: patch -p1 --fuzz=0 < OUT.patch in a copy of STOCK (without cmake/CheckCompilerFlag.cmake, see container/Dockerfile.*).
set -euo pipefail
[ $# = 3 ] || { sed -n '2,7p' "$0"; exit 2; }
here=$(cd "$(dirname "$0")/../.." && pwd); stock=$(realpath "$1"); mkdir "$2"; work=$(realpath "$2"); out=$(realpath -m "$3")
v79=${V79_SRC:-$here/src/v79}; v78=$here/patches/gromacs-05a553da8a-gmx5x-v78_rc4_55ac5f27.patch; hooks=$v79/hooks.patch; parts=$v79/charge_parts32.patch
echo "55ac5f27" | grep -q "$(sha256sum "$v78" | cut -c1-8)" || { echo "this isn't the patch of V78 RC4: $v78" >&2; exit 1; }

mkdir "$work/stock" "$work/patched"
cat "$v78" "$parts" "$hooks" | sed -n 's,^+++ b/\([^[:space:]]*\).*,\1,p' | sort -u | while read -r f; do
  if [ -f "$stock/$f" ]; then
    for t in stock patched; do mkdir -p "$work/$t/$(dirname "$f")"; cp "$stock/$f" "$work/$t/$f"; done
  fi
done
patch -d "$work/patched" -p1 --fuzz=0 -s < "$v78"
patch -d "$work/patched" -p1 --fuzz=0 -s < "$parts"
patch -d "$work/patched" -p1 --fuzz=0 -s < "$hooks"
mkdir "$work/patched/src/gromacs/gmx5x/v79"
cp "$v79"/*.cu "$v79"/*.cuh "$v79"/*.hpp "$v79"/*.inc "$work/patched/src/gromacs/gmx5x/v79/"
# A file of GROMACS that asks for GMX5X_V79 gets it from the list in src/gromacs/CMakeLists.txt. One that isn't in there would silently be compiled without V79.
missing=$(cd "$work/patched/src/gromacs" && grep -rlE '^[[:space:]]*#[[:space:]]*(if|elif).*GMX5X_V79' --include='*.cpp' --include='*.h' . | sed 's,^\./,,' | while read -r f; do
  sed -n '/^set_property(SOURCE/,/GMX5X_V79)/p' CMakeLists.txt | grep -qF "\${CMAKE_CURRENT_SOURCE_DIR}/$f\"" || echo "$f"; done)
[ -z "$missing" ] || { echo "these files use GMX5X_V79, but src/gromacs/CMakeLists.txt doesn't define it for them:" $missing >&2; exit 1; }

cd "$work"
code=0; LC_ALL=C diff -ruN stock patched > all.diff || code=$?
[ $code = 1 ] || { echo "diff failed" >&2; exit 1; }
sed -E 's,^--- stock/([^	]*)	.*$,--- a/\1,; s,^\+\+\+ patched/([^	]*)	.*$,+++ b/\1,' all.diff > "$out"
# The patch has to give the same files again
mkdir "$work/check"; cp -r stock/. check/
patch -d check -p1 --fuzz=0 -s < "$out"
diff -r check patched
echo "$(sha256sum "$out" | cut -c1-64)  $(basename "$out")  $(grep -c '^diff ' "$out") files"
