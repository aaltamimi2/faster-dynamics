#!/usr/bin/env bash
# A gmx for the CPU with the universal loop in it: GROMACS's own mdrun, files, checkpoints and PLUMED module around the engine, which the emulator runs. (ORION)
#
#   orion_v79_cpu_gmx.sh OUT [FLAGS...]      FLAGS go to the engine's unit, e.g. -DREAL_MESH ..., default: the parts of src/v79
#
# STOCK: source of GROMACS at 05a553da8a. BUILD: a finished build of it without a GPU (thread-MPI, mixed precision). Nothing is written there: files that V78's patch
# and hooks.patch change are compiled again into OUT and linked with the objects of BUILD. ONLY=engine|gromacs|link does one part.
# The engine is a library of its own, OUT/lib/libgmx5x_v79.so. One that nvcc has made can take its place, and the same gmx runs on a card:
#   nvcc -std=c++17 -O3 -arch=sm_89 -shared -Xcompiler=-fPIC -o OUT/lib/libgmx5x_v79.so src/v79/orion_v79_engine.cu -lcufft
set -euo pipefail
here=$(cd "$(dirname "$0")/../.." && pwd); out=$(mkdir -p "$1" && cd "$1" && pwd); shift
STOCK=${STOCK:-/tmp/gmx5x-v73-cpu-7Xcp3nM6/v140/stock}; BUILD=${BUILD:-/tmp/gmx5x-v73-cpu-7Xcp3nM6/v140/build}; ONLY=${ONLY:-all}
patch78=$here/patches/gromacs-05a553da8a-gmx5x-v78_rc4_55ac5f27.patch
compile=$here/tests/cuda_on_cpu/compile.sh # one compiler at a time on this computer, and only with enough memory

tree=$out/tree/src; unit=$out/objects; mkdir -p "$unit" "$out/lib" "$out/bin"
if [ ! -d "$tree" ]; then # the source again as links; patched files become real ones
  mkdir -p "$out/tree"; cp -rs "$STOCK/src" "$out/tree/"
  for p in "$patch78" "$here/src/v79/hooks.patch"; do
    grep '^+++ b/' "$p" | cut -c7- | cut -f1 | while read -r f; do
      if [ -L "$out/tree/$f" ]; then cp --remove-destination "$STOCK/$f" "$out/tree/$f"; fi
    done
    patch -d "$out/tree" -p1 --fuzz=0 -s < "$p"
  done
  ln -s "$here/src/v79" "$tree/gromacs/gmx5x/v79"
fi

# what the patches change, and everything that holds an object of the changed class EnergyOutput
files="mdrun/md mdrun/runner mdrun/simulatorbuilder mdrun/minimize mdrun/rerun mdrun/mimic mdrun/tpi mdrunutility/handlerestart mdlib/energyoutput mdlib/mdebin_bar mdlib/mdoutf
 mdlib/trajectory_writing mdlib/sim_util fileio/checkpoint fileio/gmxfio modularsimulator/simulatoralgorithm modularsimulator/energydata modularsimulator/modularsimulator
 applied_forces/plumed/plumedforceprovider"
flags() { sed -n "s/^CXX_$1 = //p" "$BUILD/src/gromacs/CMakeFiles/libgromacs.dir/flags.make"; }
if [ "$ONLY" = all ] || [ "$ONLY" = gromacs ]; then
  for f in $files; do
    o=$unit/${f//\//_}.o; s=$tree/gromacs/$f.cpp
    if [ "$o" -nt "$s" ]; then # up to date? With the compiler's own list of the headers if there is one, otherwise by all of ours
      if [ -s "$o.d" ]; then
        old=; for h in $(sed -e 's/^[^ ]*: *//' -e 's/\\$//' "$o.d" | tr ' ' '\n' | grep gmx5x); do [ "$h" -nt "$o" ] && old=1; done; [ -n "$old" ] || continue
      else
        grep -q 'gmx5x/v79' "$s" || continue
        [ -n "$(find -L "$here/src/v79" "$tree/gromacs/gmx5x" -maxdepth 1 -newer "$o" \( -name 'orion_v79_*.hpp' -o -name '*.inc' \) | grep -v import | head -1)" ] || continue
      fi
    fi
    echo "$(date +%T) $f"
    # The release has V78's loop as well, this gmx doesn't. What our files do only there has to compile, too.
    for more in "-MMD -MF $o.d -c -o $o" "-DGMX5X_EWALD -idirafter $here/tests/cuda_on_cpu/include -fsyntax-only"; do
      if [[ $more == -DGMX5X_EWALD* ]] && [ "$f" != mdrun/md ]; then continue; fi
      # shellcheck disable=SC2046,SC2086
      bash "$compile" g++-11 $(flags DEFINES) -DGMX5X_V79 -I"$tree" $(flags INCLUDES | sed "s,$STOCK/src,$tree,g") $(flags FLAGS) -Wno-unknown-pragmas $more "$s"
    done
  done
fi
if [ "$ONLY" = all ] || [ "$ONLY" = engine ]; then
  echo "$(date +%T) engine"
  V79_SRC=${V79_SRC:-$here/src/v79} bash "$here/tests/cuda_on_cpu/build.sh" "$here/src/v79/orion_v79_engine.cu" "$out/lib/libgmx5x_v79.so" -shared -fPIC -Wl,-soname,libgmx5x_v79.so "$@"
fi
if [ "$ONLY" = all ] || [ "$ONLY" = link ]; then
  echo "$(date +%T) link"
  cd "$BUILD/src/gromacs"
  # shellcheck disable=SC2086
  line=$(python3 -B -I - "$out" "$unit" $files <<'PY'
import re, sys
out, unit, files = sys.argv[1], sys.argv[2], sys.argv[3:]
words = []
for w in open("CMakeFiles/libgromacs.dir/link.txt").read().split():
    words += open(w[1:]).read().split() if w.startswith("@") else [w]
for f in files:  # the object of the build goes, ours comes; some modules have a folder of their own for objects
    folder, name = f.rsplit("/", 1)
    old = [w for w in words if re.fullmatch(rf"CMakeFiles/libgromacs\.dir/{f}\.cpp\.o|{folder}/CMakeFiles/[^/]+\.dir/{name}\.cpp\.o", w)]
    if len(old) != 1:
        sys.exit(f"{f}: {len(old)} objects in the build instead of one")
    words[words.index(old[0])] = f"{unit}/{f.replace('/', '_')}.o"
words[words.index("-o") + 1] = f"{out}/lib/libgromacs.so.13"
objects = [w for w in words if w.endswith(".o")]
open(f"{out}/objects.rsp", "w").write("\n".join(objects) + "\n")
print(" ".join([w for w in words if not w.endswith(".o")][:1] + [f"@{out}/objects.rsp"] + [w for w in words if not w.endswith(".o")][1:]))
PY
)
  bash "$compile" bash -c "$line $out/lib/libgmx5x_v79.so -ldl -Wl,-rpath,'\$ORIGIN',-rpath,$BUILD/lib"
  cd "$BUILD/src/programs"
  line=$(sed -e "s,-o ../../bin/gmx,-o $out/bin/gmx," -e "s,../../lib/libgromacs[^ ]*,$out/lib/libgromacs.so.13," CMakeFiles/gmx.dir/link.txt)
  bash "$compile" bash -c "$line"
fi
# Which engine runs? Without a name of its own (soname) the linker keeps the engine's full path, and a copy of OUT with a new engine in it would go on with the old one (found by KIRA).
if [ -e "$out/bin/gmx" ]; then
  runs=$(ldd "$out/bin/gmx" | grep -o '/[^ ]*libgmx5x_v79.so' || true)
  if readelf -d "$out/lib/libgromacs.so.13" | grep -q 'NEEDED.*/libgmx5x_v79.so' || [ "$(realpath -m "${runs:-none}")" != "$(realpath "$out/lib/libgmx5x_v79.so")" ]; then
    echo "$out/bin/gmx would load ${runs:-no engine} by its path instead of the one beside it. Cure: patchelf --replace-needed PATH libgmx5x_v79.so $out/lib/libgromacs.so.13"; exit 1
  fi
fi
echo "$(date +%T) done"
