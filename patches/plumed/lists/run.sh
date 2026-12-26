#!/usr/bin/env bash
# PLUMED's neighbor list with the patch against the original one, 250 random boxes, about 30 s, one processor. After "make install", while PREFIX/include still exists:
#   bash test/run.sh PREFIX [NEW.cpp]      exit 0: same lists, and the patch is in the library
#   NEW.cpp: a patched NeighborList.cpp to be tested instead of the one in the library (for trying the patch without building PLUMED)
set -euo pipefail
prefix=$(realpath "${1:?PREFIX}"); here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); new=${2:+$(realpath "$2")}
work=$(mktemp -d "${TMPDIR:-/tmp}/nltest_XXXXXX"); cd "$work"; echo "work folder: $work"
export LD_LIBRARY_PATH="$prefix/lib:/opt/libtorch/lib:${LD_LIBRARY_PATH:-}"
rename() { sed "s/NeighborList/NeighborList$1/g; s/__PLUMED_tools_NeighborList$1_h/__nl_$1_h/" "$prefix/include/plumed/tools/NeighborList.h" | sed 's/#include "\(Vector\|AtomNumber\).h"/#include "tools\/\1.h"/' > "NeighborList$1.h"
           sed "s/NeighborList/NeighborList$1/g" "$2" | sed 's/#include "\(Vector\|Pbc\|AtomNumber\|Communicator\|OpenMP\|Tools\).h"/#include "tools\/\1.h"/' > "NeighborList$1.cpp"; }
rename Old "$here/NeighborList_2.9.0.cpp"; sources="NeighborListOld.cpp" how=()
[ -z "$new" ] || { rename New "$new"; sources+=" NeighborListNew.cpp"; how=(-DNEW=NeighborListNew); }
flags=$("$prefix/bin/plumed" --no-mpi config show | sed -n 's/^makefile_conf CPPFLAGS=//p' | tr ' ' '\n' | grep '^-D__PLUMED' | tr '\n' ' ')
mpi=(); case "$flags" in *HAS_MPI*) mpi=(-isystem /usr/include/x86_64-linux-gnu/mpich -lmpichcxx -lmpich);; esac
# shellcheck disable=SC2086
g++ -O3 -std=c++14 -fopenmp -w $flags "${how[@]}" -I. -isystem "$prefix/include/plumed" "$here/test_lists.cpp" $sources -o test_lists -L"$prefix/lib" -lplumedKernel "${mpi[@]}" -Wl,-rpath-link,/opt/libtorch/lib
PLUMED_NUM_THREADS=1 ./test_lists 125 11
PLUMED_NUM_THREADS=2 ./test_lists 125 12
