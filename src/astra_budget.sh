#!/usr/bin/env bash
# Build a CPU fixture exporter from the exact GROMACS main build flags, query
# the pressure and energy tolerance constraints without integrating.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ "$root" == /workspace/gmx5x-lab ]] || { echo "GPU tests are remote-only" >&2; exit 1; }
cd "$root"
export PATH=/usr/local/cuda/bin:$PATH
mkdir -p build/list provenance/list results/astra_list
export CCACHE_DIR="$root/build/cache" CCACHE_BASEDIR="$root"
python3 -B - <<'PY'
import json, shlex, subprocess
from pathlib import Path
root=Path.cwd()
b=root/"build/main"
db=json.loads((b/"compile_commands.json").read_text())
entry=next(e for e in db if e["file"].endswith("/mdlib/calc_verletbuf.cpp"))
flags=shlex.split(entry["command"])
flags=flags[:flags.index("-o")]
subprocess.run([*flags, "-O2", root/"src/astra_budget.cpp", "-o", root/"build/list/budget",
                f"-L{b}/lib", f"-Wl,-rpath,{b}/lib", "-lgromacs"], cwd=entry["directory"], check=True)
PY
for key in A B; do
    build/list/budget "results/astra_gpu/main/$key/input/prod.tpr" >"results/astra_list/budget_$key.tsv"
done
