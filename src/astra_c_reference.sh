#!/usr/bin/env bash
# Compile against stock's internal ABI. Leave stock artifacts unchanged.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
test "$root" = /workspace/gmx5x-lab
cd "$root"
out=results/astra_sysC/reference
mkdir -p "$out" build/c-ref
python3 -B - <<'PY'
import json,shlex,subprocess
from pathlib import Path
root=Path.cwd()
b=root/'build/main'
entry=next(e for e in json.loads((b/'compile_commands.json').read_text()) if e['file'].endswith('/mdlib/calc_verletbuf.cpp'))
flags=shlex.split(entry['command'])
flags=flags[:flags.index('-o')]
subprocess.run([*flags,'-O2','-DGMX5X_EWALD',root/'src/astra_export_system.cpp','-o',root/'build/c-ref/export',f'-L{b}/lib',f'-Wl,-rpath,{b}/lib','-lgromacs'],cwd=entry['directory'],check=True)
PY
g++ -O2 -Wall -Wextra -Werror -ffp-contract=off -std=c++17 src/astra_virial_ref.cpp -o build/c-ref/ref
for ver in main v2026.4 v2025.6; do
    build/c-ref/export results/astra_sysC/$ver/C/input/prod.tpr "build/c-ref/$ver.cgl" | tee "$out/$ver.export"
    cmp build/c-ref/main.cgl "build/c-ref/$ver.cgl"
done
cp build/c-ref/main.cgl.charges.tsv "$out/charges.tsv"
sha256sum build/c-ref/*.cgl >"$out/fixtures.sha256"
build/c-ref/ref build/c-ref/main.cgl "$out/lj_bond_angle.f64" | tee "$out/lj_bond_angle.tsv"
sha256sum "$out"/lj_bond_angle.f64.{double,float_images} >"$out/reference.sha256"
sha256sum "$out"/lj_bond_angle.f64.*.edges.tsv >"$out/edges.sha256"
