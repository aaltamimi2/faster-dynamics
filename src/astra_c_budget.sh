#!/usr/bin/env bash
# No MD. Query stock libgromacs for both independent energy and pressure certificates.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
test "$root" = /workspace/gmx5x-lab
cd "$root"
out=results/astra_sysC
mkdir -p "$out" build/list
python3 -B - <<'PY'
import json, shlex, subprocess
from pathlib import Path
root = Path.cwd()
b = root / "build/main"
db=json.loads((b/"compile_commands.json").read_text())
entry=next(e for e in db if e["file"].endswith("/mdlib/calc_verletbuf.cpp"))
flags=shlex.split(entry["command"])
flags=flags[:flags.index("-o")]
for name,target in [("astra_budget","budget"),("neon_verlet_energy_audit","neon_verlet_energy_audit")]:
    subprocess.run([*flags,"-O2",root/"src"/(name+".cpp"),"-o",root/"build/list"/target,
                    f"-L{b}/lib",f"-Wl,-rpath,{b}/lib","-lgromacs"],cwd=entry["directory"],check=True)
PY
tpr="$out/main/C/input/prod.tpr"
build/list/budget "$tpr" >"$out/budget_C.check.tsv"
if test -f "$out/budget_C.tsv";then cmp "$out/budget_C.check.tsv" "$out/budget_C.tsv";else mv "$out/budget_C.check.tsv" "$out/budget_C.tsv";fi
build/list/neon_verlet_energy_audit "$tpr" 1.849 1.280 10 >"$out/neon_verlet_energy_audit_C.tsv"
