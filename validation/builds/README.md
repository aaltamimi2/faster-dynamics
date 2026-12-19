# `validation/builds/` — Remote Build & Host Preflight Templates

Per `GROMACS-validation.md` §§04, 09, 24, and 26, every target host (`R1`, `R2`, `H1`, `H4`, `K1`, `G1`, `R3`) builds **latest stable `S` (`2026.4`)**, **unmodified patch parent `T` (`05a553da8a`)**, and **patched candidate `P` (`V71.3 RF`)** from scratch with matched compiler, CUDA toolkit, FFTW, precision, SIMD, and `-DCMAKE_CUDA_ARCHITECTURES="$SM-real"`. Build `CPU_DOUBLE` (`GMX_DOUBLE=ON -DGMX_GPU=OFF`) for §11 G2 numerical checks only.

- `host_preflight.sh`: Executes the §04 acquisition checklist (`nvidia-smi`, `topo -m`, `lscpu`, affinity, cgroup limits, disk free), rejects MIG slices, competing GPU processes, or mismatched devices, and writes a **sanitized** `host_preflight.json` (raw GPU UUIDs and machine/host IDs are SHA-256 hashed; no raw PCI IDs or IPs stored).
- `build_gromacs.sh`: Builds requested arms (`S`, `T`, `P`, `CPU_DOUBLE`, or `C03` on `R3` SM89 **only** — never stacked with `V71.3`), verifies pinned commit and patch SHA-256s before configuring, runs optional matching regression tests on `S` and opt-out `P`, and writes `build_record_<arm>.json` per host.
- `build_record_schema.json`: Required fields for each archived build record under `validation/builds/<host>/<arm>/build_record.json`.

> **Never compile GROMACS locally on the WSL workstation.** Execute these scripts strictly on an authorized remote host (with explicit NEON GO and `VAST_LEASE_PUB.json`).
