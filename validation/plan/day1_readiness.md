# Day 1 Readiness, Schedule, Storage & Budget Plan — Track 3 (`NOVA`)

**Prepared:** `2026-12-18` (`PUB-P0` Day 1 AM, `$0` offline prep)  
**Matrix:** `docs/validation/benchmark-matrix.json` (`faster-dynamics.plan.1`, `20cc0878ea03…`, `510` units, `7` hosts, `30` fixtures)  
**Current authorization:** **`$0.00` / `0` GPUs** (`PUB-B1` pending PI approval & Vast.ai credit top-up; live shared Vast credit `~$19.60`, hard stop `< $3.00`).

---

## 1. Phase 0 Offline Readiness Gate (Before First GPU Dollar)

| Item | Status | Notes / Action |
| --- | --- | --- |
| 5 immutable `docs/validation/` files + `figure-kit` inner matrix | **READY** | Verified `5/5` + exact matrix match (`20cc0878ea03…`). |
| Local `benchmarks/` (`A`, `B`, `C`) | **READY** | **`40/40 OK`** (velocities, `index.ndx`, `martini_v3.0.0.itp` `0ecbf0ff…`, `solvents_v1.itp` `e6a78414…`). §02 blocker cleared locally. |
| GROMACS latest stable lock | **READY** | `2026.4` confirmed live (`2026-12-19T04:33Z`, MD5 `fbe7d507…`, regtests `7098c9e5…`). |
| Historical `W32768` seam-4100 checkpoint & `A`/`B` TPRs on `R:` | **READY** | Indexed in `p2_rf_v713_20261218` (`355f22a6…`, `7f87ae20…`) and `p2_rf_20261218` (`6b62795f…`, `9f74b820…`). |
| Offline fixture builders, `Y8.itp`, `WAT`, `fetch_external.py`, MDPs | **READY** | Tested (`test_nova_inputs.py`, pass + fail). |
| Harness (`nova_plan.py`, `nova_remote_runner.py`, `validation/builds/`, `validation/gates/`) | **READY** | Tested (`test_nova_harness.py`, `test_nova_gates.py`); zero `vastai` mutations; fail-closed on `VAST_LEASE_PUB.json` (`auth-status` reports `authorized=false, offline_only=true, gpu_rental_authorized=false` until `budget_status=="APPROVED"` and `max_active_gpus_authorized>0`, and requires a `gmx5x_pub_*` label whenever `requested_gpus>0`). |
| Analysis (`ingest`, `score_{g2,g4,speed}`, `make_{tables,figures}`, `reproduce_all.sh`) | **READY** | Tested (`test_analysis_pipeline.py`) incl. `figure-kit/add_results.py` & §24 #3 stale-label checks. |
| Independent offline audit (`PUB-P0-AUDIT`) & `test_neon_v72d.py` fix | **PENDING NEON** | NEON owns `git` commit and dual-patch header fix (`src/neon_coupling_kernels.cuh`). |
| `PUB-B1` PI budget / Vast credit top-up + `VAST_LEASE_PUB.json` | **BLOCKED (PI)** | Required before any `gmx5x_pub_*` rental. |
| `PUB-B2` `V72D-slim` re-entry (§25) | **OPTIONAL / BLOCKED** | Additive `P9` arm on `A` only after NEON locks released patch; does not block `V71.3` campaign. |

---

## 2. Core (Days 1–3) vs. Full (Days 1–5) Schedule & Cost

Illustrative Vast.ai on-demand medians from `GROMACS-validation.md` §04 (actual live offer governs; excludes optional storage/egress/tax beyond 25% contingency).

| Host | GPU (SM) | Scope | Cards × h | GPU-h | $/GPU-h | Nominal $ | Units | Primary Workload (host-ordered) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `R1` | RTX 4090 (89) | **Core** | 1 × 42 | 42 | 0.47 | 19.74 | 126 | Build `S/T/P/CPU_DOUBLE`; full G0–G3 + seam-4100; 60 speed legs (`A,B,M,W32768,Y`); 66 × 100 ns ensembles (`A,B,Y`). |
| `R2` | RTX 4090 (89, distinct host) | **Core** | 1 × 42 | 42 | 0.47 | 19.74 | 93 | Build `S/T/P`; G0–G3; 24 speed (`A,B`); 24 `W` size ladder; 36 × 100 ns ensembles (`W32768,M`); 9 `WAT` TIP3P legs. |
| `H1` | H100 SXM (90) | **Core** | 1 × 9 | 9 | 3.40 | 30.60 | 93 | Start *only after* R1/R2 G0–G3 pass. Build `S/T/P`; G0–G2 + seam; 60 speed; 12 × 50 ns transfer (`B,W32768`); 21 stock runs (`RN,MEM,GLU,ST,WAT,W262144,W1048576`). |
| **Core total** | **Days 1–3** | **Core** | — | **93** | — | **$70.08** | **312** | **`$87.60` with 25% contingency.** |
| `H4` | H100 SXM (90, 1 node) | Full | 4 × 8 | 32 | 3.40 | 108.80 | 72 | 36 `H4a` strong-scaling (`ST,RIB,PEP,W2097152`, 1/2/4 cycle); 36 `H4b` replica batches (`84` isolated jobs, `B,Y`). |
| `K1` | RTX 5090 (120) | Full | 1 × 12 | 12 | 0.60 | 7.20 | 48 | Build `S/T/P` (`sm_120`); G0 + step-0 + seam; 48 speed legs (`A,B,W32768,Y`). |
| `G1` | RTX 3090 (86) | Full | 1 × 8 | 8 | 0.21 | 1.68 | 48 | Build `S/T/P` (`sm_86`); G0 + step-0 + seam; 48 speed legs (`A,B,W32768,Y`). |
| `R3` | RTX 4090 (89) | Full | 1 × 18 | 18 | 0.47 | 8.46 | 30 | 24 ablation legs (`A,B`: `S,T,P-graph,P-direct`); 6 historical `C03` sparse-Ewald legs on `C` (separate build, `-noappend`). |
| **Full total** | **Days 1–5** | **Full** | — | **163** | — | **$196.22** | **510** | **`$245.28` with 25% contingency.** |

### Anonymized Live Vast.ai Offer Snapshot (`2026-12-19T04:57Z`, Read-Only)

Captured via read-only `vastai search offers --raw --type on-demand` (filters: `verified`, `rentable`, `rented=false`, `duration ≥ 2.0 d`, `cpu_cores_effective ≥ 8/GPU`, `cpu_ram ≥ 64 GB` decimal [`≥ 256 GB` for `4×`], pricing includes `80 GiB` storage for `1×` / `150 GiB` for `4×`). **Zero offer IDs, IPs, or raw host/machine IDs appear here**; the sanitized git-excluded scratch sheet lives in `.work/pub/offer_sheet_20261218.json`. Keep the spec's frozen `$70.08` / `$196.22` as the planning baseline because live inventory fluctuates.

| Target Class (Host) | Filter | Spec `$/GPU-h` | Live Min `$/GPU-h` | Live Median `$/GPU-h` | Qualifying Offers | Distinct Host Hashes | Availability Flag |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `RTX 4090` (`R1/R2/R3/PILOT`) | `gpu_frac=1.0` | 0.47 | 0.3956 | 0.4867 | 22 | 20 | OK (`≥ 2` distinct hosts for `R1`/`R2`) |
| `H100 SXM` (`H1`, `1×`) | `gpu_frac=1.0` | 3.40 | — | — | **0** | **0** | **FLAG: `0` exclusive whole-node `1×` offers** (see note) |
| `H100 SXM` (`H4`, `4×`) | `gpu_frac=1.0` | 3.40 | 1.7438 | 1.7438 | 2 | 1 | **LOW DIVERSITY (`1` host hash only)**; verify NVLink/peer |
| `RTX 5090` (`K1`, `1×`) | `gpu_frac=1.0` | 0.60 | 0.6415 | 0.8681 | 11 | 7 | OK (median `+$0.27/GPU-h` vs spec) |
| `RTX 3090` (`G1`, `1×`) | `gpu_frac=1.0` | 0.21 | 0.2815 | 0.3556 | 13 | 12 | OK (median `+$0.15/GPU-h` vs spec) |
| *Note: `H100 SXM` (`1×`)* | *any `gpu_frac`* | 3.40 | 1.7556 | 3.4074 | 7 | 5 | Dedicated card slice (e.g., `1/8` HGX); verify host isolation |
| *Note: `H100 SXM` (`4×`)* | *any `gpu_frac`* | 3.40 | 1.7438 | 2.5844 | 4 | 3 | Dedicated 4-card slice; confirm exclusive NVLink/peer |
| *Alt: `H100 NVL` (`1×`)* | `gpu_frac=1.0` | — | 3.3956 | 3.3956 | 1 | 1 | Distinct row only (§04/§28); never relabel as SXM |
| *Alt: `H100 PCIe` (`1×`)* | `gpu_frac=1.0` | — | — | — | **0** | **0** | **FLAG: `0` qualifying offers** |
| *Alt: `A100 SXM4` (`1×`)* | `gpu_frac=1.0` | — | 0.5511 | 0.5511 | 5 | 3 | Distinct Ampere fallback row (§04) |

*Takeaway for `H1` / `H4`:* Because `H100 SXM` hardware ships primarily in 4×/8× HGX nodes, `0` whole-machine `gpu_frac=1.0` `1×` offers exist right now; `H1` will either use a dedicated `1/8` HGX slice (with `host_preflight.sh` verifying zero competing GPU processes and explicit shared-host caveat) or re-check at booking time. Meanwhile, `4× H100 SXM` (`gpu_frac=1.0`) is currently priced near `$1.74/GPU-h` (`~$6.98/h` node, ~half the spec rate), though concentrated on `1` distinct host hash.

### Host Acquisition Requirements (§04)
- Verified on-demand hosts only; **distinct physical host ID hash** for `R1` vs `R2` (verified via `host_preflight.sh`).
- `≥ 8` dedicated physical CPU cores/GPU (`16` preferred for tuning), `≥ 64 GB` RAM (single GPU) / `≥ 256 GB` RAM (`H4`), fast local scratch (`≥ 60 GB` single GPU; `≥ 120 GB` `H4` for `PEP` + `W2097152` + builds).
- Label prefix: **`gmx5x_pub_<host>`** (e.g. `gmx5x_pub_r1`, `gmx5x_pub_pilot`). Never run on MIG slices or hosts with competing GPU processes.
- Run `python3 src/nova_plan.py capacity --host <H> --pilots <pilots.json>` immediately after `S`/`Smax` tuning + `P` pilots to execute the §20 Go/No-Go check before queuing long ensembles.
- **Cut priority if time/budget runs short (§03):** drop `PEP` → secondary GPUs (`G1`/`K1`) → diagnostic sizes (`W8192/16384/65536/131072`) → secondary timing pairs first. Keep all 6 starts for `B` and holdouts `M`/`Y`.

---

## 3. Storage Estimate vs. `25 GB` `R:` Reservation

Calibrated against the actual archived `A` XTC in `R:/s3_rf_a_20261218` (`3,165,952 B` / `129` frames / `5,259` beads = **`4.67 B/atom/frame`**; using conservative `4.7 B/atom/frame` raw and `0.90×` for `zstd` since XTC is already XDR-compressed).

| Artifact Category | Raw (GB) | Compressed `zstd` (GB) | Retention Policy |
| --- | ---: | ---: | --- |
| `A` ensemble XTCs (`24 × 201 f × 5,259`) | 0.12 | 0.11 | Keep **all** verbatim |
| `B` ensemble XTCs (`24 × 501 f × 2,387`) | 0.14 | 0.12 | Keep **all** verbatim |
| `W32768` ensemble XTCs (`18 × 501 f × 32,768`) | 1.39 | 1.25 | Keep **all** verbatim |
| `M` ensemble XTCs (`18 × 501 f × 32,768`) | 1.39 | 1.25 | Keep **all** verbatim |
| `Y` ensemble XTCs (`18 × 501 f × 2,048`) | 0.09 | 0.08 | Keep **all** verbatim |
| `H1` transfer XTCs (`6 B` + `6 W32768`, 50 ns) | 0.25 | 0.22 | Keep **all** verbatim |
| `WAT` NPT/NVE XTCs + high-cadence NVE EDRs (`3` seeds) | 0.32 | 0.15 | Keep **all** verbatim |
| **Subtotal — Core science trajectories** | **3.70** | **3.18** | — |
| Prep/eq TPRs, CPTs, `grompp -pp/-po`, `gmx dump` | 0.40 | 0.20 | Keep all |
| G0–G3 batteries + step-0/held-out force dumps + seam-4100 | 0.80 | 0.40 | Keep all |
| Logs, EDRs, terminal CPTs/GROs, receipts, NVML (`510` units) | 1.80 | 0.60 | Keep all |
| Build records, CMake/regtest logs + optional `gmx`/`libgromacs` (`7` hosts) | 1.50 | 0.65 | Do **not** archive raw CMake `build/` dirs |
| `240` speed-leg XTCs (at `~100k ns/day` × `45 s`, mostly `72` `W/M` legs) | 3.20 | 2.88 | Optional: keep all (fits!), or archive `SHA-256` only if `H1`/`K1` reach `200k+ ns/day` (`~5.8 GB` raw) |
| `H4` `W2097152` + `H1` `W1048576` + `RIB`/`PEP` timing-only XTCs | 0.00–6.00 | 0.00–5.40 | Archive **logs, EDR, CPT, NVML, and XTC SHA-256** (drop multi-GB timing-only XTCs before teardown) |
| `H4b` replica XTCs (`84` jobs, `B`/`Y` nonwater) + `R3` ablations/`C03` | 0.60 | 0.50 | Keep all |
| External AA tarballs (`JCP` 0.10 + `gmx` 0.06 + `MPINAT` ~0.8) | 0.00–1.00 | 0.00–1.00 | Optional (re-fetchable by pinned MD5/SHA-256) |
| **Estimated Core total (`R:/pub_val_20261218/`)** | **~8.5** | **~6.2** | **Well inside `25 GB` cap (~19 GB headroom)** |
| **Estimated Full total (lean timing-only XTCs)** | **~11.8** | **~8.4** | **Well inside `25 GB` cap (~16 GB headroom)** |
| **Estimated Full total (keeping ALL speed + large XTCs)** | **~19.0–22.0** | **~15.0–18.0** | **Fits `25 GB`, no expansion needed** |

- **Local WSL workspace (`<repo>/`):** stays **`≤ 1 MB`** during Phase 0 and **`≤ 15 MB`** even during/after Full execution (only `validation/`, `analysis/`, `release/` CSV/JSON/MD/vector-PDF, and tiny JSON receipts synced locally; zero `.gro`/`.tpr`/`.xtc`/`.cpt` files stored locally).
- **Safe `R:` archival:** All writes go exclusively to `/mnt/r/gmx5x-lab/pub_val_20261218/` (not yet created during Phase 0) via `nova_remote_runner.py sync-r`, which verifies `mountpoint -q /mnt/r`, enforces the exact decimal **`25,000,000,000 B` (`25.0 GB`)** cap, writes compressed tarballs via `.part → mv` and `shutil.copyfile`, and performs independent SHA-256 readback before any VM teardown.

---

## 4. Minimal Pilot / Smoke Option (Fits Existing `~$19.60` Shared Credit)

If PI wants empirical verification and pilot-rate Go/No-Go numbers **before** authorizing the `$70.08` / `$196.22` top-up (respecting the `< $3.00` shared hard stop and leaving headroom for other tracks):

- **Option P0-PILOT — Single RTX 4090 (`gmx5x_pub_pilot`, `1 × 5–6 h`, `~$2.35–$2.82` nominal, hard cap `$5.00`):**
  1. Run `host_preflight.sh` + fetch `gromacs-2026.4.tar.gz` & clone `05a553da8a` (`~15 min`).
  2. Build `S` (`2026.4`), `T` (`05a553da8a`), `P` (`V71.3`), and `CPU_DOUBLE` with matched SIMD/CUDA (`~45–60 min` parallel).
  3. Preprocess shared `v2026.4` TPRs for `A`, `B`, `W8192`, `W32768`, `W131073`, `M`, `Y`; run G0 refusal suite (20 MDP mutants + triclinic + `±q` + 17 LJ + layout) + G1 seam-4100 replay (`355f22a6…`) + G2 step-0 forces/energies/Option A (`~45 min`).
  4. Run §17/§26 `S`/`Smax` tuning sweep on `A`, `B`, `W32768`, `M`, `Y` (`~60 min`) and record actual `ns/day` for `S`, `Smax`, and `P` to run `nova_plan.py capacity` for exact `R1`/`R2` Go/No-Go hours.
  5. Optional (if `~1 h` remains): execute 1 full G3 restart battery on `B` and 1 complete 6-block paired speed cell (`B`, 12 legs) to validate the end-to-end `reproduce_all.sh` + `figure-kit/add_results.py` flow on real data.
  6. Archive sanitized receipts, build records, and pilot rates to `R:/pub_val_20261218/` with SHA-256 readback, then terminate immediately.
- **Note:** Pilot rates and the `B` cell are labeled strictly `PILOT` (not `R1`/`R2`) unless NEON explicitly designates `gmx5x_pub_pilot` as `R1` and keeps it alive into Day 1 PM. **Requires explicit NEON written GO + `VAST_LEASE_PUB.json` before launch.**
