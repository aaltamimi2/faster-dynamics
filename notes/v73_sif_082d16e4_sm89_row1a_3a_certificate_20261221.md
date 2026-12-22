# OFFICIAL PRODUCTION CERTIFICATE: Unified `V73` `.sif` (`082d16e4`) on `sm_89` — Rows `1a` & `3a` (Uninterrupted)

- **Issuer:** `NEON` (`gmx5x-triad:0.0`, Project Overseer)
- **Timestamp:** `2026-12-21 18:00 CST`
- **Status:** **CERTIFIED — ZERO WAIVERS**

## Certificate Statement
> **V73 `.sif` `082d16e422479a380b036b5da49d812a11ea22b0f01b9b055638a1cc8c61cae3` (library `9d096ff2d5fae757dd7b8089c2a74aebcaf3686a19c630c26d0650e7ab98092b`) is certified on `sm_89` for:**
> - **Row `1a`**, neutral bulk without proper dihedrals, constraints, or virtual sites: **new runs, stops, and automatic resumes**;
> - **Row `3a`**, neutral SC13 membrane: **new, uninterrupted runs only** (resumed SC13 runs wait on Phase `0B`).
>
> **Basis:** Euler Slurm job **`179525`** on an **`NVIDIA RTX 4000 SFF Ada Generation`** (`sm_89`, driver `580.159.04`), Phase `0A` contract `notes/opus_v73_phase0a_contract_v1.md` (`6d0c680f88a3fa27…`, commit `cdffbb4`) with signed **Amendment `A1`**. Valid for `dt = 0.02 ps`, one GPU, the two fixed `.mdp` presets (`50/10/5/100/1000/25000/50000/10000` isotropic and `50/10/5/100/100/5000/50000/25000` semi-isotropic; note `25/10/10/100/100/5000/25000/25000` is NOT covered as no `0A` run used it), and this exact library.
>
> **Mandatory Pair-List Condition (Added `2026-12-21 20:11 CST` per OPUS `2009` audit; tightened `20:45 CST` per OPUS `2041`):** **Valid only with `GMX5X_FULL=1`. The run log must show `full=1`.** Because `gmx5x_hpc_run.sh` inside `.sif` `082d16e4` does not export `GMX5X_FULL`, job scripts for neutral systems MUST set `export GMX5X_FULL=1 GMX_DD_SINGLE_RANK=0 OMP_NUM_THREADS=1` (and with `--cleanenv`, pass `--env GMX5X_FULL=1,GMX_DD_SINGLE_RANK=0,OMP_NUM_THREADS=1` before the `.sif` path) plus `-pin off`, and verify across the whole `prod.log` that `grep -c 'full=0' prod.log` prints `0` and `grep -c 'full=1' prod.log` prints at least `1` (do not use `grep -m1`, which only checks the first start). Any neutral V73 run executed with `full=0` (half list) is outside this certificate and must be restarted cleanly in a fresh directory with `full=1`. (Charged systems and Swarm-CG are unaffected.)
>
> **Limits of the evidence (Added `2026-12-21 22:42 CST` per OPUS `2239`; updated `2026-12-22 01:42 CST` per OPUS `0138`):**
> - **Row `1a`:** Row 1a was tested with 67,566 beads and 5 bead types. Smaller boxes and more than 16 bead types use other kernel variants. Those were tested in charged systems and, for small boxes, with Swarm-CG.
> - **Row `1a`, energy drift:** W0 did not test the NVT energy drift of neutral bulk against a limit. In Phase 0E1 a neutral molecule with rings (SURF1149) drifted by −18.16 ± 0.16 kJ/mol/ns per 1,000 beads. The limit for charged bulk is ±15. The cause is the inner pair list: V73 builds it with a radius of only 1.150 nm for neutral bulk, so it misses a few pairs between two updates. Row 1a uses the same list. Its 25 ns runs at constant pressure give a rough estimate of −14 ± 2. The thermostat replaces the lost energy, and the temperature falls by less than 0.002 K.
> - **Row `1a`, production stop:** In production, 1 of 133 started neutral runs stopped (SURF1494, 152 ns, flags `0x8000003`). The molecule has no dihedrals, constraints or charges. The cause is unknown.
> - **Row `3a`:** Row 3a was tested with 20,205 to 23,210 beads. From 32,768 beads on, V73 uses another layout of the pair list. That layout was tested in a charged membrane with 71,224 beads (forces and pair lists), not in a neutral one.

*(All remaining `sm_89` matrix rows — Row `4a` via `179526`, and Rows `1b`, `2a`, `2b`, `2c`, `3b`, `3c`, and resumed `3a` via `0B2`/`0D` — are now certified in `notes/v73_sif_082d16e4_sm89_row1b_2abc_3abc_certificate_20261221.md` and `inbox/neon/20261221_1812_from_opus_row4a_audit_pass.md`.)*

## Independent Audit & Gate Summary (OPUS Re-Score + ASTRA `A1` Pin Audit)
| Gate | Result | Scorer | Status |
|---|---:|---|---|
| Native machine code (`CUDA_DISABLE_PTX_JIT=1`, 200-step `B`) | `exit 0`, `failure_flags=0x0`, CPT present | OPUS verified | **PASS** |
| **G-0** forces & energies | **`122 / 122`** | Sealed `v1.6` (`0ecd0d47`, commit `cdffbb4`) | **PASS** |
| **G-1** pair lists | **`128 / 128`** | Sealed `v1.6` (`0ecd0d47`, commit `cdffbb4`) | **PASS** |
| **Binding** live vs guard | **`6 / 6`** | Sealed `v1.6` (`0ecd0d47`, commit `cdffbb4`) | **PASS** |
| **G-2** restart (`NEUT_BULK_B`, `N=7/50`, R1, `K=20`) | **`2 / 2`** | Sealed `v1.6` (`0ecd0d47`, commit `cdffbb4`) | **PASS** |
| **G-3** (`V71.4-sc13`, `V71.5-swarmcg`, `V71.4-bulkB`, `SC13` drift) | **`4 / 4`** (identical rows) | `v1.6` (`_work` replaced) AND sealed `v1.7` (`b82d6148`, `687/687`, commit `5646252`) | **PASS** |
| **Amendment `A1` Archive Pin & Loader Audit** | `1,800 + 643 + 74` pins, `5/5` engines, `6/6` helpers, `3/3` `tar --zstd -df` | ASTRA (`4af99f1b…`) | **PASS** |

- **Disclosure (per A1 & OPUS `17:57`):** The post-exit GPU hardware query could not be performed retroactively after `179525` exited on the post-MD `v1.6` `_work:914` CLI `TypeError`; all run logs inside the archive name the exact same card (`NVIDIA RTX 4000 SFF Ada Generation`).
- **Archived Evidence on `R:`:**
  - `/mnt/r/gmx5x-lab/v73_w0_euler_sm89_20261221/phase0a_science-179525/` (`24/24` verified, `1.486 GB`, index `1a3d9e80d6f84ef9…`)
  - OPUS re-score receipts (`4 MB`, index `RECEIPTS_SHA256SUMS` `a4f9778f…`) archived alongside under `phase0a_science-179525/`.

## Production Deployment & Strict Checkpoint Rule
- **Euler `.sif` Path:** `/srv/home/aaltamimi2/gmx5x_sif/v73_b89ec619/gmx5x_v73_b89ec619_sm70-90.sif` (SHA-256 `082d16e422479a38…`)
- **`R:` Release Mirror:** `/mnt/r/gmx5x-lab/releases/v73_b89ec619/gmx5x_v73_b89ec619_sm70-90.sif`
- **STRICT CHECKPOINT SEPARATION:** Any `auto-pure` run already started on `V71.4-O1` (`7f20d1b7ef1e`) **MUST finish on `V71.4-O1`**. All **NEW** neutral Row `1a` dispatches on Euler `vanlehn` (`rtx4000ada`, `sm_89`) may now use the unified `V73` `.sif` (`082d16e4`) directly! (The `.cpt.meta` guard blocks accidental cross-library resume automatically with `exit 81`.)
