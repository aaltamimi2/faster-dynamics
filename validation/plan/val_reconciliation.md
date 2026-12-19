# `VAL-P1` (`results/val_rf/`) Reconciliation — Separate Bridge Context Only

**Audited:** `2026-12-19T04:33Z` (`2026-12-18 22:33 CST`) — read-only inspection of `results/val_rf/plan/s1_v713.json`, `results/val_rf/plan/candidate_v713.json`, `results/val_rf/r1_adjudicate/R1-{A,B}.json`, and `results/val_rf/s1/runs/*/receipt.json`.  
**Privacy:** All raw host identifiers, Vast IDs, SSH addresses, IPs, PCI bus IDs, and GPU UUIDs were excluded/stripped. Only generic GPU model labels and SHA-256 artifact digests are reported.

> **Strict non-substitution rule (`GROMACS-validation.md` §02, §04, §13, §17):** **Zero** rows from `results/val_rf/` may substitute for any scheduled unit in `faster-dynamics.plan.1` (`R1`, `R2`, `H1`, `H4`, `K1`, `G1`, `R3`). `VAL-P1` is recorded strictly as separate, non-substitutable bridge evidence.

## 1. Snapshot vs. Protocol §02 Note

`GROMACS-validation.md` §02 (written at commit `677158270d`) noted the separate 511-run `VAL-P1` effort had *"39 completed, including 11 V71.3 runs, with scoring pending."* As of `2026-12-19T04:33Z`:

- **Planned total (`s1_v713.json`, schema `vera.val/1`):** `511` runs across 15 suites (`S0: 19`, `T1: 90`, `R1: 4`, `R2: 3`, `FP: 24`, `TA: 21`, `TB: 15`, `TIME: 120`, `PS: 4`, `PP: 4`, `FS25: 27`, `P1us: 7`, `PHYS: 96`, `MP: 7`, `M: 70`).
- **Candidate registration (`candidate_v713.json`):** `v713` patch SHA-256 `bcbe3416bb76c370110caa9ee150eb266e9bd6abe0895e97ba2f5d4517e0ea7e` (**matches** `faster-dynamics.plan.1` `rf_sha256` exactly).
- **Receipt files present locally (`results/val_rf/s1/runs/`):** `124` attempt receipts (`120` `ok=True`, `4` `ok=False`), covering **`83` unique `run_id`s** (`82` latest-attempt `ok=True`, `1` latest-attempt `ok=False`).
- **Completed unique `v713` runs (`ok=True`):** **`15`** (`v713_p4: 3`, `v713_p8: 4`, `v713_p10: 8`), plus legacy `v70` (`v70_p8: 1`, `v70_p10: 5`, and `1` failed `v70_p10` on `TP6_36k` — `T1-TP6_36k-v70_p10-r0`, fatal error on legacy `v70`).
- **Restart seam adjudications (`results/val_rf/r1_adjudicate/`):** `R1-A-v713_p8-x` (`PASS`) and `R1-B-v713_p10-x` (`PASS`) at step `250,000` (via `lyra_val_audit_seam v1.1`). Separate from prospective G3.
- **Completed unique runs by suite (`ok=True` / planned):**

| Suite | Kind | Systems | Completed (`ok=True`) | Planned | Notes |
| --- | --- | --- | ---: | ---: | --- |
| `S0` | `step0` | `A`, `B` | 19 | 19 | Includes `v713_p4/p8/p10`, `v70`, `stock_*@main`, `stock_tuned@v2026.4` |
| `T1` | `step0` | `C1/P1/SN4/SP2/TP6_36k` | 43 | 90 | 1 failed legacy `v70_p10` (`TP6_36k`); synthetic single-bead 36k boxes |
| `R1` | `physics` | `A`, `B` | 4 | 4 | Restart check (`stock_tuned@main` vs `v713_p8`/`p10`) |
| `R2` | `physics` | `A`, `B` | 3 | 3 | Additional `v713` restart checks (`v713_p4/p8/p10`) |
| `PS` / `PP` | `pilot` | `A`, `B` | 4 / 4 | 4 / 4 | Stock `v2026.4` pilots (`stock_static`, `stock_tuned`) |
| `P1us` | `physics` | `A`, `B` | 5 | 7 | Single-seed (`200101`) 1 µs legs (`A`: static/tuned/p4/p8; `B`: p10) |
| Remaining | various | various | 0 | 380 | `FP`, `TA`, `TB`, `TIME`, `FS25`, `PHYS`, `MP`, `M` not yet present |

## 2. TPR Digest Reconciliation (`v2026.4`)

| System | `VAL-P1` `S0` `mdp_sha256` | `VAL-P1` `S0` `tpr_sha256` | Protocol historical `tpr_sha256` | Match? |
| --- | --- | --- | --- | --- |
| `A` | `835a997d97a6fccd…` | `a8b0c4e501df9cd3c9e301d25f1e706cf91d7112d1372f4dcc1d10cb59387787` | `6b62795f4f4fcc5c989c2b717f80f056d8f3217a834199f5a55e8c87a4adc7ec` | **MDP matches; TPR differs** (re-run `grompp` with `v2026.4` on Track 3; historical TPR archived in `R:/p2_rf_20261218/03_inputs_01.tar.zst`) |
| `B` | `cd9a4395a3f0c615…` | `9f74b8207172bab8e486e3200168255332594ec3a680119997f8f5aaab66c092` | `9f74b8207172bab8e486e3200168255332594ec3a680119997f8f5aaab66c092` | **EXACT MATCH** |

## 3. Why `VAL-P1` Cannot Substitute for `faster-dynamics.plan.1`

1. **Different GPU hardware:** Observed `VAL-P1` receipts ran on `RTX 4060 Ti` (`64` attempts), `RTX 4070 Ti SUPER` (`39`), and `RTX 4080` (`21`). None ran on the planned target hosts (`R1`/`R2`/`R3` `RTX 4090`, `H1`/`H4` `H100 SXM`, `K1` `RTX 5090`, `G1` `RTX 3090`).
2. **Different stock tuning & flags:** `VAL-P1` stock legs used fixed `-ntmpi 1 -ntomp 6/8/12 -pin off -nb gpu -bonded gpu -update cpu` and mix `@main` (`05a553da8a`), `@v2026.4`, and `@v2025.6`. `faster-dynamics.plan.1` §17/§26 requires full per-host, per-workload tuning of `S` and `Smax` (including `-update gpu`, `-bonded auto/gpu`, `GMX_CUDA_GRAPH=1`, and `-pin on`) strictly on latest stable `2026.4`.
3. **Prebuilt vs. host-matched binaries:** `VAL-P1` reused archived SM89 binaries (with `v2026.4` built from `6c69f72` archived separately from `main`/`v713`). `faster-dynamics.plan.1` §09 requires building `S`, `T`, and `P` on the target host with matched compiler, CUDA, FFT, precision, and SIMD.
4. **Disjoint seed sets & start prep:** `VAL-P1` uses seeds `100101..101009`, `200101`, `300101..300313` (only `200101` observed so far). `faster-dynamics.plan.1` uses `317101, 317203, 317309, 317419, 317509, 317621` with `>= 20 ns` stock relaxation and `20 ns` discard per `100 ns` core leg.
5. **Different system & track coverage:** `VAL-P1` tests `A`, `B`, and single-bead `W/C1/P1/SN4/SP2/TP6` boxes; it does not cover `M` (DMSO+W), `Y` (`Y8`+W), `WAT` (TIP3P NPT/NVE), the full `W` ladder (`8k..2.10M`), external AA systems (`RN`, `MEM`, `GLU`, `ST`, `RIB`, `PEP`), `H4` 1/2/4 scaling, or `R3` `C03` sparse-Ewald replay.
6. **Pairing & unblinding separation:** `VAL-P1` uses a separate randomization schedule, block structure, and no paired 6-block `S↔P` speed timing on `v2026.4` `S`-winner.

## 4. Permissible Use

- Cite `VAL-P1` (specifically its `R1` seam `PASS` verdicts and 1 µs `P1us` sanity trajectories, once formally scored by `VAL-P1`) strictly as an independent, non-substitutable bridge/sanity reference in a clearly labeled supplementary paragraph/table, with exact GPU model and flag caveats.
- Do **not** merge `VAL-P1` receipts into `runs/`, `speed-input.csv`, or `release/` primary tables.
