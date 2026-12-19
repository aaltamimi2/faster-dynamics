# `analysis/` — Locked Scoring, Tables & Publication Figures (`§§11–24`)

Rebuild the entire `release/` bundle deterministically in one command (safe on empty `runs/` — emits `PLANNED` rows, header-only plotting CSVs, and zero fabricated points):

```bash
bash analysis/reproduce_all.sh runs/ release/ [verdicts.json]
```

## Scripts
- `thresholds.py`: Frozen §11 G2, §13–§15 G4/WAT, §16 C03, §18 speed, §19 H4, and §24 thresholds.
- `ingest.py`: Reads `runs/<id>/<attempt>/receipt.json`, enforces §24 #3 stale-label rejections and paired TPR checks, retains every attempt verbatim, and writes `release/{ledger.csv,ledger.json,speed-input.csv}`.
- `score_g2.py`: §11 forces/energies/virials/pressure/kinetic, `-pforce 0` parser, Option A CPU-double diagnostic, and §16 C03 FP64 charged-site scorer.
- `score_g4.py`: §13–§15 Geyer IPS ESS (`≥ 20`), stationarity/blocking, paired 90% TOST + 95% estimation `t` CI, LOSO, bootstrap, Holm-Bonferroni, `WAT` NPT/NVE drift, and PBC RDF/cluster helpers (`L` diagnostics never rescue `S`).
- `score_speed.py`: §18 6-block paired geometric mean & 95% `t` CI, whole-process gain, `P/Smax`, `J/ns`, `$/µs`, `ESS/day` (`PASS` only), and §19 `H4a` strong scaling / `H4b` replica throughput.
- `make_tables.py`: §22 Tables 1–4 + SI all runs (`CSV` + `Markdown`).
- `make_figures.py`: Wraps immutable `docs/validation/figure-kit.zip::figure-kit/add_results.py` in a temporary directory and generates deterministic vector PDF + SVG + CSV plotting tables (`178 mm` double-column, `≥ 8 pt` type, `≥ 0.5 pt` lines, embedded fonts, grayscale-safe palette):
  - `fig2_g4_margins.{pdf,svg}` + `fig2_g4_margins_data.csv`
  - `fig3_mechanism.{pdf,svg}` + `fig3_mechanism_data.csv` (archived vs. prospective timing + horizontal `µs/step` / nonoverlapping critical-path breakdown)
  - `fig4_tradeoffs.{pdf,svg}` + `fig4_tradeoffs_data.csv` (gain vs. `N` + `$/µs` vs. `J/ns`, failed gates marked `×`, Pareto frontier drawn strictly among `PASS` rows sharing identical endpoints)
  - `fig5_scaling.{pdf,svg}` + `fig5_scaling_data.csv` (discrete `1/2/4` ticks, `H4a` strong scaling separate from `H4b` replica throughput, never connecting across missing/OOM points)
- `tests/test_analysis_pipeline.py`: Pass + intentional-failure unit tests.

## Deferred: §23 Figure 1 (3×3 System Atlas)
Coordinate-based 3×3 physical system snapshots (`A` side/top split tile, `B`, `C`, `W/M` 2 nm slab, `Y`, `GLU`, `ST`, `RIB`) are **deferred** until the actual ~50 ns stock CG trajectories and verified AA initial frames exist. When rendered (VMD/OVITO/scripted equivalent), pin tool version, camera matrices, orthographic projection, `1/2/5 × 10ⁿ nm` scale bars, PBC-reassembled molecules, thin cell outline, 600 dpi export, and archive each frame checksum per §23.
