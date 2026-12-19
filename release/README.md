# `release/` — Public-Bound Release Bundle Contract (`section 24`)

Generated deterministically from raw `runs/<id>/<attempt>/receipt.json` artifacts by:

```bash
bash analysis/reproduce_all.sh runs/ release/
```

## Layout (populated once execution produces receipts)
- `ledger.csv` / `ledger.json`: Flat ledger with one row per attempt (retaining every `INVALID`, `FAIL`, `OOM`, and `BLOCKED` trial verbatim) plus `PLANNED` rows for all unrun units of the `510`-unit `faster-dynamics.plan.1` matrix.
- `speed-input.csv`: `240`-row plotting input conforming strictly to `docs/validation/figure-kit.zip::figure-kit/speed-input.csv`.
- `speed_summary.json`: Paired geometric-mean speedups, 95% `t` CIs, whole-process ratios, `J/ns`, and `$/µs` per cell.
- `tables/`: Section 22 CSV + Markdown tables (`table1_scope`, `table2_performance`, `table3_correctness`, `table4_scale`, `table_si_all_runs`).
- `figures/`: `measured.{csv,pdf,svg}` produced by `figure-kit/add_results.py`, companion plots, and `figure_manifest.json`.
- `SHA256SUMS.txt`: Verified checksum manifest of every file in `release/`.

> **Privacy:** No cloud credentials, private keys, raw GPU UUIDs, PCI bus IDs, IPs, or container/host IDs may ever be written here. `reproduce_all.sh` fails closed on any privacy-scanner hit.
