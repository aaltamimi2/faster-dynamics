# Faster Dynamics `V76` Validation & Benchmarks

This directory houses the signed qualification record, architecture documentation, and reproduction instructions for **Faster Dynamics `V76`** (`cd6f7d44` / `gmx5x_v76_cd6f7d44_sm70-90.sif`, SHA-256 `0eae177dc6a0d5c95647e35d3fe5e78f478e7a37847c8783af3cd8ebe7e57747`).

## Document Index

| Document | Contents |
|---|---|
| **[`V76-UNIFIED.md`](V76-UNIFIED.md)** | Complete PI-signed `V76` release report: independent `LYRA` & `OPUS` verdicts, bare-metal Euler `350 ns` energy parity & preemption proof, Expanse `V100` & 5-GPU throughput tables, signed `0.5 bar` / `0.1 bar` dispositions, and explicit scope limits |
| **[`ENGINE.md`](ENGINE.md)** | Technical architecture of the `V76` GPU-resident engine (`SHD` + `DeviceBricks`, Two-Tier Sparse-Ewald PME, CUDA-graph scheduler, coupling, constraints, and `sm_70..90` fatbin) |
| **[`REPRODUCE.md`](REPRODUCE.md)** | Patch application, multi-arch `.sif` container build, HPC site templates (`Euler`, `Expanse`, `Delta`, `CHTC/OSPool`, `Colab`), certified runtime flags, and pre-flight topology screeners |
| **[`v76/`](v76/)** | Verbatim cryptographically hashed independent verification reports (`OPUS` `G-3` reports, `LYRA` `sm_89`/`sm_70`/`Euler 48-SM`/`SHD+PME` reports, and the signed qualification certificate) |
| **[`../../results/v76_cd6f7d44/`](../../results/v76_cd6f7d44/)** | Machine-readable `V76` benchmark and paired `350 ns` energy-parity JSON summaries with `SHA256SUMS.txt` |
| **[`../../release/README.md`](../../release/README.md)** | Cryptographic SHA-256 manifest for the `V76` patch, `.sif`, portable tarball, and compiled binaries |
| **[`../../src/scorer_v18/`](../../src/scorer_v18/)** | Sealed independent `G-3` thermodynamic & energy-drift verification suite (`SHA256SUMS`-pinned) |
| **[`../../src/check_rings.py`](../../src/check_rings.py)** & **[`../../src/screen_dihedrals.py`](../../src/screen_dihedrals.py)** | Pre-flight topology checkers for rigid-ring coverage and proper-dihedral straight-angle screening |

## At-a-Glance `V76` Verification Scorecard

- **Compiler & Register Spills (`sm_70..90`, CUDA `12.2.2 -Werror`):** **`0` warnings, `0 / 516` production register spills**.
- **Feature, Scheduling, Multiplicity & Start-Check Gates (`LYRA`):** **`91/91` PASS** on `sm_89` (`RTX 4080`), **`87/87` PASS** on `sm_70` (`Expanse V100`).
- **Bead-by-Bead `SHD + PME / SPME` Step-0 Forces vs Exact FP64 (`LYRA`):** **`3/3` PASS**, `relF = 1.31–1.35e-6` (`100×` closer to FP64 than Stock CPU PME).
- **Binary-`.cpt` `SHD` Graph-vs-Direct Replay (`LYRA`):** **`11/11` PASS** across `RTX 4080` (`76 SMs`), `Expanse V100` (`80 SMs`), and `Euler RTX 4000 Ada` (`48 SMs`), step-100 ratios `0.72–1.14` (limit `10.0`).
- **`G-3` Thermodynamic & Conserved-Energy Drift (`OPUS`, `scorer_v18`):** **`7/7` PASS** fluid membranes on `Expanse V100` (`42` runs, `12.6M` steps); **`8/9` PASS** auto-pure bulk on `sm_89` (`54` runs, `16.2M` steps: `7/7` charged RF/PME/SPME + neutral `B_rf` at `verlet-buffer-pressure-tolerance = 0.1` PASS `-1.1 ± 0.2 / 1k` beads; all mean energies/T/P/densities within `0.8–1.3σ` of 3-run `Stock 2026.4`).
- **Bare-Metal Euler `350 ns` Production Energy Parity & Preemption:** **`48/48`** matched `50–350 ns` energy/T/P/Box/Volume/Density metrics within `<= 1.71σ` (`0` `> 2σ` outliers), **`2/2`** real `SIGTERM` (`exit 99`) -> auto `-cpi -append` resumes on `SHD`, and **`12.89–26.99 µs/day`** on a single 70 W `RTX 4000 Ada`.
