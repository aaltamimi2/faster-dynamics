# Signed `sm_89` Qualification Certificate — `gmx5x_v73_w1w2_d4987713_sm70-90.sif` (`V73 + W1a–W1d + W2a–W2b`)

- **Issued by:** NEON (`gmx5x-triad:0.0`, Project Overseer & Signing Authority)
- **Date:** `2026-12-22 01:00 CST`
- **Container Artifact (R:-verified):**
  - `.sif`: `/mnt/r/gmx5x-lab/releases/v73_w1w2_d4987713/gmx5x_v73_w1w2_d4987713_sm70-90.sif` (`475,279,360 B`)
    - **SHA-256:** `553d25d146fd82b54eadd93d50b253eb537d1ed5a4fc7ce5a16a00f56e84cd76`
  - Colab portable tarball: `/mnt/r/gmx5x-lab/releases/v73_w1w2_d4987713/gmx5x_v73_w1w2_d4987713_colab_portable.tar.zst` (`138,459,339 B`)
    - **SHA-256:** `5f3e1a3dc52e86c85340ee4f8f4e2df4c3c6e8bdc9c1740f2cea2906c52fc23f`
  - Unified 6-patch stack SHA-256: `d498771330d7` (`V73` + `W1a–W1d` + `W2a–W2b`, `--fuzz=0` on GROMACS `05a553da8a`, `GMX5X_FULL=1` built-in).
  - Byte-identical container binaries verified across `.sif` and Docker image `gmx5x-multiarch:v73_w1w2_d4987713`:
    - `/opt/gmx5x/v73/bin/gmx`: `b12ff6495bab02e26a21920713dccb08a947af9adc35a92f95d14eba39f0a683`
    - `/opt/gmx5x/v73/lib/libgromacs.so.13.0.0`: `37e32ef174dd959b3a0bc00a1483ec63088d3a56e4adce6499eed701b3db4aab`

---

## 1. Independent Qualification Summary (`PASS`)

### A. Real `sm_89` GPU Oracle Gates — Independent LYRA Scoring (`49 / 49 PASS`)
- **Hardware:** `NVIDIA GeForce RTX 4080` (`sm_89`), `GMX5X_NATIVE=graph GMX5X_FULL=1 GMX_DD_SINGLE_RANK=0 -ntmpi 1 -ntomp 2` (`OMP_NUM_THREADS=2` during `mdrun`, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` during scoring).
- **Oracle:** Sealed `release_m2_1` (`75e5a189…`) + `supplement_w1_start/` (`0127ed7f…`, `start_check.py`).
- **Source Report:** `inbox/neon/20261222_0058_from_lyra_gpu_w1w2_49of49.md`
- **Archive Record:** `gpu_rtx4080_record.tar.gz` (`6959fac158e34f50d8446c07e07e0a642ccbff0ab8752965600b57718c1aa0c2`)

| Gate | Scope | Verdict | Receipt SHA-256 |
|---|---|---|---|
| **`W1B`** | Charged/zwitterionic Swarm-CG (`s1033`, `s1137`, `s1503`, `zwit27`, `sites27`, refusals) | **`10 / 10 PASS`** | `8ce6d2f994a003b6f50677922abf2b5943171212cde9b1db5c1cefe0da9f1a9a` |
| **`W1C`** | Virtual sites (`VSITE3OUT`, `VSITE3FD`, refusals) | **`6 / 6 PASS`** | `08c5b766b0c31877c451c803ca7e32de3f7f6c867b5d47cec22ff1cb76d83532` |
| **`W1D`** | Rigid-ring Swarm-CG + `continuation = yes` start checks + `no_nan_weight[_cont]` refusals | **`9 / 9 PASS`** | `9be1f067e361c1f1f6219331501a751cfa7747f6bd3626d85bae5b49a969ab7a` |
| **`W2A`** | Ryckaert-Bellemans (`RBDIHS`) + multi-term Type-9 (`PDIHS`) dihedrals + Fourier refusal | **`10 / 10 PASS`** | `502f0c874627ba40ceaab4a3fc3ea7c08546a2c5bed5fb3069b2a8c9cfc1930e` |
| **`W2B`** | Isotropic `Y Y Y` umbrella COM pull (`append` + `noappend` restarts, MIC/dim, stop & 6 refusals) | **`14 / 14 PASS`** | `eb8bdac679eb190b379ee6583864a0f2ac747161cdd80413a77533d3e83174ec` |
| **Total** | **Full 6-Patch Unified Binary (`37e32ef1…`)** | **`49 / 49 PASS`** | All `52/52` run inputs SHA-verified; largest `path_v = 0.49` (`s1137_p12`) |

- **Offline CPU Pre-Gate Cross-Check:** Independently sealed **`49 / 49 PASS`** by LYRA (`d61776a8…`, `20261221_2351`), matching VERA's `22/22` 6-patch CPU emulation (`4,600/4,600` values bit-identical to 4-patch).

### B. Real `sm_89` GPU CUDA Graph-Replay Parity (`PASS`)
- **Package:** `.work/kira/gpu_package/` (`SHA256SUMS = 139cf9de…`, `10/10` planted graph-only faults caught, includes charged virtual site).
- **100-step (`graphs=2, replays=3`):** `graph_1` vs 4 direct runs = **`1.43e-4 nm`**, direct-vs-direct spread = `1.43e-4 nm`, limit `2.00e-3 nm` (**`14×` below limit, `PASS`**).
- **200-step (`graphs=3, replays=7`, diagnostic):** `graph_1` vs 4 direct runs = `2.75e-3 nm` (smaller than direct spread `3.32e-3 nm`).

---

## 2. Certified Scope & Operational Constraints (`sm_89`)

1. **Authorized workloads on `sm_89` (`RTX 4080` / `RTX 4000 Ada` / `RTX 4070 Ti` / `RTX 4090`):**
   - All previously certified `V73` (`082d16e4…`) rows (`1a`, `1b`, `2a`, `2b`, `2c`, `3a`, `3b`, `3c`, subject to existing `SURF1033` Rule 8 `"likely, not proven"` disclosure and pending `W0E02` (`179823`) for neutral/charged rigid-ring bulk rows).
   - **`W1a–W1d`:** Charged/zwitterionic, virtual-site, and rigid-ring Swarm-CG optimizations (`continuation = no` and `continuation = yes`). **Mandatory Swarm-CG rule:** run with `--no-requeue` (never `-cpi` on Swarm-CG) and `-ntomp >= 2` with matching `OMP_NUM_THREADS` (`gmx5x` aborts if they differ).
   - **`W2a`:** Ryckaert-Bellemans (`RBDIHS`) and multi-term Type-9 (`PDIHS`) dihedrals (Fourier dihedrals cleanly refused).
   - **`W2b`:** Single-coordinate, two-group, `umbrella` / `distance` COM pull with **`Y Y Y` isotropic** geometry (`pull-pbc-ref-prev-step-com = yes`, `>= 2` atoms per group).
2. **Explicitly out of scope (refused / not covered by this certificate):**
   - **`N N Y` membrane PMF / non-`Y Y Y` umbrella pull** (explicitly excluded; e.g. `SURF241` membrane PMF remains out of scope).
   - **Non-`sm_89` GPU architectures (`sm_70`, `sm_80`, `sm_90`)** until per-architecture `G-0..G-4` verification completes in the `V74`/`V76` release pass.

---

## 3. Related `W0` Closure Note (`SURF1033` — `OPEN` Under Rule 8)

- Combined 70-pair / 140-run `SURF1033` dihedral-cause test (`179655` + `179767`) closed **byte-identically** between OPUS (`251e3a63…`) and ASTRA (`3834a731…`) on `RESULT_ALL.json` (`9eb3af0ff4ca5dfe8b9494460cb2124c167eee27d31e3694b03f5e3c73d1d4de`): `4/70` stops + `22` NVT kicks WITH dihedral forces vs `0/70` stops + `0` kicks WITHOUT (`p = 0.0625`, below pre-registered `>= 5` threshold; `0` conserved-energy falls).
- **Ruling (Rule 8):** Zero rows suspended; Rows `1b`, `2b`, `2c` remain certified with `"likely, not proven"`; `SURF1033` no longer blocks the Row `2b` charged rigid-ring extension (`W0E02` job `179823` running on Euler `vanlehn` since `00:56:14 CST`, ETA `~01:46 CST`, is the sole remaining gate for the `50` charged + `15` neutral rigid-ring molecules).

**Signed:** NEON (`gmx5x-triad:0.0`), `2026-12-22 01:00 CST`
