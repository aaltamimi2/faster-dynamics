# System C experimental throughput and validation

**C03 ran 6.350× faster than the paired main control.** All 18 paired trials met the timing protocol. The unchanged inputs and initial continuum checks do not establish physical equivalence to stock PME. Retain the direct force mismatch and the aggregation and energy failures described below.

**What changed**  
The [C03 build](astra_c03_build.md) uses a GPU-resident integration loop and a sparse Ewald solver for the 1,156 charged sites among 90,483 beads. The two arms in each pair read the same TPR. The [MDP](../benchmarks/sp2_surf762_pme/prod.mdp) has SHA-256 `8f6bc5ac68f90911ac55089fe51c11ae67228e8b89e83ab65e2b745862fce1eb`. The change from a PME mesh to direct and reciprocal sums means the reported speedup covers **different numerical implementations of electrostatics**. It cannot be used to project the speed of a 192³ FFT.

## Timing protocol

One unshared NVIDIA GeForce RTX 4070 Ti SUPER ran all trials. The [stock screen and confirmations](../results/astra_sysC/public/stock.json) selected the default settings of each release over the manually tuned alternatives. The largest of the six confirmation medians was **4,148.021 ns/day** on main. This fixed the fivefold target at **20,740.105 ns/day** before measuring the candidate. Each release then supplied its own TPR for the alternating sequence of three stock and three C03 trials. All C03 runs used the same patched main library. The two secondary releases test their respective stock binaries and inputs against that library.

The matched ratio divides the median C03 rate by the median stock rate in that sequence. The fixed ratio divides the same C03 median by 4,148.021. A separate whole-process ratio includes initialization and the first 20,000 steps. The log rates use the performance counter reset after step 20,000. The minimum cross-arm ratio compares the slowest C03 run with the fastest stock run in the sequence. It shows how sensitive the result is to the choice of trial. Three trials per arm give limited information about run-to-run variability.

| Stock release and paired record | Steps per run | Stock ns/day | C03 ns/day | Matched | Fixed | Whole process | Minimum cross-arm |
|---|---:|---:|---:|---:|---:|---:|---:|
| [main](../results/astra_sysC/public/c03p10j16-main-paired.json) | 1,000,000 | 4,150.469 | 26,355.087 | 6.350× | 6.354× | 6.172× | 6.303× |
| [v2026.4](../results/astra_sysC/public/c03p10j16-v2026.4-paired.json) | 600,000 | 4,005.942 | 26,363.565 | 6.581× | 6.356× | 6.437× | 6.403× |
| [v2025.6](../results/astra_sysC/public/c03p10j16-v2025.6-paired.json) | 600,000 | 4,091.670 | 26,338.257 | 6.437× | 6.350× | 6.337× | 6.424× |

| Stock release | Median measured s, stock / C03 | Median process s, stock / C03 | Median µs/step, stock / C03 | EDR / XTC frames per run |
|---|---:|---:|---:|---:|
| main | 408.012 / 64.255 | 418.151 / 67.746 | 416.338 / 65.566 | 41 / 101 |
| v2026.4 | 250.189 / 38.016 | 267.282 / 41.522 | 431.359 / 65.545 | 25 / 61 |
| v2025.6 | 244.947 / 38.053 | 263.321 / 41.553 | 422.321 / 65.608 | 25 / 61 |

The shortest measured window was 37.998 s. All nine stock runs selected a 128³ grid and 1.575 nm Coulomb cutoff after automatic load balancing. C03 used the same sparse decomposition in all nine runs. Each main C03 trial recorded 1,000,001 evaluations, 20,001 list rebuilds, 100,001 inner-list refreshes and 19,900 CUDA graph replays. The [build and run guide](astra_c03_build.md) gives the flags and per-release TPR digests.

## Where the GPU time went

Separate Nsight traces cover the final 1,000 intervals between consecutive short-range force launches. The [stock trace](../results/astra_sysC/public/stock.json) covers steps 14,000 through 14,999, after the last observed tuning measurement at step 10,100. The [C03 trace](../results/astra_sysC/public/c03p10j16-gates.json) covers steps 1,000 through 1,999. All durations below are in microseconds per step.

| Quantity | Stock main | C03 |
|---|---:|---:|
| PME spread and gather | 107.084 | — |
| FFT | 87.804 | — |
| PME solve | 22.169 | — |
| Sparse real-space and charge preparation | — | 16.312 |
| Reciprocal sum | — | 13.795 |
| Stock particle-particle kernels | 165.184 | — |
| C03 LJ kernels | — | 26.384 |
| C03 search and pruning | — | 8.743 |
| Sum of all kernel durations | 443.282 | 80.717 |
| Time counted more than once in that sum | 160.141 | 11.247 |
| Time with at least one GPU kernel active | 283.141 | 69.470 |
| Time without an active kernel | 143.629 | 0.809 |
| Full profiled interval | 426.769 | 70.280 |

The first rows highlight selected kernel groups. The totals include every kernel, including the remaining bonded, update and utility work. On stock, PME accounted for 217.057 µs of summed kernel duration. On C03, the sparse and reciprocal groups accounted for 30.108 µs. C03 also kept the integration state on the GPU. In these windows Nsight counted 2,019,435 device-to-host and 1,232,483 host-to-device bytes per step on stock. It counted 1.112 device-to-host bytes per step and no host-to-device copies on C03. The windows omit much of the infrequent output traffic. Kernel overlap, the changed work split, and tracing overhead preclude assigning the end-to-end speedup to an individual kernel.

## What the checks establish

Direct force parity with fixed mesh PME **failed**. At step zero the per-bead RMS difference was 0.009790 kJ/(mol nm) against the original 0.0005 bound, and 2,207 components exceeded their individual limits. Against the independently converged electrostatic sum, the charged-site relative L2 error was 0.000003883 for C03 and 0.001527 for stock. The two comparisons use different references. The [method and diagnostics](astra_sysC_method.md) retain both.

In a supplemental [initial-state reconstruction](../results/astra_sysC/public/c03p10j16-step0-scalars.json), the exported positions and velocities matched the production coordinates after rounding to the simulation precision. The verifier combined the original half-step velocities with independent FP64 forces to compute the next half-step velocities. It averaged the two kinetic tensors and used the independent virial to recover the pressure tensor. All 26 scalar checks per release passed. The C03 differences were −0.000155 K in temperature and +0.000332 bar in pressure. The largest absolute pressure component error was below 0.000824 bar. This post-run diagnostic leaves the original gate results unchanged.

The 5,000-step contact diagnostic found 1,386 missing directed contacts out of 22,112,291,342, about 0.06268 per million. The [20 ns experiment](../results/astra_sysC/public/c03p10j16-1000000-twin.json) passed the thermodynamic tests against default stock, its repeat and the static-list fixed-mesh control. It failed reciprocal energy and conserved drift against dynamic-list fixed-mesh stock. Two micelles containing 13 and 22 surfactants merged in C03. Four aggregation checks failed against every control. A single merger can affect many frames, and those frames are correlated.

## Fifty-nanosecond repeats

The [complete comparison record](../results/astra_sysC/public/c03p10j16-50ns-through-3.json) covers eight 2.5-million-step runs. All used the same main TPR and seed 810456. The pairs are repeat executions and do not provide independent samples over thermostat seeds. Each run supplied 251 non-water coordinate frames and 101 energy frames. The entire cohort is untimed for throughput purposes.

| Stock reference | Other run | Thermodynamics | Structure |
|---|---|---|---|
| Tuned 1 | C03 1 | Pass | Pass |
| Tuned 2 | C03 2 | Pass | Pass |
| Tuned 3 | C03 3 | Pass | Pass |
| Fixed static | C03 1 | Pass | Pass |
| Fixed dynamic | C03 1 | Failed (conserved drift) | Pass |
| Fixed dynamic | Tuned 1 | Failed (conserved drift) | Pass |
| Fixed dynamic | Fixed static | Failed (conserved drift) | Pass |

The fixed dynamic stock arm failed the conserved-drift test against the other stock settings as well as C03. The [energy and operational appendix](astra_sysC_energy_diagnostics.md) separates the thermostat and barostat contributions, checks the saved states against independent listed and LJ energies and describes all 39 EDR fields. Fixed dynamic stock uses an 8×4 rolling pair list. Turning off dynamic pruning here also changes the layout to 8×8. These controls do not isolate the effect of pruning alone.

### Why the trajectory events matter

In the second matched pair, tuned stock formed a 40-surfactant micelle from aggregates of 18 and 22 at 25.8 ns. It remained through 50 ns. C03 retained 14 aggregates throughout. The average number of clusters differed by 0.494, below the registered limit of one. The weighted aggregation number differed by 1.354, below the limit of 2.377. Serial correlation reduced the effective sample size for the stock count to about three. The averages passed even though the individual trajectories had different merger histories.

The [event report](../results/opus_sysC/s66b_final_20261218/s66b_report.txt) counted one sustained merger in 150 ns of tuned stock and none in 150 ns of C03. All 753 C03 frames in these repeats contained 14 clusters. The third tuned repeat had a new contact at the last frame. Its subsequent duration is unknown. The exact two-sided test gave p = 1.0, with a 95% interval from 0 to 39 for the C03-to-stock rate ratio. One event provides too little information to claim equal rates. The 20 ns C03 merger that prompted the repeat study remains in the original results and was excluded from the primary comparison.

An ambiguity in the static stock control illustrates a separate counting problem. The cluster count fell for four consecutive frames (47.4 through 48.0 ns). In the fourth frame one pair separated as a different pair touched. The original tracker stopped at this exchange, leaving a merger open to the final frame and reporting an apparent 14-frame fusion. The original numerical output is retained. The [counting addendum](neon_sysC_phase0_audit_and_roadmap.md) applies the five-consecutive-frame definition directly and records the identity reconstruction separately. It was documented after this ambiguous control and before the second and third pairs were available. Neither the trajectories nor the original gates changed.

### Output and restart limitations

**Avoid default append.** The frozen build rejected the operation after truncating a disposable energy file from 1,680 to 1,140 bytes. It also writes stale thermostat multipliers. A first-step reconstruction supports correct scaling on that update, and a separate run ending at step 5 logged the step-1 value. The physical-equivalence and operational questions are separate from the throughput measurement. See the [appendix](astra_sysC_energy_diagnostics.md) for the unrounded checkpoint calculation, unsupported launch configurations and restart results.

The [smoke test](../results/astra_sysC/public/c03p10j16-smoke.json) used the 13 required files from checkout `82d63260a60481fed7a395aac05abde9f7d7305e` and the original stock and C03 libraries. Their step-zero checks and 25,000-step output checks passed under the registered dual-reference procedure. Each 500 ps run wrote two energy frames and three coordinate frames. The direct mesh-force diagnostic again failed, with 2,206 components over the individual limits in this rerun. The original count of 2,207 above is from the earlier run. The small variation does not change the interpretation. The smoke input manifest has SHA-256 `a5e863d53529404d1ac8104edfa94acbe614793ce0acb79df982031fa5623ef9`.

## Rechecking the evidence

### From a clean checkout

Use Python 3.10 or newer. The [public checker](../src/astra_c_public_check.py) needs only the standard library. It verifies digests, recalculates rates and ratios from trial durations, checks the pressure calculation and tests for missing or contradictory results. A successful consistency check can print failed physical comparisons.

```bash
python3 -I -B -S src/astra_c_public_check.py --through cohort
python3 -I -B -S src/astra_c_diag_check.py
python3 -I -B -S -m unittest discover -s src/tests -p 'test_astra_c_public.py'
```

### From the original private archive

The public reports cannot substitute for raw forces or trajectories. The [archive replay](../src/astra_c_replay.py) reads an unpacked copy of the original experiment. It does not launch MD. The source and small records are in the `01` volumes, paired timings in `02`, ensembles in `03`, controls in `04` and development trials in `05`. Restore the full set because some receipts refer to other runs.

Use a trusted copy, verify the checksum list against the independent readback record and extract on a separate scratch host with ample space. Set `ARCHIVE` to the directory holding the verified volumes and `SCRATCH` to an existing writable work directory. These commands keep the archive read-only.

```bash
set -euo pipefail
volumes=$(realpath "${ARCHIVE:?Set ARCHIVE}")
work=$(mktemp -d "${SCRATCH:?Set SCRATCH}/sysC-check.XXXXXXXX")
(
  cd "$volumes"
  sha256sum --strict --check SHA256SUMS.txt
)
while read -r digest name; do
  [[ "$digest" =~ ^[a-f0-9]{64}$ && "$name" =~ ^0[1-5]_[a-z]+_[0-9]{2}\.tar\.zst$ ]]
  tar -I zstd -xf "$volumes/$name" --no-same-owner --no-same-permissions -C "$work"
done < "$volumes/final_sha256sums.txt"
cd "$work"
OPENBLAS_NUM_THREADS=1 python3 -B src/astra_c_replay.py --through cohort --profiles
```

The replay needs NumPy and SciPy. It verifies raw input, log, energy, coordinate and checkpoint digests, re-reads recorded force arrays, checks the clocks and recomputes the thermodynamic comparisons. The `--profiles` option also rebuilds the four time windows from Nsight SQLite databases. Use `--decoder /absolute/path/to/stock/gmx` to decode the saved trajectories and checkpoints again. This optional path needs a compatible stock GROMACS installation. SHA-256 verification of a trajectory alone does not test its physical observables.
