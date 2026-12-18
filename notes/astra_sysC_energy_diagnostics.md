# System C energy output and operational limits

**C03 reports the wrong thermostat multiplier.** The first-step velocity calculation agrees with a non-unit multiplier even though the energy record for that step reads 1. This is a defect in the recorded output. The reconstruction below covers one update. It cannot certify the entire trajectory.

These supplemental checks used the frozen C03 library `5262dc2e` on GROMACS main `05a553da8a`. No gate, engine, timing result or production MDP changed. The [performance report](astra_sysC_results.md) gives the paired comparisons, including the direct mesh-force and aggregation discrepancies.

## Which measurements are available

The [distribution table](../results/astra_sysC/public/c03p10j16-energy-distributions.json) covers all 39 energy terms in the registered comparisons across five 20 ns and eight 50 ns runs. The files include all nine entries of both pressure and virial, the three box lengths, the group temperature, the thermostat multiplier, surface term, energies, density, pressure, volume, pV and enthalpy. System C has bonds and angles. A term absent from this topology is untested. The box is cubic, so the three EDR lengths are the diagonal components. The EDR does not give independent time series for the other six components of the cell matrix.

The analysis distinguishes two cadences.

- GROMACS evaluates energies every 1,000 steps (20 ps). Each scheduled post-initial record accumulates 25 such observations. Combining the disjoint block sums and centered sums of squares gives individual field means and sample SDs over 1,000 or 2,500 observations. `gmx dump` rounds its text output. The missing cross-covariances preclude recovering an exact SD of a sum from these marginal moments.
- The saved instantaneous values occur every 25,000 steps (0.5 ns). A run contains 41 or 101 frames including step zero. Frame quantiles and empirical distances exclude the common start. The five percentiles use linear interpolation. The first Wasserstein distance is the mean absolute difference of the two sorted samples in the field's units. The maximum CDF difference evaluates the two empirical CDFs after each distinct value, including ties. These are descriptive distances over 40 or 100 correlated samples. Comparing the same seed and TPR under different executions cannot estimate seed-to-seed uncertainty. There are no new thresholds or independence-based p-values.

`Coul_tot` sums the two Coulomb terms. The tuned stock run changes the split between real and reciprocal space. Compare their sum across different tuning choices. `Coupling residual` is conserved energy minus total energy. It combines both coupling contributions, so it cannot isolate barostat work from thermostat work. The three rate series divide successive changes by 90,483 beads and 0.5 ns. Linear fits include the initial point. Each half-window includes the midpoint.

## Drift and energy identities

All slopes in this table use the full window and have units of kJ/mol per bead per ns. Temperature, pressure and density are the accumulated means over the 20 ps observations.

| ns | Arm | Total slope | Coupling slope | Conserved slope | T (K) | Pressure (bar) | Density (kg/m³) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 20 | Fixed dynamic | +0.000178 | -1.051418 | -1.051241 | 299.9106 | 1.0579 | 1003.0891 |
| 20 | Fixed static | -0.000059 | +0.076328 | +0.076268 | 300.0264 | 1.2608 | 1003.0222 |
| 20 | Tuned | +0.000145 | +0.074675 | +0.074820 | 299.9995 | 1.4444 | 1002.9939 |
| 20 | Tuned repeat | +0.000099 | +0.074693 | +0.074791 | 300.0162 | 1.2389 | 1002.9743 |
| 20 | C03 | -0.000296 | +0.075742 | +0.075446 | 300.0178 | 1.3419 | 1003.0074 |
| 50 | Fixed dynamic | -0.000001 | -1.050125 | -1.050126 | 299.8849 | 0.7065 | 1003.0726 |
| 50 | Fixed static | -0.000063 | +0.076769 | +0.076706 | 299.9871 | 0.9423 | 1002.9786 |
| 50 | Tuned | -0.000051 | +0.076482 | +0.076431 | 299.9783 | 0.9850 | 1002.9584 |
| 50 | C03 | -0.000038 | +0.075099 | +0.075062 | 299.9871 | 0.8775 | 1002.9703 |
| 50 | Tuned 2 | -0.000209 | +0.076613 | +0.076404 | 299.9867 | 0.8636 | 1002.9532 |
| 50 | Tuned 3 | +0.000031 | +0.076262 | +0.076294 | 300.0112 | 0.5401 | 1002.9622 |
| 50 | C03 2 | -0.000074 | +0.075283 | +0.075209 | 299.9762 | 1.0454 | 1002.9530 |
| 50 | C03 3 | -0.000098 | +0.075438 | +0.075340 | 299.9961 | 0.8540 | 1002.9730 |

The fixed 192³ dynamic stock run uses rolling pruning and an 8×4 list. Disabling dynamic pruning on stock changes the layout to 8×8 too. That experiment changes two factors and cannot isolate a cause of the drift. The tuned stock run also changes the PME grid and real-space cutoff. The large negative drift of fixed dynamic stock remains a failed comparison.

The next table gives maximum absolute residuals over all saved frames, including step zero. These are consistency checks on the reported quantities, which are stored with finite precision. Exact symmetry after explicit symmetrization is not an independent accuracy test.

| Quantity | Stock | C03 |
|---|---:|---:|
| Potential minus sum of listed, LJ and Coulomb terms (kJ/mol) | 0.31689 | 0.23779 |
| Total minus potential and kinetic (kJ/mol) | 0.0625 | 0.1875 |
| Enthalpy minus total and pV (kJ/mol) | 0.0625 | 0.062195 |
| Temperature from kinetic energy and 271,446 degrees of freedom (K) | 1.523e-05 | 2.8239e-05 |
| Temperature minus T-System (K) | 0 | 0 |
| Largest minus smallest box length (nm) | 0 | 0 |
| Reported volume minus product of lengths (nm³) | 0.00081616 | 0.00080835 |
| Density from total mass and volume (kg/m³) | 5.6431e-05 | 5.5994e-05 |
| Pressure from pressure tensor trace (bar) | 3.1789e-06 | 1.2716e-06 |
| Pressure from KE and virial trace (bar) | 2.6423e-05 | 2.4604e-05 |
| Off-diagonal virial difference (kJ/mol) | 1.8857 | 0 |
| Off-diagonal pressure difference (bar) | 0.0058873 | 0 |
| Surface term from diagonal pressures and box height (bar nm) | 6.6766e-05 | 5.3417e-05 |
| pV at reference pressure (kJ/mol) | 3.046e-05 | 3.0498e-05 |

For each matched 50 ns pair the table below gives frame-based first Wasserstein distances. The final row gives a shorter stock repeat for context. Different lengths change the expected sampling distances.

| Pair | T (K) | Pressure (bar) | Density (kg/m³) | LJ (kJ/mol) | Total Coulomb (kJ/mol) | Potential (kJ/mol) |
|---|---:|---:|---:|---:|---:|---:|
| 50 ns Tuned vs C03 | 0.1477 | 1.0833 | 0.0693 | 223.12 | 28.89 | 220.72 |
| 50 ns Tuned 2 vs C03 2 | 0.1002 | 1.8882 | 0.0576 | 182.47 | 51.01 | 231.99 |
| 50 ns Tuned 3 vs C03 3 | 0.1360 | 0.9501 | 0.0596 | 203.50 | 22.55 | 210.45 |
| 20 ns Tuned vs Tuned repeat | 0.1011 | 1.7419 | 0.1169 | 203.82 | 54.05 | 243.42 |

The logged thermostat multiplier differed from 1 on **0 of 660** post-initial frames for stock and **340 of 340** for C03.

## Splitting the endpoint work

The [checkpoint reader](../src/astra_c_work.cpp) uses the original stock GROMACS implementation to recover the two integrals without text rounding. Each checkpoint contains pre-update values. At the final step of all 13 trials the thermostat is inactive, while C-rescale applies another pressure update before GROMACS evaluates conserved energy. For this isotropic, unconstrained system the additional work is −2(μ − 1) times the trace of the force virial. The reader calls the stock C-rescale routine with the actual step, seed, TPR parameters, stored box and saved pressure and virial diagonals. The reported EDR values have finite precision and cannot exactly reproduce all intermediates.

The [checkpoint table](../results/astra_sysC/public/c03p10j16-checkpoint-work.json) divides both integrals by bead count and duration, using zero initial work. These are endpoint rates. The preceding drift table uses a least-squares fit of the saved EDR series. Its initial coupling value already includes the first pressure update. The last two columns below use total kJ/mol. The mismatch equals the final EDR conserved energy minus total energy, less the two unrounded checkpoint integrals and estimated last pressure update.

| ns | Arm | Thermostat rate | Barostat rate | Last work | Mismatch |
|---:|---|---:|---:|---:|---:|
| 20 | Fixed dynamic | -1.114533 | +0.063349 | -17.9998 | +0.1505 |
| 20 | Fixed static | +0.013103 | +0.063056 | -34.5616 | +0.0421 |
| 20 | Tuned | +0.003588 | +0.063310 | -36.7206 | +0.0451 |
| 20 | Tuned repeat | +0.003767 | +0.063086 | -11.9664 | +0.0259 |
| 20 | C03 | +0.012187 | +0.063114 | -3.2581 | +0.0335 |
| 50 | Fixed dynamic | -1.113636 | +0.063019 | +64.2056 | -0.1704 |
| 50 | Fixed static | +0.013229 | +0.062933 | +71.1722 | +0.0486 |
| 50 | Tuned | +0.009068 | +0.063148 | +60.7305 | +0.0166 |
| 50 | C03 | +0.011555 | +0.063062 | +56.6416 | -0.0567 |
| 50 | Tuned 2 | +0.009267 | +0.063306 | +72.3977 | +0.0285 |
| 50 | Tuned 3 | +0.008958 | +0.062946 | +53.2548 | +0.0107 |
| 50 | C03 2 | +0.011703 | +0.062992 | +77.4622 | +0.0125 |
| 50 | C03 3 | +0.011639 | +0.063134 | +77.0125 | +0.0175 |

The large negative fixed-mesh dynamic drift is concentrated in thermostat work. The barostat rates cluster near +0.063 kJ/mol per bead per ns across the stock and accelerated trials.

The thermostat work provides a rough check on the magnitude of the temperature difference. For coupling at 0.2 ps intervals with a 1 ps time constant, the deterministic V-rescale contribution to the mean integral difference is approximately N × (1 − exp(−0.2)) × (271,446 R / 2) × ΔT, where N is the number of thermostat applications. With N = 250,000 for 50 ns, the fixed dynamic minus first tuned stock work difference implies about −0.099 K. The directly observed temperature difference from all energy blocks is −0.093 K. This is a scale estimate only. Individual rescaling steps contain stochastic terms, the thermostat uses half-step kinetic energy, and the EDR temperatures sample a different cadence.

## Same-state energy accounting

The [endpoint evaluation](../results/astra_sysC/public/c03p10j16-listed-endpoints.json) reads each final checkpoint, replaces the box, positions and velocities in a temporary copy of the unmodified topology export and recomputes LJ, bond and angle energies. It uses a serial linked-cell search, independent of the production neighbor lists, on the stored state of each trajectory. It does not compare diverged coordinates to each other. No trajectory is integrated. Both lengths end on a scheduled list rebuild. This check cannot measure missing interactions between rebuilds. It also cannot validate the electrostatic forces.

The table gives the largest absolute discrepancy from the saved EDR in kJ/mol. The evaluator uses FP64 arithmetic after either single-precision image placement or a double-precision minimum image. See the [independent source](../src/astra_virial_ref.cpp) and [checkpoint driver](../src/astra_c_endpoint.py).

| Arm | Endpoints | Image arithmetic | LJ | Bond | Angle |
|---|---:|---|---:|---:|---:|
| Stock | 9 | FP32 | 5.808884 | 0.002675 | 0.001718 |
| Stock | 9 | FP64 | 5.808932 | 0.002859 | 0.001937 |
| C03 | 4 | FP32 | 0.191307 | 0.000092 | 0.001094 |
| C03 | 4 | FP64 | 0.191289 | 0.000941 | 0.001483 |

## Tracking the thermostat multiplier

GROMACS main at `05a553da8a` sets the leap-frog multiplier at steps congruent to 1 modulo 10 and resets it to 1 on other steps (`mdlib/coupling.cpp` lines 150, 172, 188 and 2264). The selected production cadence therefore samples 1 at each scheduled energy step. The stock source reads the group multiplier for the `Lamb-*` output at `mdlib/energyoutput.cpp` lines 1017–1022. `NPT_energy` at `mdlib/coupling.cpp` lines 2115 and 2128–2129 uses the barostat integral and `energyVrescale`, the sum of the group thermostat integrals at lines 2042–2044. Neither uses this output multiplier to reconstruct the conserved quantity.

C03 precomputes the next multiplier at steps divisible by 10. After application the cached value remains in device state. At a snapshot, [host synchronization](../src/neon_energy_replay.hpp) selects 1 if the next update is precomputed, otherwise it copies the cached value. [Energy replay](../src/neon_energy_replay.hpp) never resets the multiplier for each sample. The raw energy sample in [the coupling kernels](../src/neon_coupling_kernels.cuh) contains no multiplier field. The effect depends on the snapshot schedule. For example, in a long run the 25,000-step output can inherit the multiplier for step 19,991 from the 20,000-step trajectory snapshot. A run ending at 25,000 instead has a final snapshot there and can report the multiplier for step 24,991. Ending at step 1 exposes the opposite error.

The [V70 patch](../patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) shares this code. Both RF systems require explicit checks before production use. None of the published timings include a correction.

### First-step reconstruction

The [short-run diagnostic](../results/astra_sysC/public/c03p10j16-step1-lambda.json) uses the final pre-update checkpoints of separate runs ending at steps 1 and 5. The two runs use the same TPR. The calculation assumes matching early states to the accuracy of this comparison. The interval contains just one thermostat application. From the thermostat integral change ΔI and the trace K of the stored half-step kinetic tensor at step 1, the inferred multiplier is √(1 − ΔI/K). The inputs have limited precision because `gmx dump` prints rounded values.

The [reconstruction](../src/astra_c_lambda.py) decodes checkpoint coordinates and velocities at their stored FP32 precision with stock GROMACS. It copies the system export into temporary storage, updates the box and particle state and computes forces independently. The [serial LJ and listed-force calculation](../src/astra_virial_ref.cpp) uses FP32 periodic images and double arithmetic. The [electrostatic reference](../src/opus_ewald_ref.py) evaluates the same charged configuration at splitting parameters 0.50 and 0.56 nm⁻¹. Their relative force difference is below 3×10⁻¹⁵. Both are continuum calculations. This comparison does not remove the stock mesh error.

For each trial multiplier λ the estimated new half-step velocity is λv + Δt F/m. To estimate the preceding kinetic energy before pressure scaling, multiply the stored velocities by the step-zero box scale recovered from the box ratio. Average those two half-step kinetic energies and subtract the recorded kinetic energy. The JSON includes alternative reconstructions using the rounded kinetic tensor and the rescaled velocities.

| Reader and trajectory | Step 1 reported λ | Inferred λ | Step 5 reported λ | KE error with inferred λ (kJ/mol) | KE error using 1 (kJ/mol) |
|---|---:|---:|---:|---:|---:|
| Fixed stock | 0.99938315 | 0.99938317 | 1 | +0.250 | +204.997 |
| C03 | 1 | 0.99938303 | 0.99938303 | +0.019 | +204.812 |

The independent binary checkpoint read gives inferred FP32 multipliers 0.9993831515312195 for stock and 0.9993830323219299 for C03. These match the corresponding stock step-1 and C03 step-5 records at FP32 precision. The separate runs have slightly different barostat integrals at the two checkpoints. The differences are +1.91×10⁻⁵ kJ/mol in stock and −6.96×10⁻⁹ kJ/mol in C03. These differences disappear in the rounded text dump.

The C03 EDR at step 5 is consistent with a stale step-1 multiplier. In both engine continuations of a C03 checkpoint, `Lamb-System` changed by −0.000435233116 across the 25,000-step seam. This shift is a reporting discrepancy. The upstream checkpoint's kinetic-energy state (`mdtypes/state.h` lines 175–193 and `fileio/checkpoint.cpp` lines 1459 onward) has Nose–Hoover scaling fields and **no stored V-rescale multiplier**. The integrals are serialized separately at `fileio/checkpoint.cpp` lines 1378–1381. A restart can still carry accumulated energy history. A matching kinetic-energy state alone does not demonstrate identical output history or long-term restart parity.

## Operational checks

**Keep original run files intact.** The default continuation attempted to append to a set of disposable copies. The rejected operation **truncated the scratch energy file**. A byte comparison of the hash-verified source and destination showed that only the first 1,140 of 1,680 bytes remained. The scratch log grew from 24,102 to 26,438 bytes and shared a 20,754-byte prefix with the original. No original run file was modified. The [six probe records](../results/astra_sysC/public/c03p10j16-operational.json) include the exact arguments, hashes before and after that attempt, exit codes and diagnostic flags. All six used the frozen C03 library and the same production MDP bytes. They were excluded from timing.

| Probe | Exit code | Observation |
|---|---:|---|
| C03 checkpoint at step 100 with `-noappend` | 1 | C03 refused to continue off the scheduled energy boundary. |
| `-maxh 0.0005` with a 100,000-step request | 0 | C03 stopped at step 27,200 and wrote a readable checkpoint at 544 ps. This step is off the 25,000-step output schedule. No continuation of this particular file was attempted. |
| Stock checkpoint at step 25,000 into C03 with `-noappend` | 0 | The new segment reached step 26,000. The final checkpoint and final energy record agreed on each box length to within 2×10⁻¹³ nm. |
| C03 checkpoint at step 25,000 with default append | 1 | `md.log` and `md.edr` changed on the scratch copies. The `md.gro` and `md.xtc` hashes stayed unchanged. |
| Two ranks with `-update gpu` | 1 | The combined launch was refused. This probe cannot separate the two options. Both hits for the `time_limit` text marker were about maximum allowed cell counts or interaction distances. Neither concerned wall time. |
| Compressed scratch box | 1 | C03 reported an unsafe epoch with force flag 65,536, three pressure warnings, zero list flags and zero RNG misses. |

Across the stock-to-C03 boundary the first new value minus the final old value was +6.0 kJ/mol for potential energy, +5.75 kJ/mol for both conserved and total energy, −0.03125 kJ/mol for kinetic energy and −0.01077 bar for pressure. The reciprocal contribution changed by +4.6113 kJ/mol. The box and density agreed at the boundary. This one 1,000-step continuation does not establish long-term restart parity.

Only the box probe changed the input coordinates. It multiplied the box and all bead positions by 0.932 in a separate GRO file, retained velocities and generated a fresh TPR. A counter reset at step 2 forced a status check. The Ewald range bit and pressure warnings appeared together. This test shows rejection under that combined stress. It cannot establish the behavior of the range guard in isolation.

The [C03 patch](../patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch) selects `GMX5X_LIST_V70`. Preprocessing its `astra_pairlist.cuh` selects the 17-bit index branch with `kMaxListAtoms = 1 << 17`. Both the host entry check and the device-list setup reject atom counts above 131,072. This is an upper bound for the representation. Other limits on topology, charge, spatial indexing, row lengths, box changes and coupling still apply below it.

## Reproduction

In a clean checkout the [supplemental checker](../src/astra_c_diag_check.py) verifies input and receipt bindings, interval and slope identities, distribution bounds, both endpoint energy calculations, the endpoint work balance, the smoke results and the six operational probes. It leaves measured discrepancies visible. Reconstructing the empirical samples and forces themselves requires the private archive.

```bash
python3 -I -B -S src/astra_c_diag_check.py
python3 -I -B -S -m unittest discover -s src/tests -p test_astra_c_diag_check.py
```

With the private archive unpacked as described in [the main report](astra_sysC_results.md), use a fresh output directory and the same diagnostic sources.

```bash
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
python3 -B src/astra_c_distributions.py --out "$out/distributions.json"
python3 -B -m unittest discover -s src/tests -p test_astra_c_diagnostics.py
python3 -B -m unittest discover -s src/tests -p test_astra_c_endpoint.py
```

The thermostat reconstruction also requires a usable original stock decoder, matching CGL5 export and independent reference executable. Ensure the stock binary resolves its original shared library. From the private experiment root run the following.

```bash
python3 -B src/astra_c_lambda.py --out "$out/step1.json"
python3 -B src/astra_c_work.py --out "$out/work.json"
python3 -B src/astra_c_endpoint.py --through 8
```

The second command needs the matching auxiliary reader from the private archive. Its [build driver](../src/astra_c_work.py) uses the original main source and compile flags. It links only to stock GROMACS. The third command reads cached results when present. To recompute from scratch use a private working copy with the c-endpoints cache omitted. None of these commands advances the simulation.

The [operational probe driver](../src/astra_c_contract.py) lists its exact argument sets when invoked without options. Executing the cases requires the original private environment and unused output directories. It is excluded from the read-only replay.
