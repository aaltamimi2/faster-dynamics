# System C performance and physics protocol (experimental)

The 11-file snapshot is pinned by the SHA-256 manifest in `benchmarks/sp2_surf762_pme`. Its production MDP SHA-256 is `8f6bc5ac68f90911ac55089fe51c11ae67228e8b89e83ab65e2b745862fce1eb`. Each stock build prepared its own TPR. The GROMACS fork reads the very same TPR as its stock partner. All three TPRs exported identical CGL5 topology and state fixtures. The input hashes, `grompp` receipts and fixture hashes are in `results/astra_sysC`. The timings use a single simulation and one PP rank on one isolated RTX 4070 Ti SUPER.

## Stock and timing

The 81 short runs selected one explicit configuration for each build. The screening interval after counter reset was only 6,000 steps. The screening results are ineligible for a speedup claim. The 32-thread v2025.6 CUDA Graph case ran particularly slowly. The container exposed 32 logical CPUs and a quota of 30.72 cores. GROMACS reported disabling pinning even when requested. PME tuning chose 160³ for that case, compared with 128³ on the faster 16-thread case. The timing difference cannot be attributed to a single factor.

The locked plan uses three fresh default runs and three fresh explicitly configured runs in alternation on each release. Each run integrates through step 110,000 and resets counters at step 20,000 after load balancing. This preserves the CPU and GPU paths selected by each release. Report the largest of all six medians and the rate of the matched longer stock arm. The screening and confirmation scripts are `src/astra_c_sweep.py` and `src/astra_c_confirm.py`. Retain all requested options, the actual grid recorded in the log, the process time, output cadence and sampled clocks. The cycle and Nsight runs are separate from the measured runs.

## Physics

The opt-in CUDA fork replaces mesh interpolation and the FFT with a sparse Ewald decomposition. It uses the stock topology, charges, periodic cells, permittivity and original potential shift. A different Ewald decomposition can produce a numerically different approximation of the electrostatics. Keeping the MDP and TPR identical does not imply the same 192³ mesh approximation. The fixed stock control and an independently evaluated continuum reference both matter.

The oracle combines the TPR-based list-independent double-precision LJ, angle and bond calculation with a converged Ewald sum. The chosen image convention applies float32 PBC placement before double-precision evaluation. The real-space reference inputs and records are in `reference/`. A manifest binds the charge indices and values, the independent Ewald result, all charged forces, the three LJ pairs within 5e-7 nm² of the cutoff and the two stock-mesh controls. The mesh controls use 192³ and 144³. The 144³ control is an analytical comparison to an alternative mesh. It does not imply that any specific stock run selected 144³. The mesh diagnostics retain the raw error and the charged subset. The neutral comparison uses every neutral bead. Only the scalar sum of SR and reciprocal Coulomb is compared across different tuned splits. Fixed-split controls compare the individual components as well.

The CPU-based Ewald and pressure error calculations are outside the timed runs. GROMACS returned 1.849 nm outer and 1.280 nm inner for a 10-step synchronous refresh. The estimated combined pressure error is 0.499902 bar against 0.5 bar allowed. The upper energy estimate is 0.0025039 against 0.005 allowed. These are estimates from the buffered-list model. The actual drift, force and ensemble tests remain separate.

## Restart diagnostic

A restart must explicitly request `-noappend` and provide a complete pre-update checkpoint on an energy boundary, including the kinetic state. Restart initialization uses the actual absolute step for thermostat and barostat random-number sequences and for EDR timestamps. The engine reconstructs the charge table, compact reciprocal plan and neighbor lists before its first update. A fresh run retains the zero-start requirement. The comparison reads the same checkpoint in stock and the candidate with only 1,000 further steps. The test checks the source hashes before and after, first and final EDR steps and times, box continuity, energies, checkpoint content, and completion of the native launch schedule. This is a short non-appending restart test. It cannot establish arbitrary-step, append or bitwise continuation behavior.

## Reproduction entry points

On the approved CUDA host, `src/astra_c_reference.sh` exports the CGL5 fixtures and serial reference, and `src/astra_c_budget.sh` performs the stock pressure and energy estimates. The pinned OPUS and NEON electrostatic reference records must also be available. Use `python3 -B src/astra_c_reference_check.py` for the three fixed-mesh controls and `python3 -B src/astra_c_timing.py main` for the default and explicit stock timing audit. Replace the version for the other two builds. These analyses read small records and do not integrate the system.

The Nsight analysis in `src/astra_c_profile.py` uses the final 1,000 closed intervals between successive primary force-kernel launches. It verifies one launch per MD step before using that partition. It reports summed kernel time, the union of GPU kernel intervals, time with no kernel activity and transfer volume. Adjacent iterations can overlap across this partition. These measurements explain performance and are ineligible for a throughput ratio.

## Frozen stock denominator

All six groups had three qualifying repeats. The highest median was 4,148.021 ns/day with default task selection on upstream `05a553da8ab70cec2657bb669adbc3927ba42d64`. Its fivefold threshold is 20,740.105 ns/day, equivalent to 83.317 µs per 20 fs step. The `v2026.4` and `v2025.6` winners also used defaults. See `results/astra_sysC/public/stock.json` for the clock and timing records. The longer interleaved trials use fresh stock arms and separately report the ratio against that fastest original median.

## Development checks at 20 ns

These are untimed runs on the same input. The production seed is 810456 in all three TPRs. Distinct trajectories at that seed can show sensitivity to parallel reduction order. They do not establish independent sampling across seeds.

| Path | Temperature (K) | Conserved drift (kJ mol⁻¹ ns⁻¹ bead⁻¹) | Coulomb sum (kJ mol⁻¹) |
|---|---:|---:|---:|
| Stock fixed 192³, dynamic pruning | 299.91063 | −1.051241 | −11,231.816 |
| Stock fixed 192³, static list | 300.02642 | +0.076268 | −11,153.647 |
| Stock default, tuned to 128³ | 299.99948 | +0.074820 | −11,215.162 |
| C01, initial reciprocal reduction | 300.00791 | +0.075263 | −11,162.600 |
| C02, compensated reciprocal reduction | 299.98030 | +0.075076 | −11,199.503 |

Both candidates passed thermodynamics against the static and default controls. Both failed on conserved drift against dynamic fixed-grid stock. Stock fixed dynamic versus fixed static failed on drift, total Coulomb energy and reciprocal Coulomb energy. The static experiment keeps the fixed mesh and switches off dynamic pruning. It also changes the list layout from dual 8×4 to static 8×8. This implicates the stock list path without isolating a single mechanism.

All 19 structural checks passed across these candidate and stock pairs. Little change in cluster counts limits the sensitivity of a 20 ns test to slower aggregation processes. The first isolated reciprocal implementation missed its stricter unit-test force threshold. C02 changes only this header to the compensated version, which passed all four isolated split counts. Both C01 and C02 passed the integrated dual-reference checks. The raw differences from PME remain in the reports.

For C01 and C02, the independent FP64 Ewald sum at the final full-precision checkpoint agreed with each reported Coulomb sum to within 0.00055 kJ/mol. The test checks energy accounting at the sampled states. It does not establish force accuracy throughout the trajectory. Both readers continued from the 25,000-step checkpoint to step 26,000. The initial C01 native restart verifier used the original TPR density for the buffer check and rejected the result. The corrected check calls the stock estimator at the checkpoint density. Both attempts are retained.

## Frozen C03 solver and 20 ns trial

The [build guide](astra_c03_build.md) identifies the standalone experimental patch, three original TPRs, benchmark device and launch options. C03 uses the C02 compensated reciprocal sum. It stages the 1,156 ion positions once per step, then lets the bonded and electrostatic branch run alongside the short-range LJ branch. The [roundoff study](../results/astra_sysC/public/c03-roundoff.json) records the differences between independently executed kernels. The retained force-summation order is sensitive to GPU scheduling.

The short split-count screen used three orders, `4,8,16`, `8,16,4` and `16,4,8`. Each pilot measured 80,001 evaluations after the reset. The median rates for 4, 8 and 16 partitions were 24,439.434, 25,781.760 and 25,896.142 ns/day. These short pilots select the implementation only. The frozen choice uses 16 real-space partitions and four reciprocal partitions. The original 1.1 nm LJ cutoff is retained. A 9.89911337 nm Coulomb real-space sum and 1,300 valid reciprocal half-space modes implement the new Ewald decomposition.

The [step-zero results](../results/astra_sysC/public/c03p10j16-gates.json) separate two questions.

* **How close is the initial force to the stock mesh calculation?** The full force relative L2 error was 0.00004828. The per-bead RMS was 0.009790 kJ/(mol nm), above the original 0.0005 limit. There were 2,207 components above the original componentwise tolerance. Direct mesh-force parity failed.
* **How close is the electrostatic contribution to the converged FP64 result?** The charged-bead relative L2 error was 0.000003883 for C03 and 0.001527 for stock. The candidate peak component error was 0.001103 kJ/(mol nm), under the registered 0.01 bound. This field was initially recorded without an automated peak rejection. An independent review checked the values on all eight measured configurations, then added a failing test for a single 0.011 error. The measured values and bounds remain unchanged.

All short checks passed under the dual-reference protocol. Against the independent continuum sum, total Coulomb energy differed by +0.000824 kJ/mol at step zero and [by +0.000645 kJ/mol at 20 ns](../results/astra_sysC/public/c03p10j16-1000000-charged.json). These two samples test energy accounting on those states.

C03 averaged 300.01778 K and −11,186.870 kJ/mol total Coulomb energy at 20 ns. [The scored comparisons](../results/astra_sysC/public/c03p10j16-1000000-twin.json) passed thermodynamics against both tuned runs and the static list. They failed on reciprocal energy and conserved drift against the dynamic fixed mesh. C03 drift was +0.075446 kJ/(mol ns bead).

The 20 ns C03 trajectory failed four of 19 structural criteria against each stock control. The number of micelles fell from 14 to 13 at the 2.2 ns observation. The 13- and 22-molecule micelles remained connected through the last frame. Tracking the same two clusters in the initial fixed and tuned stock controls found contacts at 17.2 and 6.0 ns, respectively, each lasting a single saved frame. The resulting correlated failures affect both aggregation-number measures, the largest aggregate fraction and the 0.70 nm tail-contact measure. Local RDF and ion metrics passed. This observation motivated the separate prospective 50 ns repeats. It cannot determine whether the solver changes the fusion rate.
