# V72D-slim System A measurement

The median speedup exceeded the 10× timing target on one RTX 4080 SUPER. **The temperature and energy-drift comparisons failed against the timed stock control, so these measurements do not establish physical equivalence.**

## Timing under S3-RULE-01

The three paired speedups ranged from 10.83323125× to 11.01484301×. The median, calculated before rounding, was **10.89214603×**.

S denotes unmodified GROMACS v2026.4 with six OpenMP threads. C denotes V72D-slim on GROMACS `05a553da8a`, using eight threads and library `e8e44d95`. The selected mode was `p9 tri-early` with hoisting disabled. Both arms received `-bonded gpu -update cpu`. The candidate performs the update in its GPU-resident engine. Each trial ran 3,200,000 steps at 20 fs with the counters reset at step 5,000. No trial was replaced.

| Leg | Measured s | µs/step | ns/day | C/S in ns/day | Median MHz | Median GPU % |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 375.635 | 117.569512 | 14697.688 | — | 2610.0 | 29.0 |
| C1 | 34.674 | 10.852673 | 159223.453 | 10.83323125× | 2745.0 | 100.0 |
| S2 | 374.262 | 117.139812 | 14751.603 | — | 2610.0 | 29.0 |
| C2 | 34.361 | 10.754521 | 160676.614 | 10.89214603× | 2775.0 | 100.0 |
| S3 | 375.557 | 117.545247 | 14700.722 | — | 2610.0 | 29.0 |
| C3 | 34.096 | 10.671532 | 161926.145 | 11.01484301× | 2775.0 | 100.0 |

- Candidate median 160676.614 ns/day and 10.754521 µs/step, mean 160608.737 ns/day and 10.759575 µs/step.
- Stock median 14700.722 ns/day and 117.545247 µs/step, mean 14716.671 ns/day and 117.418190 µs/step.
- Ratio of medians 10.92984508×. Minimum candidate divided by maximum stock 10.79363734×.
- All six measured intervals ≥30 s with minimum 34.096 s. Verified 641 EDR, 129 XTC and 129 log records per leg, chronological order, dispatch and local SHA-256s. Each candidate reports 3,200,001 early-triangle steps.
- Byte-identical MDP `835a997d97a6fccdd3e648fa72a738857ef895b7f2cbe373f75982f53ad96ca4` and TPR `6b62795f4f4fcc5c989c2b717f80f056d8f3217a834199f5a55e8c87a4adc7ec` across all six.

## Numerical checks and limitations

The paired screen for hoisting missed its predeclared threshold at stride 9. The native outer list is rebuilt every 25 steps. Pruning uses stride 9 and restarts its phase at each rebuild. The two arms used the same TPR and unedited MDP. The Verlet calculation used outer and inner radii of 1.4110000133514404 and 1.2450000047683716 nm. Estimated pressure loss was 0.499937981 bar against 0.5 bar. The synchronous and rolling upper bounds were 0.0015842972 and 0.001623385 against an energy tolerance of 0.00499999989. The timing path used synchronous pruning.

For this candidate, the step-zero relative force error was 1.095 × 10⁻⁶, the relative virial error was 2.124 × 10⁻⁵, and the potential-energy difference was 0.0390625 kJ/mol. The qualification suite passed 168 bitwise comparisons, 70 short tests, three expected refusals and 12 restart tests. Restarts for the selected mode covered 50, 75 and 100 steps. Each timed leg is 64 ns, with the same initial conditions. These runs do not establish independent-seed or long-time equivalence.

| Comparison | Thermal passes | Structural passes |
|---|---:|---:|
| Dynamic stock vs candidate | 54/72 | 30/30 |
| Static control vs dynamic stock | 55/72 | 30/30 |
| Static control vs candidate | 69/72 | 30/30 |

Each thermal comparison checks 20 means and four standard deviations. The ten structural checks use the same trajectories. Checkpoints are also verified. The last two rows reuse one earlier 64 ns stock trajectory with dynamic pruning disabled. Their errors are correlated. This control did not contribute to timing. The list layout can change along with the pruning mode, so the comparison cannot isolate a single cause.

- **Dynamic stock vs candidate**. Run 1 failed T-SC_LIPID, T-W, Temperature, conserved_drift_per_bead_ns · Run 2 failed Angle, Box-Z, Improper Dih., LJ (SR), Potential, T-SC_LIPID, T-W, Temperature, Total Energy, conserved_drift_per_bead_ns · Run 3 failed T-SC_LIPID, T-W, Temperature, conserved_drift_per_bead_ns.
- **Static control vs dynamic stock**. Run 1 failed T-SC_LIPID, T-W, Temperature, conserved_drift_per_bead_ns · Run 2 failed Angle, Improper Dih., LJ (SR), Potential, T-SC_LIPID, T-W, Temperature, Total Energy, conserved_drift_per_bead_ns · Run 3 failed T-SC_LIPID, T-W, Temperature, conserved_drift_per_bead_ns.
- **Static control vs candidate**. Run 1 failed Box-Z · Run 2 failed Box-Z · Run 3 failed APL std.

The additional energy failures in pair two also appear when comparing the second dynamic stock run to the static stock control. With the static control as reference the candidate missed the box-height limit by 0.000125 and 0.009934 nm in runs one and two, respectively. Its area-per-lipid standard deviation differed by 18.08% in run three, above the 15% bound. No thresholds were changed.

| Trajectory | Mean temperature (K) | Conserved energy drift (kJ mol⁻¹ bead⁻¹ ns⁻¹) |
|---|---:|---:|
| Dynamic stock, range of three | 302.85182–302.86407 | −1.71253 to −1.69814 |
| V72D-slim, range of three | 303.13487–303.14129 | +1.18201 to +1.18706 |
| Shared static stock | 303.14187 | +1.16658 |

The drift test uses the mean energy increment across 640 blocks per run.

## Compiler diagnostics

The separate sm_89 test translation unit passed all 48 instruction checks and failed the zero-stack-and-spill resource check. The affected slim-F key 010 is a virial-only update without temperature scaling. It is scheduled for 288,000 of 3,200,001 updates according to a CPU replay of the frozen scheduler. Of 86 entries, three used an eight-byte stack frame. These were slim-F and the two earlier V72D variants with early triangle processing at the same key. All recorded zero spill loads and stores. The checker returned 1 and its failure is retained. Compiler allocation in this separate test cannot establish production memory traffic.

## Reproduce the timing and diagnostic decisions

From the repository root, run the following with Python 3.10 or newer.

```bash
python3 -B -I -S src/astra_v72d_slim_receipt.py results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json
```

The checker recalculates paired ratios, verifies the stored diagnostic decisions and binds them to the compact source records. Rebuilding the summaries from raw EDR, XTC and checkpoint data requires the original files.

- MDP SHA-256 `835a997d97a6fccdd3e648fa72a738857ef895b7f2cbe373f75982f53ad96ca4`
- TPR SHA-256 `6b62795f4f4fcc5c989c2b717f80f056d8f3217a834199f5a55e8c87a4adc7ec`
- Patch SHA-256 `5d4edd425261cd37d367f1cec3a80fac3a05b7c36e1a91ebc29da9bfc8da2836`
- Qualification SHA-256 `01c31f980c007fc8adc4c4bb5706e597b71ecc21a0ec89d61af0c5805db3f7bd`
- Verlet certificate SHA-256 `e5ab6628302661ab48a3835db0bf9a3c7ca33fb68472789decfc0d608f114c7c`
- Compact receipt SHA-256 `896ecd900877d91aa1d16af3d0789facbc099066d2110fad18671e65e90c41a4`
