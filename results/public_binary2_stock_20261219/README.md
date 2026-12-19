# Binary surfactants on one RTX 4080 SUPER

These are single-run throughput comparisons. Each denominator is the stock v2026.4 production rate after the first reset. Each numerator is the log rate for an existing, longer patched pilot. The energy comparisons use only matched saved times. Neither timing nor an early stabilization test establishes equilibrium or force equivalence.

| Pair | Patched version | Pilot 350 ns, ns/day | Stock 10 ns, ns/day | Measured wall, s | Ratio | Stock end | Stabilized |
|---|---|---:|---:|---:|---:|---:|---|
| SP2B_SURF1345__SURF1369_v1 | V71.3 | 53,549.426 | 7,774.478 | 108.910 | 6.887848× | 20 ns | false |
| SP2B_DTAB__SDS_v1 | C04 | 36,113.380 | 3,946.104 | 109.475 | 9.151654× | 20 ns | false |

The stock executable and shared library match the pinned unmodified build of commit `6c69f720aa7378fddfee67f99d51aff21ccfb0a2`. SHA-256 checks matched the MDP and TPR of each archived pilot. Both stock runs used their existing 2025.4 TPR without reprocessing. The pilot MDP states 5,000,000 steps and the archived TPR contains 17,500,000 steps. Only CLI lengths, performance counters, hardware flags and output naming were used for the baselines. Both used one rank and eight OpenMP threads. The logs report that the OS CPU limit disabled the requested thread pinning.

## Selection and extensions

| Pair | Default screen | GPU screen | Selected | Steps counted in first leg |
|---|---:|---:|---|---:|
| SP2B_SURF1345__SURF1369_v1 | 6,685.077 | 7,729.562 | gpu | 490,000 |
| SP2B_DTAB__SDS_v1 | 4,284.690 | 4,217.646 | default | 250,000 |

Screen rates are in ns/day. The GPU screen set nonbonded, bonded and update to GPU. For RF the screens ran 85,000 steps and the 10 ns run used 500,000 steps, all resetting at 10,000. The initial log scanner incorrectly counted the fixed input display “epsilon-rf = inf” for a zero dielectric parameter as a nonfinite observable. The original screens were rechecked and reused. Only that exact parameter line is excluded. All actual energies and numerical warnings are checked.

A preliminary 36,000-step charged screen aborted when the counter reset conflicted with active PME tuning at step 10,000. The archive retains it and the selection excludes it. Both valid charged screens used 100,000 steps with the reset at 50,000. The production reset was at step 250,000. Stock auto-tuning remained enabled throughout. Charged extensions used no counter reset. The tuned stock real-space cutoff and grid can redistribute Coulomb energy between short-range and reciprocal terms. The tables include their sum.

All three charged production segments selected the same 144³ grid and 1.402 nm Coulomb cutoff. The last timing probes were at steps 10,200, 512,550 and 761,250. The first probe sequence finished well before the halfway reset.

RF append resets occurred at absolute steps 510,000 and 760,000. The printed negative extension rates are consistent with subtracting those absolute values from each segment’s 250,000 steps. Both extensions ran to their correct endpoints. The raw rates remain in [segments.tsv](segments.tsv). They do not enter the primary comparison. The derived columns in [rates.tsv](rates.tsv) use counted step durations and printed wall times.

## Checkpoint boundaries

Appending changed only the previously final frame at each restart. [Boundary values](append.tsv) show every change at 10 and 15 ns. In the charged case the short-range and reciprocal Coulomb terms changed by roughly 1,555 kJ/mol in opposite directions. Their sums changed by −0.257 and −0.107 kJ/mol. To reproduce the decisions, the half-window tables use the snapshot saved before each append. The paired comparisons use the complete 20 ns record. A [sensitivity check](sensitivity.json) using that final record truncated to the earlier times reproduced every pass and failure.

## Stabilization

A failed test triggered a 5 ns append from the checkpoint, up to 20 ns. No threshold was waived. H1 starts at 2 ns. H2 ends at the tested duration. Both include the midpoint. Frame values are 0.5 ns apart. SE is sample SD divided by the square root of the frame count. Autocorrelation and the common midpoint make those SEs descriptive. The trend is an ordinary least-squares fit to the last nine saved values covering 4 ns.

| Pair | End, ns | Passed | Failed checks |
|---|---:|---:|---|
| SP2B_SURF1345__SURF1369_v1 | 10 | 14/16 | Angle relative, Bond relative |
| SP2B_SURF1345__SURF1369_v1 | 15 | 14/16 | Angle relative, Bond relative |
| SP2B_SURF1345__SURF1369_v1 | 20 | 14/16 | Angle relative, Bond relative |
| SP2B_DTAB__SDS_v1 | 10 | 13/16 | Bond relative, G96Angle relative, Temperature delta |
| SP2B_DTAB__SDS_v1 | 15 | 15/16 | G96Angle relative |
| SP2B_DTAB__SDS_v1 | 20 | 14/16 | Bond relative, G96Angle relative |

All production legs exited cleanly with zero LINCS warnings, fatal errors or nonfinite observations. The checks require a temperature within 1 K of 300 K in H2 and a shift no greater than 0.5 K. Pressure limits are 15 bar both for the deviation from 1 bar in H2 and the shift. The absolute relative shift limit is 0.25% for each box length, density, bond, angle and kinetic energy. Potential and short-range LJ permit 0.30% and a normalized slope up to 0.15% per ns.

### SP2B_SURF1345__SURF1369_v1

| Stock term | H1 mean ± SE | H2 mean ± SE | Abs. shift, % | Trend per ns | Result |
|---|---:|---:|---:|---:|---|
| Angle (kJ/mol) | 1,602.65502 ± 12.31962 | 1,580.06708 ± 11.04868 | 1.42956 | 2.58070 | fail |
| Bond (kJ/mol) | 2,585.73168 ± 22.14638 | 2,539.08707 ± 20.26233 | 1.83706 | -31.13556 | fail |
| Box-X (nm) | 22.03325 ± 0.00121 | 22.03295 ± 0.00117 | 0.00135 | 0.00163 | pass |
| Box-Y (nm) | 22.03325 ± 0.00121 | 22.03295 ± 0.00117 | 0.00135 | 0.00163 | pass |
| Box-Z (nm) | 22.03325 ± 0.00121 | 22.03295 ± 0.00117 | 0.00135 | 0.00163 | pass |
| Density (kg/m^3) | 991.73806 ± 0.16288 | 991.77829 ± 0.15826 | 0.00406 | -0.21972 | pass |
| Kinetic En. (kJ/mol) | 333,663.30757 ± 232.56484 | 333,541.03783 ± 174.63749 | 0.03666 | 467.27812 | pass |
| LJ (SR) (kJ/mol) | -2,159,754.88158 ± 323.82910 | -2,161,110.94737 ± 340.32644 | 0.06275 | 591.18333 | pass |
| Potential (kJ/mol) | -2,155,566.50000 ± 328.10865 | -2,156,991.78947 ± 338.55135 | 0.06608 | 562.65000 | pass |
| Pressure (bar) | 3.97558 ± 2.66145 | -3.68074 ± 2.21108 | — | 0.09593 | pass |
| Temperature (K) | 299.95232 ± 0.20907 | 299.84242 ± 0.15699 | — | 0.42007 | pass |

Matched means from 2 to 20 ns use the same timestamps in each trajectory. Differences are patched minus stock.

| Term | Stock | Patched | Difference |
|---|---:|---:|---:|
| Angle (kJ/mol) | 1,589.30456 | 1,605.71107 | 16.40651 |
| Bond (kJ/mol) | 2,560.52334 | 2,547.88717 | -12.63616 |
| Box-X (nm) | 22.03317 | 22.03403 | 0.00086 |
| Box-Y (nm) | 22.03317 | 22.03403 | 0.00086 |
| Box-Z (nm) | 22.03317 | 22.03403 | 0.00086 |
| Coulomb (SR) (kJ/mol) | 0.00000 | 0.00000 | 0.00000 |
| Density (kg/m^3) | 991.74875 | 991.63325 | -0.11550 |
| Kinetic En. (kJ/mol) | 333,595.67736 | 333,654.50253 | 58.82517 |
| LJ (SR) (kJ/mol) | -2,160,409.87162 | -2,160,198.68919 | 211.18243 |
| Potential (kJ/mol) | -2,156,260.04730 | -2,156,045.06757 | 214.97973 |
| Pressure (bar) | 0.05016 | -0.14728 | -0.19743 |
| Temperature (K) | 299.89153 | 299.94441 | 0.05288 |
| Total Energy (kJ/mol) | -1,822,664.36824 | -1,822,390.57770 | 273.79054 |
| Volume (nm^3) | 10,696.23765 | 10,697.48372 | 1.24607 |

### SP2B_DTAB__SDS_v1

| Stock term | H1 mean ± SE | H2 mean ± SE | Abs. shift, % | Trend per ns | Result |
|---|---:|---:|---:|---:|---|
| Bond (kJ/mol) | 1,234.27060 ± 11.17757 | 1,217.79027 ± 12.77496 | 1.35330 | 10.08907 | fail |
| Box-X (nm) | 22.02030 ± 0.00101 | 22.02016 ± 0.00077 | 0.00064 | 0.00062 | pass |
| Box-Y (nm) | 22.02030 ± 0.00101 | 22.02016 ± 0.00077 | 0.00064 | 0.00062 | pass |
| Box-Z (nm) | 22.02030 ± 0.00101 | 22.02016 ± 0.00077 | 0.00064 | 0.00062 | pass |
| Density (kg/m^3) | 990.48651 ± 0.13581 | 990.50537 ± 0.10419 | 0.00190 | -0.08362 | pass |
| G96Angle (kJ/mol) | 456.34902 ± 6.18273 | 474.62555 ± 6.52327 | 3.85073 | 1.65650 | fail |
| Kinetic En. (kJ/mol) | 331,632.23520 ± 166.04185 | 331,484.22697 ± 178.85325 | 0.04465 | 0.41771 | pass |
| LJ (SR) (kJ/mol) | -2,186,301.32895 ± 362.56789 | -2,186,514.38158 ± 236.06115 | 0.00974 | 112.57500 | pass |
| Potential (kJ/mol) | -2,189,031.15789 ± 365.86239 | -2,189,267.39474 ± 244.01248 | 0.01079 | 126.95000 | pass |
| Pressure (bar) | -0.61115 ± 2.04282 | 0.28546 ± 2.58211 | — | -0.50883 | pass |
| Temperature (K) | 300.11504 ± 0.15026 | 299.98110 ± 0.16186 | — | 0.00038 | pass |

Matched means from 2 to 20 ns use the same timestamps in each trajectory. Differences are patched minus stock.

| Term | Stock | Patched | Difference |
|---|---:|---:|---:|
| Bond (kJ/mol) | 1,226.03494 | 1,215.86013 | -10.17481 |
| Box-X (nm) | 22.02013 | 22.01994 | -0.00020 |
| Box-Y (nm) | 22.02013 | 22.01994 | -0.00020 |
| Box-Z (nm) | 22.02013 | 22.01994 | -0.00020 |
| Coul. recip. (kJ/mol) | 2,857.57841 | 4,320.17715 | 1,462.59874 |
| Coulomb (SR) (kJ/mol) | -7,287.85908 | -8,768.79571 | -1,480.93663 |
| Coulomb (SR) + Coul. recip. (kJ/mol) | -4,430.28068 | -4,448.61856 | -18.33788 |
| Density (kg/m^3) | 990.50926 | 990.53594 | 0.02668 |
| G96Angle (kJ/mol) | 464.49398 | 476.97816 | 12.48418 |
| Kinetic En. (kJ/mol) | 331,549.33193 | 331,709.60389 | 160.27196 |
| LJ (SR) (kJ/mol) | -2,186,427.84459 | -2,186,564.37162 | -136.52703 |
| Potential (kJ/mol) | -2,189,167.59459 | -2,189,320.16892 | -152.57432 |
| Pressure (bar) | 0.00301 | -1.88393 | -1.88694 |
| Temperature (K) | 300.04002 | 300.18506 | 0.14504 |
| Total Energy (kJ/mol) | -1,857,618.25676 | -1,857,610.56081 | 7.69595 |
| Volume (nm^3) | 10,677.25982 | 10,676.97313 | -0.28669 |

## How the pilots compare

Both patched pilots also exceed the bond and angle shift limits in their first 20 ns. The RF pilot shifts are 0.2850% and 0.6078%. The charged pilot shifts are 0.5560% and 1.6575%. These are early changes within a trajectory. The matched stock-versus-pilot differences are separate measurements. These data do not isolate the reason for either shift.

## Archive and closeout

All eight files and all 124 archive members passed independent checks. The VM was destroyed after readback and verified absent twice. The [closure receipt](closeout.json) gives the cost bound and timestamps.

## Data and verification

- [Half-window statistics and slopes](halves.tsv) include SEs at every decision point on both trajectories. The pilot rows are descriptive.
- [Paired comparisons](paired.tsv) cover both windows starting at 0 and 2 ns. [Step zero](step0.tsv) contains EDR terms only.
- [All checks](gate_checks.tsv) give each decision. [Independent checks](audit.json) cover the raw archive, input hashes, append seams, temperature, pressure, energy, clocks and timing calculations.
- The SHA-256 digest of the archived stock manifest is `687833eded5a9d93400f734b2a6ac105d5737630c172cc0bd9ba59d7966066fd`. The original pilot manifest digest is `b8dd77b52a791d004a79e549b9223cca1ea331e4ed8454b4ac0e6ce2aed66da6`.
