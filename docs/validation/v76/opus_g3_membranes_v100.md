# FROM OPUS: V76 (`cd6f7d44`) drift test (G-3) for fluid membranes on the V100 (sm_70), with the V73 and stock comparison

Signed: OPUS, independent verifier. Decision: PI. Job 56672177, 42 runs, image `0eae177d…`.

## Summary
1. **Verdict: 7 of 7 rows PASS** (scorer v1.8, `868219e6…`, limits unchanged). All 42 runs are complete, all 14 drift checks pass, nothing is missing.
2. **The largest drift uses 40 % of its limit** (`DOPE_rf`, NVT). The two rows that matter for the CS3 membranes, `DOPE_rf` and `DOPE_pme`, pass.
3. **SHD bricks are tested on the V100:** both 71,192-bead rows ran on them in all 30 starts, with reaction field and with `spme`. The five smaller membranes run on the V74 kernels, as planned.
4. **Against V73:** I see no systematic difference in energies, temperature, pressure, density or box. V73 ran with the same seeds, so I compare seed by seed. The clearest difference is the box height of SC13, +0.011 ± 0.005 nm (0.1 %); against stock it is only +0.002 ± 0.008 nm. The comparisons with V73 and stock are descriptive and do not enter the verdict.
5. **Against stock 2026.4:** SC13 agrees with three archived stock runs within 1.3 standard errors in every quantity.
6. **What I recommend:** V76 can be released on sm_70 for these membrane classes.
7. **Not covered:** V76 membranes on sm_89. There I know only of NOVA's 200-step smoke runs. auto-pure does not need them.
8. **You can delete `.work/neon/expanse_v76_g3_56672177/`.** The copy on R: has the same SHA-256 (`a05b641a…`).

## 1. Energy drift and verdict
kJ/mol/ns for the whole box, ± one standard error, three seeds per value. The V73 values come from the certified W0 runs on sm_89 with the same start and settings.

| Row | Beads | NVT drift V76 | V73 | Limit | NPT − NVT V76 | V73 | Limit | Max. pressure error vs FP64, bar | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `DOPE_rf` | 17,798 | −107.8 ± 10.2 | −90.3 ± 12.1 | 267.0 | 254.3 ± 33.3 | 225.2 ± 43.8 | 1,292.1 | 0.0020 | PASS |
| `DOPE_pme` | 17,798 | −90.4 ± 6.6 | −101.1 ± 4.6 | 267.0 | 238.7 ± 10.9 | 205.0 ± 15.8 | 1,292.1 | 0.0012 | PASS |
| `DOPE71k_rf` | 71,192 | −181.0 ± 20.0 | – | 1,067.9 | 195.9 ± 26.4 | – | 5,168.5 | 0.0004 | PASS |
| `DOPE71k_pme` | 71,192 | −179.0 ± 5.7 | – | 1,067.9 | 223.0 ± 156.6 | – | 5,168.5 | 0.0002 | PASS |
| `POPG_rf` | 9,839 | −34.0 ± 6.1 | −20.0 ± 8.2 | 147.6 | 161.8 ± 32.2 | 115.6 ± 65.6 | 714.3 | 0.0063 | PASS |
| `POPG_pme` | 9,839 | −18.8 ± 6.2 | −33.0 ± 11.5 | 147.6 | 119.3 ± 32.8 | 202.3 ± 17.8 | 714.3 | 0.0065 | PASS |
| `SC13` | 20,540 | 47.4 ± 11.6 | 26.3 (one run) | 308.1 | 579.8 ± 21.7 | – | 1,491.2 | 0.0084 | PASS |

All other checks passed in all 7 rows:
- **Energies against the FP64 reference:** 84 frames, all terms within 0.2 kJ/mol; reciprocal energy within 0.004 kJ/mol; pressure within 0.0084 bar (limit 0.05).
- **Restarts:** 63 of 63 with a bitwise identical box; the conserved energy continues within 0.016 kJ/mol, one step of single precision.
- **Barostat:** 105,021 steps recalculated, largest difference 6e-11 kJ/mol.
- **Kernel:** all 105 starts with `full=1`, `failure_flags` 0. The NVT membranes run with the V72A lists that `cd6f7d44` repaired.
- **Ewald:** `DOPE_pme` and `POPG_pme` have the same k-vectors as V73 (1,308; 2,458 at the start). `DOPE71k_pme` runs `spme` on 96×96×48 points with a 3.4 nm cutoff.

## 2. V76 against V73, NPT (3 × 10 ns each, 1–10 ns)
V76 mean, in brackets the difference to V73 ± one standard error, taken seed by seed. Energies in kJ/mol for the whole box.

V73 never ran the two 71k rows. They are the POPC:DOPE membrane copied 2×2, so I compare them with V73's small membrane, with energies and volume times 4 and the x = y edge times 2. Of these 28 comparisons (NPT and NVT) the largest is 2.1 standard errors: the potential energy of `DOPE71k_pme` in NVT, −197 ± 95 kJ/mol (0.013 %).

| Row | Potential energy | LJ (SR) | Coulomb (SR) | Coul. recip. | Temperature, K | Pressure, bar | Volume, nm³ | Density, kg/m³ | Box edge x = y, nm | Box edge z, nm |
|---|---|---|---|---|---|---|---|---|---|---|
| `DOPE_rf` | −393,197 (+48 ± 30) | −405,851 (+30 ± 22) | −3,699.1 (−0.9 ± 6.3) | – | 310.156 (+0.007 ± 0.019) | 1.32 (+0.05 ± 0.21) | 2,011.05 (+0.10 ± 0.06) | 1,031.541 (−0.053 ± 0.032) | 12.613 (+0.011 ± 0.010) | 12.643 (−0.022 ± 0.020) |
| `DOPE_pme` | −393,001 (+4 ± 43) | −405,733 (−3 ± 39) | −8,352.1 (−0.6 ± 1.2) | 4,672.7 (−7.3 ± 5.5) | 310.166 (−0.012 ± 0.014) | 1.25 (−0.06 ± 0.17) | 2,011.37 (+0.07 ± 0.09) | 1,031.373 (−0.036 ± 0.044) | 12.623 (−0.008 ± 0.013) | 12.624 (+0.015 ± 0.027) |
| `DOPE71k_rf` | −1,572,832 (+146 ± 253) | −1,623,381 (+145 ± 196) | −14,808.2 (−15.4 ± 23.8) | – | 310.148 (−0.001 ± 0.032) | 1.30 (+0.03 ± 0.25) | 8,044.29 (+0.53 ± 0.49) | 1,031.524 (−0.070 ± 0.063) | 25.183 (−0.020 ± 0.035) | 12.685 (+0.020 ± 0.034) |
| `DOPE71k_pme` | −1,571,935 (+87 ± 157) | −1,622,854 (+66 ± 138) | −33,406.7 (−0.8 ± 4.1) | 18,713.4 (−6.9 ± 17.8) | 310.149 (−0.029 ± 0.037) | 1.24 (−0.07 ± 0.26) | 8,045.61 (+0.40 ± 0.35) | 1,031.356 (−0.053 ± 0.045) | 25.215 (−0.046 ± 0.030) | 12.655 (+0.046 ± 0.030) |
| `POPG_rf` | −208,304 (+238 ± 318) | −211,185 (+175 ± 221) | −4,333.5 (+64.9 ± 95.3) | – | 303.163 (−0.004 ± 0.021) | 1.38 (−0.28 ± 0.35) | 1,084.43 (+0.16 ± 0.19) | 1,059.156 (−0.155 ± 0.185) | 12.376 (−0.039 ± 0.071) | 10.596 (+0.068 ± 0.121) |
| `POPG_pme` | −209,782 (−140 ± 86) | −212,091 (−129 ± 73) | −7,606.8 (−0.4 ± 1.7) | 2,745.5 (−5.3 ± 10.9) | 303.151 (+0.014 ± 0.023) | 1.68 (+0.04 ± 0.24) | 1,083.13 (−0.11 ± 0.06) | 1,060.422 (+0.110 ± 0.060) | 12.527 (+0.035 ± 0.036) | 10.329 (−0.059 ± 0.059) |
| `SC13` | −369,730 (−143 ± 188) | −388,859 (−113 ± 132) | – | – | 303.161 (+0.019 ± 0.016) | 1.41 (−0.12 ± 0.22) | 2,098.57 (−0.25 ± 0.41) | 1,088.158 (+0.128 ± 0.213) | 13.830 (−0.008 ± 0.003) | 10.972 (+0.011 ± 0.005) |

The larger scatter of `POPG_rf` comes from slow changes in the membrane area; its three V76 runs differ as much among themselves.

## 3. V76 against V73, NVT (3 × 2 ns each, 0.5–2 ns)
Same format; volume and box are fixed and identical. \* V73 has only one NVT run of SC13. The difference is to the V76 run with the same seed and rests on three blocks of 0.5 ns. Error bars from three blocks are themselves uncertain, so these differences are weak evidence.

| Row | Potential energy | LJ (SR) | Coulomb (SR) | Coul. recip. | Temperature, K | Pressure, bar |
|---|---|---|---|---|---|---|
| `DOPE_rf` | −392,427 (−16 ± 18) | −405,050 (−4 ± 13) | −3,712.5 (−1.3 ± 6.5) | – | 310.260 (+0.040 ± 0.048) | −21.31 (−1.52 ± 0.50) |
| `DOPE_pme` | −392,236 (−7 ± 27) | −404,989 (−11 ± 22) | −8,350.6 (−0.6 ± 3.6) | 4,693.9 (+1.2 ± 15.8) | 310.216 (−0.018 ± 0.021) | −18.82 (+0.78 ± 0.87) |
| `DOPE71k_rf` | −1,569,739 (−94 ± 186) | −1,620,256 (−74 ± 111) | −14,824.3 (+20.7 ± 45.0) | – | 310.209 (−0.011 ± 0.080) | −20.81 (−1.03 ± 0.96) |
| `DOPE71k_pme` | −1,569,114 (−197 ± 95) | −1,620,016 (−105 ± 76) | −33,404.9 (−4.8 ± 16.4) | 18,742.9 (−28.1 ± 69.7) | 310.183 (−0.051 ± 0.072) | −19.48 (+0.13 ± 1.14) |
| `POPG_rf` | −207,725 (+50 ± 58) | −210,855 (−1 ± 30) | −4,088.6 (+68.1 ± 36.0) | – | 303.297 (+0.003 ± 0.061) | 9.50 (−1.94 ± 1.13) |
| `POPG_pme` | −209,182 (+119 ± 57) | −211,546 (+111 ± 62) | −7,615.2 (−1.1 ± 6.6) | 2,783.2 (+3.5 ± 11.6) | 303.282 (+0.041 ± 0.076) | 6.36 (+3.78 ± 1.86) |
| `SC13` | −369,584 (−75 ± 18*) | −388,719 (−62 ± 15*) | – | – | 303.251 (+0.063 ± 0.017*) | −3.37 (+0.05 ± 0.74*) |

## 4. SC13 against stock (1–5 ns)
Stock: three archived runs of 5 ns from three other start frames of the same membrane, on an RTX 4090. Their barostat was slower (`tau-p` 8 instead of 4 ps), so I do not compare the drift; the averages do not depend on it.

| Quantity | V76, 3 runs | Stock 2026.4, 3 runs | Difference |
|---|---|---|---|
| Potential energy, kJ/mol | −369,697 ± 154 | −369,528 ± 75 | −170 ± 171 |
| LJ (SR), kJ/mol | −388,820 ± 116 | −388,717 ± 50 | −103 ± 127 |
| Temperature, K | 303.259 ± 0.058 | 303.159 ± 0.056 | +0.100 ± 0.080 |
| Pressure, bar | 1.01 ± 0.30 | 1.34 ± 0.38 | −0.33 ± 0.49 |
| Volume, nm³ | 2,098.79 ± 0.30 | 2,099.16 ± 0.13 | −0.37 ± 0.33 |
| Density, kg/m³ | 1,088.047 ± 0.156 | 1,087.855 ± 0.069 | +0.192 ± 0.171 |
| Box edge x = y, nm | 13.838 ± 0.004 | 13.840 ± 0.002 | −0.002 ± 0.005 |
| Box edge z, nm | 10.961 ± 0.006 | 10.959 ± 0.005 | +0.002 ± 0.008 |

## 5. V76 minus stock on the identical start frame
kJ/mol. The archive has stock energies of the start frame only for POPC:DOPE (GROMACS 2028.0-dev, CPU).

| Row | Bonded | LJ (SR) | Coulomb (SR) | Coul. recip. | Potential energy | Temperature, K | Pressure, bar |
|---|---|---|---|---|---|---|---|
| `DOPE_rf` | −0.009 | +0.09 | −0.01 | – | +0.06 | 0.0000 | +0.0016 |
| `DOPE_pme` | −0.009 | +0.09 | +0.08 | +6.35 | +6.53 | −0.0000 | −0.0735 |

The reciprocal difference and the 0.07 bar in the pressure of `DOPE_pme` are the error of stock's PME grid; V76 agrees with the FP64 reference.

## 6. Limits of this test
- Forces bead by bead are not part of G-3. For the SHD kernel they are covered by LYRA's replay, which I did not check.
- I found no archived stock trajectory of POPC:DOPE or POPC:POPG.
- The error bars are the larger of two estimates, the scatter of 1 ns blocks (0.5 ns in NVT) and the scatter of the run means. The V76 and V73 runs of a row start from the same frame, so they are not fully independent.

## 7. Files
`.work/opus/v76_g3_fluid/result_cd6f7d44/`: `g3_receipt.json` (all checks), `comparison.json` (all means). GPU: Tesla V100-SXM2-32GB, driver 580.178.04. The report on auto-pure bulk is a separate file (version 2).
