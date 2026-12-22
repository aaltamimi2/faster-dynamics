# FROM OPUS: V76 (`cd6f7d44`) drift test (G-3) for auto-pure bulk on sm_89, with the V73 and stock comparison

Signed: OPUS, independent verifier. Decision: PI.

**Version 2. It replaces the report of 09:40.** All verdicts are the same. Two comparisons are better now: V76 and V73 are compared seed by seed, because they ran with the same seeds, and the stock comparison of System B rests on three runs instead of one. The comparisons with V73 and stock are descriptive: they have no limits and do not enter the verdict.

## Summary
1. **Verdict: 8 of 9 rows PASS, `B_rf` FAILS** (scorer v1.8, `868219e6…`, limits unchanged). All 54 runs are complete and were scored.
2. **Charged bulk passes completely:** rows 2a, 2b and 2c, with reaction field and with PME, both `direct` and `spme`.
3. **Neutral bulk (rows 1a, 1b) with the standard `.mdp` fails one test, the NVT energy drift:** −1,271.9 ± 12.7 kJ/mol/ns, limit ±1,013.5 (−18.8 per 1,000 beads, limit ±15). The cause is the inner pair list of 1.150 nm.
4. **Neutral bulk with `verlet-buffer-pressure-tolerance = 0.1` passes:** −76.2 ± 11.4 kJ/mol/ns (−1.1 per 1,000 beads).
5. **Against V73:** I see no systematic difference in energies, temperature, pressure or density. The largest difference is the LJ energy of `SURF102_rf` in NPT, −271 ± 52 kJ/mol (0.016 %), lower on V76 in all three seeds. I read it as chance, not as an engine error; section 3 gives the reasons.
6. **Against stock 2026.4:** System B agrees within 0.4 standard errors in energy, temperature, pressure and density (three archived stock runs, same start frame, same settings, 1–10 ns). For the other molecules I found stock energies of the start frame only; the potential energy agrees within 0.001 %.
7. **The failed row is not worse than V73, and close to stock.** In NPT, the raw slope of the conserved energy on System B is +4,401 ± 5 kJ/mol/ns on V76 with the standard list, +4,397 ± 46 on V73 and +4,251 ± 18 on stock 2026.4.
8. **What I recommend:** release V76 on sm_89 for charged bulk. Start neutral bulk only from a `.tpr` made with the new line; its `md.log` must show `tolerance=0.100000001` in the line `GMX5X_NATIVE budget`. Running neutral bulk with the standard `.mdp` would need a decision by the PI.
9. **Still open:** a short check on Euler's card. The brick layout depends on the number of SMs, and this job ran on an RTX 4080 (76 SMs), not on a 4090.
10. **You can delete `.work/neon/v76_g3_autopure_sm89/`.** The copy on R: has the same SHA-256 (`a95697a8…`).

## 1. Energy drift and verdict
kJ/mol/ns for the whole box, ± one standard error, three seeds per value. The V73 values come from the certified W0 runs with the same `.tpr` files; V73 was never tested this way on System B.

| Row | Certificate row | Beads | NVT drift V76 | V73 | Limit | NPT − NVT V76 | V73 | Limit | Max. pressure error vs FP64, bar | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| `B_rf` | 1a, 1b | 67,566 | **−1,271.9 ± 12.7** | – | 1,013.5 | 157.9 ± 41.8 | – | 4,905.3 | 0.0007 | **FAIL (NVT)** |
| `B_rf_p01` | 1a, 1b + new line | 67,566 | −76.2 ± 11.4 | – | 1,013.5 | 205.0 ± 30.6 | – | 4,905.3 | 0.0005 | PASS |
| `SURF103_rf` | 2a | 67,850 | 40.4 ± 11.6 | 59.7 ± 17.6 | 1,017.8 | −7.5 ± 33.8 | 15.6 ± 21.8 | 4,925.9 | 0.0004 | PASS |
| `SURF103_pme` | 2a | 67,850 | 97.3 ± 15.8 | 52.2 ± 4.4 | 1,017.8 | 24.3 ± 42.4 | 50.8 ± 20.8 | 4,925.9 | 0.0005 | PASS |
| `SURF102_rf` | 2b | 67,683 | 742.9 ± 12.1 | 694.2 ± 43.8 | 1,015.2 | −131.5 ± 41.2 | −58.5 ± 49.9 | 4,913.8 | 0.0010 | PASS |
| `SURF102_pme` | 2b | 67,683 | 728.9 ± 30.1 | 709.7 ± 14.6 | 1,015.2 | −126.4 ± 89.2 | −27.4 ± 36.8 | 4,913.8 | 0.0006 | PASS |
| `SURF102_spme` | 2b | 67,683 | 743.6 ± 33.7 | 776.1 ± 8.2 | 1,015.2 | −107.0 ± 63.7 | −252.9 ± 140.0 | 4,913.8 | 0.0009 | PASS |
| `SURF674_rf` | 2c, 1b | 91,300 | 532.7 ± 11.7 | 617.1 ± 23.8 | 1,369.5 | −171.3 ± 37.4 | −197.7 ± 32.8 | 6,628.4 | 0.0007 | PASS |
| `SURF674_pme` | 2c, 1b | 91,300 | 559.3 ± 41.0 | 537.8 ± 35.3 | 1,369.5 | 171.9 ± 65.2 | 199.8 ± 41.7 | 6,628.4 | 0.0009 | PASS |

All other checks passed in all 9 rows:
- **Energies against the FP64 reference:** 108 frames, all terms within 0.4 kJ/mol of about 2 million; reciprocal energy within 0.001 kJ/mol.
- **Restarts:** 81 of 81 with a bitwise identical box; the conserved energy continues within 0.125 kJ/mol, one step of single precision.
- **Barostat:** 13,527 steps recalculated, largest difference 8e-11 kJ/mol.
- **Kernel:** all 135 starts report `GMX5X_NB SHD bricks`, `full=1`, `prune=4`. `failure_flags` is 0 everywhere.
- **Ewald:** `direct` has the same 1,300 k-vectors as V73. `spme` runs on 80×80×80 points with a 3.4 nm cutoff; V73 had 98×98×98 and 2.56 nm. This is the approved change of patch 02.

## 2. System B: standard list against the new line, V73 and stock
Same start frame and same settings everywhere, except for the pressure tolerance of `B_rf_p01`. V76: three runs. V73: two runs of 5 ns, so it is compared over 1–5 ns. Stock: three archived runs of version 2026.4, on an RTX 4070 Ti SUPER, an RTX 4090 and an RTX 3090, of which I use 1–10 ns. The last two share one random seed and their energies move together (correlation 0.7), so I average them and count them as one run.

| Quantity | V76 `B_rf` 1–5 ns | V76 `B_rf_p01` 1–5 ns | V73 1–5 ns | V76 `B_rf` 1–10 ns | V76 `B_rf_p01` 1–10 ns | Stock 2026.4 (3 runs) 1–10 ns |
|---|---|---|---|---|---|---|
| Potential energy, kJ/mol | −1,624,792 ± 58 | −1,624,762 ± 32 | −1,624,912 ± 102 | −1,624,861 ± 35 | −1,624,839 ± 38 | −1,624,850 ± 26 |
| LJ (SR), kJ/mol | −1,629,732 ± 54 | −1,629,699 ± 31 | −1,629,853 ± 106 | −1,629,803 ± 33 | −1,629,781 ± 34 | −1,629,795 ± 27 |
| Temperature, K | 300.032 ± 0.066 | 300.030 ± 0.080 | 300.007 ± 0.043 | 300.009 ± 0.049 | 299.975 ± 0.043 | 299.990 ± 0.033 |
| Pressure, bar | 0.91 ± 0.65 | 0.99 ± 0.59 | 2.33 ± 0.64 | 1.12 ± 0.37 | 1.48 ± 0.36 | 1.29 ± 0.53 |
| Volume, nm³ | 8,070.58 ± 0.31 | 8,070.66 ± 0.24 | 8,069.64 ± 0.44 | 8,070.27 ± 0.18 | 8,070.21 ± 0.18 | 8,070.22 ± 0.15 |
| Density, kg/m³ | 993.700 ± 0.038 | 993.691 ± 0.029 | 993.817 ± 0.054 | 993.739 ± 0.022 | 993.747 ± 0.023 | 993.745 ± 0.018 |
| Box edge, nm | 20.0586 ± 0.0003 | 20.0587 ± 0.0002 | 20.0579 ± 0.0004 | 20.0584 ± 0.0002 | 20.0583 ± 0.0002 | 20.0583 ± 0.0001 |
| Raw slope of the conserved energy, kJ/mol/ns (barostat included) | 4,417 ± 31 | 5,638 ± 31 | 4,397 ± 46 | 4,401 ± 5 | 5,652 ± 15 | 4,251 ± 18 |

| | `B_rf` | `B_rf_p01` |
|---|---|---|
| Pressure tolerance | 0.5 bar (standard) | 0.1 bar |
| Outer / inner list | 1.843 / 1.150 nm | 1.954 / 1.156 nm |
| Pressure lost by the inner list (estimate of GROMACS) | 0.0118 bar | 0.0028 bar |
| NVT drift per 1,000 beads (limit ±15) | **−18.8 ± 0.2** | −1.1 ± 0.2 |

- The raw slope contains the barostat's own contribution, about +5,500 in the scorer's estimate. The row with the standard list lies 1,250 below the row with the new line, which matches its loss in NVT. Stock 2026.4 also uses an inner list of 1.150 nm and has nearly the same slope, so my reading is that it loses about as much.
- One run of stock's development version (2028.0-dev), which chose a larger inner list (1.183 to 1.188 nm), has a slope of +5,427, close to the new line. This also points to the inner list as the cause.
- I did not measure the cost in speed. The inner list becomes 1.6 % larger in volume, the outer list 19 %.

## 3. V76 against V73, NPT (3 × 10 ns each, 1–10 ns)
V76 mean, in brackets the difference to V73 ± one standard error, taken seed by seed. Energies in kJ/mol for the whole box.

| Row | Potential energy | LJ (SR) | Coulomb (SR) | Coul. recip. | Temperature, K | Pressure, bar | Volume, nm³ | Density, kg/m³ | Box edge, nm |
|---|---|---|---|---|---|---|---|---|---|
| `SURF103_rf` | −1,686,829 (+89 ± 60) | −1,683,351 (+13 ± 28) | −7,026.6 (+83.1 ± 72.8) | – | 300.017 (+0.010 ± 0.038) | 0.89 (−0.11 ± 0.40) | 8,090.36 (+0.03 ± 0.07) | 997.940 (−0.004 ± 0.009) | 20.0750 (+0.0000 ± 0.0001) |
| `SURF103_pme` | −1,687,710 (−4 ± 38) | −1,682,501 (+4 ± 35) | −13,360.4 (−1.9 ± 3.3) | 4,605.0 (−14.4 ± 13.2) | 299.992 (−0.010 ± 0.027) | 1.20 (+0.14 ± 0.25) | 8,092.34 (−0.01 ± 0.11) | 997.695 (+0.001 ± 0.013) | 20.0767 (−0.0000 ± 0.0001) |
| `SURF102_rf` | −1,656,732 (−266 ± 61) | −1,656,890 (−271 ± 52) | −2,852.0 (+12.6 ± 6.1) | – | 300.003 (+0.015 ± 0.021) | 1.01 (−0.18 ± 0.20) | 8,076.93 (−0.22 ± 0.11) | 994.651 (+0.028 ± 0.013) | 20.0639 (−0.0002 ± 0.0001) |
| `SURF102_pme` | −1,656,450 (+18 ± 43) | −1,655,874 (+29 ± 45) | −6,658.1 (−0.7 ± 0.6) | 3,094.3 (−10.6 ± 6.5) | 300.008 (−0.023 ± 0.034) | 1.08 (+0.26 ± 0.36) | 8,077.18 (+0.02 ± 0.08) | 994.620 (−0.002 ± 0.010) | 20.0641 (+0.0000 ± 0.0001) |
| `SURF102_spme` | −1,656,460 (−55 ± 31) | −1,655,885 (−57 ± 29) | −6,659.2 (+0.1 ± 1.2) | 3,092.7 (−2.0 ± 17.6) | 300.008 (+0.018 ± 0.023) | 0.98 (−0.17 ± 0.24) | 8,077.19 (−0.11 ± 0.08) | 994.620 (+0.013 ± 0.010) | 20.0641 (−0.0001 ± 0.0001) |
| `SURF674_rf` | −2,196,880 (+38 ± 323) | −2,207,303 (−41 ± 312) | −9,036.7 (+60.8 ± 23.7) | – | 299.996 (−0.031 ± 0.026) | 0.96 (+0.20 ± 0.31) | 10,615.31 (−0.24 ± 0.21) | 1,007.093 (+0.023 ± 0.020) | 21.9775 (−0.0002 ± 0.0001) |
| `SURF674_pme` | −2,197,718 (−33 ± 61) | −2,205,182 (+23 ± 45) | −18,138.6 (−2.6 ± 3.5) | 6,081.0 (−33.8 ± 12.4) | 300.008 (+0.004 ± 0.024) | 1.06 (+0.04 ± 0.21) | 10,620.87 (+0.09 ± 0.14) | 1,006.566 (−0.008 ± 0.014) | 21.9813 (+0.0001 ± 0.0001) |

**The largest difference** is the LJ energy of `SURF102_rf`: −271 ± 52 kJ/mol, lower on V76 in all three seeds (−260, −366, −186). With only three seeds this is weaker evidence than it looks: a t-test gives p = 0.035, and it is the largest of 85 comparisons. An engine error in the energy would show from the first step and in both ensembles. It does not:
- On the start frame V76 and V73 agree within 0.13 kJ/mol. On 12 later frames of these runs (2.5 to 10 ns) V76 agrees with the FP64 reference within 0.3 kJ/mol.
- In NVT the difference is +30 ± 44 kJ/mol.
- In NPT it builds up during the run. The LJ energy is still falling in all six runs (by 180 to 800 kJ/mol between the second and the last nanosecond), probably because the surfactant is still aggregating, and this goes at a different pace in each run.

Three seeds cannot prove that it is chance. Three more seeds of this row would tell; I do not think the release needs them.

## 4. V76 against V73, NVT (3 × 2 ns each, 0.5–2 ns)
Same format. Volume, density and box are fixed and identical.

| Row | Potential energy | LJ (SR) | Coulomb (SR) | Coul. recip. | Temperature, K | Pressure, bar |
|---|---|---|---|---|---|---|
| `SURF103_rf` | −1,686,736 (+72 ± 84) | −1,682,673 (+35 ± 79) | −7,625.3 (+44.0 ± 43.6) | – | 300.106 (+0.023 ± 0.068) | −1.64 (+0.44 ± 0.75) |
| `SURF103_pme` | −1,687,471 (+15 ± 47) | −1,682,291 (−6 ± 37) | −13,357.6 (+5.0 ± 3.8) | 4,632.9 (+12.4 ± 21.4) | 300.093 (−0.017 ± 0.043) | 0.10 (−0.41 ± 0.65) |
| `SURF102_rf` | −1,657,928 (+61 ± 36) | −1,657,872 (+30 ± 44) | −3,084.4 (+20.2 ± 18.1) | – | 300.027 (−0.052 ± 0.054) | 12.05 (+0.14 ± 0.64) |
| `SURF102_pme` | −1,657,793 (+17 ± 38) | −1,657,214 (+23 ± 37) | −6,659.1 (−1.5 ± 1.5) | 3,081.5 (−8.3 ± 12.8) | 300.022 (−0.010 ± 0.044) | 12.36 (+0.06 ± 0.53) |
| `SURF102_spme` | −1,657,837 (−46 ± 41) | −1,657,262 (−24 ± 43) | −6,659.9 (+0.5 ± 1.1) | 3,095.5 (−12.4 ± 11.6) | 300.060 (+0.008 ± 0.049) | 12.14 (−0.25 ± 0.48) |
| `SURF674_rf` | −2,196,349 (+121 ± 64) | −2,205,698 (+81 ± 74) | −10,123.0 (+41.2 ± 87.6) | – | 300.078 (−0.012 ± 0.053) | −2.62 (+0.75 ± 0.55) |
| `SURF674_pme` | −2,197,491 (+38 ± 68) | −2,205,017 (+39 ± 74) | −18,136.4 (−1.3 ± 3.5) | 6,115.5 (−10.8 ± 17.2) | 300.034 (−0.012 ± 0.070) | 1.30 (+0.12 ± 0.71) |

## 5. V76 minus stock on the identical start frame
kJ/mol. Stock is the unmodified GROMACS 2028.0-dev, the version V76 is built on, run on the CPU for the W0 certification.

| Row | Bonded | LJ (SR) | Coulomb (SR) | Coul. recip. | Potential energy | Temperature, K | Pressure, bar |
|---|---|---|---|---|---|---|---|
| `B_rf` | +0.001 | −2.25 | – | – | −2.25 | +0.0013 | +0.0022 |
| `SURF103_rf` | −0.002 | +0.12 | +0.08 | – | +0.25 | +0.0018 | +0.0042 |
| `SURF103_pme` | −0.002 | +0.12 | −0.09 | +7.38 | +7.38 | +0.0018 | −0.0109 |
| `SURF102_rf` | +0.002 | +4.38 | −0.00 | – | +4.50 | +0.0013 | +0.0035 |
| `SURF102_pme` | +0.002 | +4.38 | +0.03 | +3.99 | +8.50 | +0.0013 | −0.0038 |
| `SURF102_spme` | +0.002 | +4.38 | +0.03 | +3.99 | +8.50 | +0.0013 | −0.0038 |
| `SURF674_rf` | −0.001 | +6.75 | +0.14 | – | +7.00 | +0.0032 | +0.0061 |
| `SURF674_pme` | −0.001 | +6.75 | −0.22 | +9.44 | +16.00 | +0.0032 | −0.0078 |

- The LJ differences (up to 7 of 2.2 million kJ/mol) come from stock's single-precision sum.
- The reciprocal differences (up to 9.4 kJ/mol, 0.16 %) are the error of stock's PME grid; V76 agrees with the FP64 reference.

## 6. Limits of this test
- Forces bead by bead are not part of G-3. For the SHD kernel they are covered by LYRA's replay, which I did not check.
- I found no archived stock trajectories for `SURF102`, `SURF103` and `SURF674`, so their stock comparison is limited to the start frame.
- Neutral molecules with rigid rings were not tested and stay closed.
- The error bars are the larger of two estimates, the scatter of 1 ns blocks (0.5 ns in NVT) and the scatter of the run means. All runs of a row start from the same frame, so they are not fully independent.

## 7. Files
`.work/opus/v76_g3_autopure_sm89/`: `result_cd6f7d44/g3_receipt.json` (all checks), `result_cd6f7d44/comparison.json` (all means), `score_autopure.py`, `compare.py`. Engine: `gmx` `59ffde09…`, library `1544cd31…`, RTX 4080, driver 617.24.
