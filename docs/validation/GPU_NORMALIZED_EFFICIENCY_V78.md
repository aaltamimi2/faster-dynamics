# V77 and V78: how much of each GPU do they use?

V78 `41f4f44f7c97` against V77 `65c7397eff0e`, 12 benchmark boxes, 4 cards, 2026-12-24. Metrics as in SPEC-08, section 5. The [V77 baseline](GPU_NORMALIZED_EFFICIENCY_BASELINE_V77.md) describes how the work was counted; this page only describes what is different.

## Result

**V78 is faster than V77 on all four cards: 1.22 times on the V100, 1.19 on the RTX 4080, 1.15 on the A4500 and 1.07 on the SFF Ada** (geometric mean over 12 boxes, steps alone). All 384 runs of V77 and V78 used the intended path and ended without failure flags.

Speedup by kind of box (geometric means):

| Boxes | RTX 4080 | V100 | A4500 | SFF Ada |
|---|---:|---:|---:|---:|
| Few charges: SURF102, SURF674, DOPE 18k, POPG 10k | 1.43 | 1.63 | 1.37 | 1.15 |
| Large charged membranes, 71k to 142k beads (4) | 1.11 | 1.07 | 1.06 | 1.04 |
| No charges: B, SURF1149, SC 23k | 1.09 | 1.05 | 1.05 | 1.03 |
| SURF1033x2, 180k beads | 0.99 | 0.99 | 1.04 | 1.03 |
| **All 12** | **1.19** | **1.22** | **1.15** | **1.07** |

- **The largest gains come from fewer launches.** The four boxes with few charges need 190 to 195 launches per 50 steps instead of 404 to 439. Three of them are faster although the direct sum needs more arithmetic than the mesh.
- **45 of 48 pairs are faster.** The other three are 0.6 to 1.2 % slower: SURF1033x2 on the RTX 4080 and the V100, and B on the V100.
- **The A4500 and the SFF Ada gain less.** Both run at their power limit in nearly all boxes, which is probably the reason.
- **There is still room.** V78 reaches 7 to 21 % of the simple ceiling (`η_roof`, medians by card), or 4 to 9 % if the L2 cache is taken into account.
- **Per watt**, V78 gives 12 to 24 % more ns/day (medians by card).

## What changed from V77 to V78

| Part of the step | Change | Boxes it affects here |
|---|---|---|
| Charges, few of them | Direct sum in one launch instead of a mesh with five, up to about 1,570 charges in a cubic box | SURF674, DOPE 18k and POPG 10k change the method. SURF102 used the direct sum before and gets the faster kernel |
| End of the step | Update with constraints, kinetic energies and coupling in one launch; without charges also the bonded forces | All except B. Little effect in SURF1033x2, which couples only every 10th step |
| Lists of the LJ kernel | Number of bricks and steps per list are chosen together for each card, which gives fewer and fuller bricks | The four large membranes on the RTX 4080, DOPE 71k and POPC/DOPE 142k on the V100, none on the A4500 and the SFF Ada |
| Update beside the molecules | Fewer and larger thread blocks: one per SM on the RTX 4080 and the V100, two on the A4500 and the SFF Ada | B |
| Pressure steps | Three sums instead of six for LJ and charges | All boxes at constant pressure |
| Safety | 32 instead of 24 rows per list group, evenly filled sort columns, clean stop when a run blows up | No gain in speed; the columns cost about 0.1 µs per step (ATLAS, RTX 4080) |

Read from the log lines of these runs (launches: nodes of the recorded graph of 50 steps):

| Box | Launches per 50 steps | LJ bricks, RTX 4080 | V100 | A4500 | SFF Ada |
|---|---:|---:|---:|---:|---:|
| W1_B_rf | 133 | 76 | 80 | 112 | 96 |
| W1_SURF1149_rf | 203 → 136 | 76 | 80 | 112 | 96 |
| W2_SURF102_pme | 404 → 190 | 76 | 80 | 112 | 96 |
| W2_SURF674_pme | 416 → 190 | 152 | 160 | 112 | 144 |
| W2_SURF1033x2_180k | 445 → 432 | 228 | 240 | 224 | 192 |
| W3_SC_SURF1319_23k | 224 → 139 | 76 | 80 | 56 | 48 |
| W3_DOPE_pme | 417 → 192 | 76 | 80 | 56 | 48 |
| W3_POPG_pme | 439 → 195 | 76 | 80 | 56 | 48 |
| W4_DOPE71k_pme | 417 → 390 | 152 → 76 | 160 → 80 | 112 | 96 |
| W4_POPG71k_L_pme | 439 → 393 | 152 → 76 | 80 | 112 | 96 |
| W4_POPC_DOPE_142k_pme | 417 → 390 | 228 → 152 | 240 → 160 | 168 | 192 |
| W4_POPC_CHOL_139k_pme | 439 → 393 | 228 → 152 | 160 | 168 | 192 |

## How to read the tables

- **Same yardstick for both versions.** `t_roof` depends only on the card and the box. V77 and V78 are therefore measured against the same useful work, and a higher `η_roof` always means a faster step.
- **Three boxes change the method for the charges.** Their useful work is still counted with V77's mesh. The direct sum needs more arithmetic but fewer launches: 1.2 times the counted work in SURF674, 1.9 times in DOPE 18k, 2.0 times in POPG 10k. In these boxes the cards are busier by that factor than the column "FP32 peak" says.
- **Time per step** comes from the steps alone, for both versions and on all cards. Two rounds, the second in reverse order. If the rounds of one version differ by more than 10 %, the faster one counts (mark ³). The V77 page used the slope of the whole run on three cards, so its times differ a little.
- **Clock and power** were recorded under load, ten times per second.
- **"With L2"** uses the list sizes of V77. Those of V78 are not included.

## Stock reference

- **`S_raw`: use this one for "how many times faster than stock".** It compares with stock on the same kind of card. On the SFF Ada and the A4500 stock ran in the same job as the engine. For the V100 it ran in a job of its own on the same kind of node. On the A4500 node other jobs used the CPU at the same time, so only 7 of 12 boxes have a usable value there. There is no value for the RTX 4080, because there is no clean stock run on a Linux host with this card.
- **`S_norm`: only the ratio between two cards or two versions means something, not its level.** The formula assumes that stock gets faster with the memory bandwidth of the card. It doesn't: stock also depends on the CPU, and on the V100 node (900 GB/s) it is 1.1 to 2.4 times slower than on the SFF Ada node (280 GB/s) in 10 of 12 boxes. On the RTX 4080 the median of `S_norm` is 10.0 with stock from the SFF Ada node and 46 with stock from the V100 node, for the same runs.
- **Reference used here: stock on the SFF Ada, from the same job as the engine.** It is clean in all 12 boxes (rounds within 1.1 %), and so is the V100. The SFF Ada was chosen because stock is faster there in 10 of 12 boxes, which gives the more cautious values. This was decided after seeing the numbers. With the separate stock run on another SFF Ada node (8 real cores, clean in 11 boxes) the median on the RTX 4080 would be 9.5 instead of 10.0.
- **Threads:** as many as real cores, that is 6 on the SFF Ada, 8 on the A4500 and 10 on the V100, with about 10 s per round and two rounds. On the V77 page stock had 4 threads on all cards, and `S_norm` used our RTX 4080 under WSL2. So `S_raw` and `S_norm` of the two pages can't be compared.

## A speed bug found with these numbers

**In V77 and in V78, a run with the mesh becomes slower once its box has grown by 3 %, and stays slower until it writes its next checkpoint** (by default every 15 minutes). The results stay correct, only the speed suffers. They are not bitwise equal to those of a run that sorts once per search, because the additional sorts change the rounding: at most 4.8e-7 nm after 20 steps in a POPG membrane (CPU engine, measured by SOLIS).

- **Cause:** when a box length exceeds that of the TPR by 3 %, the engine renews the plan of the mesh. From then on it sorts the charges and rebuilds their lists in every step, instead of only after a neighbor search (`astra_mesh_gpu.cuh:1565`). Writing a checkpoint rebuilds the whole engine and ends this state.
- **Seen in two runs of V77, both POPG 10k:** 129.8 instead of 94.3 µs per step on the V100, and 65.0 instead of 40.9 µs on the SFF Ada. The graph then has 534 instead of 436 launches, which is two more in each of the 49 steps without a neighbor search. The slower times are averages over the run, including the part before the renewal.
- **V78 has the same line.** It did not happen in any V78 run with the mesh here. On the CPU, a box made to expand gives 119 instead of 101 launches per 10 steps, and a checkpoint removes the extra ones.
- **Which boxes:** in V78 only those that use the mesh, above about 1,570 charges. POPG 10k, DOPE 18k and SURF674 use the direct sum now and are safe. Small boxes can reach 3 % by chance; large ones probably only when they start away from equilibrium.
- **What happens now:** `41f4f44f7c97` stays as it is, and the fix, one line of host code, comes with V78.1 (decided by NEON). It is ready (SOLIS, `03f3a9df45fb`): on the CPU, a run of 110 steps with a renewal sorts 11 times instead of 56. Until then a shorter checkpoint interval (`-cpt`) limits the loss.
- **In this scorecard** the faster round counts for these two runs (mark ³). The speedup of POPG 10k is therefore given against V77 at full speed. The tables of the benchmark script use the average of both rounds and therefore show 2.37 instead of 1.99 on the V100, and 1.67 instead of 1.29 on the SFF Ada.

## What is not settled yet

- **B gains 5.5 % on the RTX 4080, but only 2.1 % on the SFF Ada and 1.2 % on the A4500, and it is 1.2 % slower on the V100.** The new rule for the thread blocks was measured on the RTX 4080 only. A short kernel benchmark on a V100 would show whether another number of blocks is better there.
- **One start frame per box.** ATLAS saw differences of -2.5 to +2.1 % between two ways to cut the same box into bricks, so single speedups within about 3 % of 1 are not certain.
- **L2 cache.** Table 3 uses the list sizes of V77. The DRAM traffic itself has still not been measured.
- **RTX 4070 Ti SUPER.** Ready in the script, no measurement yet.

## Repeat it

```
gpu_roofline_scorecard.py --bench bench_local_4080.json bench_euler_vanlehn.json bench_euler_a4500.json bench_expanse_v100.json \
  bench_expanse_v100_stock.json bench_linux_stock.json --stock euler_vanlehn --work work_atlas.csv work_solis.csv work_kira.csv \
  --lists lists_atlas.csv --telemetry telemetry_load.json --out-md THIS_FILE --out-json scorecard_v78.json
```

<!-- tables written by gpu_roofline_scorecard.py, do not edit below -->

Engine: v78, 48 rows. Where the numbers come from:

- RTX 4000 SFF Ada: time from the steps alone; clock: under load
- RTX A4500: time from the steps alone; clock: under load
- RTX 4080: time from the steps alone; clock: under load
- V100 SXM2: time from the steps alone; clock: under load

Stock for S_raw comes from another job on the same kind of card: V100 SXM2 from expanse_v100_stock.

Stock reference of S_norm: RTX 4000 SFF Ada, 12 boxes, 12 of them clean.

### Before and after 1. V78 against V77, by card

Medians over the boxes; the speedup is the geometric mean. Both versions are measured with the same work, because `t_roof` depends only on card and box (SPEC-08).

| Card | Boxes | Speedup | Range | ns/day per TFLOPS | FP32 peak | DRAM peak | η_roof | S_raw | S_norm | ns/day per W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 4000 SFF Ada | 12 | 1.072 | 1.02 to 1.29 | 891 → 1,100 | 3.7 → 4.1 % | 20.1 → 21.3 % | 20.1 → 21.3 % | 12.6 → 13.2 | 12.6 → 13.2 | 294 → 335 |
| RTX A4500 | 12 | 1.147 | 1.01 to 1.68 | 678 → 882 | 2.8 → 3.4 % | 8.4 → 8.9 % | 8.4 → 9.2 % | 16.2 → 17.3 (7 boxes) | 4.8 → 5.4 | 88 → 109 |
| RTX 4080 | 12 | 1.190 | 0.99 to 1.63 | 688 → 947 | 3.0 → 3.6 % | 16.9 → 19.6 % | 16.9 → 19.6 % | n/a | 8.5 → 10.0 | 194 → 233 |
| V100 SXM2 | 12 | 1.218 | 0.99 to 1.99 | 882 → 1,206 | 3.8 → 4.6 % | 5.0 → 5.8 % | 5.8 → 7.0 % | 12.7 → 13.9 | 4.0 → 4.9 | 88 → 99 |

### Before and after 2. By box and card

±: half the difference between the rounds. S_raw: times stock on the same kind of card, n/a without a clean stock run. S_norm with ~: the stock value is not clean.

| Box | Card | t_step (µs) | Speedup | ns/day per TFLOPS | FP32 peak | DRAM peak | η_roof | S_raw | S_norm | ns/day per W | Charges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | RTX 4000 SFF Ada | 48.12 → 47.14 | 1.021 ± 0.000 | 1,709 → 1,767 | 4.6 → 4.7 % | 26.1 → 26.6 % | 26.1 → 26.6 % | 5.1 → 5.2 | 5.1 → 5.2 | 512 → 521 | none |
| W1_B_rf | RTX A4500 | 55.50 → 54.84 | 1.012 ± 0.001 | 1,276 → 1,297 | 3.4 → 3.5 % | 9.9 → 10.0 % | 9.9 → 10.0 % | n/a | 1.9 → 2.0 | 156 → 158 | none |
| W1_B_rf | RTX 4080 | 21.86 → 20.73 | 1.055 ± 0.004 | 1,448 → 1,527 | 3.9 → 4.1 % | 22.4 → 23.6 % | 22.4 → 23.6 % | n/a | 4.4 → 4.7 | 318 → 322 | none |
| W1_B_rf | V100 SXM2 | 56.28 → 56.94 | 0.988 ± 0.000 | 1,960 → 1,937 | 5.2 → 5.2 % | 6.9 → 6.9 % | 6.9 → 6.9 % | 6.7 → 6.7 | 1.4 → 1.3 | 151 → 150 | none |
| W1_SURF1149_rf | RTX 4000 SFF Ada | 54.06 → 52.45 | 1.031 ± 0.004 | 1,470 → 1,528 | 4.0 → 4.1 % | 23.3 → 24.0 % | 23.3 → 24.0 % | 7.4 → 7.6 | 7.4 → 7.6 | 455 → 469 | none |
| W1_SURF1149_rf | RTX A4500 | 65.35 → 61.97 | 1.055 ± 0.001 | 1,047 → 1,118 | 2.8 → 3.0 % | 8.4 → 8.9 % | 8.4 → 8.9 % | n/a | 2.7 → 2.8 | 133 → 140 | none |
| W1_SURF1149_rf | RTX 4080 | 25.99 → 23.53 | 1.105 ± 0.003 | 1,218 → 1,349 | 3.3 → 3.6 % | 18.9 → 20.9 % | 18.9 → 20.9 % | n/a | 6.0 → 6.6 | 292 → 304 | none |
| W1_SURF1149_rf | V100 SXM2 | 71.40 → 67.62 | 1.056 ± 0.001 | 1,545 → 1,631 | 4.2 → 4.4 % | 5.5 → 5.8 % | 5.5 → 5.8 % | 7.4 → 7.8 | 1.7 → 1.8 | 132 → 136 | none |
| W2_SURF102_pme | RTX 4000 SFF Ada | 71.04 → 58.47 | 1.215 ± 0.001 | 1,035 → 1,376 | 3.3 → 4.4 % | 17.8 → 21.6 % | 17.8 → 21.6 % | 14.2 → 17.3 | 14.2 → 17.3 | 347 → 418 | direct sum |
| W2_SURF102_pme | RTX A4500 | 84.44 → 65.31 | 1.293 ± 0.001 | 783 → 1,074 | 2.5 → 3.5 % | 6.6 → 8.5 % | 6.6 → 8.5 % | 20.6 → 26.7 | 5.2 → 6.8 | 103 → 133 | direct sum |
| W2_SURF102_pme | RTX 4080 | 40.26 → 27.26 | 1.477 ± 0.010 | 786 → 1,162 | 2.5 → 3.7 % | 12.3 → 18.1 % | 12.3 → 18.1 % | n/a | 9.8 → 14.5 | 231 → 313 | direct sum |
| W2_SURF102_pme | V100 SXM2 | 100.69 → 77.46 | 1.300 ± 0.002 | 1,095 → 1,424 | 3.5 → 4.6 % | 3.9 → 5.1 % | 5.8 → 7.5 % | 23.7 → 30.8 | 4.6 → 6.0 | 105 → 121 | direct sum |
| W2_SURF674_pme | RTX 4000 SFF Ada | 102.89 → 97.62 | 1.054 ± 0.001 | 747 → 824 | 3.5 → 3.9 % | 20.2 → 21.3 % | 20.2 → 21.3 % | 15.0 → 15.9 | 15.0 → 15.9 | 240 → 253 | mesh → direct sum |
| W2_SURF674_pme | RTX A4500 | 117.47 → 101.26 | 1.160 ± 0.001 | 573 → 690 | 2.7 → 3.3 % | 7.7 → 9.0 % | 7.7 → 9.0 % | 21.7 → 25.2 | 5.8 → 6.7 | 74 → 86 | mesh → direct sum |
| W2_SURF674_pme | RTX 4080 | 53.62 → 43.21 | 1.241 ± 0.010 | 591 → 733 | 2.8 → 3.5 % | 15.1 → 18.8 % | 15.1 → 18.8 % | n/a | 11.3 → 14.0 | 157 → 163 | mesh → direct sum |
| W2_SURF674_pme | V100 SXM2 | 160.43 → 111.73 | 1.436 ± 0.001 | 687 → 987 | 3.3 → 4.7 % | 4.0 → 5.8 % | 5.4 → 7.8 % | 17.2 → 24.7 | 4.0 → 5.8 | 70 → 76 | mesh → direct sum |
| W2_SURF1033x2_180k | RTX 4000 SFF Ada | 214.56 → 208.23 | 1.030 ± 0.001 | 201 → 207 | 4.1 → 4.2 % | 19.1 → 19.7 % | 19.1 → 19.7 % | 33.4 → 34.4 | 33.4 → 34.4 | 58 → 59 | mesh |
| W2_SURF1033x2_180k | RTX A4500 | 198.32 → 191.05 | 1.038 ± 0.001 | 172 → 180 | 3.5 → 3.7 % | 9.0 → 9.4 % | 9.0 → 9.4 % | n/a | 15.8 → 16.4 | 22 → 23 | mesh |
| W2_SURF1033x2_180k | RTX 4080 | 75.92 → 76.80 | 0.989 ± 0.002 | 209 → 206 | 4.3 → 4.2 % | 21.1 → 20.9 % | 21.1 → 20.9 % | n/a | 36.9 → 36.4 | 47 → 43 | mesh |
| W2_SURF1033x2_180k | V100 SXM2 | 218.65 → 220.05 | 0.994 ± 0.003 | 252 → 251 | 5.2 → 5.1 % | 5.8 → 5.8 % | 5.8 → 5.8 % | 27.7 → 27.6 | 10.2 → 10.1 | 22 → 22 | mesh |
| W3_SC_SURF1319_23k | RTX 4000 SFF Ada | 32.53 → 31.49 | 1.033 ± 0.004 | 2,183 → 2,265 | 2.7 → 2.8 % | 13.3 → 13.7 % | 13.3 → 13.7 % | 11.5 → 11.9 | 11.5 → 11.9 | 756 → 782 | none |
| W3_SC_SURF1319_23k | RTX A4500 | 37.18 → 34.69 | 1.072 ± 0.003 | 1,764 → 1,914 | 2.2 → 2.4 % | 5.1 → 5.4 % | 5.1 → 5.4 % | n/a | 4.4 → 4.7 | 234 → 250 | none |
| W3_SC_SURF1319_23k | RTX 4080 | 20.36 → 18.15 | 1.122 ± 0.000 | 1,555 → 1,745 | 1.9 → 2.2 % | 8.3 → 9.3 % | 8.3 → 9.3 % | n/a | 7.2 → 8.0 | 466 → 497 | none |
| W3_SC_SURF1319_23k | V100 SXM2 | 58.88 → 53.07 | 1.109 ± 0.003 | 1,873 → 2,078 | 2.3 → 2.6 % | 2.3 → 2.5 % | 4.9 → 5.5 % | 7.3 → 8.1 | 4.3 → 4.7 | 201 → 215 | none |
| W3_DOPE_pme | RTX 4000 SFF Ada | 47.22 → 44.88 | 1.052 ± 0.005 | 1,379 → 1,600 | 2.2 → 2.5 % | 15.5 → 16.3 % | 15.5 → 16.3 % | 4.8 → 5.0 | 4.8 → 5.0 | 521 → 548 | mesh → direct sum |
| W3_DOPE_pme | RTX A4500 | 62.40 → 44.76 | 1.394 ± 0.005 | 1,026 → 1,478 | 1.6 → 2.3 % | 5.1 → 7.2 % | 5.8 → 8.0 % | 4.6 → 6.4 | 1.8 → 2.5 | 158 → 196 | mesh → direct sum |
| W3_DOPE_pme | RTX 4080 | 34.04 → 24.59 | 1.384 ± 0.004 | 928 → 1,288 | 1.5 → 2.0 % | 8.4 → 11.6 % | 9.7 → 13.4 % | n/a | 3.0 → 4.1 | 352 → 359 | mesh → direct sum |
| W3_DOPE_pme | V100 SXM2 | 102.47 → 54.02 | 1.897 ± 0.004 | 1,076 → 2,042 | 1.7 → 3.2 % | 2.2 → 4.2 % | 8.5 → 16.1 % | 4.3 → 8.1 | 2.6 → 4.9 | 143 → 181 | mesh → direct sum |
| W3_POPG_pme | RTX 4000 SFF Ada | 40.92 → 31.74 | 1.289 ³ | 1,464 → 2,095 | 1.3 → 1.8 % | 13.5 → 17.4 % | 13.5 → 17.4 % | 5.8 → 7.5 | 5.8 → 7.5 | 622 → 776 | mesh → direct sum |
| W3_POPG_pme | RTX A4500 | 55.69 → 33.18 | 1.678 ± 0.004 | 1,145 → 1,930 | 1.0 → 1.7 % | 4.3 → 7.3 % | 6.5 → 10.8 % | 6.3 → 10.6 | 2.8 → 4.7 | 206 → 287 | mesh → direct sum |
| W3_POPG_pme | RTX 4080 | 34.14 → 20.98 | 1.627 ± 0.006 | 923 → 1,505 | 0.8 → 1.3 % | 6.3 → 10.3 % | 9.7 → 15.7 % | n/a | 4.2 → 6.8 | 421 → 582 | mesh → direct sum |
| W3_POPG_pme | V100 SXM2 | 94.34 → 47.31 | 1.994 ³ | 1,169 → 2,331 | 1.0 → 2.1 % | 1.8 → 3.6 % | 9.2 → 18.4 % | 5.2 → 10.4 | 4.0 → 7.9 | 170 → 255 | mesh → direct sum |
| W4_DOPE71k_pme | RTX 4000 SFF Ada | 116.64 → 112.69 | 1.035 ± 0.001 | 681 → 730 | 4.3 → 4.7 % | 25.1 → 26.0 % | 25.1 → 26.0 % | 7.7 → 7.9 | 7.7 → 7.9 | 211 → 219 | mesh |
| W4_DOPE71k_pme | RTX A4500 | 128.43 → 122.43 | 1.049 ± 0.002 | 533 → 563 | 3.4 → 3.6 % | 10.0 → 10.5 % | 10.0 → 10.5 % | 11.8 → 12.3 | 3.0 → 3.2 | 68 → 71 | mesh |
| W4_DOPE71k_pme | RTX 4080 | 61.33 → 56.24 | 1.091 ± 0.002 | 516 → 563 | 3.3 → 3.6 % | 18.7 → 20.4 % | 18.7 → 20.4 % | n/a | 5.7 → 6.2 | 130 → 140 | mesh |
| W4_DOPE71k_pme | V100 SXM2 | 167.42 → 152.70 | 1.096 ± 0.001 | 659 → 722 | 4.2 → 4.6 % | 5.4 → 6.0 % | 5.4 → 6.0 % | 10.7 → 11.8 | 1.7 → 1.8 | 59 → 63 | mesh |
| W4_POPG71k_L_pme | RTX 4000 SFF Ada | 122.10 → 117.88 | 1.036 ± 0.002 | 637 → 666 | 3.3 → 3.5 % | 20.6 → 21.3 % | 20.6 → 21.3 % | 14.6 → 15.2 | 14.6 → 15.2 | 202 → 209 | mesh |
| W4_POPG71k_L_pme | RTX A4500 | 132.85 → 127.13 | 1.045 ± 0.003 | 513 → 536 | 2.7 → 2.8 % | 8.3 → 8.7 % | 8.3 → 8.7 % | n/a | 5.9 → 6.2 | 65 → 68 | mesh |
| W4_POPG71k_L_pme | RTX 4080 | 66.14 → 58.12 | 1.138 ± 0.012 | 479 → 545 | 2.5 → 2.9 % | 14.9 → 16.9 % | 14.9 → 16.9 % | n/a | 10.6 → 12.0 | 127 → 140 | mesh |
| W4_POPG71k_L_pme | V100 SXM2 | 169.30 → 160.72 | 1.053 ± 0.005 | 651 → 686 | 3.4 → 3.6 % | 4.6 → 4.9 % | 5.1 → 5.4 % | 15.8 → 16.6 | 3.7 → 3.8 | 59 → 62 | mesh |
| W4_POPC_DOPE_142k_pme | RTX 4000 SFF Ada | 289.61 → 277.74 | 1.043 ± 0.002 | 304 → 321 | 3.9 → 4.2 % | 20.2 → 21.1 % | 20.2 → 21.1 % | 14.1 → 14.7 | 14.1 → 14.7 | 85 → 89 | mesh |
| W4_POPC_DOPE_142k_pme | RTX A4500 | 230.07 → 215.28 | 1.069 ± 0.002 | 310 → 333 | 4.0 → 4.3 % | 11.1 → 11.9 % | 11.1 → 11.9 % | 16.2 → 17.3 | 7.7 → 8.3 | 38 → 40 | mesh |
| W4_POPC_DOPE_142k_pme | RTX 4080 | 97.21 → 87.44 | 1.112 ± 0.000 | 327 → 363 | 4.2 → 4.7 % | 23.6 → 26.2 % | 23.6 → 26.2 % | n/a | 16.4 → 18.2 | 66 → 71 | mesh |
| W4_POPC_DOPE_142k_pme | V100 SXM2 | 258.16 → 235.39 | 1.097 ± 0.001 | 427 → 469 | 5.5 → 6.1 % | 7.1 → 7.7 % | 7.1 → 7.7 % | 14.6 → 16.0 | 4.9 → 5.4 | 32 → 35 | mesh |
| W4_POPC_CHOL_139k_pme | RTX 4000 SFF Ada | 278.14 → 261.79 | 1.062 ± 0.003 | 316 → 341 | 3.8 → 4.1 % | 20.0 → 21.2 % | 20.0 → 21.2 % | 13.6 → 14.5 | 13.6 → 14.5 | 89 → 94 | mesh |
| W4_POPC_CHOL_139k_pme | RTX A4500 | 224.11 → 211.74 | 1.058 ± 0.001 | 317 → 336 | 3.8 → 4.1 % | 10.8 → 11.5 % | 10.8 → 11.5 % | 19.8 → 20.9 | 7.4 → 7.8 | 39 → 41 | mesh |
| W4_POPC_CHOL_139k_pme | RTX 4080 | 94.33 → 85.79 | 1.100 ± 0.001 | 337 → 371 | 4.1 → 4.5 % | 23.0 → 25.3 % | 23.0 → 25.3 % | n/a | 15.7 → 17.2 | 68 → 74 | mesh |
| W4_POPC_CHOL_139k_pme | V100 SXM2 | 248.74 → 240.14 | 1.036 ± 0.001 | 443 → 459 | 5.4 → 5.6 % | 6.9 → 7.2 % | 6.9 → 7.2 % | 16.8 → 17.4 | 4.7 → 4.9 | 34 → 35 | mesh |

³ The rounds differ by more than 10 %, so the faster one counts: W3_POPG_pme on RTX 4000 SFF Ada: V77 65.0 and 40.9 µs; W3_POPG_pme on V100 SXM2: V77 129.8 and 94.3 µs. Clock and power still come from both rounds.

V78 handles the charges with another method in W2_SURF674_pme, W3_DOPE_pme, W3_POPG_pme. Their useful work is still counted with the method of V77.

### Table 1. Cards, medians over the 12 boxes

| Card | Clock (MHz) | TFLOPS | % of FP32 peak | ns/day per TFLOPS, RTX 4080 = 1 | % of DRAM peak | η_roof | S_norm, RTX 4080 = 1 | η with L2 | S_norm with L2, RTX 4080 = 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 4000 SFF Ada | 1,575 to 2,115 | 19.4 to 26.0 | 4.1 | 1.17 | 21.3 | 21.3 % | 1.14 | 4.2 % | 0.76 |
| RTX A4500 | 1,680 to 1,882 | 24.1 to 27.0 | 3.4 | 0.93 | 8.9 | 9.2 % | 0.47 | 9.2 % | 1.66 |
| RTX 4080 | 2,790 to 2,812 | 54.3 to 54.7 | 3.6 | 1.00 | 19.6 | 19.6 % | 1.00 | 5.8 % | 1.00 |
| V100 SXM2 | 1,530 | 15.7 | 4.6 | 1.26 | 5.8 | 7.0 % | 0.31 | 7.0 % | 1.18 |

### Table 2. All numbers of section 5, by box and card

| Box | Card | t_step (µs) | ns/day | f_sust | TFLOPS | ns/d/TFLOPS | % FP32 | ns/d/(TB/s) | % DRAM | t_roof (µs), limit | η_roof | S_raw | S_norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | RTX 4000 SFF Ada | 47.1 | 36,657 | 1,688 | 20.7 | 1,767 | 4.7 | 130,917 | 26.6 | 12.5 DRAM | 27 % | 5.2 | 5.2 |
| W1_B_rf | RTX A4500 | 54.8 | 31,510 | 1,695 | 24.3 | 1,297 | 3.5 | 49,234 | 10.0 | 5.5 DRAM | 10 % | n/a | 2.0 |
| W1_B_rf | RTX 4080 | 20.7 | 83,357 | 2,805 | 54.6 | 1,527 | 4.1 | 116,291 | 23.6 | 4.9 DRAM | 24 % | n/a | 4.7 |
| W1_B_rf | V100 SXM2 | 56.9 | 30,348 | 1,530 | 15.7 | 1,937 | 5.2 | 33,720 | 6.9 | 3.9 DRAM | 7 % | 6.7 | 1.3 |
| W1_SURF1149_rf | RTX 4000 SFF Ada | 52.5 | 32,946 | 1,755 | 21.6 | 1,528 | 4.1 | 117,663 | 24.0 | 12.6 DRAM | 24 % | 7.6 | 7.6 |
| W1_SURF1149_rf | RTX A4500 | 62.0 | 27,884 | 1,740 | 24.9 | 1,118 | 3.0 | 43,569 | 8.9 | 5.5 DRAM | 9 % | n/a | 2.8 |
| W1_SURF1149_rf | RTX 4080 | 23.5 | 73,438 | 2,798 | 54.4 | 1,349 | 3.6 | 102,453 | 20.9 | 4.9 DRAM | 21 % | n/a | 6.6 |
| W1_SURF1149_rf | V100 SXM2 | 67.6 | 25,555 | 1,530 | 15.7 | 1,631 | 4.4 | 28,394 | 5.8 | 3.9 DRAM | 6 % | 7.8 | 1.8 |
| W2_SURF102_pme | RTX 4000 SFF Ada | 58.5 | 29,554 | 1,748 | 21.5 | 1,376 | 4.4 | 105,549 | 21.6 | 12.6 DRAM | 22 % | 17.3 | 17.3 |
| W2_SURF102_pme | RTX A4500 | 65.3 | 26,458 | 1,718 | 24.6 | 1,074 | 3.5 | 41,341 | 8.5 | 5.5 DRAM | 8 % | 26.7 | 6.8 |
| W2_SURF102_pme | RTX 4080 | 27.3 | 63,390 | 2,805 | 54.6 | 1,162 | 3.7 | 88,434 | 18.1 | 4.9 DRAM | 18 % | n/a | 14.5 |
| W2_SURF102_pme | V100 SXM2 | 77.5 | 22,308 | 1,530 | 15.7 | 1,424 | 4.6 | 24,787 | 5.1 | 5.8 launch | 7 % | 30.8 | 6.0 |
| W2_SURF674_pme | RTX 4000 SFF Ada | 97.6 | 17,701 | 1,748 | 21.5 | 824 | 3.9 | 63,219 | 21.3 | 20.8 DRAM | 21 % | 15.9 | 15.9 |
| W2_SURF674_pme | RTX A4500 | 101.3 | 17,065 | 1,725 | 24.7 | 690 | 3.3 | 26,664 | 9.0 | 9.1 DRAM | 9 % | 25.2 | 6.7 |
| W2_SURF674_pme | RTX 4080 | 43.2 | 39,991 | 2,805 | 54.6 | 733 | 3.5 | 55,791 | 18.8 | 8.1 DRAM | 19 % | n/a | 14.0 |
| W2_SURF674_pme | V100 SXM2 | 111.7 | 15,466 | 1,530 | 15.7 | 987 | 4.7 | 17,184 | 5.8 | 8.7 launch | 8 % | 24.7 | 5.8 |
| W2_SURF1033x2_180k | RTX 4000 SFF Ada | 208.2 | 4,149 | 1,635 | 20.1 | 207 | 4.2 | 14,819 | 19.7 | 41.0 DRAM | 20 % | 34.4 | 34.4 |
| W2_SURF1033x2_180k | RTX A4500 | 191.1 | 4,522 | 1,755 | 25.2 | 180 | 3.7 | 7,066 | 9.4 | 17.9 DRAM | 9 % | n/a | 16.4 |
| W2_SURF1033x2_180k | RTX 4080 | 76.8 | 11,250 | 2,805 | 54.6 | 206 | 4.2 | 15,695 | 20.9 | 16.0 DRAM | 21 % | n/a | 36.4 |
| W2_SURF1033x2_180k | V100 SXM2 | 220.1 | 3,926 | 1,530 | 15.7 | 251 | 5.1 | 4,363 | 5.8 | 12.8 DRAM | 6 % | 27.6 | 10.1 |
| W3_SC_SURF1319_23k | RTX 4000 SFF Ada | 31.5 | 54,875 | 1,972 | 24.2 | 2,265 | 2.8 | 195,981 | 13.7 | 4.3 DRAM | 14 % | 11.9 | 11.9 |
| W3_SC_SURF1319_23k | RTX A4500 | 34.7 | 49,813 | 1,815 | 26.0 | 1,914 | 2.4 | 77,832 | 5.4 | 1.9 DRAM | 5 % | n/a | 4.7 |
| W3_SC_SURF1319_23k | RTX 4080 | 18.1 | 95,207 | 2,805 | 54.6 | 1,745 | 2.2 | 132,822 | 9.3 | 1.7 DRAM | 9 % | n/a | 8.0 |
| W3_SC_SURF1319_23k | V100 SXM2 | 53.1 | 32,561 | 1,530 | 15.7 | 2,078 | 2.6 | 36,179 | 2.5 | 2.9 launch | 5 % | 8.1 | 4.7 |
| W3_DOPE_pme | RTX 4000 SFF Ada | 44.9 | 38,503 | 1,958 | 24.1 | 1,600 | 2.5 | 137,510 | 16.3 | 7.3 DRAM | 16 % | 5.0 | 5.0 |
| W3_DOPE_pme | RTX A4500 | 44.8 | 38,606 | 1,822 | 26.1 | 1,478 | 2.3 | 60,322 | 7.2 | 3.6 launch | 8 % | 6.4 | 2.5 |
| W3_DOPE_pme | RTX 4080 | 24.6 | 70,272 | 2,805 | 54.6 | 1,288 | 2.0 | 98,036 | 11.6 | 3.3 launch | 13 % | n/a | 4.1 |
| W3_DOPE_pme | V100 SXM2 | 54.0 | 31,988 | 1,530 | 15.7 | 2,042 | 3.2 | 35,542 | 4.2 | 8.7 launch | 16 % | 8.1 | 4.9 |
| W3_POPG_pme | RTX 4000 SFF Ada | 31.7 | 54,442 | 2,115 | 26.0 | 2,095 | 1.8 | 194,437 | 17.4 | 5.5 DRAM | 17 % | 7.5 | 7.5 |
| W3_POPG_pme | RTX A4500 | 33.2 | 52,080 | 1,882 | 27.0 | 1,930 | 1.7 | 81,374 | 7.3 | 3.6 launch | 11 % | 10.6 | 4.7 |
| W3_POPG_pme | RTX 4080 | 21.0 | 82,364 | 2,812 | 54.7 | 1,505 | 1.3 | 114,905 | 10.3 | 3.3 launch | 16 % | n/a | 6.8 |
| W3_POPG_pme | V100 SXM2 | 47.3 | 36,525 | 1,530 | 15.7 | 2,331 | 2.1 | 40,583 | 3.6 | 8.7 launch | 18 % | 10.4 | 7.9 |
| W4_DOPE71k_pme | RTX 4000 SFF Ada | 112.7 | 15,334 | 1,710 | 21.0 | 730 | 4.7 | 54,765 | 26.0 | 29.3 DRAM | 26 % | 7.9 | 7.9 |
| W4_DOPE71k_pme | RTX A4500 | 122.4 | 14,114 | 1,748 | 25.1 | 563 | 3.6 | 22,053 | 10.5 | 12.8 DRAM | 10 % | 12.3 | 3.2 |
| W4_DOPE71k_pme | RTX 4080 | 56.2 | 30,725 | 2,805 | 54.6 | 563 | 3.6 | 42,865 | 20.4 | 11.5 DRAM | 20 % | n/a | 6.2 |
| W4_DOPE71k_pme | V100 SXM2 | 152.7 | 11,316 | 1,530 | 15.7 | 722 | 4.6 | 12,574 | 6.0 | 9.1 DRAM | 6 % | 11.8 | 1.8 |
| W4_POPG71k_L_pme | RTX 4000 SFF Ada | 117.9 | 14,659 | 1,792 | 22.0 | 666 | 3.5 | 52,353 | 21.3 | 25.2 DRAM | 21 % | 15.2 | 15.2 |
| W4_POPG71k_L_pme | RTX A4500 | 127.1 | 13,592 | 1,770 | 25.4 | 536 | 2.8 | 21,238 | 8.7 | 11.0 DRAM | 9 % | n/a | 6.2 |
| W4_POPG71k_L_pme | RTX 4080 | 58.1 | 29,732 | 2,805 | 54.6 | 545 | 2.9 | 41,478 | 16.9 | 9.8 DRAM | 17 % | n/a | 12.0 |
| W4_POPG71k_L_pme | V100 SXM2 | 160.7 | 10,752 | 1,530 | 15.7 | 686 | 3.6 | 11,946 | 4.9 | 8.7 launch | 5 % | 16.6 | 3.8 |
| W4_POPC_DOPE_142k_pme | RTX 4000 SFF Ada | 277.7 | 6,222 | 1,575 | 19.4 | 321 | 4.2 | 22,220 | 21.1 | 58.6 DRAM | 21 % | 14.7 | 14.7 |
| W4_POPC_DOPE_142k_pme | RTX A4500 | 215.3 | 8,027 | 1,680 | 24.1 | 333 | 4.3 | 12,542 | 11.9 | 25.6 DRAM | 12 % | 17.3 | 8.3 |
| W4_POPC_DOPE_142k_pme | RTX 4080 | 87.4 | 19,762 | 2,798 | 54.4 | 363 | 4.7 | 27,570 | 26.2 | 22.9 DRAM | 26 % | n/a | 18.2 |
| W4_POPC_DOPE_142k_pme | V100 SXM2 | 235.4 | 7,341 | 1,530 | 15.7 | 469 | 6.1 | 8,157 | 7.7 | 18.2 DRAM | 8 % | 16.0 | 5.4 |
| W4_POPC_CHOL_139k_pme | RTX 4000 SFF Ada | 261.8 | 6,601 | 1,575 | 19.4 | 341 | 4.1 | 23,574 | 21.2 | 55.5 DRAM | 21 % | 14.5 | 14.5 |
| W4_POPC_CHOL_139k_pme | RTX A4500 | 211.7 | 8,161 | 1,695 | 24.3 | 336 | 4.1 | 12,751 | 11.5 | 24.3 DRAM | 11 % | 20.9 | 7.8 |
| W4_POPC_CHOL_139k_pme | RTX 4080 | 85.8 | 20,142 | 2,790 | 54.3 | 371 | 4.5 | 28,100 | 25.3 | 21.7 DRAM | 25 % | n/a | 17.2 |
| W4_POPC_CHOL_139k_pme | V100 SXM2 | 240.1 | 7,196 | 1,530 | 15.7 | 459 | 5.6 | 7,995 | 7.2 | 17.3 DRAM | 7 % | 17.4 | 4.9 |

### Table 3. η with the L2 cache taken into account

The DRAM limit is left out where the lists and coordinates of the pair kernels fit into the L2 cache. In brackets: share of the step that these data need
at the peak of the DRAM where they do not fit.

| Box | MB per step | RTX 4000 SFF Ada | RTX A4500 | RTX 4080 | V100 SXM2 |
|---|---:|---:|---:|---:|---:|
| W1_B_rf | 11.2 | 5 % FP32 | 10 % DRAM (32 %) | 5 % launch | 7 % DRAM (22 %) |
| W1_SURF1149_rf | 11.3 | 4 % FP32 | 9 % DRAM (28 %) | 5 % launch | 6 % DRAM (19 %) |
| W2_SURF102_pme | 11.2 | 4 % FP32 | 8 % DRAM (27 %) | 8 % launch | 7 % launch (16 %) |
| W2_SURF674_pme | 18.1 | 4 % FP32 | 9 % DRAM (28 %) | 8 % launch | 8 % launch (18 %) |
| W2_SURF1033x2_180k | 32.1 | 4 % FP32 | 9 % DRAM (26 %) | 4 % launch | 6 % DRAM (16 %) |
| W3_SC_SURF1319_23k | 4.7 | 4 % launch | 3 % launch | 6 % launch | 5 % launch |
| W3_DOPE_pme | 5.4 | 8 % launch | 8 % launch | 13 % launch | 16 % launch |
| W3_POPG_pme | 3.4 | 11 % launch | 11 % launch | 16 % launch | 18 % launch |
| W4_DOPE71k_pme | 17.7 | 5 % FP32 | 10 % DRAM (23 %) | 6 % launch | 6 % DRAM (13 %) |
| W4_POPG71k_L_pme | 16.1 | 3 % FP32 | 9 % DRAM (20 %) | 6 % launch | 5 % launch (11 %) |
| W4_POPC_DOPE_142k_pme | 34.3 | 4 % FP32 | 12 % DRAM (25 %) | 5 % FP32 | 8 % DRAM (16 %) |
| W4_POPC_CHOL_139k_pme | 32.8 | 4 % FP32 | 11 % DRAM (24 %) | 4 % FP32 | 7 % DRAM (15 %) |

### Table 4. Energy and cost

Per watt under load where it was measured; otherwise a lower bound (≥) with the power limit of the card.

| Box | RTX 4000 SFF Ada (ns/day per W) | RTX A4500 (ns/day per W) | RTX 4080 (ns/day per W) | RTX 4080 (ns/day per $/h) | V100 SXM2 (ns/day per W) |
|---|---:|---:|---:|---:|---:|
| W1_B_rf | 521 at 70 W | 158 at 199 W | 322 at 258 W | 378,898 | 150 at 202 W |
| W1_SURF1149_rf | 469 at 70 W | 140 at 199 W | 304 at 242 W | 333,810 | 136 at 188 W |
| W2_SURF102_pme | 418 at 71 W | 133 at 199 W | 313 at 202 W | 288,134 | 121 at 185 W |
| W2_SURF674_pme | 253 at 70 W | 86 at 199 W | 163 at 246 W | 181,776 | 76 at 202 W |
| W2_SURF1033x2_180k | 59 at 70 W | 23 at 199 W | 43 at 260 W | 51,136 | 22 at 179 W |
| W3_SC_SURF1319_23k | 782 at 70 W | 250 at 199 W | 497 at 191 W | 432,757 | 215 at 152 W |
| W3_DOPE_pme | 548 at 70 W | 196 at 197 W | 359 at 196 W | 319,420 | 181 at 177 W |
| W3_POPG_pme | 776 at 70 W | 287 at 181 W | 582 at 141 W | 374,383 | 255 at 144 W |
| W4_DOPE71k_pme | 219 at 70 W | 71 at 199 W | 140 at 220 W | 139,661 | 63 at 179 W |
| W4_POPG71k_L_pme | 209 at 70 W | 68 at 199 W | 140 at 212 W | 135,144 | 62 at 173 W |
| W4_POPC_DOPE_142k_pme | 89 at 70 W | 40 at 199 W | 71 at 279 W | 89,828 | 35 at 212 W |
| W4_POPC_CHOL_139k_pme | 94 at 70 W | 41 at 199 W | 74 at 272 W | 91,555 | 35 at 205 W |

### Table 5. Useful work per MD step

| Box | MFLOP | LJ | charge pairs | mesh or direct sum | rest | MB | stages |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | 46.1 | 42.9 | 0.0 | 0.0 | 3.2 | 3.5 | 1 |
| W1_SURF1149_rf | 46.6 | 43.2 | 0.0 | 0.0 | 3.4 | 3.5 | 1 |
| W2_SURF102_pme | 55.7 | 43.1 | 2.1 | 7.2 | 3.4 | 3.5 | 2 |
| W2_SURF674_pme | 82.1 | 60.3 | 8.7 | 7.2 | 5.9 | 5.8 | 3 |
| W2_SURF1033x2_180k | 176.5 | 116.4 | 35.3 | 14.8 | 9.9 | 11.5 | 3 |
| W3_SC_SURF1319_23k | 21.3 | 17.9 | 0.0 | 0.0 | 3.5 | 1.2 | 1 |
| W3_DOPE_pme | 27.2 | 12.0 | 5.2 | 8.1 | 2.0 | 2.1 | 3 |
| W3_POPG_pme | 15.2 | 6.8 | 1.7 | 5.6 | 1.1 | 1.5 | 3 |
| W4_DOPE71k_pme | 110.2 | 48.0 | 20.8 | 33.5 | 7.8 | 8.2 | 3 |
| W4_POPG71k_L_pme | 90.6 | 41.9 | 17.8 | 22.8 | 8.0 | 7.0 | 3 |
| W4_POPC_DOPE_142k_pme | 223.2 | 96.1 | 42.0 | 69.5 | 15.7 | 16.4 | 3 |
| W4_POPC_CHOL_139k_pme | 209.0 | 96.4 | 34.5 | 62.9 | 15.2 | 15.6 | 3 |
