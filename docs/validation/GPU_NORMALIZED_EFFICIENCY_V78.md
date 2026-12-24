# V77 and V78: how much of each GPU do they use?

V78 RC3 `c87e07ed922d` against V77 `65c7397eff0e`, 12 benchmark boxes, 6 cards, 2026-12-24. Metrics as in SPEC-08, section 5. The [V77 baseline](GPU_NORMALIZED_EFFICIENCY_BASELINE_V77.md) describes how the work was counted; this page only describes what is different. It replaces the page for RC2 (`41f4f44f7c97`), which was not released.

## Result

**V78 is faster than V77 on all six cards: 1.24 times on the H100, 1.22 on the V100, 1.19 on the RTX 4080, 1.18 on the A100, 1.15 on the A4500 and 1.07 on the SFF Ada** (geometric mean over 12 boxes, steps alone). All 576 runs of V77 and V78 used the intended path and ended without failure flags.

Speedup by kind of box (geometric means):

| Boxes | RTX 4080 | H100 | A100 | V100 | A4500 | SFF Ada |
|---|---:|---:|---:|---:|---:|---:|
| Few charges: SURF102, SURF674, DOPE 18k, POPG 10k | 1.42 | 1.61 | 1.44 | 1.63 | 1.37 | 1.15 |
| Large charged membranes, 69k to 142k beads (4) | 1.11 | 1.09 | 1.05 | 1.07 | 1.06 | 1.05 |
| No charges: B, SURF1149, SC 23k | 1.09 | 1.12 | 1.11 | 1.05 | 1.04 | 1.03 |
| SURF1033x2, 180k beads | 1.03 | 1.03 | 1.00 | 0.99 | 1.04 | 1.03 |
| **All 12** | **1.19** | **1.24** | **1.18** | **1.22** | **1.15** | **1.07** |

- **The largest gains come from fewer launches.** The four boxes with few charges need 190 to 195 launches per 50 steps instead of 404 to 439. Three of them are faster although the direct sum needs more arithmetic than the mesh.
- **69 of 72 pairs are faster.** The other three are 0.4 to 1.2 % slower: SURF1033x2 on the A100, SURF1033x2 on the V100 and B on the V100.
- **The A4500 and the SFF Ada gain less.** Both run at their power limit in nearly all boxes, which is probably the reason.
- **The H100 gains the most, but the RTX 4080 is still faster** in 11 of 12 boxes. A step takes 14 % longer on the H100 on average. It uses only 2.8 % of its FP32 peak (median), and in 10 of 12 boxes the launches set its ceiling, not arithmetic or memory.
- **The A100 pays off in large boxes.** With V78 it is 1.2 to 1.8 times as fast as the SFF Ada in the boxes with 67k beads or more, about equal in SC 23k (1.03) and DOPE 18k (1.01), and slower in POPG 10k (0.87).
- **There is still room.** V78 reaches 6 to 21 % of the simple ceiling (`η_roof`, medians by card), or 4 to 9 % if the L2 cache is taken into account.
- **Per watt**, V78 gives 7 to 14 % more ns/day (geometric mean over the boxes, by card). The RC2 page said 12 to 24 %: that was the ratio of two medians, which overstates it.

## What changed from V77 to V78

| Part of the step | Change | Boxes it affects here |
|---|---|---|
| Charges, few of them | Direct sum in one launch instead of a mesh with five, up to about 1,570 charges in a cubic box | SURF674, DOPE 18k and POPG 10k change the method. SURF102 used the direct sum before and gets the faster kernel |
| End of the step | Update with constraints, kinetic energies and coupling in one launch; without charges also the bonded forces | All except B. Little effect in SURF1033x2, which couples only every 10th step |
| Lists of the LJ kernel | Number of bricks and steps per list are chosen together for each card, which gives fewer and fuller bricks | The four large membranes on the RTX 4080, DOPE 71k and POPC/DOPE 142k on the V100, none on the other four cards |
| Update beside the molecules | Fewer and larger thread blocks: one per SM on the RTX 4080, V100, A100 and H100, two on the A4500 and the SFF Ada | B |
| Pressure steps | Three sums instead of six for LJ and charges | All boxes at constant pressure |
| Safety | 32 instead of 24 rows per list group, evenly filled sort columns, clean stop when a run blows up | No gain in speed; the columns cost about 0.1 µs per step (ATLAS, RTX 4080) |
| Mesh after a plan renewal | Charges sorted once per neighbor search again, see "A speed bug" below | None: no V78 run with the mesh renewed its plan here |

Read from the log lines of these runs (launches: nodes of the recorded graph of 50 steps):

| Box | Launches per 50 steps | LJ bricks, RTX 4080 | H100 | A100 | V100 | A4500 | SFF Ada |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | 133 | 76 | 132 | 108 | 80 | 112 | 96 |
| W1_SURF1149_rf | 203 → 136 | 76 | 132 | 108 | 80 | 112 | 96 |
| W2_SURF102_pme | 404 → 190 | 76 | 132 | 108 | 80 | 112 | 96 |
| W2_SURF674_pme | 416 → 190 | 152 | 132 | 108 | 160 | 112 | 144 |
| W2_SURF1033x2_180k | 445 → 432 | 228 | 264 | 216 | 240 | 224 | 192 |
| W3_SC_SURF1319_23k | 224 → 139 | 76 | 132 | 108 | 80 | 56 | 48 |
| W3_DOPE_pme | 417 → 192 | 76 | 132 | 108 | 80 | 56 | 48 |
| W3_POPG_pme | 439 → 195 | 76 | 132 | 108 | 80 | 56 | 48 |
| W4_DOPE71k_pme | 417 → 390 | 152 → 76 | 132 | 108 | 160 → 80 | 112 | 96 |
| W4_POPG71k_L_pme | 439 → 393 | 152 → 76 | 132 | 108 | 80 | 112 | 96 |
| W4_POPC_DOPE_142k_pme | 417 → 390 | 228 → 152 | 264 | 216 | 240 → 160 | 168 | 192 |
| W4_POPC_CHOL_139k_pme | 439 → 393 | 228 → 152 | 264 | 216 | 160 | 168 | 192 |

## How to read the tables

- **Same yardstick for both versions.** `t_roof` depends only on the card and the box. V77 and V78 are therefore measured against the same useful work, and a higher `η_roof` always means a faster step.
- **Three boxes change the method for the charges.** Their useful work is still counted with V77's mesh. The direct sum needs more arithmetic but fewer launches: 1.2 times the counted work in SURF674, 1.9 times in DOPE 18k, 2.0 times in POPG 10k. In these boxes the cards are busier by that factor than the column "FP32 peak" says.
- **Time per step** comes from the steps alone, for both versions and on all cards. Two rounds, the second in reverse order; the tables use their average. If the rounds of one version differ by more than 10 %, the faster one counts (mark ³, one row). All other rounds are at most 7 % apart.
- **Clock and power** were recorded under load, ten times per second.
- **Bead counts** from the logs: B 67,566, SURF1149 67,704, SURF102 67,683, SURF674 91,300, SURF1033x2 180,476, SC 23k 21,290, DOPE 18k 17,798, POPG 10k 9,479, DOPE 71k 71,192, POPG 71k 68,664, POPC/DOPE 142k 142,384, POPC/CHOL 139k 135,464.
- **Launch time of the A100 and the H100:** 1.8 and 1.3 µs, measured like on the other cards, from kernel traces of V76.1b.
- **"With L2"** uses the list sizes of V77. Those of V78 are not included.

## Stock reference

- **`S_raw`: use this one for "how many times faster than stock".** It compares with stock on the same kind of card. On the A100 and the H100 stock ran in the same job as the engine. For the SFF Ada, the A4500 and the V100 the stock runs of the RC2 session this morning are used again, from the same kind of node; they don't depend on V78. On the A4500 node other jobs used the CPU at the same time, so only 7 of 12 boxes have a usable value there. On the H100 it is 11 of 12: in B the two stock rounds took 205 and 174 µs. There is no value for the RTX 4080, because there is no clean stock run on a Linux host with this card.
- **`S_norm`: only the ratio between two cards or two versions means something, not its level.** The formula assumes that stock gets faster with the memory bandwidth of the card. It doesn't, because stock also depends on the CPU. On the V100 node (900 GB/s) it is 1.1 to 2.4 times slower than on the SFF Ada node (280 GB/s) in 10 of 12 boxes. The H100 has 12 times the bandwidth of the SFF Ada, but stock is only 2.6 times faster there on average. For the same RTX 4080 runs, the median of `S_norm` is 9.9 with stock from the SFF Ada node, 46 with stock from the V100 node and 30 with stock from the H100 node.
- **Reference used here: stock on the SFF Ada**, as on the RC2 page and with the same runs. It is clean in all 12 boxes (rounds within 1.1 %). With the separate stock run on another SFF Ada node (8 real cores, clean in 11 boxes) the median on the RTX 4080 would be 9.3 instead of 9.9.
- **Threads:** as many as real cores, that is 6 on the SFF Ada, 8 on the A4500, the A100 and the H100, and 10 on the V100, with about 10 s per round and two rounds. On the V77 page stock had 4 threads on all cards, and `S_norm` used our RTX 4080 under WSL2. So `S_raw` and `S_norm` of the two pages can't be compared.

## A speed bug of V77, fixed in RC3

**In V77, a run with the mesh becomes slower once its box has grown by 3 %, and stays slower until it writes its next checkpoint** (by default every 15 minutes). The results stay correct, only the speed suffers. RC2 still had the bug; V78 RC3 is RC2 with this one fix (SOLIS, `03f3a9df45fb`).

- **Cause:** when a box length exceeds that of the TPR by 3 %, the engine renews the plan of the mesh. From then on V77 sorts the charges and rebuilds their lists in every step, instead of only after a neighbor search. Writing a checkpoint rebuilds the whole engine and ends this state. The fix is one line of host code.
- **How much it costs:** two V77 runs of POPG 10k in this morning's RC2 session took 129.8 instead of 94.3 µs per step on the V100, and 65.0 instead of 40.9 µs on the SFF Ada. These are averages over the run, including the part before the renewal.
- **Checked on GPUs (LYRA):** a DOPE membrane whose plan is renewed at step 200. RC2 needed 488 and 483 launches per 50 steps afterwards instead of 390 and 385 (RTX 4080). RC3 stays at 390 and 385 on the RTX 4080, the H100, the A100, the V100 and the A4500 (SFF Ada: see LYRA's report), and a run with graphs ends in the same bits as one without.
- **V77 in production:** affected are boxes with the mesh at constant pressure, if they grow by more than 3 %. Until they run on V78, a shorter checkpoint interval (`-cpt`) limits the loss.
- **On this page** one V77 run was hit: POPG 10k on the A100, 90.8 instead of 59.4 µs per step. The faster round counts there (mark ³), so the speedup is given against V77 at full speed. The tables of the benchmark script average both rounds and therefore show 2.03 instead of 1.61 on the A100.
- **With the direct sum a renewal costs nothing:** V78 renewed its plan in POPG 10k on the RTX 4080 (21.02 µs per step in that round, 21.28 in the other) and POPG 10k on the SFF Ada (32.24 µs per step in that round, 32.26 in the other).

## What is not settled yet

- **How well the numbers repeat.** RC2 and RC3 do the same work in these boxes, and four cards were measured with both today. The average speedup of a card changed by at most 0.001. A single speedup changed by at most 0.4 % on the V100, 0.8 % on the A4500, 0.8 % on the SFF Ada and 3.7 % on the RTX 4080. The RTX 4080 runs under WSL2, and other programs use its host.
- **B gains 5.2 % on the RTX 4080, 4.3 % on the A100, 2.4 % on the H100, 2.3 % on the SFF Ada and 1.1 % on the A4500, and it is 1.2 % slower on the V100.** The new rule for the thread blocks was measured on the RTX 4080 only. A short kernel benchmark on a V100 would show whether another number of blocks is better there.
- **One start frame per box.** ATLAS saw differences of -2.5 to +2.1 % between two ways to cut the same box into bricks, so single speedups within about 3 % of 1 are not certain.
- **L2 cache.** Table 3 uses the list sizes of V77. The DRAM traffic itself has still not been measured.
- **RTX 4070 Ti SUPER.** Ready in the script, no measurement yet.

## Repeat it

```
gpu_roofline_scorecard.py --bench bench_local_4080.json bench_euler_h100.json bench_euler_a100.json bench_expanse_v100.json bench_euler_a4500.json bench_euler_vanlehn.json \
  stock/bench_*.json --stock euler_vanlehn --work work_atlas.csv work_solis.csv work_kira.csv --lists lists_atlas.csv --telemetry telemetry_load.json \
  --out-md THIS_FILE --out-json scorecard_v78.json
```

`stock/` holds the stock runs of the RC2 session alone (`stock_only.py`): `euler_vanlehn`, `euler_a4500`, `expanse_v100_stock`, `linux_stock`. The six benchmark files are those of the RC3 session (NOVA, `cluster_results_rc3`), SHA-256: `local_4080` bed0da917833, `euler_h100` ab773784c953, `euler_a100` 8e4b39c9c66a, `expanse_v100` 2081f931f017, `euler_a4500` d2b3f0c22931, `euler_vanlehn` ff15a36ffb73.

<!-- tables written by gpu_roofline_scorecard.py, do not edit below -->

Engine: v78, 72 rows. Where the numbers come from:

- RTX 4000 SFF Ada: time from the steps alone; clock: under load
- RTX A4500: time from the steps alone; clock: under load
- RTX 4080: time from the steps alone; clock: under load
- V100 SXM2: time from the steps alone; clock: under load
- A100 SXM4 40GB: time from the steps alone; clock: under load
- H100 SXM5: time from the steps alone; clock: under load

Stock for S_raw comes from another job on the same kind of card: V100 SXM2 from expanse_v100_stock.

Stock reference of S_norm: RTX 4000 SFF Ada, 12 boxes, 12 of them clean.

### Before and after 1. V78 against V77, by card

Medians over the boxes; the speedup is the geometric mean. Both versions are measured with the same work, because `t_roof` depends only on card and box (SPEC-08).

| Card | Boxes | Speedup | Range | ns/day per TFLOPS | FP32 peak | DRAM peak | η_roof | S_raw | S_norm | ns/day per W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 4000 SFF Ada | 12 | 1.073 | 1.02 to 1.29 | 887 → 1,104 | 3.7 → 4.2 % | 19.9 → 21.0 % | 19.9 → 21.0 % | 12.4 → 13.0 | 12.4 → 13.0 | 292 → 332 |
| RTX A4500 | 12 | 1.146 | 1.01 to 1.69 | 674 → 878 | 2.8 → 3.3 % | 8.4 → 9.0 % | 8.4 → 9.2 % | 16.2 → 17.3 (7 boxes) | 4.8 → 5.5 | 89 → 110 |
| RTX 4080 | 12 | 1.190 | 1.03 to 1.62 | 687 → 926 | 3.0 → 3.6 % | 16.7 → 19.3 % | 16.7 → 19.3 % | n/a | 8.5 → 9.9 | 196 → 221 |
| V100 SXM2 | 12 | 1.217 | 0.99 to 1.99 | 881 → 1,203 | 3.9 → 4.6 % | 5.0 → 5.8 % | 5.8 → 7.0 % | 12.7 → 13.9 | 4.0 → 4.9 | 88 → 98 |
| A100 SXM4 40GB | 12 | 1.176 | 1.00 to 1.61 | 1,150 → 1,628 | 5.1 → 6.2 % | 4.7 → 5.4 % | 6.2 → 7.0 % | 11.5 → 12.4 | 4.1 → 4.9 | 130 → 157 |
| H100 SXM5 | 12 | 1.241 | 1.02 to 1.74 | 478 → 747 | 2.2 → 2.8 % | 3.1 → 3.7 % | 5.2 → 5.9 % | 8.2 → 9.4 (11 boxes) | 3.3 → 4.2 | 130 → 166 |

### Before and after 2. By box and card

±: half the difference between the rounds. S_raw: times stock on the same kind of card, n/a without a clean stock run. S_norm with ~: the stock value is not clean.

| Box | Card | t_step (µs) | Speedup | ns/day per TFLOPS | FP32 peak | DRAM peak | η_roof | S_raw | S_norm | ns/day per W | Charges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | RTX 4000 SFF Ada | 48.77 → 47.69 | 1.023 ± 0.000 | 1,716 → 1,771 | 4.6 → 4.7 % | 25.7 → 26.3 % | 25.7 → 26.3 % | 5.1 → 5.2 | 5.1 → 5.2 | 504 → 516 | none |
| W1_B_rf | RTX A4500 | 55.29 → 54.69 | 1.011 ± 0.000 | 1,264 → 1,283 | 3.4 → 3.4 % | 9.9 → 10.0 % | 9.9 → 10.0 % | n/a | 2.0 → 2.0 | 157 → 159 | none |
| W1_B_rf | RTX 4080 | 22.25 → 21.16 | 1.052 ± 0.005 | 1,423 → 1,500 | 3.8 → 4.0 % | 22.0 → 23.2 % | 22.0 → 23.2 % | n/a | 4.3 → 4.6 | 319 → 324 | none |
| W1_B_rf | V100 SXM2 | 56.23 → 56.91 | 0.988 ± 0.001 | 1,961 → 1,938 | 5.2 → 5.2 % | 6.9 → 6.9 % | 6.9 → 6.9 % | 6.7 → 6.7 | 1.4 → 1.4 | 150 → 149 | none |
| W1_B_rf | A100 SXM4 40GB | 34.54 → 33.13 | 1.043 ± 0.001 | 2,567 → 2,676 | 6.9 → 7.1 % | 6.5 → 6.8 % | 6.9 → 7.1 % | 8.7 → 9.1 | 1.3 → 1.4 | 240 → 242 | none |
| W1_B_rf | H100 SXM5 | 22.58 → 22.06 | 1.024 ± 0.001 | 1,144 → 1,171 | 3.1 → 3.1 % | 4.6 → 4.8 % | 5.8 → 5.9 % | n/a | 1.1 → 1.2 | 245 → 248 | none |
| W1_SURF1149_rf | RTX 4000 SFF Ada | 54.93 → 53.38 | 1.029 ± 0.003 | 1,459 → 1,531 | 3.9 → 4.1 % | 22.9 → 23.6 % | 22.9 → 23.6 % | 7.2 → 7.5 | 7.2 → 7.5 | 446 → 461 | none |
| W1_SURF1149_rf | RTX A4500 | 65.01 → 61.83 | 1.051 ± 0.001 | 1,043 → 1,111 | 2.8 → 3.0 % | 8.5 → 8.9 % | 8.5 → 8.9 % | n/a | 2.7 → 2.8 | 134 → 140 | none |
| W1_SURF1149_rf | RTX 4080 | 26.83 → 24.18 | 1.110 ± 0.008 | 1,180 → 1,313 | 3.2 → 3.5 % | 18.3 → 20.3 % | 18.3 → 20.3 % | n/a | 5.8 → 6.4 | 289 → 302 | none |
| W1_SURF1149_rf | V100 SXM2 | 71.32 → 67.49 | 1.057 ± 0.000 | 1,546 → 1,634 | 4.2 → 4.4 % | 5.5 → 5.8 % | 5.5 → 5.8 % | 7.4 → 7.8 | 1.7 → 1.8 | 131 → 135 | none |
| W1_SURF1149_rf | A100 SXM4 40GB | 42.35 → 38.04 | 1.113 ± 0.005 | 2,093 → 2,331 | 5.6 → 6.3 % | 5.3 → 6.0 % | 5.6 → 6.3 % | 11.6 → 12.9 | 1.8 → 2.0 | 214 → 225 | none |
| W1_SURF1149_rf | H100 SXM5 | 29.52 → 25.52 | 1.157 ± 0.000 | 875 → 1,012 | 2.4 → 2.7 % | 3.6 → 4.1 % | 4.4 → 5.1 % | 8.2 → 9.4 | 1.4 → 1.6 | 209 → 229 | none |
| W2_SURF102_pme | RTX 4000 SFF Ada | 71.69 → 59.27 | 1.210 ± 0.003 | 1,030 → 1,381 | 3.3 → 4.4 % | 17.6 → 21.3 % | 17.6 → 21.3 % | 14.1 → 17.0 | 14.1 → 17.0 | 344 → 415 | direct sum |
| W2_SURF102_pme | RTX A4500 | 83.98 → 65.13 | 1.289 ± 0.002 | 781 → 1,069 | 2.5 → 3.4 % | 6.6 → 8.5 % | 6.6 → 8.5 % | 20.8 → 26.8 | 5.3 → 6.8 | 103 → 133 | direct sum |
| W2_SURF102_pme | RTX 4080 | 40.47 → 27.88 | 1.452 ± 0.004 | 782 → 1,139 | 2.5 → 3.7 % | 12.2 → 17.7 % | 12.2 → 17.7 % | n/a | 9.7 → 14.1 | 233 → 278 | direct sum |
| W2_SURF102_pme | V100 SXM2 | 100.35 → 77.51 | 1.295 ± 0.002 | 1,099 → 1,423 | 3.5 → 4.6 % | 3.9 → 5.1 % | 5.8 → 7.5 % | 23.8 → 30.8 | 4.6 → 6.0 | 106 → 120 | direct sum |
| W2_SURF102_pme | A100 SXM4 40GB | 66.64 → 44.79 | 1.488 ± 0.005 | 1,330 → 1,979 | 4.3 → 6.4 % | 3.4 → 5.1 % | 5.4 → 8.0 % | 13.8 → 20.5 | 4.3 → 6.4 | 156 → 194 | direct sum |
| W2_SURF102_pme | H100 SXM5 | 47.74 → 29.69 | 1.608 ± 0.001 | 541 → 870 | 1.7 → 2.8 % | 2.2 → 3.6 % | 5.4 → 8.8 % | 9.6 → 15.5 | 4.3 → 7.0 | 153 → 199 | direct sum |
| W2_SURF674_pme | RTX 4000 SFF Ada | 103.97 → 98.63 | 1.054 ± 0.001 | 745 → 827 | 3.5 → 3.9 % | 20.0 → 21.1 % | 20.0 → 21.1 % | 14.9 → 15.7 | 14.9 → 15.7 | 239 → 250 | mesh → direct sum |
| W2_SURF674_pme | RTX A4500 | 117.09 → 100.83 | 1.161 ± 0.001 | 567 → 687 | 2.7 → 3.3 % | 7.8 → 9.0 % | 7.8 → 9.0 % | 21.8 → 25.3 | 5.8 → 6.7 | 74 → 86 | mesh → direct sum |
| W2_SURF674_pme | RTX 4080 | 53.47 → 44.32 | 1.206 ± 0.025 | 592 → 714 | 2.8 → 3.4 % | 15.2 → 18.3 % | 15.2 → 18.3 % | n/a | 11.3 → 13.6 | 158 → 164 | mesh → direct sum |
| W2_SURF674_pme | V100 SXM2 | 160.62 → 112.26 | 1.431 ± 0.000 | 687 → 982 | 3.3 → 4.7 % | 4.0 → 5.8 % | 5.4 → 7.7 % | 17.2 → 24.6 | 4.0 → 5.8 | 70 → 76 | mesh → direct sum |
| W2_SURF674_pme | A100 SXM4 40GB | 91.44 → 68.18 | 1.341 ± 0.009 | 970 → 1,300 | 4.6 → 6.2 % | 4.1 → 5.5 % | 5.9 → 7.9 % | 13.6 → 18.3 | 4.4 → 5.9 | 104 → 120 | mesh → direct sum |
| W2_SURF674_pme | H100 SXM5 | 62.30 → 41.32 | 1.508 ± 0.002 | 415 → 625 | 2.0 → 3.0 % | 2.8 → 4.2 % | 6.3 → 9.4 % | 8.8 → 13.3 | 4.7 → 7.0 | 107 → 133 | mesh → direct sum |
| W2_SURF1033x2_180k | RTX 4000 SFF Ada | 215.97 → 209.26 | 1.032 ± 0.000 | 201 → 207 | 4.1 → 4.2 % | 19.0 → 19.6 % | 19.0 → 19.6 % | 33.2 → 34.2 | 33.2 → 34.2 | 58 → 59 | mesh |
| W2_SURF1033x2_180k | RTX A4500 | 197.86 → 190.38 | 1.039 ± 0.001 | 172 → 180 | 3.5 → 3.7 % | 9.1 → 9.4 % | 9.1 → 9.4 % | n/a | 15.8 → 16.5 | 22 → 23 | mesh |
| W2_SURF1033x2_180k | RTX 4080 | 76.09 → 74.21 | 1.025 ± 0.001 | 208 → 213 | 4.2 → 4.4 % | 21.1 → 21.6 % | 21.1 → 21.6 % | n/a | 36.8 → 37.7 | 46 → 48 | mesh |
| W2_SURF1033x2_180k | V100 SXM2 | 219.41 → 220.80 | 0.994 ± 0.003 | 251 → 250 | 5.1 → 5.1 % | 5.8 → 5.8 % | 5.8 → 5.8 % | 27.6 → 27.5 | 10.2 → 10.1 | 22 → 22 | mesh |
| W2_SURF1033x2_180k | A100 SXM4 40GB | 137.38 → 137.94 | 0.996 ± 0.004 | 323 → 321 | 6.6 → 6.6 % | 5.4 → 5.4 % | 6.6 → 6.6 % | 20.2 → 20.1 | 11.5 → 11.5 | 29 → 29 | mesh |
| W2_SURF1033x2_180k | H100 SXM5 | 97.65 → 95.00 | 1.028 ± 0.000 | 132 → 136 | 2.7 → 2.8 % | 3.5 → 3.6 % | 4.0 → 4.1 % | 12.8 → 13.2 | 7.0 → 7.2 | 29 → 29 | mesh |
| W3_SC_SURF1319_23k | RTX 4000 SFF Ada | 33.17 → 31.85 | 1.041 ± 0.001 | 2,174 → 2,300 | 2.7 → 2.8 % | 13.0 → 13.5 % | 13.0 → 13.5 % | 11.3 → 11.7 | 11.3 → 11.7 | 741 → 772 | none |
| W3_SC_SURF1319_23k | RTX A4500 | 37.18 → 34.71 | 1.071 ± 0.001 | 1,772 → 1,898 | 2.2 → 2.3 % | 5.1 → 5.4 % | 5.1 → 5.4 % | n/a | 4.4 → 4.7 | 234 → 250 | none |
| W3_SC_SURF1319_23k | RTX 4080 | 20.34 → 18.23 | 1.116 ± 0.005 | 1,557 → 1,737 | 1.9 → 2.1 % | 8.3 → 9.2 % | 8.3 → 9.2 % | n/a | 7.2 → 8.0 | 471 → 501 | none |
| W3_SC_SURF1319_23k | V100 SXM2 | 58.93 → 53.14 | 1.109 ± 0.002 | 1,872 → 2,076 | 2.3 → 2.6 % | 2.3 → 2.5 % | 4.9 → 5.5 % | 7.3 → 8.1 | 4.3 → 4.7 | 202 → 217 | none |
| W3_SC_SURF1319_23k | A100 SXM4 40GB | 36.26 → 31.06 | 1.167 ± 0.007 | 2,445 → 2,854 | 3.0 → 3.5 % | 2.1 → 2.5 % | 5.0 → 5.8 % | 12.5 → 14.6 | 4.3 → 5.0 | 301 → 330 | none |
| W3_SC_SURF1319_23k | H100 SXM5 | 26.92 → 22.84 | 1.179 ± 0.001 | 959 → 1,131 | 1.2 → 1.4 % | 1.3 → 1.6 % | 4.8 → 5.7 % | 8.2 → 9.7 | 4.2 → 4.9 | 279 → 312 | none |
| W3_DOPE_pme | RTX 4000 SFF Ada | 48.02 → 45.80 | 1.048 ± 0.002 | 1,365 → 1,603 | 2.2 → 2.5 % | 15.3 → 16.0 % | 15.3 → 16.0 % | 4.7 → 4.9 | 4.7 → 4.9 | 512 → 535 | mesh → direct sum |
| W3_DOPE_pme | RTX A4500 | 61.48 → 44.44 | 1.383 ± 0.001 | 1,021 → 1,470 | 1.6 → 2.3 % | 5.2 → 7.2 % | 5.9 → 8.1 % | 4.7 → 6.4 | 1.8 → 2.5 | 151 → 196 | mesh → direct sum |
| W3_DOPE_pme | RTX 4080 | 35.05 → 24.49 | 1.431 ± 0.053 | 903 → 1,293 | 1.4 → 2.0 % | 8.2 → 11.7 % | 9.4 → 13.5 % | n/a | 2.9 → 4.1 | 349 → 356 | mesh → direct sum |
| W3_DOPE_pme | V100 SXM2 | 102.65 → 54.02 | 1.900 ± 0.002 | 1,074 → 2,042 | 1.7 → 3.2 % | 2.2 → 4.2 % | 8.5 → 16.1 % | 4.3 → 8.1 | 2.6 → 4.9 | 142 → 180 | mesh → direct sum |
| W3_DOPE_pme | A100 SXM4 40GB | 59.95 → 45.31 | 1.323 ± 0.005 | 1,479 → 1,957 | 2.3 → 3.1 % | 2.2 → 2.9 % | 9.0 → 11.9 % | 4.3 → 5.7 | 2.8 → 3.6 | 206 → 227 | mesh → direct sum |
| W3_DOPE_pme | H100 SXM5 | 44.85 → 28.35 | 1.582 ± 0.005 | 576 → 911 | 0.9 → 1.4 % | 1.4 → 2.2 % | 8.7 → 13.8 % | 2.8 → 4.4 | 2.7 → 4.2 | 188 → 238 | mesh → direct sum |
| W3_POPG_pme | RTX 4000 SFF Ada | 41.67 → 32.25 | 1.292 ± 0.000 | 1,461 → 2,076 | 1.3 → 1.8 % | 13.2 → 17.1 % | 13.2 → 17.1 % | 5.7 → 7.4 | 5.7 → 7.4 | 591 → 763 | mesh → direct sum |
| W3_POPG_pme | RTX A4500 | 54.95 → 32.57 | 1.687 ± 0.007 | 1,142 → 1,928 | 1.0 → 1.7 % | 4.4 → 7.4 % | 6.6 → 11.1 % | 6.4 → 10.8 | 2.8 → 4.8 | 196 → 276 | mesh → direct sum |
| W3_POPG_pme | RTX 4080 | 34.23 → 21.15 | 1.618 ± 0.006 | 925 → 1,497 | 0.8 → 1.3 % | 6.3 → 10.2 % | 9.6 → 15.6 % | n/a | 4.2 → 6.7 | 426 → 589 | mesh → direct sum |
| W3_POPG_pme | V100 SXM2 | 94.50 → 47.37 | 1.995 ± 0.005 | 1,167 → 2,328 | 1.0 → 2.0 % | 1.8 → 3.6 % | 9.2 → 18.4 % | 5.2 → 10.4 | 4.0 → 7.9 | 177 → 256 | mesh → direct sum |
| W3_POPG_pme | A100 SXM4 40GB | 59.43 → 36.98 | 1.607 ³ | 1,492 → 2,397 | 1.3 → 2.1 % | 1.7 → 2.7 % | 9.1 → 14.6 % | 5.3 → 8.5 | 3.9 → 6.3 | 242 → 311 | mesh → direct sum |
| W3_POPG_pme | H100 SXM5 | 46.37 → 26.69 | 1.737 ± 0.001 | 557 → 968 | 0.5 → 0.9 % | 1.0 → 1.7 % | 8.4 → 14.6 % | 3.9 → 6.7 | 3.6 → 6.3 | 201 → 284 | mesh → direct sum |
| W4_DOPE71k_pme | RTX 4000 SFF Ada | 118.92 → 114.15 | 1.042 ± 0.004 | 675 → 727 | 4.3 → 4.6 % | 24.6 → 25.7 % | 24.6 → 25.7 % | 7.5 → 7.8 | 7.5 → 7.8 | 208 → 216 | mesh |
| W4_DOPE71k_pme | RTX A4500 | 128.20 → 122.05 | 1.050 ± 0.000 | 529 → 558 | 3.4 → 3.6 % | 10.0 → 10.5 % | 10.0 → 10.5 % | 11.8 → 12.4 | 3.0 → 3.2 | 68 → 71 | mesh |
| W4_DOPE71k_pme | RTX 4080 | 61.49 → 56.44 | 1.089 ± 0.001 | 515 → 561 | 3.3 → 3.6 % | 18.6 → 20.3 % | 18.6 → 20.3 % | n/a | 5.7 → 6.2 | 130 → 140 | mesh |
| W4_DOPE71k_pme | V100 SXM2 | 167.38 → 152.81 | 1.095 ± 0.001 | 659 → 722 | 4.2 → 4.6 % | 5.4 → 6.0 % | 5.4 → 6.0 % | 10.7 → 11.8 | 1.7 → 1.8 | 58 → 63 | mesh |
| W4_DOPE71k_pme | A100 SXM4 40GB | 100.29 → 96.95 | 1.034 ± 0.002 | 884 → 914 | 5.6 → 5.8 % | 5.3 → 5.4 % | 5.6 → 5.8 % | 7.8 → 8.0 | 1.7 → 1.8 | 87 → 92 | mesh |
| W4_DOPE71k_pme | H100 SXM5 | 69.77 → 63.22 | 1.104 ± 0.001 | 370 → 409 | 2.4 → 2.6 % | 3.5 → 3.9 % | 5.6 → 6.2 % | 4.7 → 5.2 | 1.7 → 1.9 | 91 → 98 | mesh |
| W4_POPG71k_L_pme | RTX 4000 SFF Ada | 123.19 → 119.45 | 1.031 ± 0.002 | 634 → 665 | 3.3 → 3.5 % | 20.4 → 21.1 % | 20.4 → 21.1 % | 14.5 → 15.0 | 14.5 → 15.0 | 200 → 206 | mesh |
| W4_POPG71k_L_pme | RTX A4500 | 132.29 → 126.44 | 1.046 ± 0.001 | 510 → 534 | 2.7 → 2.8 % | 8.3 → 8.7 % | 8.3 → 8.7 % | n/a | 5.9 → 6.2 | 66 → 69 | mesh |
| W4_POPG71k_L_pme | RTX 4080 | 66.13 → 59.22 | 1.117 ± 0.008 | 479 → 535 | 2.5 → 2.8 % | 14.9 → 16.6 % | 14.9 → 16.6 % | n/a | 10.6 → 11.8 | 127 → 139 | mesh |
| W4_POPG71k_L_pme | V100 SXM2 | 169.52 → 160.77 | 1.054 ± 0.002 | 651 → 686 | 3.4 → 3.6 % | 4.6 → 4.9 % | 5.1 → 5.4 % | 15.8 → 16.6 | 3.6 → 3.8 | 60 → 62 | mesh |
| W4_POPG71k_L_pme | A100 SXM4 40GB | 106.95 → 102.64 | 1.042 ± 0.009 | 829 → 864 | 4.3 → 4.5 % | 4.2 → 4.4 % | 5.0 → 5.3 % | 11.4 → 11.9 | 3.6 → 3.7 | 85 → 90 | mesh |
| W4_POPG71k_L_pme | H100 SXM5 | 78.22 → 66.56 | 1.175 ± 0.000 | 330 → 388 | 1.7 → 2.0 % | 2.7 → 3.2 % | 5.0 → 5.9 % | 8.3 → 9.8 | 3.5 → 4.2 | 84 → 96 | mesh |
| W4_POPC_DOPE_142k_pme | RTX 4000 SFF Ada | 292.93 → 280.32 | 1.045 ± 0.000 | 309 → 328 | 4.0 → 4.2 % | 20.0 → 20.9 % | 20.0 → 20.9 % | 13.9 → 14.5 | 13.9 → 14.5 | 84 → 88 | mesh |
| W4_POPC_DOPE_142k_pme | RTX A4500 | 228.98 → 214.46 | 1.068 ± 0.000 | 308 → 332 | 4.0 → 4.3 % | 11.2 → 12.0 % | 11.2 → 12.0 % | 16.2 → 17.3 | 7.8 → 8.3 | 38 → 41 | mesh |
| W4_POPC_DOPE_142k_pme | RTX 4080 | 99.42 → 89.12 | 1.116 ± 0.000 | 318 → 356 | 4.1 → 4.6 % | 23.0 → 25.7 % | 23.0 → 25.7 % | n/a | 16.0 → 17.8 | 66 → 70 | mesh |
| W4_POPC_DOPE_142k_pme | V100 SXM2 | 257.91 → 235.19 | 1.097 ± 0.000 | 428 → 469 | 5.5 → 6.1 % | 7.1 → 7.8 % | 7.1 → 7.8 % | 14.6 → 16.0 | 4.9 → 5.4 | 32 → 34 | mesh |
| W4_POPC_DOPE_142k_pme | A100 SXM4 40GB | 164.07 → 153.40 | 1.070 ± 0.001 | 540 → 578 | 7.0 → 7.5 % | 6.4 → 6.9 % | 7.0 → 7.5 % | 10.4 → 11.2 | 4.8 → 5.2 | 45 → 47 | mesh |
| W4_POPC_DOPE_142k_pme | H100 SXM5 | 107.86 → 105.37 | 1.024 ± 0.001 | 239 → 245 | 3.1 → 3.2 % | 4.5 → 4.6 % | 4.5 → 4.6 % | 6.5 → 6.7 | 3.2 → 3.2 | 46 → 48 | mesh |
| W4_POPC_CHOL_139k_pme | RTX 4000 SFF Ada | 281.35 → 264.60 | 1.063 ± 0.001 | 322 → 346 | 3.9 → 4.2 % | 19.7 → 21.0 % | 19.7 → 21.0 % | 13.5 → 14.3 | 13.5 → 14.3 | 88 → 93 | mesh |
| W4_POPC_CHOL_139k_pme | RTX A4500 | 223.30 → 210.88 | 1.059 ± 0.000 | 313 → 334 | 3.8 → 4.0 % | 10.9 → 11.5 % | 10.9 → 11.5 % | 19.8 → 21.0 | 7.4 → 7.9 | 39 → 41 | mesh |
| W4_POPC_CHOL_139k_pme | RTX 4080 | 94.93 → 86.28 | 1.100 ± 0.012 | 334 → 368 | 4.0 → 4.4 % | 22.9 → 25.1 % | 22.9 → 25.1 % | n/a | 15.6 → 17.1 | 68 → 73 | mesh |
| W4_POPC_CHOL_139k_pme | V100 SXM2 | 248.79 → 240.40 | 1.035 ± 0.000 | 443 → 459 | 5.4 → 5.5 % | 6.9 → 7.2 % | 6.9 → 7.2 % | 16.8 → 17.4 | 4.7 → 4.9 | 34 → 35 | mesh |
| W4_POPC_CHOL_139k_pme | A100 SXM4 40GB | 163.91 → 154.21 | 1.063 ± 0.000 | 541 → 575 | 6.5 → 7.0 % | 6.1 → 6.5 % | 6.5 → 7.0 % | 13.8 → 14.7 | 4.5 → 4.7 | 46 → 48 | mesh |
| W4_POPC_CHOL_139k_pme | H100 SXM5 | 112.47 → 107.12 | 1.050 ± 0.002 | 230 → 241 | 2.8 → 2.9 % | 4.1 → 4.3 % | 4.1 → 4.3 % | 8.8 → 9.2 | 2.8 → 3.0 | 46 → 49 | mesh |

³ The rounds differ by more than 10 %, so the faster one counts: W3_POPG_pme on A100 SXM4 40GB: V77 90.8 and 59.4 µs. Clock and power still come from both rounds.

V78 handles the charges with another method in W2_SURF674_pme, W3_DOPE_pme, W3_POPG_pme. Their useful work is still counted with the method of V77.

### Table 1. Cards, medians over the 12 boxes

| Card | Clock (MHz) | TFLOPS | % of FP32 peak | ns/day per TFLOPS, RTX 4080 = 1 | % of DRAM peak | η_roof | S_norm, RTX 4080 = 1 | η with L2 | S_norm with L2, RTX 4080 = 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 4000 SFF Ada | 1,530 to 2,100 | 18.8 to 25.8 | 4.2 | 1.20 | 21.0 | 21.0 % | 1.15 | 4.2 % | 0.75 |
| RTX A4500 | 1,695 to 1,920 | 24.3 to 27.5 | 3.3 | 0.95 | 9.0 | 9.2 % | 0.49 | 9.2 % | 1.68 |
| RTX 4080 | 2,798 to 2,805 | 54.4 to 54.6 | 3.6 | 1.00 | 19.3 | 19.3 % | 1.00 | 5.7 % | 1.00 |
| V100 SXM2 | 1,530 | 15.7 | 4.6 | 1.28 | 5.8 | 7.0 % | 0.31 | 7.0 % | 1.19 |
| A100 SXM4 40GB | 1,410 | 19.5 | 6.2 | 1.63 | 5.4 | 7.0 % | 0.31 | 7.0 % | 1.04 |
| H100 SXM5 | 1,980 | 66.9 | 2.8 | 0.72 | 3.7 | 5.9 % | 0.33 | 5.9 % | 1.04 |

### Table 2. All numbers of section 5, by box and card

| Box | Card | t_step (µs) | ns/day | f_sust | TFLOPS | ns/d/TFLOPS | % FP32 | ns/d/(TB/s) | % DRAM | t_roof (µs), limit | η_roof | S_raw | S_norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | RTX 4000 SFF Ada | 47.7 | 36,234 | 1,665 | 20.5 | 1,771 | 4.7 | 129,407 | 26.3 | 12.5 DRAM | 26 % | 5.2 | 5.2 |
| W1_B_rf | RTX A4500 | 54.7 | 31,596 | 1,718 | 24.6 | 1,283 | 3.4 | 49,369 | 10.0 | 5.5 DRAM | 10 % | n/a | 2.0 |
| W1_B_rf | RTX 4080 | 21.2 | 81,664 | 2,798 | 54.4 | 1,500 | 4.0 | 113,928 | 23.2 | 4.9 DRAM | 23 % | n/a | 4.6 |
| W1_B_rf | V100 SXM2 | 56.9 | 30,364 | 1,530 | 15.7 | 1,938 | 5.2 | 33,737 | 6.9 | 3.9 DRAM | 7 % | 6.7 | 1.4 |
| W1_B_rf | A100 SXM4 40GB | 33.1 | 52,158 | 1,410 | 19.5 | 2,676 | 7.1 | 33,542 | 6.8 | 2.4 FP32 | 7 % | 9.1 | 1.4 |
| W1_B_rf | H100 SXM5 | 22.1 | 78,332 | 1,980 | 66.9 | 1,171 | 3.1 | 23,369 | 4.8 | 1.3 launch | 6 % | n/a | 1.2 |
| W1_SURF1149_rf | RTX 4000 SFF Ada | 53.4 | 32,372 | 1,721 | 21.1 | 1,531 | 4.1 | 115,613 | 23.6 | 12.6 DRAM | 24 % | 7.5 | 7.5 |
| W1_SURF1149_rf | RTX A4500 | 61.8 | 27,948 | 1,755 | 25.2 | 1,111 | 3.0 | 43,668 | 8.9 | 5.5 DRAM | 9 % | n/a | 2.8 |
| W1_SURF1149_rf | RTX 4080 | 24.2 | 71,464 | 2,798 | 54.4 | 1,313 | 3.5 | 99,699 | 20.3 | 4.9 DRAM | 20 % | n/a | 6.4 |
| W1_SURF1149_rf | V100 SXM2 | 67.5 | 25,604 | 1,530 | 15.7 | 1,634 | 4.4 | 28,449 | 5.8 | 3.9 DRAM | 6 % | 7.8 | 1.8 |
| W1_SURF1149_rf | A100 SXM4 40GB | 38.0 | 45,426 | 1,410 | 19.5 | 2,331 | 6.3 | 29,213 | 6.0 | 2.4 FP32 | 6 % | 12.9 | 2.0 |
| W1_SURF1149_rf | H100 SXM5 | 25.5 | 67,712 | 1,980 | 66.9 | 1,012 | 2.7 | 20,200 | 4.1 | 1.3 launch | 5 % | 9.4 | 1.6 |
| W2_SURF102_pme | RTX 4000 SFF Ada | 59.3 | 29,155 | 1,718 | 21.1 | 1,381 | 4.4 | 104,124 | 21.3 | 12.6 DRAM | 21 % | 17.0 | 17.0 |
| W2_SURF102_pme | RTX A4500 | 65.1 | 26,532 | 1,732 | 24.8 | 1,069 | 3.4 | 41,456 | 8.5 | 5.5 DRAM | 8 % | 26.8 | 6.8 |
| W2_SURF102_pme | RTX 4080 | 27.9 | 61,980 | 2,798 | 54.4 | 1,139 | 3.7 | 86,468 | 17.7 | 4.9 DRAM | 18 % | n/a | 14.1 |
| W2_SURF102_pme | V100 SXM2 | 77.5 | 22,294 | 1,530 | 15.7 | 1,423 | 4.6 | 24,771 | 5.1 | 5.8 launch | 7 % | 30.8 | 6.0 |
| W2_SURF102_pme | A100 SXM4 40GB | 44.8 | 38,580 | 1,410 | 19.5 | 1,979 | 6.4 | 24,810 | 5.1 | 3.6 launch | 8 % | 20.5 | 6.4 |
| W2_SURF102_pme | H100 SXM5 | 29.7 | 58,201 | 1,980 | 66.9 | 870 | 2.8 | 17,363 | 3.6 | 2.6 launch | 9 % | 15.5 | 7.0 |
| W2_SURF674_pme | RTX 4000 SFF Ada | 98.6 | 17,520 | 1,725 | 21.2 | 827 | 3.9 | 62,572 | 21.1 | 20.8 DRAM | 21 % | 15.7 | 15.7 |
| W2_SURF674_pme | RTX A4500 | 100.8 | 17,138 | 1,740 | 24.9 | 687 | 3.3 | 26,778 | 9.0 | 9.1 DRAM | 9 % | 25.3 | 6.7 |
| W2_SURF674_pme | RTX 4080 | 44.3 | 38,989 | 2,805 | 54.6 | 714 | 3.4 | 54,393 | 18.3 | 8.1 DRAM | 18 % | n/a | 13.6 |
| W2_SURF674_pme | V100 SXM2 | 112.3 | 15,393 | 1,530 | 15.7 | 982 | 4.7 | 17,103 | 5.8 | 8.7 launch | 8 % | 24.6 | 5.8 |
| W2_SURF674_pme | A100 SXM4 40GB | 68.2 | 25,345 | 1,410 | 19.5 | 1,300 | 6.2 | 16,299 | 5.5 | 5.4 launch | 8 % | 18.3 | 5.9 |
| W2_SURF674_pme | H100 SXM5 | 41.3 | 41,820 | 1,980 | 66.9 | 625 | 3.0 | 12,476 | 4.2 | 3.9 launch | 9 % | 13.3 | 7.0 |
| W2_SURF1033x2_180k | RTX 4000 SFF Ada | 209.3 | 4,129 | 1,620 | 19.9 | 207 | 4.2 | 14,746 | 19.6 | 41.0 DRAM | 20 % | 34.2 | 34.2 |
| W2_SURF1033x2_180k | RTX A4500 | 190.4 | 4,538 | 1,755 | 25.2 | 180 | 3.7 | 7,091 | 9.4 | 17.9 DRAM | 9 % | n/a | 16.5 |
| W2_SURF1033x2_180k | RTX 4080 | 74.2 | 11,643 | 2,805 | 54.6 | 213 | 4.4 | 16,243 | 21.6 | 16.0 DRAM | 22 % | n/a | 37.7 |
| W2_SURF1033x2_180k | V100 SXM2 | 220.8 | 3,913 | 1,530 | 15.7 | 250 | 5.1 | 4,348 | 5.8 | 12.8 DRAM | 6 % | 27.5 | 10.1 |
| W2_SURF1033x2_180k | A100 SXM4 40GB | 137.9 | 6,264 | 1,410 | 19.5 | 321 | 6.6 | 4,028 | 5.4 | 9.1 FP32 | 7 % | 20.1 | 11.5 |
| W2_SURF1033x2_180k | H100 SXM5 | 95.0 | 9,095 | 1,980 | 66.9 | 136 | 2.8 | 2,713 | 3.6 | 3.9 launch | 4 % | 13.2 | 7.2 |
| W3_SC_SURF1319_23k | RTX 4000 SFF Ada | 31.9 | 54,254 | 1,920 | 23.6 | 2,300 | 2.8 | 193,765 | 13.5 | 4.3 DRAM | 14 % | 11.7 | 11.7 |
| W3_SC_SURF1319_23k | RTX A4500 | 34.7 | 49,784 | 1,830 | 26.2 | 1,898 | 2.3 | 77,787 | 5.4 | 1.9 DRAM | 5 % | n/a | 4.7 |
| W3_SC_SURF1319_23k | RTX 4080 | 18.2 | 94,789 | 2,805 | 54.6 | 1,737 | 2.1 | 132,239 | 9.2 | 1.7 DRAM | 9 % | n/a | 8.0 |
| W3_SC_SURF1319_23k | V100 SXM2 | 53.1 | 32,518 | 1,530 | 15.7 | 2,076 | 2.6 | 36,131 | 2.5 | 2.9 launch | 5 % | 8.1 | 4.7 |
| W3_SC_SURF1319_23k | A100 SXM4 40GB | 31.1 | 55,634 | 1,410 | 19.5 | 2,854 | 3.5 | 35,778 | 2.5 | 1.8 launch | 6 % | 14.6 | 5.0 |
| W3_SC_SURF1319_23k | H100 SXM5 | 22.8 | 75,657 | 1,980 | 66.9 | 1,131 | 1.4 | 22,571 | 1.6 | 1.3 launch | 6 % | 9.7 | 4.9 |
| W3_DOPE_pme | RTX 4000 SFF Ada | 45.8 | 37,729 | 1,916 | 23.5 | 1,603 | 2.5 | 134,747 | 16.0 | 7.3 DRAM | 16 % | 4.9 | 4.9 |
| W3_DOPE_pme | RTX A4500 | 44.4 | 38,884 | 1,845 | 26.4 | 1,470 | 2.3 | 60,756 | 7.2 | 3.6 launch | 8 % | 6.4 | 2.5 |
| W3_DOPE_pme | RTX 4080 | 24.5 | 70,559 | 2,805 | 54.6 | 1,293 | 2.0 | 98,437 | 11.7 | 3.3 launch | 13 % | n/a | 4.1 |
| W3_DOPE_pme | V100 SXM2 | 54.0 | 31,988 | 1,530 | 15.7 | 2,042 | 3.2 | 35,542 | 4.2 | 8.7 launch | 16 % | 8.1 | 4.9 |
| W3_DOPE_pme | A100 SXM4 40GB | 45.3 | 38,137 | 1,410 | 19.5 | 1,957 | 3.1 | 24,526 | 2.9 | 5.4 launch | 12 % | 5.7 | 3.6 |
| W3_DOPE_pme | H100 SXM5 | 28.4 | 60,952 | 1,980 | 66.9 | 911 | 1.4 | 18,184 | 2.2 | 3.9 launch | 14 % | 4.4 | 4.2 |
| W3_POPG_pme | RTX 4000 SFF Ada | 32.2 | 53,581 | 2,100 | 25.8 | 2,076 | 1.8 | 191,362 | 17.1 | 5.5 DRAM | 17 % | 7.4 | 7.4 |
| W3_POPG_pme | RTX A4500 | 32.6 | 53,055 | 1,920 | 27.5 | 1,928 | 1.7 | 82,898 | 7.4 | 3.6 launch | 11 % | 10.8 | 4.8 |
| W3_POPG_pme | RTX 4080 | 21.1 | 81,702 | 2,805 | 54.6 | 1,497 | 1.3 | 113,982 | 10.2 | 3.3 launch | 16 % | n/a | 6.7 |
| W3_POPG_pme | V100 SXM2 | 47.4 | 36,479 | 1,530 | 15.7 | 2,328 | 2.0 | 40,532 | 3.6 | 8.7 launch | 18 % | 10.4 | 7.9 |
| W3_POPG_pme | A100 SXM4 40GB | 37.0 | 46,728 | 1,410 | 19.5 | 2,397 | 2.1 | 30,050 | 2.7 | 5.4 launch | 15 % | 8.5 | 6.3 |
| W3_POPG_pme | H100 SXM5 | 26.7 | 64,743 | 1,980 | 66.9 | 968 | 0.9 | 19,315 | 1.7 | 3.9 launch | 15 % | 6.7 | 6.3 |
| W4_DOPE71k_pme | RTX 4000 SFF Ada | 114.2 | 15,138 | 1,695 | 20.8 | 727 | 4.6 | 54,064 | 25.7 | 29.3 DRAM | 26 % | 7.8 | 7.8 |
| W4_DOPE71k_pme | RTX A4500 | 122.0 | 14,158 | 1,770 | 25.4 | 558 | 3.6 | 22,122 | 10.5 | 12.8 DRAM | 11 % | 12.4 | 3.2 |
| W4_DOPE71k_pme | RTX 4080 | 56.4 | 30,617 | 2,805 | 54.6 | 561 | 3.6 | 42,713 | 20.3 | 11.5 DRAM | 20 % | n/a | 6.2 |
| W4_DOPE71k_pme | V100 SXM2 | 152.8 | 11,308 | 1,530 | 15.7 | 722 | 4.6 | 12,565 | 6.0 | 9.1 DRAM | 6 % | 11.8 | 1.8 |
| W4_DOPE71k_pme | A100 SXM4 40GB | 97.0 | 17,824 | 1,410 | 19.5 | 914 | 5.8 | 11,462 | 5.4 | 5.7 FP32 | 6 % | 8.0 | 1.8 |
| W4_DOPE71k_pme | H100 SXM5 | 63.2 | 27,333 | 1,980 | 66.9 | 409 | 2.6 | 8,154 | 3.9 | 3.9 launch | 6 % | 5.2 | 1.9 |
| W4_POPG71k_L_pme | RTX 4000 SFF Ada | 119.5 | 14,466 | 1,770 | 21.7 | 665 | 3.5 | 51,665 | 21.1 | 25.2 DRAM | 21 % | 15.0 | 15.0 |
| W4_POPG71k_L_pme | RTX A4500 | 126.4 | 13,667 | 1,785 | 25.6 | 534 | 2.8 | 21,354 | 8.7 | 11.0 DRAM | 9 % | n/a | 6.2 |
| W4_POPG71k_L_pme | RTX 4080 | 59.2 | 29,179 | 2,805 | 54.6 | 535 | 2.8 | 40,708 | 16.6 | 9.8 DRAM | 17 % | n/a | 11.8 |
| W4_POPG71k_L_pme | V100 SXM2 | 160.8 | 10,748 | 1,530 | 15.7 | 686 | 3.6 | 11,943 | 4.9 | 8.7 launch | 5 % | 16.6 | 3.8 |
| W4_POPG71k_L_pme | A100 SXM4 40GB | 102.6 | 16,836 | 1,410 | 19.5 | 864 | 4.5 | 10,827 | 4.4 | 5.4 launch | 5 % | 11.9 | 3.7 |
| W4_POPG71k_L_pme | H100 SXM5 | 66.6 | 25,962 | 1,980 | 66.9 | 388 | 2.0 | 7,745 | 3.2 | 3.9 launch | 6 % | 9.8 | 4.2 |
| W4_POPC_DOPE_142k_pme | RTX 4000 SFF Ada | 280.3 | 6,164 | 1,530 | 18.8 | 328 | 4.2 | 22,016 | 20.9 | 58.6 DRAM | 21 % | 14.5 | 14.5 |
| W4_POPC_DOPE_142k_pme | RTX A4500 | 214.5 | 8,057 | 1,695 | 24.3 | 332 | 4.3 | 12,590 | 12.0 | 25.6 DRAM | 12 % | 17.3 | 8.3 |
| W4_POPC_DOPE_142k_pme | RTX 4080 | 89.1 | 19,390 | 2,798 | 54.4 | 356 | 4.6 | 27,050 | 25.7 | 22.9 DRAM | 26 % | n/a | 17.8 |
| W4_POPC_DOPE_142k_pme | V100 SXM2 | 235.2 | 7,347 | 1,530 | 15.7 | 469 | 6.1 | 8,164 | 7.8 | 18.2 DRAM | 8 % | 16.0 | 5.4 |
| W4_POPC_DOPE_142k_pme | A100 SXM4 40GB | 153.4 | 11,265 | 1,410 | 19.5 | 578 | 7.5 | 7,244 | 6.9 | 11.5 FP32 | 7 % | 11.2 | 5.2 |
| W4_POPC_DOPE_142k_pme | H100 SXM5 | 105.4 | 16,399 | 1,980 | 66.9 | 245 | 3.2 | 4,892 | 4.6 | 4.9 DRAM | 5 % | 6.7 | 3.2 |
| W4_POPC_CHOL_139k_pme | RTX 4000 SFF Ada | 264.6 | 6,531 | 1,538 | 18.9 | 346 | 4.2 | 23,324 | 21.0 | 55.5 DRAM | 21 % | 14.3 | 14.3 |
| W4_POPC_CHOL_139k_pme | RTX A4500 | 210.9 | 8,194 | 1,710 | 24.5 | 334 | 4.0 | 12,803 | 11.5 | 24.3 DRAM | 12 % | 21.0 | 7.9 |
| W4_POPC_CHOL_139k_pme | RTX 4080 | 86.3 | 20,028 | 2,798 | 54.4 | 368 | 4.4 | 27,941 | 25.1 | 21.7 DRAM | 25 % | n/a | 17.1 |
| W4_POPC_CHOL_139k_pme | V100 SXM2 | 240.4 | 7,188 | 1,530 | 15.7 | 459 | 5.5 | 7,987 | 7.2 | 17.3 DRAM | 7 % | 17.4 | 4.9 |
| W4_POPC_CHOL_139k_pme | A100 SXM4 40GB | 154.2 | 11,205 | 1,410 | 19.5 | 575 | 7.0 | 7,206 | 6.5 | 10.7 FP32 | 7 % | 14.7 | 4.7 |
| W4_POPC_CHOL_139k_pme | H100 SXM5 | 107.1 | 16,131 | 1,980 | 66.9 | 241 | 2.9 | 4,812 | 4.3 | 4.6 DRAM | 4 % | 9.2 | 3.0 |

### Table 3. η with the L2 cache taken into account

The DRAM limit is left out where the lists and coordinates of the pair kernels fit into the L2 cache. In brackets: share of the step that these data need
at the peak of the DRAM where they do not fit.

| Box | MB per step | RTX 4000 SFF Ada | RTX A4500 | RTX 4080 | V100 SXM2 | A100 SXM4 40GB | H100 SXM5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | 11.2 | 5 % FP32 | 10 % DRAM (32 %) | 5 % launch | 7 % DRAM (22 %) | 7 % FP32 | 6 % launch |
| W1_SURF1149_rf | 11.3 | 4 % FP32 | 9 % DRAM (29 %) | 5 % launch | 6 % DRAM (19 %) | 6 % FP32 | 5 % launch |
| W2_SURF102_pme | 11.2 | 4 % FP32 | 8 % DRAM (27 %) | 8 % launch | 7 % launch (16 %) | 8 % launch | 9 % launch |
| W2_SURF674_pme | 18.1 | 4 % FP32 | 9 % DRAM (28 %) | 7 % launch | 8 % launch (18 %) | 8 % launch | 9 % launch |
| W2_SURF1033x2_180k | 32.1 | 4 % FP32 | 9 % DRAM (26 %) | 4 % launch | 6 % DRAM (16 %) | 7 % FP32 | 4 % launch |
| W3_SC_SURF1319_23k | 4.7 | 4 % launch | 3 % launch | 6 % launch | 5 % launch | 6 % launch | 6 % launch |
| W3_DOPE_pme | 5.4 | 8 % launch | 8 % launch | 13 % launch | 16 % launch | 12 % launch | 14 % launch |
| W3_POPG_pme | 3.4 | 11 % launch | 11 % launch | 16 % launch | 18 % launch | 15 % launch | 15 % launch |
| W4_DOPE71k_pme | 17.7 | 5 % FP32 | 11 % DRAM (23 %) | 6 % launch | 6 % DRAM (13 %) | 6 % FP32 | 6 % launch |
| W4_POPG71k_L_pme | 16.1 | 3 % FP32 | 9 % DRAM (20 %) | 6 % launch | 5 % launch (11 %) | 5 % launch | 6 % launch |
| W4_POPC_DOPE_142k_pme | 34.3 | 4 % FP32 | 12 % DRAM (25 %) | 5 % FP32 | 8 % DRAM (16 %) | 7 % FP32 | 4 % launch |
| W4_POPC_CHOL_139k_pme | 32.8 | 4 % FP32 | 12 % DRAM (24 %) | 4 % FP32 | 7 % DRAM (15 %) | 7 % FP32 | 4 % launch |

### Table 4. Energy and cost

Per watt under load where it was measured; otherwise a lower bound (≥) with the power limit of the card.

| Box | RTX 4000 SFF Ada (ns/day per W) | RTX A4500 (ns/day per W) | RTX 4080 (ns/day per W) | RTX 4080 (ns/day per $/h) | V100 SXM2 (ns/day per W) | A100 SXM4 40GB (ns/day per W) | H100 SXM5 (ns/day per W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | 516 at 70 W | 159 at 199 W | 324 at 252 W | 371,198 | 149 at 203 W | 242 at 215 W | 248 at 316 W |
| W1_SURF1149_rf | 461 at 70 W | 140 at 199 W | 302 at 237 W | 324,836 | 135 at 189 W | 225 at 202 W | 229 at 296 W |
| W2_SURF102_pme | 415 at 70 W | 133 at 199 W | 278 at 223 W | 281,727 | 120 at 185 W | 194 at 199 W | 199 at 293 W |
| W2_SURF674_pme | 250 at 70 W | 86 at 199 W | 164 at 237 W | 177,223 | 76 at 203 W | 120 at 210 W | 133 at 315 W |
| W2_SURF1033x2_180k | 59 at 70 W | 23 at 199 W | 48 at 240 W | 52,921 | 22 at 179 W | 29 at 213 W | 29 at 308 W |
| W3_SC_SURF1319_23k | 772 at 70 W | 250 at 199 W | 501 at 189 W | 430,858 | 217 at 150 W | 330 at 168 W | 312 at 243 W |
| W3_DOPE_pme | 535 at 70 W | 196 at 199 W | 356 at 198 W | 320,725 | 180 at 177 W | 227 at 168 W | 238 at 256 W |
| W3_POPG_pme | 763 at 70 W | 276 at 192 W | 589 at 139 W | 371,373 | 256 at 142 W | 311 at 150 W | 284 at 228 W |
| W4_DOPE71k_pme | 216 at 70 W | 71 at 199 W | 140 at 218 W | 139,166 | 63 at 181 W | 92 at 195 W | 98 at 279 W |
| W4_POPG71k_L_pme | 206 at 70 W | 69 at 199 W | 139 at 209 W | 132,633 | 62 at 173 W | 90 at 188 W | 96 at 270 W |
| W4_POPC_DOPE_142k_pme | 88 at 70 W | 41 at 199 W | 70 at 278 W | 88,134 | 34 at 213 W | 47 at 240 W | 48 at 345 W |
| W4_POPC_CHOL_139k_pme | 93 at 70 W | 41 at 199 W | 73 at 276 W | 91,036 | 35 at 203 W | 48 at 234 W | 49 at 332 W |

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
