# V77 and V78: how much of each GPU do they use?

V78 RC4 `59f7d948c943` against V77 `65c7397eff0e`, 12 benchmark boxes, 6 cards, 2026-12-24. Metrics as in SPEC-08, section 5. The [V77 baseline](GPU_NORMALIZED_EFFICIENCY_BASELINE_V77.md) describes how the work was counted; this page only describes what is different. It replaces the pages for RC2 (`41f4f44f7c97`) and RC3 (`c87e07ed922d`), which were not released.

## Result

**V78 is faster than V77 on all six cards: 1.24 times on the H100, 1.22 on the V100, 1.19 on the RTX 4080, 1.17 on the A100, 1.15 on the A4500 and 1.07 on the SFF Ada** (geometric mean over 12 boxes, steps alone). All 576 runs of V77 and V78 used the intended path and ended without failure flags.

Speedup by kind of box (geometric means):

| Boxes | RTX 4080 | H100 | A100 | V100 | A4500 | SFF Ada |
|---|---:|---:|---:|---:|---:|---:|
| Few charges: SURF102, SURF674, DOPE 18k, POPG 10k | 1.42 | 1.61 | 1.43 | 1.63 | 1.37 | 1.14 |
| Large charged membranes, 69k to 142k beads (4) | 1.11 | 1.09 | 1.04 | 1.07 | 1.06 | 1.04 |
| No charges: B, SURF1149, SC 23k | 1.09 | 1.12 | 1.10 | 1.05 | 1.05 | 1.03 |
| SURF1033x2, 180k beads | 0.97 | 1.03 | 1.00 | 0.99 | 1.03 | 1.00 |
| **All 12** | **1.19** | **1.24** | **1.17** | **1.22** | **1.15** | **1.07** |

- **The largest gains come from fewer launches.** The four boxes with few charges need 190 to 195 launches per 50 steps instead of 404 to 439. Three of them are faster although the direct sum needs more arithmetic than the mesh.
- **69 of 72 pairs are faster.** The other three are 0.7 to 2.9 % slower: B on the V100 and SURF1033x2 on the RTX 4080 and the V100.
- **The A4500 and the SFF Ada gain less.** They are held back by their power limit: with V78 they reach at least 98 % of it in 11 and 12 of 12 boxes. The other four cards stay at 88 % or less.
- **The H100 gains the most, but the RTX 4080 is still faster** in 11 of 12 boxes. A step takes 14 % longer on the H100 on average. It uses only 2.8 % of its FP32 peak (median), and in 10 of 12 boxes the launches set its ceiling, not arithmetic or memory.
- **The A100 pays off in large boxes.** With V78 it is 1.2 to 1.9 times as fast as the SFF Ada in the boxes with 67k beads or more, about equal in DOPE 18k (1.02), faster in SC 23k (1.05) and slower in POPG 10k (0.89).
- **There is still room.** V78 reaches 6 to 21 % of the simple ceiling (`η_roof`, medians by card), or 4 to 9 % if the L2 cache is taken into account.
- **Per watt**, V78 gives 6 to 14 % more ns/day (geometric mean over the boxes, by card). The RC2 page said 12 to 24 %: that was the ratio of two medians, which overstates it.

## What changed from V77 to V78

| Part of the step | Change | Boxes it affects here |
|---|---|---|
| Charges, few of them | Direct sum in one launch instead of a mesh with five, up to about 1,570 charges in a cubic box | SURF674, DOPE 18k and POPG 10k change the method. SURF102 used the direct sum before and gets the faster kernel |
| End of the step | Update with constraints, kinetic energies and coupling in one launch; without charges also the bonded forces | All except B. Little effect in SURF1033x2, which couples only every 10th step |
| Lists of the LJ kernel | Number of bricks and steps per list are chosen together for each card, which gives fewer and fuller bricks | The four large membranes on the RTX 4080; DOPE 71k and POPC/DOPE 142k on the V100; none on the other four cards |
| Update beside the molecules | Fewer and larger thread blocks: one per SM on the RTX 4080, V100, A100 and H100, two on the A4500 and the SFF Ada | B |
| Pressure steps | Three sums instead of six for LJ and charges | All boxes at constant pressure |
| Safety | 32 instead of 24 rows per list group, evenly filled sort columns, clean stop when a run blows up | No gain in speed; the columns cost about 0.1 µs per step (ATLAS, RTX 4080) |
| Safety of boxes that are mostly water (new in RC4) | Fewer surfactant beads per brick, see the next section | More bricks in SURF1033x2 on the SFF Ada (192 → 240) |
| Mesh after a plan renewal | Charges sorted once per neighbor search again, see "A speed bug" below | None: no V78 run with the mesh renewed its plan here |

Read from the log lines of these runs (launches: nodes of the recorded graph of 50 steps):

| Box | Launches per 50 steps | LJ bricks, RTX 4080 | H100 | A100 | V100 | A4500 | SFF Ada |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | 133 | 76 | 132 | 108 | 80 | 112 | 96 |
| W1_SURF1149_rf | 203 → 136 | 76 | 132 | 108 | 80 | 112 | 96 |
| W2_SURF102_pme | 404 → 190 | 76 | 132 | 108 | 80 | 112 | 96 |
| W2_SURF674_pme | 416 → 190 | 152 | 132 | 108 | 160 | 112 | 144 |
| W2_SURF1033x2_180k | 445 → 432 | 228 | 264 | 216 | 240 | 224 | 192 → 240 |
| W3_SC_SURF1319_23k | 224 → 139 | 76 | 132 | 108 | 80 | 56 | 48 |
| W3_DOPE_pme | 417 → 192 | 76 | 132 | 108 | 80 | 56 | 48 |
| W3_POPG_pme | 439 → 195 | 76 | 132 | 108 | 80 | 56 | 48 |
| W4_DOPE71k_pme | 417 → 390 | 152 → 76 | 132 | 108 | 160 → 80 | 112 | 96 |
| W4_POPG71k_L_pme | 439 → 393 | 152 → 76 | 132 | 108 | 80 | 112 | 96 |
| W4_POPC_DOPE_142k_pme | 417 → 390 | 228 → 152 | 264 | 216 | 240 → 160 | 168 | 192 |
| W4_POPC_CHOL_139k_pme | 439 → 393 | 228 → 152 | 264 | 216 | 160 | 168 | 192 |

## What RC4 changes against RC3

**RC4 is RC3 with one new rule for cutting surfactant boxes into bricks.** With RC3 the micelles of some dense boxes could need more than the 64 row groups of a brick. The run then stops; it never computes with wrong forces (ORION, ATLAS). No GPU code changed.

- **Which boxes:** at least two thirds water and more than 480 beads per brick. Here these are B, SURF1149, SURF102, SURF674 and SURF1033x2, on all six cards.
- **What the rule does:** when the box is cut, a surfactant bead counts 1.9 or 2.3 times as much as a water bead. RC3 could also choose 1.0 to 1.6. Bricks are also filled to at most 84 % as long as the molecules are spread out in the water, or if their micelles are dense.

Speedup against V77 with RC3 and with RC4, each measured in its own session (**bold**: RC4 uses more bricks than RC3):

| Box | RTX 4080 | H100 | A100 | V100 | A4500 | SFF Ada |
|---|---:|---:|---:|---:|---:|---:|
| B | 1.05 → 1.05 | 1.02 → 1.06 | 1.04 → 1.04 | 0.99 → 0.99 | 1.01 → 1.01 | 1.02 → 1.02 |
| SURF1149 | 1.11 → 1.10 | 1.16 → 1.15 | 1.11 → 1.10 | 1.06 → 1.06 | 1.05 → 1.06 | 1.03 → 1.03 |
| SURF102 | 1.45 → 1.46 | 1.61 → 1.60 | 1.49 → 1.48 | 1.29 → 1.30 | 1.29 → 1.29 | 1.21 → 1.19 |
| SURF674 | 1.21 → 1.23 | 1.51 → 1.50 | 1.34 → 1.33 | 1.43 → 1.43 | 1.16 → 1.16 | 1.05 → 1.04 |
| SURF1033x2 | 1.03 → 0.97 | 1.03 → 1.03 | 1.00 → 1.00 | 0.99 → 0.99 | 1.04 → 1.03 | **1.03 → 1.00** |
| The other seven (geometric mean) | 1.21 → 1.21 | 1.24 → 1.24 | 1.17 → 1.17 | 1.28 → 1.28 | 1.18 → 1.18 | 1.08 → 1.07 |

- **Number of bricks:** it changes in one of these 30 pairs: SURF1033x2 on the SFF Ada, 192 → 240.
- **Speed:** averaged over the five boxes, the speedup changes by -1.2 to +0.5 %, depending on the card. Single values differ by up to 2.7 % between the sessions even in the seven other boxes, which RC4 cuts exactly like RC3. Three values change by more in the table: SURF1033x2 on the RTX 4080 (-5.3 %), SURF1033x2 on the SFF Ada (-3.0 %) and B on the H100 (+3.4 %).
- **Not measured here:** a start with molecules spread out in the water. Some boxes then get one more brick per SM until the first checkpoint, and the LJ kernel needs an estimated 11 to 15 % longer (ORION, ATLAS). All five boxes here start with micelles.

## How to read the tables

- **Same yardstick for both versions.** `t_roof` depends only on the card and the box. V77 and V78 are therefore measured against the same useful work, and a higher `η_roof` always means a faster step.
- **Three boxes change the method for the charges.** Their useful work is still counted with V77's mesh. The direct sum needs more arithmetic but fewer launches: 1.2 times the counted work in SURF674, 1.9 times in DOPE 18k, 2.0 times in POPG 10k. In these boxes the cards are busier by that factor than the column "FP32 peak" says.
- **Time per step** comes from the steps alone, for both versions and on all cards. Two rounds, the second in reverse order; the tables use their average. If the rounds of one version differ by more than 10 %, the faster one counts (mark ³, here in no row). All other rounds are at most 2 % apart. The time per step is the difference between a long and a short run, divided by the steps.
- **Two rows are decided by hand.**
  - **SURF1033x2 on the RTX 4080, V78:** in the first round the short run was disturbed (0.53 s in the graph instead of 0.19 s). That makes the difference too small and the round look too fast (65.9 µs per step), so only the second round counts (78.2 µs). The long runs alone put V78 1.7 % behind V77 there, the table shows 2.9 %.
  - **POPG 10k on the SFF Ada, V77:** V77 renewed its plan in both rounds and took 65.7 and 75.2 µs per step (see "A speed bug"), so its full speed was not measured. The table uses V77's runs from the RC3 session with the same image, input and kind of card: 41.7 µs in both rounds.
- **Clock and power** were recorded under load, ten times per second.
- **Bead counts** from the logs, virtual sites included: B 67,566, SURF1149 67,704, SURF102 67,683, SURF674 91,300, SURF1033x2 180,476, SC 23k 23,210 (1,920 of them virtual sites), DOPE 18k 17,798, POPG 10k 9,839 (360 of them virtual sites), DOPE 71k 71,192, POPG 71k 71,224 (2,560 of them virtual sites), POPC/DOPE 142k 142,384, POPC/CHOL 139k 139,544 (4,080 of them virtual sites).
- **Launch time of the A100 and the H100:** 1.8 and 1.3 µs, measured like on the other cards, from kernel traces of V76.1b.
- **"With L2"** uses the list sizes of V77. Those of V78 are not included.

## Stock reference

- **`S_raw`: use this one for "how many times faster than stock".** It compares with stock on the same kind of card. Stock does not depend on V78, so no new stock runs were made for RC4. The runs for the A100 and the H100 come from the RC3 session, those for the SFF Ada, the A4500 and the V100 from the RC2 session, all of 2026-12-24, with the same run inputs and on the same kind of node. On the A4500 node other jobs used the CPU at the same time, so only 7 of 12 boxes have a usable value there. On the H100 it is 11 of 12: in B the two stock rounds took 205 and 174 µs. There is no value for the RTX 4080, because there is no clean stock run on a Linux host with this card.
- **`S_norm`: only the ratio between two cards or two versions means something, not its level.** The formula assumes that stock gets faster with the memory bandwidth of the card. It doesn't, because stock also depends on the CPU. On the V100 node (900 GB/s) it is 1.1 to 2.4 times slower than on the SFF Ada node (280 GB/s) in 10 of 12 boxes. The H100 has 12 times the bandwidth of the SFF Ada, but stock is only 2.6 times faster there on average. For the same RTX 4080 runs, the median of `S_norm` is 9.9 with stock from the SFF Ada node, 46 with stock from the V100 node and 30 with stock from the H100 node.
- **Reference used here: stock on the SFF Ada**, as on the pages for RC2 and RC3 and with the same runs. It is clean in all 12 boxes (rounds within 1.1 %). With the separate stock run on another SFF Ada node (8 real cores, clean in 11 boxes) the median on the RTX 4080 would be 9.4 instead of 9.9.
- **Threads:** as many as real cores, that is 6 on the SFF Ada, 8 on the A4500, the A100 and the H100, and 10 on the V100, with about 10 s per round and two rounds. On the V77 page stock had 4 threads on all cards, and `S_norm` used our RTX 4080 under WSL2. So `S_raw` and `S_norm` of the two pages can't be compared.

## A speed bug of V77, fixed in V78

**In V77, a run with the mesh becomes slower once its box has grown by 3 %, and stays slower until it writes its next checkpoint** (by default every 15 minutes). The results stay correct, only the speed suffers. The fix came with RC3 (SOLIS, `03f3a9df45fb`) and is part of RC4.

- **Cause:** when a box length exceeds that of the TPR by 3 %, the engine renews the plan of the mesh. From then on V77 sorts the charges and rebuilds their lists in every step, instead of only after a neighbor search. Writing a checkpoint rebuilds the whole engine and ends this state. The fix is one line of host code.
- **How much it costs:** two V77 runs of POPG 10k in the RC2 session took 129.8 instead of 94.3 µs per step on the V100, and 65.0 instead of 40.9 µs on the SFF Ada. In the RC3 session one took 90.8 instead of 59.4 µs on the A100. These are averages over the run, including the part before the renewal.
- **Checked on GPUs (LYRA):** a DOPE membrane whose plan is renewed at step 200. RC2 needed 488 and 483 launches per 50 steps afterwards instead of 390 and 385 (RTX 4080). RC3 stays at 390 and 385 on all six cards, and a run with graphs ends in the same bits as one without. RC4 passes the same test on all six cards.
- **V77 in production:** affected are boxes with the mesh at constant pressure, if they grow by more than 3 %. Until they run on V78, a shorter checkpoint interval (`-cpt`) limits the loss.
- **Both rounds of one V77 pair were hit:** POPG 10k on the SFF Ada, where V77 took 65.7 and 75.2 instead of 41.7 µs per step. V77's full speed is taken from the RC3 session there. Against V77 as it ran here, V78 is 2.01 and 2.30 times as fast.
- **With the direct sum a renewal costs nothing:** V78 renewed its plan in POPG 10k on the SFF Ada (32.80 µs per step in that round, 32.70 in the other).

## What is not settled yet

- **How well the numbers repeat.** RC3 and RC4 do the same work in the seven boxes that the new rule does not cover, and all six cards were measured with both on the same day. The average speedup of a card over these seven changed by at most 0.006. A single speedup changed by at most 0.1 % on the A4500, 0.8 % on the V100, 1.5 % on the SFF Ada, 1.6 % on the A100, 2.2 % on the H100 and 2.7 % on the RTX 4080. The RTX 4080 runs under WSL2, and other programs use its host.
- **B gains 5.8 % on the H100, 5.4 % on the RTX 4080, 4.4 % on the A100, 1.8 % on the SFF Ada and 1.0 % on the A4500, and it is 1.2 % slower on the V100.** The new rule for the thread blocks was measured on the RTX 4080 only. A short kernel benchmark on a V100 would show whether another number of blocks is better there.
- **One start frame per box.** ATLAS saw differences of -2.5 to +2.1 % between two ways to cut the same box into bricks, so single speedups within about 3 % of 1 are not certain.
- **L2 cache.** Table 3 uses the list sizes of V77. The DRAM traffic itself has still not been measured.
- **RTX 4070 Ti SUPER.** Ready in the script, no measurement yet.

## Repeat it

```
gpu_roofline_scorecard.py --bench bench_local_4080.json bench_euler_h100.json bench_euler_a100.json bench_expanse_v100.json bench_euler_a4500.json bench_euler_vanlehn.json \
  stock/bench_*.json --stock euler_vanlehn --work work_atlas.csv work_solis.csv work_kira.csv --lists lists_atlas.csv --telemetry telemetry_load.json \
  --out-md THIS_FILE --out-json scorecard_v78.json
```

The files `bench_*.json` are copies of NOVA's files in `bench/`, written by `prepare.py`. They differ from the originals only in the two rows decided by hand, where the entry `by_hand` keeps the original values.

Engine runs of the RC4 session (NOVA), SHA-256: `local_4080` fe3ce50b8929, `euler_h100` d2e66aef1fa5, `euler_a100` 6d0cbe28c1a2, `expanse_v100` a299bcc28920, `euler_a4500` 4dc97cabe728, `euler_vanlehn` b71047f20966. Stock runs alone in `stock/` (written by `stock_only.py`), from the RC3 session for `euler_a100` and `euler_h100`, else from the RC2 session: `euler_a100` b1635b678aeb, `euler_h100` f89197f77be8, `euler_vanlehn` 507101ba0643, `euler_a4500` cc148e00981c, `expanse_v100_stock` 5e567b83f954, `linux_stock` d5576ad0445d.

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
| RTX 4000 SFF Ada | 12 | 1.065 | 1.00 to 1.27 | 886 → 1,102 | 3.7 → 4.2 % | 19.5 → 20.5 % | 19.5 → 20.5 % | 12.1 → 12.8 | 12.1 → 12.8 | 287 → 322 |
| RTX A4500 | 12 | 1.146 | 1.01 to 1.69 | 676 → 875 | 2.8 → 3.3 % | 8.4 → 9.0 % | 8.4 → 9.2 % | 16.3 → 17.4 (7 boxes) | 4.9 → 5.5 | 89 → 110 |
| RTX 4080 | 12 | 1.185 | 0.97 to 1.62 | 694 → 945 | 3.1 → 3.6 % | 17.0 → 19.6 % | 17.0 → 19.6 % | n/a | 8.5 → 9.9 | 198 → 227 |
| V100 SXM2 | 12 | 1.217 | 0.99 to 1.98 | 880 → 1,203 | 3.9 → 4.6 % | 5.0 → 5.8 % | 5.8 → 7.0 % | 12.7 → 13.9 | 4.0 → 4.9 | 83 → 93 |
| A100 SXM4 40GB | 12 | 1.171 | 1.00 to 1.62 | 1,156 → 1,614 | 5.2 → 6.2 % | 4.8 → 5.4 % | 6.2 → 7.0 % | 11.6 → 12.3 | 4.1 → 4.9 | 136 → 170 |
| H100 SXM5 | 12 | 1.242 | 1.03 to 1.74 | 479 → 747 | 2.2 → 2.8 % | 3.2 → 3.7 % | 5.2 → 6.0 % | 8.3 → 9.4 (11 boxes) | 3.3 → 4.2 | 140 → 177 |

### Before and after 2. By box and card

±: half the difference between the rounds. S_raw: times stock on the same kind of card, n/a without a clean stock run. S_norm with ~: the stock value is not clean.

| Box | Card | t_step (µs) | Speedup | ns/day per TFLOPS | FP32 peak | DRAM peak | η_roof | S_raw | S_norm | ns/day per W | Charges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | RTX 4000 SFF Ada | 50.47 → 49.57 | 1.018 ± 0.002 | 1,704 → 1,760 | 4.5 → 4.7 % | 24.9 → 25.3 % | 24.9 → 25.3 % | 4.9 → 5.0 | 4.9 → 5.0 | 488 → 497 | none |
| W1_B_rf | RTX A4500 | 55.00 → 54.47 | 1.010 ± 0.000 | 1,260 → 1,283 | 3.4 → 3.4 % | 10.0 → 10.1 % | 10.0 → 10.1 % | n/a | 2.0 → 2.0 | 158 → 159 | none |
| W1_B_rf | RTX 4080 | 21.89 → 20.77 | 1.054 ± 0.001 | 1,446 → 1,524 | 3.9 → 4.1 % | 22.4 → 23.6 % | 22.4 → 23.6 % | n/a | 4.4 → 4.6 | 321 → 325 | none |
| W1_B_rf | V100 SXM2 | 56.23 → 56.91 | 0.988 ± 0.001 | 1,961 → 1,938 | 5.2 → 5.2 % | 6.9 → 6.9 % | 6.9 → 6.9 % | 6.7 → 6.7 | 1.4 → 1.4 | 142 → 141 | none |
| W1_B_rf | A100 SXM4 40GB | 34.65 → 33.20 | 1.044 ± 0.001 | 2,559 → 2,670 | 6.8 → 7.1 % | 6.5 → 6.8 % | 6.8 → 7.1 % | 8.7 → 9.1 | 1.3 → 1.4 | 257 → 260 | none |
| W1_B_rf | H100 SXM5 | 22.66 → 21.41 | 1.058 ± 0.002 | 1,140 → 1,206 | 3.0 → 3.2 % | 4.6 → 4.9 % | 5.7 → 6.1 % | n/a | 1.1 → 1.2 | 259 → 266 | none |
| W1_SURF1149_rf | RTX 4000 SFF Ada | 56.80 → 55.22 | 1.029 ± 0.001 | 1,461 → 1,543 | 3.9 → 4.2 % | 22.1 → 22.8 % | 22.1 → 22.8 % | 7.0 → 7.2 | 7.0 → 7.2 | 433 → 446 | none |
| W1_SURF1149_rf | RTX A4500 | 64.92 → 61.46 | 1.056 ± 0.000 | 1,040 → 1,108 | 2.8 → 3.0 % | 8.5 → 9.0 % | 8.5 → 9.0 % | n/a | 2.7 → 2.8 | 134 → 141 | none |
| W1_SURF1149_rf | RTX 4080 | 26.10 → 23.70 | 1.101 ± 0.006 | 1,213 → 1,336 | 3.3 → 3.6 % | 18.8 → 20.7 % | 18.8 → 20.7 % | n/a | 6.0 → 6.6 | 296 → 307 | none |
| W1_SURF1149_rf | V100 SXM2 | 71.32 → 67.52 | 1.056 ± 0.000 | 1,546 → 1,634 | 4.2 → 4.4 % | 5.5 → 5.8 % | 5.5 → 5.8 % | 7.4 → 7.8 | 1.7 → 1.8 | 125 → 128 | none |
| W1_SURF1149_rf | A100 SXM4 40GB | 41.96 → 38.31 | 1.095 ± 0.002 | 2,113 → 2,314 | 5.7 → 6.2 % | 5.4 → 5.9 % | 5.7 → 6.2 % | 11.7 → 12.8 | 1.8 → 2.0 | 224 → 240 | none |
| W1_SURF1149_rf | H100 SXM5 | 29.52 → 25.56 | 1.155 ± 0.000 | 875 → 1,010 | 2.4 → 2.7 % | 3.6 → 4.1 % | 4.4 → 5.1 % | 8.2 → 9.4 | 1.4 → 1.6 | 224 → 244 | none |
| W2_SURF102_pme | RTX 4000 SFF Ada | 72.91 → 61.17 | 1.192 ± 0.003 | 1,029 → 1,381 | 3.3 → 4.4 % | 17.3 → 20.7 % | 17.3 → 20.7 % | 13.8 → 16.5 | 13.8 → 16.5 | 339 → 401 | direct sum |
| W2_SURF102_pme | RTX A4500 | 83.47 → 64.69 | 1.290 ± 0.001 | 783 → 1,062 | 2.5 → 3.4 % | 6.6 → 8.6 % | 6.6 → 8.6 % | 20.9 → 26.9 | 5.3 → 6.8 | 104 → 134 | direct sum |
| W2_SURF102_pme | RTX 4080 | 39.97 → 27.34 | 1.462 ± 0.003 | 792 → 1,158 | 2.6 → 3.7 % | 12.4 → 18.1 % | 12.4 → 18.1 % | n/a | 9.9 → 14.4 | 235 → 289 | direct sum |
| W2_SURF102_pme | V100 SXM2 | 100.44 → 77.49 | 1.296 ± 0.002 | 1,098 → 1,423 | 3.5 → 4.6 % | 3.9 → 5.1 % | 5.8 → 7.5 % | 23.8 → 30.8 | 4.6 → 6.0 | 100 → 114 | direct sum |
| W2_SURF102_pme | A100 SXM4 40GB | 66.08 → 44.69 | 1.479 ± 0.003 | 1,342 → 1,984 | 4.3 → 6.4 % | 3.4 → 5.1 % | 5.4 → 8.1 % | 13.9 → 20.5 | 4.3 → 6.4 | 163 → 209 | direct sum |
| W2_SURF102_pme | H100 SXM5 | 47.66 → 29.72 | 1.604 ± 0.001 | 542 → 869 | 1.7 → 2.8 % | 2.2 → 3.6 % | 5.5 → 8.7 % | 9.7 → 15.5 | 4.4 → 7.0 | 165 → 212 | direct sum |
| W2_SURF674_pme | RTX 4000 SFF Ada | 105.94 → 101.62 | 1.043 ± 0.003 | 744 → 824 | 3.5 → 3.9 % | 19.6 → 20.5 % | 19.6 → 20.5 % | 14.6 → 15.2 | 14.6 → 15.2 | 235 → 243 | mesh → direct sum |
| W2_SURF674_pme | RTX A4500 | 116.60 → 100.29 | 1.163 ± 0.003 | 570 → 688 | 2.7 → 3.3 % | 7.8 → 9.1 % | 7.8 → 9.1 % | 21.8 → 25.4 | 5.8 → 6.8 | 75 → 87 | mesh → direct sum |
| W2_SURF674_pme | RTX 4080 | 53.16 → 43.32 | 1.227 ± 0.010 | 596 → 731 | 2.8 → 3.5 % | 15.3 → 18.8 % | 15.3 → 18.8 % | n/a | 11.4 → 14.0 | 160 → 165 | mesh → direct sum |
| W2_SURF674_pme | V100 SXM2 | 160.58 → 112.31 | 1.430 ± 0.002 | 687 → 982 | 3.3 → 4.7 % | 4.0 → 5.8 % | 5.4 → 7.7 % | 17.2 → 24.6 | 4.0 → 5.8 | 66 → 72 | mesh → direct sum |
| W2_SURF674_pme | A100 SXM4 40GB | 91.29 → 68.61 | 1.331 ± 0.002 | 971 → 1,292 | 4.6 → 6.1 % | 4.1 → 5.5 % | 5.9 → 7.9 % | 13.7 → 18.2 | 4.4 → 5.9 | 109 → 131 | mesh → direct sum |
| W2_SURF674_pme | H100 SXM5 | 62.00 → 41.38 | 1.498 ± 0.001 | 417 → 624 | 2.0 → 3.0 % | 2.8 → 4.2 % | 6.3 → 9.4 % | 8.9 → 13.3 | 4.7 → 7.0 | 115 → 141 | mesh → direct sum |
| W2_SURF1033x2_180k | RTX 4000 SFF Ada | 221.89 → 221.67 | 1.001 ± 0.000 | 209 → 205 | 4.3 → 4.2 % | 18.5 → 18.5 % | 18.5 → 18.5 % | 32.3 → 32.3 | 32.3 → 32.3 | 57 → 56 | mesh |
| W2_SURF1033x2_180k | RTX A4500 | 197.17 → 190.52 | 1.035 ± 0.001 | 171 → 179 | 3.5 → 3.7 % | 9.1 → 9.4 % | 9.1 → 9.4 % | n/a | 15.9 → 16.4 | 22 → 23 | mesh |
| W2_SURF1033x2_180k | RTX 4080 | 75.97 → 78.21 | 0.971 | 208 → 202 | 4.3 → 4.1 % | 21.1 → 20.5 % | 21.1 → 20.5 % | n/a | 36.8 → 35.8 | 47 → 43 | mesh |
| W2_SURF1033x2_180k | V100 SXM2 | 218.79 → 220.33 | 0.993 ± 0.001 | 252 → 250 | 5.1 → 5.1 % | 5.8 → 5.8 % | 5.8 → 5.8 % | 27.7 → 27.5 | 10.2 → 10.1 | 21 → 21 | mesh |
| W2_SURF1033x2_180k | A100 SXM4 40GB | 138.24 → 138.17 | 1.001 ± 0.001 | 321 → 321 | 6.5 → 6.6 % | 5.3 → 5.3 % | 6.5 → 6.6 % | 20.0 → 20.0 | 11.4 → 11.4 | 31 → 32 | mesh |
| W2_SURF1033x2_180k | H100 SXM5 | 97.70 → 94.77 | 1.031 ± 0.004 | 132 → 136 | 2.7 → 2.8 % | 3.5 → 3.6 % | 4.0 → 4.1 % | 12.8 → 13.2 | 7.0 → 7.2 | 31 → 31 | mesh |
| W3_SC_SURF1319_23k | RTX 4000 SFF Ada | 33.78 → 32.59 | 1.037 ± 0.004 | 2,168 → 2,273 | 2.7 → 2.8 % | 12.8 → 13.2 % | 12.8 → 13.2 % | 11.1 → 11.5 | 11.1 → 11.5 | 729 → 755 | none |
| W3_SC_SURF1319_23k | RTX A4500 | 37.06 → 34.63 | 1.070 ± 0.001 | 1,763 → 1,902 | 2.2 → 2.3 % | 5.1 → 5.4 % | 5.1 → 5.4 % | n/a | 4.4 → 4.7 | 235 → 251 | none |
| W3_SC_SURF1319_23k | RTX 4080 | 20.60 → 18.67 | 1.103 ± 0.003 | 1,537 → 1,696 | 1.9 → 2.1 % | 8.2 → 9.0 % | 8.2 → 9.0 % | n/a | 7.1 → 7.8 | 469 → 501 | none |
| W3_SC_SURF1319_23k | V100 SXM2 | 59.02 → 53.27 | 1.108 ± 0.001 | 1,869 → 2,070 | 2.3 → 2.6 % | 2.3 → 2.5 % | 4.9 → 5.4 % | 7.3 → 8.1 | 4.3 → 4.7 | 190 → 204 | none |
| W3_SC_SURF1319_23k | A100 SXM4 40GB | 36.14 → 30.92 | 1.169 ± 0.002 | 2,453 → 2,867 | 3.0 → 3.5 % | 2.1 → 2.5 % | 5.0 → 5.8 % | 12.5 → 14.7 | 4.3 → 5.1 | 307 → 342 | none |
| W3_SC_SURF1319_23k | H100 SXM5 | 26.42 → 22.92 | 1.153 ± 0.003 | 978 → 1,127 | 1.2 → 1.4 % | 1.4 → 1.6 % | 4.9 → 5.7 % | 8.4 → 9.7 | 4.3 → 4.9 | 302 → 334 | none |
| W3_DOPE_pme | RTX 4000 SFF Ada | 49.30 → 46.83 | 1.053 ± 0.006 | 1,378 → 1,589 | 2.2 → 2.5 % | 14.9 → 15.6 % | 14.9 → 15.6 % | 4.5 → 4.8 | 4.5 → 4.8 | 499 → 526 | mesh → direct sum |
| W3_DOPE_pme | RTX A4500 | 61.36 → 44.35 | 1.384 ± 0.002 | 1,023 → 1,473 | 1.6 → 2.3 % | 5.2 → 7.2 % | 5.9 → 8.1 % | 4.7 → 6.5 | 1.8 → 2.5 | 153 → 197 | mesh → direct sum |
| W3_DOPE_pme | RTX 4080 | 34.15 → 24.52 | 1.393 ± 0.009 | 927 → 1,291 | 1.5 → 2.0 % | 8.4 → 11.7 % | 9.7 → 13.5 % | n/a | 3.0 → 4.1 | 355 → 363 | mesh → direct sum |
| W3_DOPE_pme | V100 SXM2 | 102.85 → 53.99 | 1.905 ± 0.003 | 1,072 → 2,043 | 1.7 → 3.2 % | 2.2 → 4.2 % | 8.5 → 16.1 % | 4.2 → 8.1 | 2.6 → 4.9 | 136 → 171 | mesh → direct sum |
| W3_DOPE_pme | A100 SXM4 40GB | 59.72 → 45.78 | 1.304 ± 0.003 | 1,484 → 1,936 | 2.3 → 3.1 % | 2.2 → 2.9 % | 9.0 → 11.8 % | 4.4 → 5.7 | 2.8 → 3.6 | 211 → 231 | mesh → direct sum |
| W3_DOPE_pme | H100 SXM5 | 45.01 → 28.31 | 1.590 ± 0.003 | 574 → 912 | 0.9 → 1.4 % | 1.4 → 2.2 % | 8.7 → 13.8 % | 2.8 → 4.4 | 2.7 → 4.2 | 202 → 256 | mesh → direct sum |
| W3_POPG_pme | RTX 4000 SFF Ada | 41.67 → 32.75 | 1.272 ± 0.002 | 1,461 → 2,113 | 1.3 → 1.9 % | 13.2 → 16.8 % | 13.2 → 16.8 % | 5.7 → 7.2 | 5.7 → 7.2 | 591 → 752 | mesh → direct sum |
| W3_POPG_pme | RTX A4500 | 54.83 → 32.47 | 1.689 ± 0.000 | 1,154 → 1,933 | 1.0 → 1.7 % | 4.4 → 7.4 % | 6.6 → 11.1 % | 6.4 → 10.8 | 2.8 → 4.8 | 197 → 280 | mesh → direct sum |
| W3_POPG_pme | RTX 4080 | 34.28 → 21.14 | 1.622 ± 0.001 | 919 → 1,498 | 0.8 → 1.3 % | 6.3 → 10.2 % | 9.6 → 15.6 % | n/a | 4.1 → 6.7 | 423 → 545 | mesh → direct sum |
| W3_POPG_pme | V100 SXM2 | 94.10 → 47.56 | 1.979 ± 0.002 | 1,172 → 2,319 | 1.0 → 2.0 % | 1.8 → 3.6 % | 9.2 → 18.3 % | 5.2 → 10.4 | 4.0 → 7.9 | 165 → 243 | mesh → direct sum |
| W3_POPG_pme | A100 SXM4 40GB | 59.55 → 36.78 | 1.619 ± 0.006 | 1,489 → 2,410 | 1.3 → 2.1 % | 1.7 → 2.7 % | 9.1 → 14.7 % | 5.3 → 8.5 | 3.9 → 6.3 | 236 → 318 | mesh → direct sum |
| W3_POPG_pme | H100 SXM5 | 46.58 → 26.73 | 1.743 ± 0.000 | 554 → 966 | 0.5 → 0.9 % | 1.0 → 1.7 % | 8.4 → 14.6 % | 3.8 → 6.7 | 3.6 → 6.3 | 217 → 307 | mesh → direct sum |
| W4_DOPE71k_pme | RTX 4000 SFF Ada | 121.86 → 118.29 | 1.030 ± 0.001 | 675 → 727 | 4.3 → 4.6 % | 24.1 → 24.8 % | 24.1 → 24.8 % | 7.3 → 7.6 | 7.3 → 7.6 | 203 → 209 | mesh |
| W4_DOPE71k_pme | RTX A4500 | 127.73 → 121.70 | 1.050 ± 0.000 | 529 → 560 | 3.4 → 3.6 % | 10.0 → 10.5 % | 10.0 → 10.5 % | 11.8 → 12.4 | 3.1 → 3.2 | 68 → 71 | mesh |
| W4_DOPE71k_pme | RTX 4080 | 61.40 → 56.02 | 1.096 ± 0.005 | 516 → 565 | 3.3 → 3.6 % | 18.6 → 20.4 % | 18.6 → 20.4 % | n/a | 5.7 → 6.2 | 131 → 143 | mesh |
| W4_DOPE71k_pme | V100 SXM2 | 167.26 → 152.73 | 1.095 ± 0.001 | 659 → 722 | 4.2 → 4.6 % | 5.5 → 6.0 % | 5.5 → 6.0 % | 10.7 → 11.8 | 1.7 → 1.8 | 55 → 59 | mesh |
| W4_DOPE71k_pme | A100 SXM4 40GB | 99.14 → 96.71 | 1.025 ± 0.005 | 894 → 917 | 5.7 → 5.8 % | 5.3 → 5.5 % | 5.7 → 5.8 % | 7.9 → 8.1 | 1.7 → 1.8 | 92 → 96 | mesh |
| W4_DOPE71k_pme | H100 SXM5 | 69.85 → 63.33 | 1.103 ± 0.002 | 370 → 408 | 2.4 → 2.6 % | 3.5 → 3.9 % | 5.6 → 6.2 % | 4.7 → 5.2 | 1.7 → 1.9 | 97 → 104 | mesh |
| W4_POPG71k_L_pme | RTX 4000 SFF Ada | 126.63 → 122.76 | 1.032 ± 0.000 | 633 → 658 | 3.3 → 3.5 % | 19.9 → 20.5 % | 19.9 → 20.5 % | 14.1 → 14.6 | 14.1 → 14.6 | 195 → 201 | mesh |
| W4_POPG71k_L_pme | RTX A4500 | 131.47 → 125.59 | 1.047 ± 0.001 | 509 → 533 | 2.7 → 2.8 % | 8.4 → 8.8 % | 8.4 → 8.8 % | n/a | 6.0 → 6.2 | 66 → 69 | mesh |
| W4_POPG71k_L_pme | RTX 4080 | 65.58 → 58.51 | 1.121 ± 0.004 | 483 → 541 | 2.5 → 2.8 % | 15.0 → 16.8 % | 15.0 → 16.8 % | n/a | 10.7 → 11.9 | 129 → 141 | mesh |
| W4_POPG71k_L_pme | V100 SXM2 | 169.49 → 160.30 | 1.057 ± 0.000 | 651 → 688 | 3.4 → 3.6 % | 4.6 → 4.9 % | 5.1 → 5.4 % | 15.8 → 16.7 | 3.6 → 3.9 | 56 → 59 | mesh |
| W4_POPG71k_L_pme | A100 SXM4 40GB | 105.60 → 102.98 | 1.025 ± 0.000 | 840 → 861 | 4.4 → 4.5 % | 4.3 → 4.4 % | 5.1 → 5.2 % | 11.5 → 11.8 | 3.6 → 3.7 | 92 → 94 | mesh |
| W4_POPG71k_L_pme | H100 SXM5 | 78.47 → 66.85 | 1.174 ± 0.002 | 329 → 386 | 1.7 → 2.0 % | 2.7 → 3.1 % | 5.0 → 5.8 % | 8.3 → 9.7 | 3.5 → 4.1 | 90 → 102 | mesh |
| W4_POPC_DOPE_142k_pme | RTX 4000 SFF Ada | 297.95 → 285.51 | 1.044 ± 0.001 | 315 → 332 | 4.1 → 4.3 % | 19.7 → 20.5 % | 19.7 → 20.5 % | 13.7 → 14.3 | 13.7 → 14.3 | 83 → 86 | mesh |
| W4_POPC_DOPE_142k_pme | RTX A4500 | 227.84 → 213.49 | 1.067 ± 0.000 | 307 → 333 | 4.0 → 4.3 % | 11.3 → 12.0 % | 11.3 → 12.0 % | 16.3 → 17.4 | 7.8 → 8.3 | 38 → 41 | mesh |
| W4_POPC_DOPE_142k_pme | RTX 4080 | 99.40 → 89.21 | 1.114 ± 0.008 | 319 → 355 | 4.1 → 4.6 % | 23.0 → 25.7 % | 23.0 → 25.7 % | n/a | 16.0 → 17.8 | 66 → 69 | mesh |
| W4_POPC_DOPE_142k_pme | V100 SXM2 | 257.84 → 234.96 | 1.097 ± 0.001 | 428 → 469 | 5.5 → 6.1 % | 7.1 → 7.8 % | 7.1 → 7.8 % | 14.6 → 16.1 | 4.9 → 5.4 | 30 → 33 | mesh |
| W4_POPC_DOPE_142k_pme | A100 SXM4 40GB | 164.02 → 153.75 | 1.067 ± 0.007 | 540 → 577 | 7.0 → 7.4 % | 6.4 → 6.9 % | 7.0 → 7.4 % | 10.4 → 11.1 | 4.8 → 5.2 | 49 → 51 | mesh |
| W4_POPC_DOPE_142k_pme | H100 SXM5 | 108.28 → 105.33 | 1.028 ± 0.000 | 239 → 245 | 3.1 → 3.2 % | 4.5 → 4.6 % | 4.5 → 4.6 % | 6.5 → 6.7 | 3.1 → 3.2 | 49 → 50 | mesh |
| W4_POPC_CHOL_139k_pme | RTX 4000 SFF Ada | 286.42 → 269.72 | 1.062 ± 0.001 | 324 → 351 | 3.9 → 4.2 % | 19.4 → 20.6 % | 19.4 → 20.6 % | 13.2 → 14.0 | 13.2 → 14.0 | 86 → 92 | mesh |
| W4_POPC_CHOL_139k_pme | RTX A4500 | 222.23 → 210.02 | 1.058 ± 0.001 | 314 → 333 | 3.8 → 4.0 % | 10.9 → 11.6 % | 10.9 → 11.6 % | 19.9 → 21.1 | 7.5 → 7.9 | 39 → 41 | mesh |
| W4_POPC_CHOL_139k_pme | RTX 4080 | 96.32 → 86.67 | 1.111 ± 0.004 | 329 → 365 | 4.0 → 4.4 % | 22.5 → 25.0 % | 22.5 → 25.0 % | n/a | 15.4 → 17.1 | 67 → 73 | mesh |
| W4_POPC_CHOL_139k_pme | V100 SXM2 | 248.74 → 240.67 | 1.034 ± 0.003 | 443 → 458 | 5.4 → 5.5 % | 6.9 → 7.2 % | 6.9 → 7.2 % | 16.8 → 17.4 | 4.7 → 4.9 | 32 → 33 | mesh |
| W4_POPC_CHOL_139k_pme | A100 SXM4 40GB | 163.88 → 154.14 | 1.063 ± 0.002 | 541 → 575 | 6.5 → 7.0 % | 6.1 → 6.5 % | 6.5 → 7.0 % | 13.8 → 14.7 | 4.5 → 4.7 | 50 → 52 | mesh |
| W4_POPC_CHOL_139k_pme | H100 SXM5 | 112.89 → 107.42 | 1.051 ± 0.000 | 229 → 240 | 2.8 → 2.9 % | 4.1 → 4.3 % | 4.1 → 4.3 % | 8.7 → 9.2 | 2.8 → 2.9 | 49 → 52 | mesh |

V78 handles the charges with another method in W2_SURF674_pme, W3_DOPE_pme, W3_POPG_pme. Their useful work is still counted with the method of V77.

### Table 1. Cards, medians over the 12 boxes

| Card | Clock (MHz) | TFLOPS | % of FP32 peak | ns/day per TFLOPS, RTX 4080 = 1 | % of DRAM peak | η_roof | S_norm, RTX 4080 = 1 | η with L2 | S_norm with L2, RTX 4080 = 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 4000 SFF Ada | 1,485 to 2,032 | 18.2 to 25.0 | 4.2 | 1.17 | 20.5 | 20.5 % | 1.10 | 4.3 % | 0.75 |
| RTX A4500 | 1,695 to 1,920 | 24.3 to 27.5 | 3.3 | 0.94 | 9.0 | 9.2 % | 0.48 | 9.2 % | 1.67 |
| RTX 4080 | 2,805 | 54.6 | 3.6 | 1.00 | 19.6 | 19.6 % | 1.00 | 5.8 % | 1.00 |
| V100 SXM2 | 1,530 | 15.7 | 4.6 | 1.27 | 5.8 | 7.0 % | 0.31 | 7.0 % | 1.18 |
| A100 SXM4 40GB | 1,410 | 19.5 | 6.2 | 1.62 | 5.4 | 7.0 % | 0.32 | 7.0 % | 1.02 |
| H100 SXM5 | 1,980 | 66.9 | 2.8 | 0.71 | 3.7 | 6.0 % | 0.32 | 6.0 % | 1.03 |

### Table 2. All numbers of section 5, by box and card

| Box | Card | t_step (µs) | ns/day | f_sust | TFLOPS | ns/d/TFLOPS | % FP32 | ns/d/(TB/s) | % DRAM | t_roof (µs), limit | η_roof | S_raw | S_norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | RTX 4000 SFF Ada | 49.6 | 34,860 | 1,612 | 19.8 | 1,760 | 4.7 | 124,499 | 25.3 | 12.5 DRAM | 25 % | 5.0 | 5.0 |
| W1_B_rf | RTX A4500 | 54.5 | 31,724 | 1,725 | 24.7 | 1,283 | 3.4 | 49,569 | 10.1 | 5.5 DRAM | 10 % | n/a | 2.0 |
| W1_B_rf | RTX 4080 | 20.8 | 83,197 | 2,805 | 54.6 | 1,524 | 4.1 | 116,067 | 23.6 | 4.9 DRAM | 24 % | n/a | 4.6 |
| W1_B_rf | V100 SXM2 | 56.9 | 30,364 | 1,530 | 15.7 | 1,938 | 5.2 | 33,737 | 6.9 | 3.9 DRAM | 7 % | 6.7 | 1.4 |
| W1_B_rf | A100 SXM4 40GB | 33.2 | 52,048 | 1,410 | 19.5 | 2,670 | 7.1 | 33,472 | 6.8 | 2.4 FP32 | 7 % | 9.1 | 1.4 |
| W1_B_rf | H100 SXM5 | 21.4 | 80,710 | 1,980 | 66.9 | 1,206 | 3.2 | 24,078 | 4.9 | 1.3 launch | 6 % | n/a | 1.2 |
| W1_SURF1149_rf | RTX 4000 SFF Ada | 55.2 | 31,293 | 1,650 | 20.3 | 1,543 | 4.2 | 111,761 | 22.8 | 12.6 DRAM | 23 % | 7.2 | 7.2 |
| W1_SURF1149_rf | RTX A4500 | 61.5 | 28,116 | 1,770 | 25.4 | 1,108 | 3.0 | 43,931 | 9.0 | 5.5 DRAM | 9 % | n/a | 2.8 |
| W1_SURF1149_rf | RTX 4080 | 23.7 | 72,911 | 2,805 | 54.6 | 1,336 | 3.6 | 101,718 | 20.7 | 4.9 DRAM | 21 % | n/a | 6.6 |
| W1_SURF1149_rf | V100 SXM2 | 67.5 | 25,592 | 1,530 | 15.7 | 1,634 | 4.4 | 28,436 | 5.8 | 3.9 DRAM | 6 % | 7.8 | 1.8 |
| W1_SURF1149_rf | A100 SXM4 40GB | 38.3 | 45,106 | 1,410 | 19.5 | 2,314 | 6.2 | 29,007 | 5.9 | 2.4 FP32 | 6 % | 12.8 | 2.0 |
| W1_SURF1149_rf | H100 SXM5 | 25.6 | 67,606 | 1,980 | 66.9 | 1,010 | 2.7 | 20,169 | 4.1 | 1.3 launch | 5 % | 9.4 | 1.6 |
| W2_SURF102_pme | RTX 4000 SFF Ada | 61.2 | 28,249 | 1,665 | 20.5 | 1,381 | 4.4 | 100,890 | 20.7 | 12.6 DRAM | 21 % | 16.5 | 16.5 |
| W2_SURF102_pme | RTX A4500 | 64.7 | 26,712 | 1,755 | 25.2 | 1,062 | 3.4 | 41,738 | 8.6 | 5.5 DRAM | 9 % | 26.9 | 6.8 |
| W2_SURF102_pme | RTX 4080 | 27.3 | 63,204 | 2,805 | 54.6 | 1,158 | 3.7 | 88,175 | 18.1 | 4.9 DRAM | 18 % | n/a | 14.4 |
| W2_SURF102_pme | V100 SXM2 | 77.5 | 22,300 | 1,530 | 15.7 | 1,423 | 4.6 | 24,777 | 5.1 | 5.8 launch | 7 % | 30.8 | 6.0 |
| W2_SURF102_pme | A100 SXM4 40GB | 44.7 | 38,666 | 1,410 | 19.5 | 1,984 | 6.4 | 24,866 | 5.1 | 3.6 launch | 8 % | 20.5 | 6.4 |
| W2_SURF102_pme | H100 SXM5 | 29.7 | 58,143 | 1,980 | 66.9 | 869 | 2.8 | 17,346 | 3.6 | 2.6 launch | 9 % | 15.5 | 7.0 |
| W2_SURF674_pme | RTX 4000 SFF Ada | 101.6 | 17,005 | 1,680 | 20.6 | 824 | 3.9 | 60,730 | 20.5 | 20.8 DRAM | 20 % | 15.2 | 15.2 |
| W2_SURF674_pme | RTX A4500 | 100.3 | 17,230 | 1,748 | 25.1 | 688 | 3.3 | 26,922 | 9.1 | 9.1 DRAM | 9 % | 25.4 | 6.8 |
| W2_SURF674_pme | RTX 4080 | 43.3 | 39,889 | 2,805 | 54.6 | 731 | 3.5 | 55,649 | 18.8 | 8.1 DRAM | 19 % | n/a | 14.0 |
| W2_SURF674_pme | V100 SXM2 | 112.3 | 15,386 | 1,530 | 15.7 | 982 | 4.7 | 17,096 | 5.8 | 8.7 launch | 8 % | 24.6 | 5.8 |
| W2_SURF674_pme | A100 SXM4 40GB | 68.6 | 25,186 | 1,410 | 19.5 | 1,292 | 6.1 | 16,197 | 5.5 | 5.4 launch | 8 % | 18.2 | 5.9 |
| W2_SURF674_pme | H100 SXM5 | 41.4 | 41,759 | 1,980 | 66.9 | 624 | 3.0 | 12,458 | 4.2 | 3.9 launch | 9 % | 13.3 | 7.0 |
| W2_SURF1033x2_180k | RTX 4000 SFF Ada | 221.7 | 3,898 | 1,545 | 19.0 | 205 | 4.2 | 13,920 | 18.5 | 41.0 DRAM | 19 % | 32.3 | 32.3 |
| W2_SURF1033x2_180k | RTX A4500 | 190.5 | 4,535 | 1,770 | 25.4 | 179 | 3.7 | 7,086 | 9.4 | 17.9 DRAM | 9 % | n/a | 16.4 |
| W2_SURF1033x2_180k | RTX 4080 | 78.2 | 11,047 | 2,805 | 54.6 | 202 | 4.1 | 15,412 | 20.5 | 16.0 DRAM | 20 % | n/a | 35.8 |
| W2_SURF1033x2_180k | V100 SXM2 | 220.3 | 3,921 | 1,530 | 15.7 | 250 | 5.1 | 4,357 | 5.8 | 12.8 DRAM | 6 % | 27.5 | 10.1 |
| W2_SURF1033x2_180k | A100 SXM4 40GB | 138.2 | 6,253 | 1,410 | 19.5 | 321 | 6.6 | 4,021 | 5.3 | 9.1 FP32 | 7 % | 20.0 | 11.4 |
| W2_SURF1033x2_180k | H100 SXM5 | 94.8 | 9,117 | 1,980 | 66.9 | 136 | 2.8 | 2,720 | 3.6 | 3.9 launch | 4 % | 13.2 | 7.2 |
| W3_SC_SURF1319_23k | RTX 4000 SFF Ada | 32.6 | 53,022 | 1,898 | 23.3 | 2,273 | 2.8 | 189,366 | 13.2 | 4.3 DRAM | 13 % | 11.5 | 11.5 |
| W3_SC_SURF1319_23k | RTX A4500 | 34.6 | 49,899 | 1,830 | 26.2 | 1,902 | 2.3 | 77,967 | 5.4 | 1.9 DRAM | 5 % | n/a | 4.7 |
| W3_SC_SURF1319_23k | RTX 4080 | 18.7 | 92,555 | 2,805 | 54.6 | 1,696 | 2.1 | 129,122 | 9.0 | 1.7 DRAM | 9 % | n/a | 7.8 |
| W3_SC_SURF1319_23k | V100 SXM2 | 53.3 | 32,439 | 1,530 | 15.7 | 2,070 | 2.6 | 36,043 | 2.5 | 2.9 launch | 5 % | 8.1 | 4.7 |
| W3_SC_SURF1319_23k | A100 SXM4 40GB | 30.9 | 55,886 | 1,410 | 19.5 | 2,867 | 3.5 | 35,940 | 2.5 | 1.8 launch | 6 % | 14.7 | 5.1 |
| W3_SC_SURF1319_23k | H100 SXM5 | 22.9 | 75,393 | 1,980 | 66.9 | 1,127 | 1.4 | 22,492 | 1.6 | 1.3 launch | 6 % | 9.7 | 4.9 |
| W3_DOPE_pme | RTX 4000 SFF Ada | 46.8 | 36,899 | 1,890 | 23.2 | 1,589 | 2.5 | 131,784 | 15.6 | 7.3 DRAM | 16 % | 4.8 | 4.8 |
| W3_DOPE_pme | RTX A4500 | 44.4 | 38,963 | 1,845 | 26.4 | 1,473 | 2.3 | 60,879 | 7.2 | 3.6 launch | 8 % | 6.5 | 2.5 |
| W3_DOPE_pme | RTX 4080 | 24.5 | 70,473 | 2,805 | 54.6 | 1,291 | 2.0 | 98,316 | 11.7 | 3.3 launch | 13 % | n/a | 4.1 |
| W3_DOPE_pme | V100 SXM2 | 54.0 | 32,006 | 1,530 | 15.7 | 2,043 | 3.2 | 35,562 | 4.2 | 8.7 launch | 16 % | 8.1 | 4.9 |
| W3_DOPE_pme | A100 SXM4 40GB | 45.8 | 37,746 | 1,410 | 19.5 | 1,936 | 3.1 | 24,274 | 2.9 | 5.4 launch | 12 % | 5.7 | 3.6 |
| W3_DOPE_pme | H100 SXM5 | 28.3 | 61,039 | 1,980 | 66.9 | 912 | 1.4 | 18,210 | 2.2 | 3.9 launch | 14 % | 4.4 | 4.2 |
| W3_POPG_pme | RTX 4000 SFF Ada | 32.8 | 52,763 | 2,032 | 25.0 | 2,113 | 1.9 | 188,441 | 16.8 | 5.5 DRAM | 17 % | 7.2 | 7.2 |
| W3_POPG_pme | RTX A4500 | 32.5 | 53,218 | 1,920 | 27.5 | 1,933 | 1.7 | 83,154 | 7.4 | 3.6 launch | 11 % | 10.8 | 4.8 |
| W3_POPG_pme | RTX 4080 | 21.1 | 81,741 | 2,805 | 54.6 | 1,498 | 1.3 | 114,036 | 10.2 | 3.3 launch | 16 % | n/a | 6.7 |
| W3_POPG_pme | V100 SXM2 | 47.6 | 36,333 | 1,530 | 15.7 | 2,319 | 2.0 | 40,370 | 3.6 | 8.7 launch | 18 % | 10.4 | 7.9 |
| W3_POPG_pme | A100 SXM4 40GB | 36.8 | 46,982 | 1,410 | 19.5 | 2,410 | 2.1 | 30,214 | 2.7 | 5.4 launch | 15 % | 8.5 | 6.3 |
| W3_POPG_pme | H100 SXM5 | 26.7 | 64,646 | 1,980 | 66.9 | 966 | 0.9 | 19,286 | 1.7 | 3.9 launch | 15 % | 6.7 | 6.3 |
| W4_DOPE71k_pme | RTX 4000 SFF Ada | 118.3 | 14,608 | 1,635 | 20.1 | 727 | 4.6 | 52,172 | 24.8 | 29.3 DRAM | 25 % | 7.6 | 7.6 |
| W4_DOPE71k_pme | RTX A4500 | 121.7 | 14,199 | 1,770 | 25.4 | 560 | 3.6 | 22,186 | 10.5 | 12.8 DRAM | 11 % | 12.4 | 3.2 |
| W4_DOPE71k_pme | RTX 4080 | 56.0 | 30,846 | 2,805 | 54.6 | 565 | 3.6 | 43,033 | 20.4 | 11.5 DRAM | 20 % | n/a | 6.2 |
| W4_DOPE71k_pme | V100 SXM2 | 152.7 | 11,314 | 1,530 | 15.7 | 722 | 4.6 | 12,571 | 6.0 | 9.1 DRAM | 6 % | 11.8 | 1.8 |
| W4_DOPE71k_pme | A100 SXM4 40GB | 96.7 | 17,868 | 1,410 | 19.5 | 917 | 5.8 | 11,491 | 5.5 | 5.7 FP32 | 6 % | 8.1 | 1.8 |
| W4_DOPE71k_pme | H100 SXM5 | 63.3 | 27,286 | 1,980 | 66.9 | 408 | 2.6 | 8,140 | 3.9 | 3.9 launch | 6 % | 5.2 | 1.9 |
| W4_POPG71k_L_pme | RTX 4000 SFF Ada | 122.8 | 14,076 | 1,740 | 21.4 | 658 | 3.5 | 50,272 | 20.5 | 25.2 DRAM | 20 % | 14.6 | 14.6 |
| W4_POPG71k_L_pme | RTX A4500 | 125.6 | 13,759 | 1,800 | 25.8 | 533 | 2.8 | 21,499 | 8.8 | 11.0 DRAM | 9 % | n/a | 6.2 |
| W4_POPG71k_L_pme | RTX 4080 | 58.5 | 29,533 | 2,805 | 54.6 | 541 | 2.8 | 41,202 | 16.8 | 9.8 DRAM | 17 % | n/a | 11.9 |
| W4_POPG71k_L_pme | V100 SXM2 | 160.3 | 10,780 | 1,530 | 15.7 | 688 | 3.6 | 11,978 | 4.9 | 8.7 launch | 5 % | 16.7 | 3.9 |
| W4_POPG71k_L_pme | A100 SXM4 40GB | 103.0 | 16,780 | 1,410 | 19.5 | 861 | 4.5 | 10,791 | 4.4 | 5.4 launch | 5 % | 11.8 | 3.7 |
| W4_POPG71k_L_pme | H100 SXM5 | 66.8 | 25,849 | 1,980 | 66.9 | 386 | 2.0 | 7,711 | 3.1 | 3.9 launch | 6 % | 9.7 | 4.1 |
| W4_POPC_DOPE_142k_pme | RTX 4000 SFF Ada | 285.5 | 6,052 | 1,485 | 18.2 | 332 | 4.3 | 21,615 | 20.5 | 58.6 DRAM | 21 % | 14.3 | 14.3 |
| W4_POPC_DOPE_142k_pme | RTX A4500 | 213.5 | 8,094 | 1,695 | 24.3 | 333 | 4.3 | 12,647 | 12.0 | 25.6 DRAM | 12 % | 17.4 | 8.3 |
| W4_POPC_DOPE_142k_pme | RTX 4080 | 89.2 | 19,370 | 2,805 | 54.6 | 355 | 4.6 | 27,023 | 25.7 | 22.9 DRAM | 26 % | n/a | 17.8 |
| W4_POPC_DOPE_142k_pme | V100 SXM2 | 235.0 | 7,354 | 1,530 | 15.7 | 469 | 6.1 | 8,172 | 7.8 | 18.2 DRAM | 8 % | 16.1 | 5.4 |
| W4_POPC_DOPE_142k_pme | A100 SXM4 40GB | 153.8 | 11,239 | 1,410 | 19.5 | 577 | 7.4 | 7,228 | 6.9 | 11.5 FP32 | 7 % | 11.1 | 5.2 |
| W4_POPC_DOPE_142k_pme | H100 SXM5 | 105.3 | 16,406 | 1,980 | 66.9 | 245 | 3.2 | 4,894 | 4.6 | 4.9 DRAM | 5 % | 6.7 | 3.2 |
| W4_POPC_CHOL_139k_pme | RTX 4000 SFF Ada | 269.7 | 6,407 | 1,485 | 18.2 | 351 | 4.2 | 22,881 | 20.6 | 55.5 DRAM | 21 % | 14.0 | 14.0 |
| W4_POPC_CHOL_139k_pme | RTX A4500 | 210.0 | 8,228 | 1,725 | 24.7 | 333 | 4.0 | 12,856 | 11.6 | 24.3 DRAM | 12 % | 21.1 | 7.9 |
| W4_POPC_CHOL_139k_pme | RTX 4080 | 86.7 | 19,938 | 2,805 | 54.6 | 365 | 4.4 | 27,815 | 25.0 | 21.7 DRAM | 25 % | n/a | 17.1 |
| W4_POPC_CHOL_139k_pme | V100 SXM2 | 240.7 | 7,180 | 1,530 | 15.7 | 458 | 5.5 | 7,978 | 7.2 | 17.3 DRAM | 7 % | 17.4 | 4.9 |
| W4_POPC_CHOL_139k_pme | A100 SXM4 40GB | 154.1 | 11,211 | 1,410 | 19.5 | 575 | 7.0 | 7,209 | 6.5 | 10.7 FP32 | 7 % | 14.7 | 4.7 |
| W4_POPC_CHOL_139k_pme | H100 SXM5 | 107.4 | 16,086 | 1,980 | 66.9 | 240 | 2.9 | 4,799 | 4.3 | 4.6 DRAM | 4 % | 9.2 | 2.9 |

### Table 3. η with the L2 cache taken into account

The DRAM limit is left out where the lists and coordinates of the pair kernels fit into the L2 cache. In brackets: share of the step that these data need
at the peak of the DRAM where they do not fit.

| Box | MB per step | RTX 4000 SFF Ada | RTX A4500 | RTX 4080 | V100 SXM2 | A100 SXM4 40GB | H100 SXM5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | 11.2 | 5 % FP32 | 10 % DRAM (32 %) | 5 % launch | 7 % DRAM (22 %) | 7 % FP32 | 6 % launch |
| W1_SURF1149_rf | 11.3 | 4 % FP32 | 9 % DRAM (29 %) | 5 % launch | 6 % DRAM (19 %) | 6 % FP32 | 5 % launch |
| W2_SURF102_pme | 11.2 | 4 % FP32 | 9 % DRAM (27 %) | 8 % launch | 7 % launch (16 %) | 8 % launch | 9 % launch |
| W2_SURF674_pme | 18.1 | 4 % FP32 | 9 % DRAM (28 %) | 8 % launch | 8 % launch (18 %) | 8 % launch | 9 % launch |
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
| W1_B_rf | 497 at 70 W | 159 at 199 W | 325 at 256 W | 378,168 | 141 at 215 W | 260 at 200 W | 266 at 303 W |
| W1_SURF1149_rf | 446 at 70 W | 141 at 199 W | 307 at 237 W | 331,415 | 128 at 200 W | 240 at 188 W | 244 at 277 W |
| W2_SURF102_pme | 401 at 70 W | 134 at 199 W | 289 at 219 W | 287,291 | 114 at 196 W | 209 at 185 W | 212 at 274 W |
| W2_SURF674_pme | 243 at 70 W | 87 at 199 W | 165 at 242 W | 181,315 | 72 at 214 W | 131 at 193 W | 141 at 296 W |
| W2_SURF1033x2_180k | 56 at 69 W | 23 at 199 W | 43 at 255 W | 50,214 | 21 at 189 W | 32 at 198 W | 31 at 292 W |
| W3_SC_SURF1319_23k | 755 at 70 W | 251 at 199 W | 501 at 185 W | 420,704 | 204 at 159 W | 342 at 163 W | 334 at 226 W |
| W3_DOPE_pme | 526 at 70 W | 197 at 197 W | 363 at 194 W | 320,332 | 171 at 187 W | 231 at 163 W | 256 at 238 W |
| W3_POPG_pme | 752 at 70 W | 280 at 190 W | 545 at 150 W | 371,549 | 243 at 150 W | 318 at 148 W | 307 at 211 W |
| W4_DOPE71k_pme | 209 at 70 W | 71 at 199 W | 143 at 216 W | 140,210 | 59 at 190 W | 96 at 186 W | 104 at 262 W |
| W4_POPG71k_L_pme | 201 at 70 W | 69 at 199 W | 141 at 209 W | 134,243 | 59 at 184 W | 94 at 179 W | 102 at 252 W |
| W4_POPC_DOPE_142k_pme | 86 at 70 W | 41 at 199 W | 69 at 281 W | 88,046 | 33 at 225 W | 51 at 220 W | 50 at 325 W |
| W4_POPC_CHOL_139k_pme | 92 at 70 W | 41 at 199 W | 73 at 272 W | 90,626 | 33 at 216 W | 52 at 215 W | 52 at 312 W |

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
