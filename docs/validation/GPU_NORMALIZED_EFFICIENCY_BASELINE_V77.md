# How much of each GPU does V77 use? Baseline for CG-V78

V77 `65c7397eff0e`, 12 benchmark boxes, 4 cards, 2026-12-23; clock and power of the Ada added on 2026-12-24. Metrics as in SPEC-08, section 5. Everything comes from the V77 release benchmarks, except one run of 32 s for the clock and power of the Ada.

## Result

1. **No card is near its compute limit.** The useful arithmetic takes 0.8 to 5.5 % of the FP32 peak. Judging by the kernel traces, the time goes into waiting for memory and for the previous kernel, and into work that is not arithmetic (lists, masks, adding up forces).
2. **`S_norm` should not be used to rank the cards yet.** The formula of the spec gives Ada 1.30, RTX 4080 1.00, A4500 0.52, V100 0.33. In 38 of 48 rows it assumes that the DRAM sets the limit. But on the Ada and the RTX 4080 the data of the pair kernels (3 to 34 MB per step) fit into the L2 cache, so this limit does not apply there. Without it the order becomes A4500 1.74, V100 1.03, RTX 4080 1.00, Ada 0.77. Until the DRAM traffic is measured, **ns/day per TFLOPS** is the safer comparison (V100 1.28, Ada 1.23, RTX 4080 1.00, A4500 0.98).
3. **Largest single gap: the Ada with boxes of 139k beads and more.** Boxes of 64k to 91k beads take 1.8 to 2.2 times as long as on the RTX 4080, the three large ones 2.9 to 3.0 times. That is about 70 to 100 µs per step too much. The A4500 and the V100 show no such jump. In DOPE142k two causes of about equal size add up:
   - **Power limit, about 47 µs.** The card is at its 70 W limit all the time (136 of 137 samples) and runs at 1,590 MHz, in DOPE71k at 1,898 MHz. The other two large boxes ran just as slowly in the release benchmark (1,560 MHz).
   - **Something besides the clock, about 50 µs, probably memory.** Counted in clock cycles, the Ada needs as many as the A4500 in DOPE71k and in the 180k box (0 and 2 % more), but 16 and 20 % more in the two large membranes with a mesh. There 33 to 34 MB of lists and coordinates plus the mesh come close to the 48 MB of its L2 cache. The DRAM traffic itself was not measured.
4. **A4500 and V100: the lists are too large for the cache (6 MB).** In 9 of 12 boxes V77 has to read lists and coordinates from the DRAM in every step. At the peak rate of the DRAM this alone takes 19 to 31 % of the step on the A4500 and 11 to 22 % on the V100. Smaller lists would help there.
5. **Small boxes with a mesh wait for the chain of kernels.** Three kernels have to run one after another. The launches alone cost 6 to 10 % of the step in the 10k and 18k boxes. In DOPE71k the mesh needs 0.6 µs of arithmetic at the peak of the RTX 4080, but its three kernels take 16.9 µs.

| Time per step, RTX 4080 = 1 | Ada | A4500 | V100 |
|---|---:|---:|---:|
| 6 boxes, 64k to 91k beads | 1.8 to 2.2 | 2.1 to 2.5 | 2.5 to 3.0 |
| 3 boxes, 139k to 180k beads | **2.9 to 3.0** | 2.4 to 2.6 | 2.6 to 2.9 |

## What is not settled yet

- **Stock reference.** `S_raw` and `S_norm` use stock on our RTX 4080, which runs under WSL2 with 4 CPU threads. Stock spends 24 to 70 % of its time there waiting for data from the GPU. In 5 of 12 boxes it is even faster on the V100 node. A box B with the same 67,566 beads and 20 fs reached 11,240 ns/day with stock on a Linux host with an RTX 4080 SUPER (2026-12-18; other settings may differ), here it reaches 2,635. So the level of both numbers is too high, for B by up to about 4 times. The order of the cards is not affected, because stock cancels out. A clean reference needs 12 short stock runs on a Linux host with an RTX 4080, and the PI's permission.
- **Power of V77 (`P_sust`): measured in one box only.** Ada, DOPE142k: 70.0 W, which is the power limit. The values in the benchmark files (31 to 33 W on the Ada) include the start of the program. For all other rows Table 4 gives lower bounds, calculated with the power limit.
- **Clocks.** RTX 4080: 2,820 MHz, measured while V77 was running (the benchmark file says 2,505 to 2,812, which is too low). Ada, DOPE142k: 1,590 MHz, measured under load; the benchmark file says 1,560. All other clocks of the Ada and the A4500 are from the benchmark files, whose runs were short.
- **L2 cache.** 48 MB for the Ada and 6 MB for the A4500 are from data sheets and card databases, not read from the cards.
- **RTX 4070 Ti SUPER.** Ready in the script, no measurement yet.

NOVA's new benchmark script (`v78_paired_bench.py`) records clock and power under load and the time of the steps alone. With its files, power and clocks of the other boxes are settled without any change to this script.

## Method

| Quantity | How |
|---|---|
| TFLOPS | 2 x FP32 units x clock |
| `t_roof` | the largest of: useful FLOPs / TFLOPS, smallest number of bytes / DRAM bandwidth, chain of kernels x launch time |
| `η_roof` | `t_roof` / time per step |
| `S_raw` | V77 / stock on the same card, only if both stock rounds agree within 10 % |
| `S_norm` | (V77 / stock on the RTX 4080) / (`t_roof` of the RTX 4080 / `t_roof` of the card). `~`: this stock value is not clean |
| "with L2" | the same without the DRAM limit, if the data of the pair kernels fit into the L2 cache |

- **Useful work** was counted from the start frames: each pair once and only inside the cutoff, no lists, no repeated work. Pairs by ATLAS, mesh and direct sum by SOLIS, everything else by KIRA. A second, independent count (`count_work.py`) gives the same LJ pairs within 0.001 %, the charge pairs within 1 % (it leaves out the excluded ones) and the mesh within 15 %. The direct sum of SURF102 differs by a factor of 1.7 because the second count uses a simpler formula; it is 13 % of the work of that box.
- **Time per step:** RTX 4080 from the steps alone, other cards from the slope of the whole run (error at most 2.3 %).
- **Launch time:** shortest kernel plus the pause before the next one, from traces: RTX 4080 1.1 µs, Ada and A4500 1.2 µs, V100 2.9 µs.
- **Kernel budgets in SPEC-08, section 3.1** come from traces of 400 steps and are 7 to 11 % above the real step (for example 24.2 instead of 22.7 µs for B).
- **RTX A4500: 640 GB/s** ([NVIDIA data sheet](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a4500-datasheet.pdf)), not 384 as in SPEC-08, section 5.1. The 4 MB of L2 given there are also too small; [6 MB](https://sysrqmts.com/gpus/nvidia/quadro/rtx-a4500) is used here.
- **Prices per hour:** RTX 4070 Ti SUPER $0.19 and RTX 4080 $0.22 (offers for the 4080 SUPER), Vast, December 2026. The other cards have no hourly price for us (Euler, Expanse).

## Add a card or a new version

Add the new benchmark file to `--bench`; the card is recognised by its name. If a file contains V78, V78 is scored, otherwise V77 (`--engine` overrides this). The tables below the marker line are rewritten, the text above stays.

```
gpu_roofline_scorecard.py --bench bench_*.json --work work_atlas.csv work_solis.csv work_kira.csv --lists lists_atlas.csv \
  --telemetry telemetry_load.json --steps local_4080=bench_local_4080_steps.txt --out-md THIS_FILE --out-json scorecard_v77.json
gpu_roofline_scorecard.py --selftest
```

<!-- tables written by gpu_roofline_scorecard.py, do not edit below -->

Engine: v77, 48 rows. Where the numbers come from:

- RTX 4000 SFF Ada: time from the whole run; clock: DOPE142k: 10 samples per second over 17 s of steps, card at its 70 W limit, Euler job 186159; other boxes: whole short run
- RTX 4000 SFF Ada: time from the whole run; clock: whole short run
- RTX A4500: time from the whole run; clock: whole short run
- RTX 4080: time from the steps alone; clock: nvidia-smi for 30 s while V77 ran a small Swarm-CG box at 72 to 74 W, 2026-12-23; stock runs at 139 to 200 W: 2805 MHz
- V100 SXM2: time from the whole run; clock: whole short run

### Table 1. Cards, medians over the 12 boxes

| Card | Clock (MHz) | TFLOPS | % of FP32 peak | ns/day per TFLOPS, RTX 4080 = 1 | % of DRAM peak | η_roof | S_norm, RTX 4080 = 1 | η with L2 | S_norm with L2, RTX 4080 = 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 4000 SFF Ada | 1,560 to 2,355 | 19.2 to 28.9 | 3.4 | 1.23 | 19.6 | 19.6 % | 1.30 | 3.8 % | 0.77 |
| RTX A4500 | 1,680 to 1,890 | 24.1 to 27.1 | 2.7 | 0.98 | 8.3 | 8.3 % | 0.52 | 8.3 % | 1.74 |
| RTX 4080 | 2,820 | 54.9 | 3.0 | 1.00 | 16.9 | 16.9 % | 1.00 | 5.2 % | 1.00 |
| V100 SXM2 | 1,530 | 15.7 | 3.8 | 1.28 | 5.0 | 5.8 % | 0.33 | 5.8 % | 1.03 |

### Table 2. All numbers of section 5, by box and card

| Box | Card | t_step (µs) | ns/day | f_sust | TFLOPS | ns/d/TFLOPS | % FP32 | ns/d/(TB/s) | % DRAM | t_roof (µs), limit | η_roof | S_raw | S_norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W1_B_rf | RTX 4000 SFF Ada | 49.5 | 34,909 | 1,988 | 24.4 | 1,429 | 3.8 | 124,675 | 25.3 | 12.5 DRAM | 25 % | n/a | 33.9 |
| W1_B_rf | RTX A4500 | 55.8 | 30,984 | 1,710 | 24.5 | 1,264 | 3.4 | 48,413 | 9.8 | 5.5 DRAM | 10 % | n/a | 13.2 |
| W1_B_rf | RTX 4080 | 22.7 | 76,123 | 2,820 | 54.9 | 1,387 | 3.7 | 106,199 | 21.6 | 4.9 DRAM | 22 % | 28.9 | 28.9 |
| W1_B_rf | V100 SXM2 | 55.7 | 31,040 | 1,530 | 15.7 | 1,981 | 5.3 | 34,489 | 7.0 | 3.9 DRAM | 7 % | 6.6 | 9.4 |
| W1_SURF1149_rf | RTX 4000 SFF Ada | 55.7 | 31,012 | 2,074 | 25.5 | 1,217 | 3.3 | 110,758 | 22.6 | 12.6 DRAM | 23 % | n/a | 25.9 |
| W1_SURF1149_rf | RTX A4500 | 65.6 | 26,354 | 1,830 | 26.2 | 1,005 | 2.7 | 41,177 | 8.4 | 5.5 DRAM | 8 % | n/a | 9.6 |
| W1_SURF1149_rf | RTX 4080 | 26.1 | 66,207 | 2,820 | 54.9 | 1,207 | 3.3 | 92,365 | 18.8 | 4.9 DRAM | 19 % | 21.6 | 21.6 |
| W1_SURF1149_rf | V100 SXM2 | 71.5 | 24,185 | 1,530 | 15.7 | 1,544 | 4.2 | 26,872 | 5.5 | 3.9 DRAM | 5 % | 6.7 | 6.3 |
| W2_SURF102_pme | RTX 4000 SFF Ada | 71.4 | 24,212 | 1,905 | 23.4 | 1,034 | 3.3 | 86,471 | 17.7 | 12.6 DRAM | 18 % | n/a | 33.9 |
| W2_SURF102_pme | RTX A4500 | 85.0 | 20,329 | 1,830 | 26.2 | 775 | 2.5 | 31,765 | 6.5 | 5.5 DRAM | 7 % | 17.0 | 12.5 |
| W2_SURF102_pme | RTX 4080 | 40.1 | 43,092 | 2,820 | 54.9 | 785 | 2.5 | 60,118 | 12.3 | 4.9 DRAM | 12 % | 23.6 | 23.6 |
| W2_SURF102_pme | V100 SXM2 | 100.6 | 17,182 | 1,530 | 15.7 | 1,097 | 3.5 | 19,091 | 3.9 | 5.8 launch | 6 % | 22.4 | 11.0 |
| W2_SURF674_pme | RTX 4000 SFF Ada | 106.0 | 16,296 | 1,792 | 22.0 | 740 | 3.5 | 58,199 | 19.6 | 20.8 DRAM | 20 % | n/a | 29.5 ~ |
| W2_SURF674_pme | RTX A4500 | 117.6 | 14,696 | 1,789 | 25.6 | 573 | 2.7 | 22,963 | 7.7 | 9.1 DRAM | 8 % | 18.0 | 11.6 ~ |
| W2_SURF674_pme | RTX 4080 | 53.1 | 32,542 | 2,820 | 54.9 | 593 | 2.8 | 45,400 | 15.3 | 8.1 DRAM | 15 % | n/a | 23.0 ~ |
| W2_SURF674_pme | V100 SXM2 | 161.5 | 10,702 | 1,530 | 15.7 | 683 | 3.2 | 11,891 | 4.0 | 8.7 launch | 5 % | 15.9 | 8.1 ~ |
| W2_SURF1033x2_180k | RTX 4000 SFF Ada | 224.4 | 3,851 | 1,560 | 19.2 | 201 | 4.1 | 13,752 | 18.3 | 41.0 DRAM | 18 % | 41.0 | 45.3 |
| W2_SURF1033x2_180k | RTX A4500 | 198.9 | 4,344 | 1,732 | 24.8 | 175 | 3.6 | 6,788 | 9.0 | 17.9 DRAM | 9 % | 25.0 | 22.3 |
| W2_SURF1033x2_180k | RTX 4080 | 76.7 | 11,265 | 2,820 | 54.9 | 205 | 4.2 | 15,715 | 20.9 | 16.0 DRAM | 21 % | 51.7 | 51.7 |
| W2_SURF1033x2_180k | V100 SXM2 | 218.4 | 3,955 | 1,530 | 15.7 | 252 | 5.2 | 4,395 | 5.8 | 12.8 DRAM | 6 % | 23.4 | 14.5 |
| W3_SC_SURF1319_23k | RTX 4000 SFF Ada | 33.5 | 51,659 | 2,160 | 26.5 | 1,946 | 2.4 | 184,497 | 12.9 | 4.3 DRAM | 13 % | 13.6 | 29.9 |
| W3_SC_SURF1319_23k | RTX A4500 | 37.6 | 45,982 | 1,852 | 26.6 | 1,732 | 2.1 | 71,847 | 5.0 | 1.9 DRAM | 5 % | 12.9 | 11.7 |
| W3_SC_SURF1319_23k | RTX 4080 | 20.7 | 83,478 | 2,820 | 54.9 | 1,521 | 1.9 | 116,460 | 8.1 | 1.7 DRAM | 8 % | 18.9 | 18.9 |
| W3_SC_SURF1319_23k | V100 SXM2 | 59.1 | 29,214 | 1,530 | 15.7 | 1,865 | 2.3 | 32,460 | 2.3 | 2.9 launch | 5 % | 6.4 | 11.4 |
| W3_DOPE_pme | RTX 4000 SFF Ada | 48.3 | 35,776 | 2,272 | 27.9 | 1,281 | 2.0 | 127,773 | 15.2 | 7.3 DRAM | 15 % | n/a | 21.2 |
| W3_DOPE_pme | RTX A4500 | 62.7 | 27,560 | 1,886 | 27.0 | 1,019 | 1.6 | 43,062 | 5.1 | 3.6 launch | 6 % | 4.5 | 8.0 |
| W3_DOPE_pme | RTX 4080 | 33.8 | 51,124 | 2,820 | 54.9 | 932 | 1.5 | 71,323 | 8.5 | 3.3 launch | 10 % | 13.7 | 13.7 |
| W3_DOPE_pme | V100 SXM2 | 102.8 | 16,806 | 1,530 | 15.7 | 1,073 | 1.7 | 18,673 | 2.2 | 8.7 launch | 8 % | 3.9 | 11.8 |
| W3_POPG_pme | RTX 4000 SFF Ada | 41.4 | 41,719 | 2,355 | 28.9 | 1,442 | 1.3 | 148,996 | 13.3 | 5.5 DRAM | 13 % | n/a | 16.7 |
| W3_POPG_pme | RTX A4500 | 55.1 | 31,350 | 1,890 | 27.1 | 1,157 | 1.0 | 48,984 | 4.4 | 3.6 launch | 7 % | 4.8 | 8.2 |
| W3_POPG_pme | RTX 4080 | 34.2 | 50,526 | 2,820 | 54.9 | 921 | 0.8 | 70,489 | 6.3 | 3.3 launch | 10 % | 12.1 | 12.1 |
| W3_POPG_pme | V100 SXM2 | 94.4 | 18,301 | 1,530 | 15.7 | 1,168 | 1.0 | 20,335 | 1.8 | 8.7 launch | 9 % | 3.7 | 11.5 |
| W4_DOPE71k_pme | RTX 4000 SFF Ada | 119.8 | 14,418 | 1,898 | 23.3 | 618 | 3.9 | 51,493 | 24.5 | 29.3 DRAM | 24 % | n/a | 16.9 |
| W4_DOPE71k_pme | RTX A4500 | 129.6 | 13,338 | 1,755 | 25.2 | 530 | 3.4 | 20,841 | 9.9 | 12.8 DRAM | 10 % | 11.3 | 6.9 |
| W4_DOPE71k_pme | RTX 4080 | 62.0 | 27,871 | 2,820 | 54.9 | 508 | 3.2 | 38,882 | 18.5 | 11.5 DRAM | 18 % | 12.8 | 12.8 |
| W4_DOPE71k_pme | V100 SXM2 | 168.2 | 10,270 | 1,530 | 15.7 | 656 | 4.2 | 11,412 | 5.4 | 9.1 DRAM | 5 % | 10.3 | 3.8 |
| W4_POPG71k_L_pme | RTX 4000 SFF Ada | 124.1 | 13,924 | 1,792 | 22.0 | 632 | 3.3 | 49,729 | 20.3 | 25.2 DRAM | 20 % | n/a | 24.0 |
| W4_POPG71k_L_pme | RTX A4500 | 133.2 | 12,973 | 1,762 | 25.3 | 514 | 2.7 | 20,270 | 8.3 | 11.0 DRAM | 8 % | 17.7 | 9.8 |
| W4_POPG71k_L_pme | RTX 4080 | 64.5 | 26,791 | 2,820 | 54.9 | 488 | 2.6 | 37,375 | 15.2 | 9.8 DRAM | 15 % | 18.0 | 18.0 |
| W4_POPG71k_L_pme | V100 SXM2 | 169.2 | 10,213 | 1,530 | 15.7 | 652 | 3.4 | 11,348 | 4.6 | 8.7 launch | 5 % | 15.0 | 6.1 |
| W4_POPC_DOPE_142k_pme | RTX 4000 SFF Ada | 293.9 | 5,881 | 1,590 | 19.5 | 301 | 3.9 | 21,002 | 20.0 | 58.6 DRAM | 20 % | n/a | 20.1 |
| W4_POPC_DOPE_142k_pme | RTX A4500 | 230.8 | 7,488 | 1,680 | 24.1 | 311 | 4.0 | 11,700 | 11.1 | 25.6 DRAM | 11 % | n/a | 11.2 |
| W4_POPC_DOPE_142k_pme | RTX 4080 | 97.8 | 17,669 | 2,820 | 54.9 | 322 | 4.2 | 24,649 | 23.4 | 22.9 DRAM | 23 % | 23.6 | 23.6 |
| W4_POPC_DOPE_142k_pme | V100 SXM2 | 258.5 | 6,686 | 1,530 | 15.7 | 427 | 5.5 | 7,429 | 7.1 | 18.2 DRAM | 7 % | 14.8 | 7.1 |
| W4_POPC_CHOL_139k_pme | RTX 4000 SFF Ada | 284.2 | 6,080 | 1,560 | 19.2 | 317 | 3.8 | 21,713 | 19.5 | 55.5 DRAM | 20 % | n/a | 23.5 |
| W4_POPC_CHOL_139k_pme | RTX A4500 | 225.8 | 7,654 | 1,695 | 24.3 | 315 | 3.8 | 11,959 | 10.8 | 24.3 DRAM | 11 % | 15.3 | 12.9 |
| W4_POPC_CHOL_139k_pme | RTX 4080 | 94.3 | 18,324 | 2,820 | 54.9 | 334 | 4.0 | 25,564 | 23.0 | 21.7 DRAM | 23 % | 27.7 | 27.7 |
| W4_POPC_CHOL_139k_pme | V100 SXM2 | 247.5 | 6,983 | 1,530 | 15.7 | 446 | 5.4 | 7,759 | 7.0 | 17.3 DRAM | 7 % | 15.8 | 8.4 |

### Table 3. η with the L2 cache taken into account

The DRAM limit is left out where the lists and coordinates of the pair kernels fit into the L2 cache. In brackets: share of the step that these data need
at the peak of the DRAM where they do not fit.

| Box | MB per step | RTX 4000 SFF Ada | RTX A4500 | RTX 4080 | V100 SXM2 |
|---|---:|---:|---:|---:|---:|
| W1_B_rf | 11.2 | 4 % FP32 | 10 % DRAM (31 %) | 5 % launch | 7 % DRAM (22 %) |
| W1_SURF1149_rf | 11.3 | 3 % FP32 | 8 % DRAM (27 %) | 4 % launch | 5 % DRAM (18 %) |
| W2_SURF102_pme | 11.2 | 3 % launch | 7 % DRAM (21 %) | 5 % launch | 6 % launch (12 %) |
| W2_SURF674_pme | 18.1 | 4 % FP32 | 8 % DRAM (24 %) | 6 % launch | 5 % launch (12 %) |
| W2_SURF1033x2_180k | 32.1 | 4 % FP32 | 9 % DRAM (25 %) | 4 % launch | 6 % DRAM (16 %) |
| W3_SC_SURF1319_23k | 4.7 | 4 % launch | 3 % launch | 5 % launch | 5 % launch |
| W3_DOPE_pme | 5.4 | 7 % launch | 6 % launch | 10 % launch | 8 % launch |
| W3_POPG_pme | 3.4 | 9 % launch | 7 % launch | 10 % launch | 9 % launch |
| W4_DOPE71k_pme | 17.7 | 4 % FP32 | 10 % DRAM (21 %) | 5 % launch | 5 % DRAM (12 %) |
| W4_POPG71k_L_pme | 16.1 | 3 % FP32 | 8 % DRAM (19 %) | 5 % launch | 5 % launch (11 %) |
| W4_POPC_DOPE_142k_pme | 34.3 | 4 % FP32 | 11 % DRAM (23 %) | 4 % FP32 | 7 % DRAM (15 %) |
| W4_POPC_CHOL_139k_pme | 32.8 | 4 % FP32 | 11 % DRAM (23 %) | 4 % FP32 | 7 % DRAM (15 %) |

### Table 4. Energy and cost

Per watt under load where it was measured; otherwise a lower bound (≥) with the power limit of the card.

| Box | RTX 4000 SFF Ada (ns/day per W) | RTX A4500 (ns/day per W) | RTX 4080 (ns/day per W) | RTX 4080 (ns/day per $/h) | V100 SXM2 (ns/day per W) |
|---|---:|---:|---:|---:|---:|
| W1_B_rf | ≥ 499 | ≥ 155 | ≥ 238 | 346,015 | ≥ 103 |
| W1_SURF1149_rf | ≥ 443 | ≥ 132 | ≥ 207 | 300,940 | ≥ 81 |
| W2_SURF102_pme | ≥ 346 | ≥ 102 | ≥ 135 | 195,874 | ≥ 57 |
| W2_SURF674_pme | ≥ 233 | ≥ 73 | ≥ 102 | 147,920 | ≥ 36 |
| W2_SURF1033x2_180k | ≥ 55 | ≥ 22 | ≥ 35 | 51,203 | ≥ 13 |
| W3_SC_SURF1319_23k | ≥ 738 | ≥ 230 | ≥ 261 | 379,447 | ≥ 97 |
| W3_DOPE_pme | ≥ 511 | ≥ 138 | ≥ 160 | 232,383 | ≥ 56 |
| W3_POPG_pme | ≥ 596 | ≥ 157 | ≥ 158 | 229,665 | ≥ 61 |
| W4_DOPE71k_pme | ≥ 206 | ≥ 67 | ≥ 87 | 126,686 | ≥ 34 |
| W4_POPG71k_L_pme | ≥ 199 | ≥ 65 | ≥ 84 | 121,776 | ≥ 34 |
| W4_POPC_DOPE_142k_pme | 84 at 70 W | ≥ 37 | ≥ 55 | 80,312 | ≥ 22 |
| W4_POPC_CHOL_139k_pme | ≥ 87 | ≥ 38 | ≥ 57 | 83,293 | ≥ 23 |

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
