# RF timing and short-run numerical controls for V71.1

On an RTX 4080 SUPER and Ryzen 9 5950X, V71.1 reached **6.57× at p4 and 6.95× at p8 on A** and **5.92× at p10 on B**. These are ratios of the candidate and stock median throughputs. Each comparison used three interleaved pairs. Here p is the inner-list pruning interval in integration steps. The two A settings have separate stock measurements. The results establish throughput on this host. They do not establish long-time sampling equivalence or a 10× speedup.

## Throughput

| System and interval | Stock ns/day | V71.1 ns/day | Ratio of medians | Individual pair ratios | Slowest V71.1 / fastest stock |
| --- | ---: | ---: | ---: | --- | ---: |
| A p4 | 14,875.603 | 97,784.981 | 6.574× | 6.428, 6.636, 6.579 | 6.428× |
| A p8 | 14,652.748 | 101,896.124 | 6.954× | 6.892, 7.017, 6.955 | 6.892× |
| B p10 | 11,239.785 | 66,524.331 | 5.919× | 5.877, 6.086, 5.924 | 5.764× |

B stock varied from 10,721.417 to 11,320.244 ns/day, a spread of 5.3% of the faster run. The B candidate ranged from 65,252.828 to 66,580.127. For the same stock medians, a 10× result would require average step times of 11.616 µs on A p4, 11.793 µs on A p8 and 15.374 µs on B p10. The measured V71.1 medians were 17.671, 16.958 and 25.975 µs.

The timing series comprised 18 V70 and V71.1 comparison runs, six single-run stock screens, then 18 stock and V71.1 runs. All 42 had measured intervals of at least 38.767 s. A used 2,400,000 steps per paired run and B used 1,500,000. Both reset counters at step 5,000. A produced 481 energy records, 97 trajectory frames and 97 log records per paired arm. B produced 61, 151 and 31. The 400,000-step A and 300,000-step B stock screens selected v2026.4 for both systems from that release, main and v2025.6, using the prior per-release launch configurations. Stock used six OpenMP threads and CPU update on A, 16 threads and GPU update on B. Both stock arms used GPU bonded interactions. V71.1 used eight threads and the native graph path. The data do not represent a new exhaustive tuning sweep on this host.

The same-host V71.1 / V70 median paired ratios were 0.98024 on A p4, 0.98033 on A p8 and 0.99405 on B p10. All cleared the predeclared 0.98 median and 0.97 minimum requirements. Both A results are close to the median cutoff. Separate screen and paired measurements used the same physical device, with a stop and resume before the first stock pair. No measurements from another GPU enter the table.

## Evidence for numerical agreement and its limits

Test C here means a cholesterol stress test on the **A** reaction-field membrane. It is distinct from the separate charged System C study. The original comparison against dynamically pruned stock retains 180 failed labels. The single-list GPU comparison retains 29 against V71.1 and 184 against dynamic stock. Each count is a count of labels, which can share a cause. The original verdict remains **inconclusive**. No threshold or system input was changed to obtain a passing score.

Two new CPU builds of the same main commit supplied a double-precision AVX2 reference and a single-precision no-SIMD control. The earlier CPU SIMD and single-list GPU measurements were reused. The following results are supplemental.

* At step zero, the two starting states with two V71.1 repeats each passed all 112 scalar checks and all four RMS checks over the six independent virial components. A separately implemented scorer reproduced all 336 signed differences. As one example, the tail-state Vir-ZZ reference was 113.97812 kJ/mol. The differences were +0.10513 for V71.1, +0.20742 for CPU SIMD and +0.07241 for CPU without SIMD.
* At steps 1, 2, 5, 10 and 25 all 20 comparisons passed the position and virial RMS criteria. Relative to the largest of the three stock-control errors from double precision, the largest V71.1 ratios were 1.115 for positions and 1.250 for virial, within the predeclared factor of three.
* Step 100 was descriptive. For the pinned state, RMS position errors from double precision were 0.0000490–0.0000493 nm for V71.1 and 0.000543–0.000563 nm for tuned stock. For the tail state they were 0.0001046–0.0001047 and 0.000562–0.000564 nm. These short comparisons cannot resolve equilibrium bias.

The independent grouped cholesterol diagnostic passed 11 checks at each of six group counts. Post-spread positions and velocities agreed bitwise, and the constraint virial met its tolerance. A separate test of the proposed V71.2 launch guard passed 30 checks at a device limit of 14 constraint warps. This is a standalone kernel test. It does not assign V71.1 timings to V71.2.

## Reproduction identifiers

The engine patch targets GROMACS commit `05a553da8ab70cec2657bb669adbc3927ba42d64`. Both arms used the same pinned TPR and byte-identical production MDP within each comparison.

| Item | SHA-256 |
| --- | --- |
| V71.1 patch | `1c75ec0edb7ab53e47bb57d0fdf7cf909ad7e772fe4256eaa4a9ccfc0e661051` |
| V71.1 shared library | `e738c06363aecadec18e313a0cd6b7d240e165edc1d2f86e37b5ab8c778f735f` |
| A MDP | `835a997d97a6fccdd3e648fa72a738857ef895b7f2cbe373f75982f53ad96ca4` |
| A paired TPR | `6b62795f4f4fcc5c989c2b717f80f056d8f3217a834199f5a55e8c87a4adc7ec` |
| B MDP | `cd9a4395a3f0c615b18730b4736b9d59f82ed6b39b5a837c8a11d10e28488bda` |
| B paired TPR | `9f74b8207172bab8e486e3200168255332594ec3a680119997f8f5aaab66c092` |
| Six-report timing audit | `81b79928be6be050cbfab969a04dd466133bebf19ee3a52b7d6e801c478c2cd6` |
| CPU precision control report | `838df9f6d8ca3ac5417b23610b6115883748c4474b2bf4767b749ced124a6b08` |
| Independent step-zero score | `d8df1198db27b738f17d74e6e329deb35fc3f4546eb503ee3a5c6fcdc3f7e291` |

The archived series is `rfada01`. With the full lab records and pinned fixtures available, use `python3 -B src/astra_s2_readback.py --series rfada01 --mode timing` for the six-report check. No multi-seed cohort is included in this series.
