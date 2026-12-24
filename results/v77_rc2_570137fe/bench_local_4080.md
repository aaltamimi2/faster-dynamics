# V77 Paired ABBA Slope Benchmark — `local_4080`
- GPU: `NVIDIA GeForce RTX 4080, 617.24, 8.9, 320.00 W`

| System | Workload | V77 us/step (ns/d) | V76.1b us/step (ns/d) | Stock us/step (ns/d) | V77/V76.1b | V77/Stock | V77 Power/Clock | V77 Path Check |
|---|---|---:|---:|---:|---:|---:|---|---|
| `W1_B_rf` | `W1_neutral_bulk_rf` | 23.10 (74805) | 27.27 (63355) | 655.70 (2635) | 1.18x | 28.39x | 47.5W / 2584.0MHz | OK(4/4 0x0) |
| `W1_SURF1149_rf` | `W1_neutral_bulk_rf` | 26.55 (65085) | 32.60 (53006) | 562.70 (3071) | 1.23x | 21.19x | 46.3W / 2655.0MHz | OK(4/4 0x0) |
| `W2_SURF102_pme` | `W2_charged_bulk_direct_ewald` | 39.20 (44082) | 47.07 (36714) | 946.12 (1826) | 1.20x | 24.14x | 49.3W / 2655.0MHz | OK(4/4 0x0) |
| `W2_SURF674_pme` | `W2_charged_bulk_direct_ewald` | 42.12 (41021) | 61.75 (27984) | 1220.00 (1416) | 1.47x | 28.96x | 47.1W / 2505.0MHz | OK(4/4 0x0) |
| `W2_SURF1033x2_180k` | `W2_charged_bulk_direct_ewald` | 89.19 (9688) | 94.50 (9143) | 3966.50 (218) | 1.06x | 44.47x | 46.5W / 2505.0MHz | OK(4/4 0x0) |
| `W3_SC_SURF1319_23k` | `W3_small_1x1_membrane` | 21.02 (82188) | 31.92 (54127) | 391.20 (4417) | 1.52x | 18.61x | 47.0W / 2655.0MHz | OK(4/4 0x0) |
| `W3_DOPE_pme` | `W3_small_1x1_membrane` | 33.67 (51314) | 39.00 (44308) | 461.80 (3742) | 1.16x | 13.72x | 50.0W / 2700.0MHz | OK(4/4 0x0) |
| `W3_POPG_pme` | `W3_small_1x1_membrane` | 34.50 (50087) | 36.38 (47505) | 413.30 (4181) | 1.05x | 11.98x | 48.3W / 2812.0MHz | OK(4/4 0x0) |
| `W4_DOPE71k_pme` | `W4_large_spme_2x2_membrane` | 62.75 (27538) | 111.35 (15519) | 792.40 (2181) | 1.77x | 12.63x | 49.9W / 2730.0MHz | OK(4/4 0x0) |
| `W4_POPG71k_L_pme` | `W4_large_spme_2x2_membrane` | 71.10 (24304) | 119.55 (14454) | 1163.00 (1486) | 1.68x | 16.36x | 48.3W / 2580.0MHz | OK(4/4 0x0) |
| `W4_POPC_DOPE_142k_pme` | `W4_large_spme_2x2_membrane` | 93.46 (18489) | 189.31 (9128) | 2311.56 (748) | 2.03x | 24.73x | 48.2W / 2576.0MHz | OK(4/4 0x0) |
| `W4_POPC_CHOL_139k_pme` | `W4_large_spme_2x2_membrane` | 94.85 (18219) | 207.85 (8314) | 2610.31 (662) | 2.19x | 27.52x | 44.8W / 2505.0MHz | OK(4/4 0x0) |
