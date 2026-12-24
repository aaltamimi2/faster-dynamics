# V77 Paired ABBA Slope Benchmark — `expanse_v100`
- GPU: `Tesla V100-SXM2-32GB, 580.178.04, 7.0, 300.00 W`

| System | Workload | V77 us/step (ns/d) | V76.1b us/step (ns/d) | Stock us/step (ns/d) | V77/V76.1b | V77/Stock | V77 Power/Clock | V77 Path Check |
|---|---|---:|---:|---:|---:|---:|---|---|
| `W1_B_rf` | `W1_neutral_bulk_rf` | 55.67 (31037) | 68.58 (25199) | 366.00 (4721) | 1.23x | 6.57x | 72.1W / 1530.0MHz | OK(4/4 0x0) |
| `W1_SURF1149_rf` | `W1_neutral_bulk_rf` | 71.45 (24185) | 82.10 (21048) | 480.10 (3599) | 1.15x | 6.72x | 73.9W / 1530.0MHz | OK(4/4 0x0) |
| `W2_SURF102_pme` | `W2_charged_bulk_direct_ewald` | 100.57 (17183) | 117.50 (14706) | 2254.25 (767) | 1.17x | 22.41x | 74.1W / 1530.0MHz | OK(4/4 0x0) |
| `W2_SURF674_pme` | `W2_charged_bulk_direct_ewald` | 161.46 (10702) | 151.58 (11400) | 2561.17 (675) | 0.94x | 15.86x | 75.5W / 1530.0MHz | OK(4/4 0x0) |
| `W2_SURF1033x2_180k` | `W2_charged_bulk_direct_ewald` | 218.44 (3955) | 261.88 (3299) | 5103.75 (169) | 1.20x | 23.36x | 74.3W / 1530.0MHz | OK(4/4 0x0) |
| `W3_SC_SURF1319_23k` | `W3_small_1x1_membrane` | 59.15 (29214) | 75.47 (22895) | 379.30 (4556) | 1.28x | 6.41x | 74.1W / 1530.0MHz | OK(4/4 0x0) |
| `W3_DOPE_pme` | `W3_small_1x1_membrane` | 102.82 (16805) | 102.67 (16830) | 406.10 (4255) | 1.00x | 3.95x | 74.1W / 1530.0MHz | OK(4/4 0x0) |
| `W3_POPG_pme` | `W3_small_1x1_membrane` | 94.42 (18300) | 83.22 (20763) | 345.50 (5001) | 0.88x | 3.66x | 73.8W / 1530.0MHz | OK(4/4 0x0) |
| `W4_DOPE71k_pme` | `W4_large_spme_2x2_membrane` | 168.25 (10270) | 212.85 (8118) | 1741.20 (992) | 1.27x | 10.35x | 75.5W / 1530.0MHz | OK(4/4 0x0) |
| `W4_POPG71k_L_pme` | `W4_large_spme_2x2_membrane` | 169.20 (10213) | 247.45 (6983) | 2536.40 (681) | 1.46x | 14.99x | 75.2W / 1530.0MHz | OK(4/4 0x0) |
| `W4_POPC_DOPE_142k_pme` | `W4_large_spme_2x2_membrane` | 258.46 (6686) | 350.69 (4927) | 3812.81 (453) | 1.36x | 14.75x | 75.0W / 1530.0MHz | OK(4/4 0x0) |
| `W4_POPC_CHOL_139k_pme` | `W4_large_spme_2x2_membrane` | 247.46 (6983) | 420.08 (4114) | 3901.88 (443) | 1.70x | 15.77x | 75.0W / 1530.0MHz | OK(4/4 0x0) |
