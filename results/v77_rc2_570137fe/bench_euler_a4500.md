# V77 Paired ABBA Slope Benchmark — `euler_a4500`
- GPU: `NVIDIA RTX A4500, 580.159.04, 8.6, 200.00 W`

| System | Workload | V77 us/step (ns/d) | V76.1b us/step (ns/d) | Stock us/step (ns/d) | V77/V76.1b | V77/Stock | V77 Power/Clock | V77 Path Check |
|---|---|---:|---:|---:|---:|---:|---|---|
| `W1_B_rf` | `W1_neutral_bulk_rf` | 55.77 (30982) | 67.35 (25657) | 225.60 (7660) | 1.21x | 4.05x | 76.5W / 1710.0MHz | OK(4/4 0x0) |
| `W1_SURF1149_rf` | `W1_neutral_bulk_rf` | 65.57 (26352) | 77.20 (22383) | 542.40 (3186) | 1.18x | 8.27x | 84.8W / 1830.0MHz | OK(4/4 0x0) |
| `W2_SURF102_pme` | `W2_charged_bulk_direct_ewald` | 85.00 (20329) | 101.67 (16997) | 1448.62 (1193) | 1.20x | 17.04x | 77.0W / 1830.0MHz | OK(4/4 0x0) |
| `W2_SURF674_pme` | `W2_charged_bulk_direct_ewald` | 117.58 (14696) | 143.12 (12073) | 2111.17 (818) | 1.22x | 17.96x | 77.8W / 1789.0MHz | OK(4/4 0x0) |
| `W2_SURF1033x2_180k` | `W2_charged_bulk_direct_ewald` | 198.88 (4344) | 289.81 (2981) | 4970.50 (174) | 1.46x | 24.99x | 77.9W / 1732.0MHz | OK(4/4 0x0) |
| `W3_SC_SURF1319_23k` | `W3_small_1x1_membrane` | 37.58 (45988) | 70.65 (24459) | 486.10 (3555) | 1.88x | 12.94x | 77.5W / 1852.0MHz | OK(4/4 0x0) |
| `W3_DOPE_pme` | `W3_small_1x1_membrane` | 62.70 (27560) | 94.65 (18257) | 279.50 (6182) | 1.51x | 4.46x | 80.5W / 1886.0MHz | OK(4/4 0x0) |
| `W3_POPG_pme` | `W3_small_1x1_membrane` | 55.12 (31347) | 75.62 (22850) | 263.20 (6565) | 1.37x | 4.78x | 77.0W / 1890.0MHz | OK(4/4 0x0) |
| `W4_DOPE71k_pme` | `W4_large_spme_2x2_membrane` | 129.55 (13338) | 206.45 (8370) | 1465.00 (1180) | 1.59x | 11.31x | 77.0W / 1755.0MHz | OK(4/4 0x0) |
| `W4_POPG71k_L_pme` | `W4_large_spme_2x2_membrane` | 133.20 (12973) | 224.85 (7685) | 2361.20 (732) | 1.69x | 17.73x | 77.7W / 1762.0MHz | OK(4/4 0x0) |
| `W4_POPC_DOPE_142k_pme` | `W4_large_spme_2x2_membrane` | 230.77 (7488) | 395.08 (4374) | 3752.81 (460) | 1.71x | 16.26x | 77.7W / 1680.0MHz | OK(4/4 0x0) |
| `W4_POPC_CHOL_139k_pme` | `W4_large_spme_2x2_membrane` | 225.77 (7654) | 407.62 (4239) | 3445.94 (502) | 1.81x | 15.26x | 77.6W / 1695.0MHz | OK(4/4 0x0) |
