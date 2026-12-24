# V77 Paired ABBA Slope Benchmark — `euler_vanlehn`
- GPU: `NVIDIA RTX 4000 SFF Ada Generation, 580.159.04, 8.9, 70.00 W`

| System | Workload | V77 us/step (ns/d) | V76.1b us/step (ns/d) | Stock us/step (ns/d) | V77/V76.1b | V77/Stock | V77 Power/Clock | V77 Path Check |
|---|---|---:|---:|---:|---:|---:|---|---|
| `W1_B_rf` | `W1_neutral_bulk_rf` | 49.50 (34909) | 61.58 (28063) | -1089.70 (0) | 1.24x | -22.01x | 31.4W / 1988.0MHz | OK(4/4 0x0) |
| `W1_SURF1149_rf` | `W1_neutral_bulk_rf` | 55.72 (31009) | 67.95 (25430) | 455.70 (3792) | 1.22x | 8.18x | 32.8W / 2074.0MHz | OK(4/4 0x0) |
| `W2_SURF102_pme` | `W2_charged_bulk_direct_ewald` | 71.37 (24213) | 89.03 (19408) | 568.75 (3038) | 1.25x | 7.97x | 31.7W / 1905.0MHz | OK(4/4 0x0) |
| `W2_SURF674_pme` | `W2_charged_bulk_direct_ewald` | 106.04 (16296) | 142.25 (12148) | 3026.33 (571) | 1.34x | 28.54x | 32.0W / 1792.0MHz | OK(4/4 0x0) |
| `W2_SURF1033x2_180k` | `W2_charged_bulk_direct_ewald` | 224.38 (3851) | 312.50 (2765) | 9199.00 (94) | 1.39x | 41.00x | 32.3W / 1560.0MHz | OK(4/4 0x0) |
| `W3_SC_SURF1319_23k` | `W3_small_1x1_membrane` | 33.45 (51659) | 71.30 (24236) | 455.80 (3791) | 2.13x | 13.63x | 31.1W / 2160.0MHz | OK(4/4 0x0) |
| `W3_DOPE_pme` | `W3_small_1x1_membrane` | 48.30 (35776) | 94.58 (18271) | 178.50 (9681) | 1.96x | 3.70x | 33.2W / 2272.0MHz | OK(4/4 0x0) |
| `W3_POPG_pme` | `W3_small_1x1_membrane` | 41.42 (41714) | 71.40 (24202) | 362.00 (4774) | 1.72x | 8.74x | 32.8W / 2355.0MHz | OK(4/4 0x0) |
| `W4_DOPE71k_pme` | `W4_large_spme_2x2_membrane` | 119.85 (14418) | 217.95 (7928) | 952.40 (1814) | 1.82x | 7.95x | 33.2W / 1898.0MHz | OK(4/4 0x0) |
| `W4_POPG71k_L_pme` | `W4_large_spme_2x2_membrane` | 124.10 (13924) | 224.20 (7707) | 1564.80 (1104) | 1.81x | 12.61x | 32.7W / 1792.0MHz | OK(4/4 0x0) |
| `W4_POPC_DOPE_142k_pme` | `W4_large_spme_2x2_membrane` | 293.85 (5881) | 479.00 (3608) | 3927.19 (440) | 1.63x | 13.36x | 32.2W / 1560.0MHz | OK(4/4 0x0) |
| `W4_POPC_CHOL_139k_pme` | `W4_large_spme_2x2_membrane` | 284.23 (6080) | 448.15 (3856) | 4660.62 (371) | 1.58x | 16.40x | 32.9W / 1560.0MHz | OK(4/4 0x0) |
