# GPU-resident Martini engine on GROMACS main

This is the earlier native09 experiment on A. The [unified V70 results](astra_phase4_results.md) include both systems, the longer validation runs and all observed failures. Use that report for the current assessment.

## A paired result from 17 December 2026

The 5,259-bead membrane ran at **89,659.185 ns/day**. Its paired stock main median was **16,135.347 ns/day**. The ratio of medians was **5.5567×**. These are single simulations on one RTX 4070 Ti SUPER. The same production TPR, initial velocities, output schedule, device UUID, 2,000,000 steps and timing reset at 5,000 apply to both sides. Combined report[^raw1] and frozen source patch[^raw2] are the records for this result. The comparison uses a separate ensemble control as detailed below.

| Run | Stock main ns/day | Modified main ns/day | Stock timed seconds | Modified timed seconds |
|---|---:|---:|---:|---:|
| 1 | 16,238.845 | 89,909.544 | 212.291 | 38.343 |
| 2 | 16,113.619 | 89,404.301 | 213.941 | 38.559 |
| 3 | 16,135.347 | 89,659.185 | 213.653 | 38.450 |
| Median step interval | 107.094 µs | 19.273 µs | | |

The preselected fastest stock median across three releases was 16,765.401 ns/day for v2026.4[^raw3] in 400,000-step trials. The new run clears that separate throughput bar by **5.348×**. Stock v2026.4 cannot read main's newer TPR format. This comparison across releases and trial lengths serves as an additional speed check.

Both paired commands request one thread-MPI rank, 8 OpenMP threads, `-pin on`, GPU short-range and bonded work and CPU update. GROMACS disabled pinning on both sides because the OS CPU quota was below the logical CPU count. CPU update selection allows standard initialization with the membrane's nonlinear virtual sites. The modified executable then opts into GPU update, virtual-site, triangle LINCS, V-rescale, C-rescale, COM and energy handling inside mdrun. The custom path supports the two audited inputs. It rejects nonzero charges. The zero-charge check covers each atom individually.

* Base commit `05a553da8ab70cec2657bb669adbc3927ba42d64`. See the build recipe[^raw4], binary digests[^raw5], patch digest[^raw6], stock command[^raw7] and candidate command[^raw8].
* Input MDP SHA-256 `835a997d97a6fccdd3e648fa72a738857ef895b7f2cbe373f75982f53ad96ca4`. Both TPRs have SHA-256 `70cb1d534f42c018a83caa8d9dc7f24d701220784f32086963f84e82c1c2b8ed`.
* This run used a four-particle query, exact atom mask, directed inner rows and one sorting cell per outer radius. Outer radius 1.411 nm recomputed every 25 steps. Inner radius 1.224 nm refreshed at offsets 0, 8, 16 and 24. The Verlet buffer estimator supplies both radii for the new geometry. Each force computation still uses 1.1 nm. The first repeat[^raw9] recorded 80,001 outer searches, 320,001 inner refreshes, 20,001 energy samples and 81 compressed trajectory frames. Four distinct CUDA graphs replayed 79,920 times.
* At step 0 the relative force error was 6.1051×10⁻⁷, the largest Cartesian force error was 0.001282 kJ mol⁻¹ nm⁻¹ and the potential differed by 0.0391 kJ/mol. Relative Frobenius virial error was 2.1777×10⁻⁵. See step 0[^raw10], short trajectory divergence[^raw11], virtual site velocities[^raw12] and step 101 COM[^raw13].

### A physics comparison, 25 ns per leg

The stock controls[^raw14] show a drift reversal when rolling pruning is disabled, also observed on the CPU. The approved untimed static-list control uses the unmodified stock executable, same TPR and the single switch `GMX_DISABLE_DYNAMICPRUNING=1`. The table gives all three results. The thermodynamic report[^raw15] and structural report[^raw16] retain both comparisons.

| Quantity | Tuned stock | Stock outer only | Candidate | Tuned-stock check | Outer-only check |
|---|---:|---:|---:|---|---|
| Temperature, K | 302.9051 | 303.1703 | 303.1303 | Fail | Pass |
| Water temperature, K | 302.7796 | 303.1123 | 303.0675 | Fail | Pass |
| Lipid temperature, K | 303.0457 | 303.2352 | 303.2008 | Pass | Pass |
| Pressure, bar | 1.416 | 1.525 | 1.799 | Pass | Pass |
| Density, kg/m³ | 1085.550 | 1085.317 | 1085.176 | Pass | Pass |
| Box X, nm | 6.9252 | 6.9213 | 6.9320 | Pass | Pass |
| Box Z, nm | 11.2511 | 11.2661 | 11.2325 | Pass | Pass |
| Area per lipid, nm² | 0.332955 | 0.332538 | 0.333617 | Pass | Pass |
| Area per lipid standard deviation, nm² | 0.002548 | 0.001946 | 0.001821 | Fail | Pass |
| Conserved-energy drift, kJ/mol/ns per bead | −1.20609 | +1.17397 | +1.18425 | Fail | Pass |

The candidate passed the trajectory structure tests against both controls. It passed the full 25 ns thermodynamic comparison against the approved outer-only control. Four thermodynamic checks fail against tuned stock. The speed measurement exclusively uses tuned stock. These results do not establish thermodynamic equivalence to the rolling-pruned trajectory under all of the original checks.

## Private records

These paths refer to the original lab workspace. The [RF replay guide](astra_release_replay.md) describes the retained data and public checks.

[^raw1]: `results/astra_gpu/main/A/all_n09a8.json`
[^raw2]: `results/astra_native/native09/applied.patch`
[^raw3]: `results/astra_gpu/v2026.4/A/baseline.json`
[^raw4]: `results/astra_native/native09/rebuild.sh`
[^raw5]: `results/astra_native/native09/sha256`
[^raw6]: `results/astra_native/native09/patch.sha256`
[^raw7]: `results/astra_gpu/main/A/stock-port/time01/command.json`
[^raw8]: `results/astra_gpu/main/A/n09a8/time01/command.json`
[^raw9]: `results/astra_gpu/main/A/n09a8/time01/run.json`
[^raw10]: `results/astra_gpu/main/A/step0_n09a8.json`
[^raw11]: `results/astra_gpu/main/A/twin_n09a8.json`
[^raw12]: `results/astra_gpu/main/A/velocity_n09a8.json`
[^raw13]: `results/astra_ablation/A/stopcm_n09a8_spec3.json`
[^raw14]: `results/astra_ablation/A/prune_control_cpu_outer.json`
[^raw15]: `results/astra_gpu/main/A/thermo_n09a8.json`
[^raw16]: `results/astra_gpu/main/A/structure_n09a8.json`
