# B development record and contact audit, 17 December

The B production snapshot has 67,566 particles. Its MDP digest is `cd9a4395a3f0c615b18730b4736b9d59f82ed6b39b5a837c8a11d10e28488bda` and its GROMACS main TPR digest is `025a9ae7afe12c72318f524e1f68152f039250638cb9da25049ee66cb99580ba`. The force cutoff remains 1.100 nm and the full search period remains 50 steps. The output periods remain those of the TPR.

## Development results

Each pilot ran 50,000 steps with a counter reset at 5,000. These short screens select variants for verification. Only paired, sufficiently long run medians count for the performance target. See the kernel profiles[^raw1]. Kernels on concurrent streams overlap.

| Build | Change | Pilot ns/day | Selected validation results |
|---|---|---:|---|
| native22 | Half of the pressure budget assigned to the outer list | 47,946 | Rejected. Drift −0.1073 kJ/mol/ns per bead against +0.0835 in tuned stock. |
| native25 | Fractional coordinates, compact circular signed offsets and a 99% outer allocation | 44,347 | 20 ns passed. Conversion from temporary 32-bit lists cost 1.82 µs/step. |
| native26 | Emit the signed offsets directly in pruning | 48,796 | 20 ns passed. |
| native28 | Compensated FP32 packing and post-coupling conversion | 50,001 | 20 ns passed. |
| native31 | Reuse initial inner masks from search | 50,243 | All list tests passed. Extra search work cost more than the first prune saved. |
| native33 | Shorter ghost spans and x-oriented subcells | 51,567 | 20 ns passed. Drift +0.08641. |
| native34 | 98% outer allocation, standard subcells | 51,762 | 20 ns passed. Drift +0.08263. |
| native36 | 96% outer allocation, x-oriented subcells | 52,570 | 20 ns passed against tuned stock. Drift +0.07889 outside 10% of static outer-list stock. |
| native37s13 | Quarter-lifetime velocity forecast, 13-step refresh | 54,036 | Rejected. Drift +0.07196. |
| native38 | Half-lifetime velocity forecast, 13-step refresh | 52,930 | Passed against tuned stock. Drift +0.07797 outside 10% of static outer-list stock. |
| native39 | Persistent fractional U32 positions, x-oriented subcells, 98% outer allocation, no forecast | 53,639 | 20 ns passed. Drift +0.08245, within 10% of both stock controls. |
| native42 | First two-neighbor vector load | — | Rejected at step zero. The producer wrote four offsets per atom per stripe while the consumer expected eight. |
| native43 | Cubic pure-water LJ scaling, scalar offset loads | 51,245 | Rejected at 20 ns. COM radial error 6.20% vs 5% limit, core aggregation difference 31.22 vs 30.37 limit. |

The 50,000-step pilots are useful for selecting paths and detecting large regressions. Several builds change more than one implementation detail. Sub-percent differences between single pilots are unresolved, and the effect of splitting the pressure budget cannot be separated from other list changes in this sequence.

### Long screens and formal confirmation

| Build | Steps per run | Repeats | ns/day | µs/step | Main change |
|---|---:|---:|---:|---:|---|
| native46, V64[^raw2] | 1,200,000 | 1 | 56,671.342 | 30.492 | Fine-column search, compact inner rows and short-prune v2 |
| native47, V66[^raw3] | 1,200,000 | 1 | 58,123.890 | 29.730 | Short-prune v3 at 12 minimum blocks per SM |
| native48, V70[^raw4] | 1,200,000 | 1 | 57,106.660 | 30.259 | Unified dispatch and coupling load changes |
| native48, V70 confirmation[^raw5] | 2,000,000 | 3 | 57,902.715 | 29.843 | Same library as the V70 screen, alternating paired runs |

The formal median is 5.26064× the paired main rate of 11,006.774 ns/day. The earlier best three-run main median was 11,314.791 ns/day, giving 5.11744×. The earlier v2026.4 tuned median of 11,254.125 gives 5.14502×. Slowest V70 over fastest paired stock is 5.21450×. Even the slowest V70 over the earlier main median is 5.07549×. The paired stock rate is 2.72% below the earlier stock rate, and V70 has only 0.701 µs/step to spare against the earlier 5× target. This margin is specific to the tested host and software.

In the separate kernel profiles[^raw1], the pruning kernels dropped from 6.460 to 5.529 µs per step between V64 and V66. Their one-shot wall times fell by 0.762 µs per step. The coupling kernels rose from 4.820 to 4.948 µs per step between V66 and V70. The independent review[^raw6] locates most of this increase in the plain and thermostat-application updates. V70 is 0.38% behind the single V66 run when comparing its formal median, too small a separation for a ranking from these trials.

Profiled kernel times overlap and the profiling tool adds overhead. The selected V70 kernel groups sum to 34.977 µs/step. All GPU kernel records sum to 35.118 µs/step. Removing the 4.051 µs/step bonded stream still leaves 31.067 µs/step, above the uninstrumented 29.843 µs/step. Kernel savings alone do not establish a wall-time gain.

The native39 force check[^raw7] measured relative L2 error 1.329×10⁻⁶, atom RMS 0.0002631 kJ/mol/nm and maximum Cartesian error 0.003204 kJ/mol/nm. Potential energy differed by 1.0 kJ/mol over the whole box. The full virial tensor differed by 5.03×10⁻⁶ relative Frobenius norm. See the 20 ns thermodynamic comparison[^raw8], structure[^raw9] and early divergence[^raw10]. A proposed lower-precision 64-bit packed position failed the atom-RMS bound independently and was dropped.

## Independent contact check

[The diagnostic](../src/astra_pair_audit.cuh) independently bins every current position into a 16³ grid at each step. It enforces cell sides wider than 1.12 nm, checks all 27 adjacent cells including the central one, removes self and topology exclusions, and queries a per-particle hash table of the actual force list. Row duplication, invalid exclusions, capacity overflow or mismatched counts invalidate the run. Both directions count. Energy and force estimates here arise solely from omitted pairs, using the current 32-bit fractional displacement and force law. They do not measure integration error or the total difference between two diverged trajectories.

The check is optional and restricted by the harness to untimed cycle diagnostics. Run `python3 -B src/astra_pair_audit.py m40age10b m41age13` to verify and summarize the saved receipts. The CLI rechecks the console digest, native configuration and age counts including the truncated final interval. Unpruned shell counts exclude bonded pairs and are normalized to the uniform density of all particles using each step's box volume.

| Variant | Steps including step 0 | Missing directed contacts / total | Rate per million | Atom RMS contribution, kJ/mol/nm |
|---|---:|---:|---:|---:|
| 98% outer, stride 10[^raw11] | 10,001 | 18,994 / 32,407,701,488 | 0.5861 | 0.003147 |
| 98% outer, stride 13[^raw12] | 2,501 | 2,344 / 8,107,607,806 | 0.2891 | 0.002277 |
| 50% outer, midpoint, stride 10[^raw13] | 2,501 | 4,542 / 8,106,846,142 | 0.5603 | 0.002850 |
| 50% outer, midpoint, stride 13[^raw14] | 10,001 | 36,460 / 32,414,117,144 | 1.125 | 0.004239 |

No refreshed list missed a current contact. The ordinary stride-10 list missed no contact for ages 0–5. Its omissions rose to 15,608 directed contacts at age 9. Near the 1.1 nm cutoff, the all-bead radial densities at the 1.099 and 1.101 nm bin centers were 0.93076 and 0.92416 for the ordinary list, versus 0.93085 and 0.92387 for midpoint stride 13. The independent grid counts from these short runs support the simpler ordinary list. They do not replace the multi-ns ensemble comparison.

## Frozen V70 on the B main TPR

The V70 diagnostic[^raw15] uses the measured library `c1ca82ba2cce0159f1493952740b8cd87b64a6281eee95116ee1150b531baf69`. It enables a separate diagnostic in the same executable and takes no part in speed measurement. The TPR, outer search every 50 steps and inner refresh every 10 match the final timing runs. No velocity forecast is active. A fresh inner list is used immediately, so the maximum age is nine steps.

| Steps since inner refresh | Frames | Missing directed contacts | Misses per million | Atom RMS from missing forces in kJ/mol/nm |
|---|---:|---:|---:|---:|
| 0–5 | 6,001 | 0 | 0 | 0 |
| 6 | 1,000 | 12 | 0.00370 | 0.000217 |
| 7 | 1,000 | 304 | 0.09379 | 0.001109 |
| 8 | 1,000 | 2,776 | 0.85646 | 0.003628 |
| 9 | 1,000 | 15,520 | 4.78827 | 0.008999 |
| All | 10,001 | 18,612 | 0.57417 | 0.003089 |

The denominator is 32,415,591,194 directed eligible contacts. The largest single-atom omitted force was 1.679 kJ/mol/nm. The radial densities on either side of the cutoff were 0.93071 and 0.92390. This checks the independent grid on the simulated trajectory, without assuming that a finite Verlet buffer catches every pair. The multi-step omissions and the separate fresh-list step-zero comparison answer different questions. No identical-trajectory claim follows from the step-zero agreement.

The [pressure and energy calculation](../results/neon_verlet_energy_audit_20261217.md) bounds the combined estimated list errors under the original MDP tolerances. The 50 ns comparison[^raw16] checks the observed conserved-energy drift separately. To reproduce this table from the small console receipt, use `python3 -B src/astra_pair_audit.py m48age10`.

## Private records

These paths refer to the original lab workspace. The [RF replay guide](astra_release_replay.md) describes the retained data and public checks.

[^raw1]: `results/astra_list/native_profiles_B.tsv`
[^raw2]: `results/astra_gpu/main/B/n46long/time01/run.json`
[^raw3]: `results/astra_gpu/main/B/n47long/time01/run.json`
[^raw4]: `results/astra_gpu/main/B/n48long/time01/run.json`
[^raw5]: `results/astra_native/native48/timing_B_main.json`
[^raw6]: `inbox/astra/20261217_1728_from_opus_b_attribution_review.md`
[^raw7]: `results/astra_gpu/main/B/step0_native39.json`
[^raw8]: `results/astra_gpu/main/B/thermo_native39.json`
[^raw9]: `results/astra_gpu/main/B/structure_native39.json`
[^raw10]: `results/astra_gpu/main/B/divergence_native39.json`
[^raw11]: `results/astra_list/contacts_m40age10b.json`
[^raw12]: `results/astra_list/contacts_m40age13.json`
[^raw13]: `results/astra_list/contacts_m41age10.json`
[^raw14]: `results/astra_list/contacts_m41age13.json`
[^raw15]: `results/astra_list/contacts_m48age10.json`
[^raw16]: `results/astra_gpu/main/B/thermo_native48x50.json`
