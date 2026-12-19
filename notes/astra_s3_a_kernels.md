# Track 1. RF System A performance experiments

## Scope and decision rule

The matched RTX 4080 SUPER stock screen corresponds to a 10× engineering target of 11.629 µs per 20 fs step for A and 15.363 µs for B. Only new same-host paired stock and candidate timings could establish a 10× result. The V71.3 clean medians require another 5.967 µs/step on A p4, 5.218 on A p8 and 10.657 on B p10. These are separate optimization problems. Neither A stride can substitute for the other in a matched comparison. A previously showed a small ensemble shift at p8.

The source for the first diagnostic fixture is the unchanged main TPR. The compact A fixture has SHA-256 `5e462fb01b0c6a789ed75c41d6421aba9f9f0a7d558d6aca6433ed28dffacfd5`. It contains 5,259 atoms and 13 types. The frozen V71.3 defaults retain the original input parameters. These labs never substitute the exported fixture for a production TPR.

## L-A2. Nonbonded forces

The standalone lab built the V71.3 directed outer list, then the corresponding 192-slot inner rows. At p4 the list contained 330,414 entries, at most 90 per atom. The p8 list contained 390,872 entries, at most 105 per atom. A CPU pass over all pairs and exclusions reproduced those counts. The outer list set the conservative image flag on all entries, although 52,946 p4 and 64,898 p8 entries actually needed a nonzero periodic shift. This suggests computing a shift tag less often.

Each of 27 trial configurations and three production controls per stride passed the fixed one-state FP64 reference, including the per-component and per-atom checks (60/60). Across the 54 trial rows, the largest relative L2 error was 1.054 × 10⁻⁶, the largest atom RMS error was 1.844 × 10⁻⁴, and the largest fraction of a component tolerance was 0.0482. Measurements cover plain LJ forces, with zeroing for validation, repeated kernel chains timed separately and no concurrent bonded stream.

| Force kernel | p4 µs | p8 µs |
| --- | ---: | ---: |
| Production, median of three controls | 4.362 | 4.477 |
| Production, fastest control | 4.118 | 4.468 |
| Best joint configuration | 3.280 | 3.413 |
| Best with the existing image predicate | 3.749 | 4.016 |
| Lab target | 2.500 | 2.500 |

The best joint variant used 16 lanes per atom, one neighbor word per lane, a 2× loop unroll, 256 threads per block, approximate reciprocal and precomputed image codes. Both reciprocal implementations test the squared distance before applying the cutoff. Only the plain kernel was timed. Obtaining these codes on the GPU, refreshing shifts after pressure coupling, applying the same rules for energy and virial steps and retaining the guard for unrepresentable images are additional work. The 1.08/1.06 µs savings versus median controls are isolated differences. Sorted-list rebuild, the bonded stream, update, graph execution and end-to-end throughput were outside this experiment. The p4 control span alone was 5.67% of the median. Avoid ranking small variant differences from these single screens.

The compact score came from `src/astra_s3_a_score.py` on `L-A2/forces.tsv` and `L-A2/report.txt` and has SHA-256 `337c8b908de6373fe9782a491408d776ec9460439d92ebcc3efd615c4905eacd`. There was no joint result at 2.5 µs or faster. The next diagnostic should include the cost of producing image codes from live positions and pressure-scaled box lengths, check list ages after a controlled displacement and measure both kernels together.

## Outer search and pruning

The A fixture contains 9,216 directed exclusions. A host check over all 27,657,081 index pairs confirmed that a per-atom 32-bit relative exclusion mask exactly matched the reciprocal sorted lookup. The maximum absolute index offset was seven. The packed experiment requires symmetry, strict ordering, distinct entries without self and offsets in [−15,+15]. Any other topology needs a full exclusion lookup.

The outer experiment compares all emitted words, row endpoints and failure flags with V71.3 for 18 configurations between two V71.3 control measurements. It preserves the corrected cell assignment. The prune experiment compares 22 configurations per stride, tests both the input and displaced states and forces an overflow. In the displaced state the box and coordinates along y grow by 0.1% and each bead receives a small deterministic x/z displacement. CPU reference counts were 330,176 and 390,754. The updated device test orders both uploads on the nonblocking prune stream and waits for their completion before releasing host storage. These transfers are outside timing.

For each complete 25-step epoch the outer search runs once. Inner pruning runs at offsets 0, 4, 8, 12, 16, 20 and 24 at stride 4, or 0, 8, 16 and 24 at stride 8. The standalone score weights savings by 1/25, 7/25 or 4/25 respectively. It reports individual control times and the improvement against the faster control as well as the midpoint.

## Profile integrity

The first L-A1 export produced both fixtures, then the receipt writer rejected the CMake linker symlink. No Nsight profiles were produced on that attempt. The supplemental driver checks the resolved file inside the original build's lib directory against the hash of the observed runtime library both before and after export. It requires byte-identical re-exported fixtures and writes to a separate directory.

The trace analysis uses the half-open interval from LJ launch 200 through the start of launch 2000. A sweep partitions 1,800 steps into idle, single-activity and concurrent time. Per-class totals may overlap. The wall comparison uses the separate timed trials throughout.

### Search and prune results on the RTX 4080 SUPER

The outer search reproduced all 310,120 words, including flags and row boundaries, for all 18 configurations. Each of 22 prune configurations at each stride matched both ordinary and displaced rows and reported the deliberate overflow. The selected outer kernel used packed exclusions, trim 2, depth 1 and 128 threads. Both stride winners used two row atoms per warp, depth 4, mode 0 and 128 threads.

| Graph component | First control µs | Last control µs | Selected µs | Saving per step vs faster control µs |
| --- | ---: | ---: | ---: | ---: |
| Search | 47.936 | 47.920 | 33.072 | 0.594 |
| Prune p4 | 8.640 | 8.6475 | 6.1595 | 0.695 |
| Prune p8 | 8.712 | 8.704 | 6.168 | 0.406 |

The sum of standalone savings is 1.288 µs per step at p4 and 1.000 at p8 against the faster control of each pair. Those estimates exclude interactions with the caches and concurrent kernels. The original score uses the midpoint of each control pair and gives 1.290 and 1.001 µs per step. The compact receipt is under `v71-05/L-A-lists/score.json`, digest `27c4e42fce22`.

### Triangle update

The Opus L-A4 lab passed all 45 bitwise comparisons for each of the two slot orders. V3 with four lanes and table lookup took 2.839 µs per mixed step, slower than the 2.600 µs partial threshold. The original verdict remains **NO-GO**. The frozen variant took 2.855 µs, compared with 4.680 µs for the baseline. We carried this variant forward under an explicit option for a combined experiment. The combined path keeps kinetic energy separate. The receipt `v71-05/L-A4/la4_A_g4.json` has digest `c2675178e7fc`.

### V72 A selection protocol

The second L-A1 attempt confirmed the original fixture hashes but obtained zero traces because it could not find Nsight Systems on the path. L-A1-v3 tried the installed toolkit locations and then attempted to use the CUDA activity interface in the profiled process only. A complete trace must include exactly 2,001 LJ starts, no dropped records, and the expected System A or B kernels. Formal measurements never load this observer.

The V72 A experiment requires all 498 force, virial and energy checks, 100 list comparisons, the expected 36 timing rows and two independent Opus API tests. The raw coordinates can be multiple box lengths from the primary cell. The second fixture applies the same wrapping as the simulation before building the list. Only the boxed graph costs select the engine option. For each of seven candidates, compute savings against the faster V71.3 control at each stride, then maximize the smaller saving across p4 and p8. If all savings are nonpositive, flag a fallback to the new lists with original force arithmetic. The inverse choices cover squared reciprocal square root, approximate reciprocal and round-to-nearest reciprocal. Each force choice has variants with and without new periodic image codes. The selected mode also requests V3 with four lanes, and the smoke screen checks its actual activation.

The screen reuses each unmodified stock run for matching arms. It covers 0, 1, 5, 10, 100, 101 and 25,000 steps. It also checks the other seven A combinations at step zero and a pre-output refusal on B. Only a complete pass permits the 150,000-step V71.3–V72–V71.3 brackets. These short pilots cannot support a T6 timing or ensemble claim.

## V72 A results on G4

The implementation is an explicit opt-in against V71.3. The full patch has SHA-256 `61438ca92db6149082dd57427dd387440af84676a17eb57413d6689b5acce6d5` and the shared library has SHA-256 `7aae2e779a70125ac96dbb6787004e1360062829fcc32af9cb40bc797df429cb`. The four-lane triangle code is from Opus revision `9e731969`. There is no change to either release patch.

All six reference states, 498 force/energy/virial checks and 100 list checks passed. The selected approximate reciprocal with ordinary periodic-image evaluation gave the following fixed-coordinate costs. The graph includes rebuild and prune work at the original step offsets, plus plain, virial and energy force launches.

| Stride | Faster of two original controls | New lists alone | New lists + approximate reciprocal | Also cache image codes |
| --- | ---: | ---: | ---: | ---: |
| p4 | 8.959 | 7.935 | 6.893 | 7.901 |
| p8 | 8.314 | 7.168 | 6.275 | 7.121 |

All values are µs per step. Generating and consuming the cached images cost more on this fixture. The selected arithmetic had maximum relative force L2 5.36 × 10⁻⁷ and maximum per-atom RMS 9.50 × 10⁻⁵ against the lab reference. Both Opus API fixtures passed 67 of 67 trajectory checks, including virtual sites and remapping. The negative control detected stale tables in x and the remapped tables restored bitwise agreement.

The GROMACS smoke test then passed all 49 positive runs. The unsupported B request returned 1 with the expected pre-output guard and zero file events. On A, p4/p8 at step zero gave force L2 errors of 1.096/1.098 × 10⁻⁶ and full virial L2 errors of 2.128/2.124 × 10⁻⁵ against stock. Post-CM at step 101 was 3.06/2.67 × 10⁻⁹ nm/ps. The stock reference and this diagnostic use the same hashed TPR and MDP. The 25,000-step checks only establish short-run behavior and output compatibility.

| A arm, 150,000 steps | V71.3 before | V72 A | V71.3 after | Remaining to 11.629 µs |
| --- | ---: | ---: | ---: | ---: |
| p4 | 17.947 | 14.351 | 17.918 | 2.722 |
| p8 | 17.254 | 13.827 | 17.220 | 2.198 |

Each cell in this table is µs per step. Each candidate has one clean observation. The original package contains `V72A/lab.tsv` (`0f79a0aeb7d6`), `V72A/score.json` (`09b28b50e6dd`) and `V72A/smoke/summary.json` (`b079ceb650cb`). Neither pilot reached the engineering target. The separate B lab failed the displaced-state atom RMS guard for all 84 combinations. It was excluded from the build. L-A1-v3 recorded no activity because GCC 13 needed an explicit C++ initializer-list header. That attempt remains archived under `L-A1-v3`.

## Measured GPU activity

Adding the explicit C++ header allowed L-A1-v4 to record all eight profiles. Each has 2,001 LJ starts and zero dropped records. The profiles include both V72 A pilots on the same device. The script `python3 -B src/astra_s3_profile4.py results/astra_s2/v71-05` rechecks the private traces, their input fingerprints and the activity partition. The summary digest starts with `eea3d08ab298` and the replay score with `309f48f7b832`.

The following numbers are in µs per step. Each kernel column includes only the time the kernel ran alone. The concurrent column counts every interval with overlapping activities once. The profiled total includes other work and gaps. The clean observations above determine speed.

| Arm | Profiled | Triangle | LJ | Search | Sort | Prune | Coupling + epoch | Concurrent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V71.3 p4 | 19.255 | 5.118 | 2.821 | 1.802 | 0.582 | 2.129 | 2.414 | 3.071 |
| V72 A p4 | 15.455 | 3.218 | 2.292 | 1.051 | 0.582 | 1.017 | 2.416 | 3.528 |
| V71.3 p8 | 18.467 | 5.130 | 2.905 | 1.808 | 0.582 | 1.215 | 2.415 | 3.096 |
| V72 A p8 | 14.828 | 3.216 | 2.216 | 1.043 | 0.582 | 0.580 | 2.415 | 3.427 |

At p8, the V72 A bonded kernels occupy 3.547 µs in aggregate but only 0.120 µs alone. LJ totals 4.968 µs and pruning totals 1.255 µs. Their isolated costs provide a better starting point for estimating savings. An overlap change can move time between columns. Even the measured difference between V71.3 and V72 A at p8 is 3.639 µs under profiling versus 3.020 µs between the clean measurements.

### Which work lies next to idle intervals

A second pass over the same eight CUPTI traces checks each raw SHA-256, reproduces the original window totals, and associates each empty interval with the closest recorded operations. The classifier in `src/astra_v72b_trace.py` also separates LJ on search, prune and list-reuse steps. The trace digest starts with `118d48820629` in the private `V72B/timeline.json` receipt.

| A configuration | Total idle | Idle bordering a memset | Time in memset | Other kernels |
| --- | ---: | ---: | ---: | ---: |
| V71.3 p4 | 0.663 | 0.427 | 0.154 | 0.253 |
| V71.3 p8 | 0.667 | 0.436 | 0.153 | 0.253 |
| V72 A p4 | 0.651 | 0.430 | 0.153 | 0.301 |
| V72 A p8 | 0.656 | 0.439 | 0.153 | 0.301 |

All entries are µs per step. With V72 A p8, 67% of the gaps by duration border a memset. The coupling path has 180 clears and the CUB cell sort has 216 per 1,800-step window. Including the clears themselves gives 0.314 µs/step around coupling and 0.279 around sorting. Adjacency alone cannot identify the cause of a gap. Removing a clear may also shift a different operation onto the critical path. An integrated test is needed to measure any resulting savings.

Of the 398 remaining kernels in V72 A p8, 252 reconstruct virtual sites, 72 remap the bonded topology, 72 build triangle tables, and two collect status. These account for approximately 0.211, 0.042, 0.047 and 0.002 µs/step respectively. An ideal overlap of both remapping and table construction could save at most 0.089 µs/step on this trace.

### First V72B scheduling experiment on system A

The candidate called V72B is a revision of the A path. The B benchmark continues to use the default path. The standalone lab for A passed 31 coupling checks, including bitwise epoch checks, but its serial weighted time rose from 1.9406 to 2.5505 µs/step. Advancing the epoch alone took 0.737 µs/call and prefetching 25 values took 9.430 µs/call, compared with 14.443 µs/call for the previous combined kernel. How much of this work overlaps depends on integration.

The first sort test aborted before measuring time. Its comparator assumed that the outer list had a nonzero split-row capacity. The actual outer rows have a 1,536-word stride recorded by their starts, and their split-row capacity field is zero. The failed receipt remains in `V72B/sort.txt`. The revised checker reads row starts and ends, verifies spacing and the final sentinel, and compares the active entries. A host regression covers both actual row widths, corrupt indices, damaged active entries, empty and full rows, and inactive padding.

### V72B restart evidence and A timings

The corrected sort comparator passed 36 checks. The original integration run passed 70 short comparisons and two refusal probes before its first checkpoint inspection stopped. The checker was looking for a dump-only record in the resume stream. A separate dump of the saved checkpoint, its independent XDR decode and the actual mdrun import now have distinct evidence. The continuation reused the saved case on copies and ran the other eleven cases fresh. All twelve appended 100 steps from steps 50, 75 or 100 with the expected stored tensors. The original error remains in the V72B-02 receipt.

Each table entry is one 150,000-step diagnostic in µs/step, with the original A TPR and a 25-step outer-list period. The first and last columns of results bracket the alternatives. These are selection data only.

| Inner stride | V71.3 first | V72A | Schedule | Schedule + sort | Small reduction + schedule + sort | V71.3 last |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 17.931 | 14.361 | 13.637 | 13.284 | 13.574 | 17.953 |
| 8 | 17.252 | 13.788 | 13.139 | 12.733 | 13.092 | 17.273 |

The sorted schedule at stride 8 took 12.733 µs/step, 1.104 µs above the strict 11.629 µs screen. The single-block reduction in the last V72B variant slowed both sorted trials. A standalone test of the distinct 128-thread hybrid reduction passed 31 checks plus the accumulator clear test. Its effect on the integrated step requires an independent measurement.

The stride-8 CUPTI trace measured 14.011 µs/step over 1,800 steps. Of 288 prune calls, 72 fell on outer searches. Pruning accounted for 1.258 µs/step summed across calls and 0.505 µs/step without concurrent device activity. Search accounted for 1.052 µs/step. The 180 coupling clears occupied 0.074 µs/step, with 0.400 µs/step of adjacent launch gaps. Neither the gaps nor the full duration of an overlapped kernel are guaranteed savings. The trace and uninstrumented timing were separate runs.

A split triangle and bonded-work test passed parity and rejected both injected errors. It lost about 1.08 µs/step in the standalone timing comparison, so it was excluded. V72C retains the bonded force fork after search and tests only an earlier topology remap. The additional stride-9 and stride-10 probes require separate stock-library evidence for the original pressure and energy error budgets. At these intervals the last refresh in an epoch is at offset 18 or 20, avoiding the single-use refresh at offset 24 in stride 8. The wider lists may offset this saving.

### V72C hybrid reduction and earlier topology remap

V72C uses the V72B sorted schedule as its control in the same binary. The new reduction uses blocks of 128 threads, the existing diagonal or full tensor as required by the step, and the mass reconstructed from inverse mass only after a host round-trip check. It clears 18 adjacent accumulation values after staging all needed values for pressure or energy output. The second variant carries the temperature group through the stable cell permutation. The third also publishes that permutation to the bonded stream before search. Only the remapping and table construction can start early. The force fork and join retain their previous positions.

The V72C trial used the unchanged A TPR. The control ran at both ends of the block. The three middle runs reversed order for stride 8. Times are µs per step for a single 150,000-step diagnostic each.

| Stride | Opening control | Hybrid | Also permute groups | Also remap early | Closing control |
|---|---:|---:|---:|---:|---:|
| 4 | 13.32277 | 12.64547 | 12.58420 | 12.54419 | 13.31955 |
| 8 | 12.84453 | 12.11813 | 12.11467 | 12.05835 | 12.79707 |

The hybrid reduction accounted for most of the observed improvement. The additional 0.060 µs between the first and third variants at stride 8 is close to the 0.047 µs spread between the two control measurements. All variants had matching logged list radii within each stride, search and prune counts, and counters for the common scheduling work. The fastest observed A step remained 0.429 µs above the 11.629 µs screen. A longer matched comparison is required for any speedup claim.

The parent receipt `3e5d95cd…` contains 70 short comparisons, two pre-output refusal probes, 12 pending kinetic-tensor append probes and 10 pilots. Across the short comparisons, the largest step-zero relative force error was 1.33×10⁻⁶, per-atom force RMS error 2.64×10⁻⁴ and relative virial error 2.13×10⁻⁵. The largest checkpoint kinetic-tensor relative residual was 2.92×10⁻⁸ or less. These checks do not establish long-run ensemble equivalence.

The first pressure audit omitted both optional strides because its aggregate result failed. On both TPRs the individually checked stride-9 row passed. At stride 10, supplying the three-decimal radius 1.267 to the standalone tool evaluated the pressure at 1.2669999599456787 nm. In stock GROMACS, calc_verletbuf.cpp adds the double-precision 0.167 nm increment to the single-precision cutoff 1.100000023841858 before converting the sum to single precision. The resulting radius is 1.2670000791549683 nm. The one-ULP difference produced 0.00615024 versus 0.00615016185 bar for the inner contribution. This missed the relative cross-check of 6×10⁻⁶ even though each combined pressure estimate was below 0.5 bar. The supplemental protocol passes round-trip decimal arguments to the same stock tools and admits each stride independently. It leaves all physical settings and tolerances unchanged.

### Supplemental stride test on the same V72C library

Both stock TPRs passed the round-trip check at each stride. The earlier failure stays in the original record. The table gives the total pressure estimate in bar and the combined energy estimates in kJ/mol per particle per ps, using the two list lifetimes.

| Stride | Actual inner radius (nm) | Pressure | Synchronous | Rolling |
|---|---:|---:|---:|---:|
| 9 | 1.2450000047683716 | 0.499937981 | 0.0015842972 | 0.001623385 |
| 10 | 1.2670000791549683 | 0.499848247 | 0.0015831756 | 0.001612824 |

All 56 short comparisons and both refusal probes passed. The two 150,000-step stride-8 bookends with early remapping took 11.97959 and 11.98471 µs/step. With the same mode at strides 9 and 10 the pilots took 11.76141 and 11.82045 µs/step. The best individual pilot reached 146,921.154 ns/day. It was 0.13241 µs/step above the strict screen. None of the pilots establish a formal 10× speedup or long-run ensemble equivalence. Stride 9 changes the inner-list age and needs its own matched physics controls.

Three complete CUPTI activity traces reported zero dropped records and zero errors. The 1,800-step window had zero explicit memsets in all three hybrid trials, down from 180 in the earlier V72B trace. Stride 9 reduced prune calls from 288 to 216 vs stride 8, at 72 searches in both runs. At stride 9 each search averaged 25.893 µs. The search and LJ kernels individually occupied 0.902 and 1.979 µs/step without simultaneous GPU work. Observed elapsed time with tracing was 12.676 µs/step. Two large copy-to-construct gaps account for about 0.602 µs/step in that trace and may reflect graph startup or measurement overhead. They are excluded from projected improvements.

Reproduction identifiers are library `7ef4463a…`, independent budget evidence `e5ab6628…`, short comparisons and pilots `ffd6de7a…`, CUPTI activity `617ba959…`, and activity scoring `484202ea…` in the private V72C-02 record.

### Stride-9 search and force experiments

The standalone search experiment replayed the V72C outer-list operation. Each frame included a deliberately undersized destination. Every valid entry, image tag, row end, unused word, sentinel and overflow result matched in all 88 comparisons. The input and wrapped input each produced 310,120 words. The displaced and multiply wound cases each produced 307,558. The seam case produced 310,080.

Timing covered the wrapped, moved and seam cases. The nine alternatives ran between two V72C controls, then in reverse order between two more controls. Each of these six blocks uses the faster control as its comparator. The best median saving was 0.640 µs per search for the 256-thread variant with folded distances. It won four of six blocks and lost up to 2.731 µs per search. No variant won all six. Retain the V72C search.

The accompanying force test stopped in its first frame. The control agreed with an independent FP64 calculation across 144,629 physical pairs, with relative force error 5.33×10⁻⁷ and per-atom RMS error 9.33×10⁻⁵ kJ/mol/nm. Every variant produced a different force word on 4,499 of 5,259 atoms. No candidate force times were measured. The three expected score files were never created. The six records that were produced are preserved with the nonzero exit code in LABS-06.

Inspection of the local sm_86 machine code showed a difference in how the compiler evaluated the same three-term squared norm in two kernels. The control multiplied x by x and used a fused multiply-add for y, followed by z. The trial multiplied y by y and used a fused multiply-add for x, followed by z. This leaves the reduction tree over neighbors unchanged while altering individual pair factors. The follow-up fixes both orders explicitly using round-to-nearest intrinsics and tests both against the control and the failed trial. A valid outcome requires a single order to match the control on all states and the other to reproduce the original failure exactly.

### Square order and periodic images on the 4080 SUPER

LABS-06b isolated the contraction order on the same sm_89 device. The explicit x-first computation matched every force word in the initial, displaced and multiply wrapped frames. The y-first computation reproduced the original implicit trial exactly. Compared with the control it changed 4,499, 4,501 and 4,530 atoms respectively. Three alternative periodic-image variants still changed 176 atoms each in the multiply wrapped frame. The test stopped there with exit code 1. All 54 completed rows are preserved, including those three failures. No force trial was timed or promoted. Both the search and Lennard-Jones code remain frozen at V72C for the next experiment.

### V72D test design

The new experiment varies when each triangle's velocity update is prepared and whether the final triangle reduction moves into the same step's pressure or energy kernel. It uses the previous sorted, overlapping hybrid as the control in the same binary. A standalone test compares three permutations and eight step types using identical input forces. A single reduction block removes nondeterminism from inter-block sums. Each of the 96 captured graphs runs twice after a state reset. Comparison includes slot data, coupling state, virial clearing, constraint error, the virtual-site freshness flag and raw energy samples. The resulting bitwise check covers this isolated update. A full simulation still uses concurrent force accumulation and requires separate physical checks.

### V72D isolated update and short MD results

The 4080 SUPER ran all 168 bitwise comparisons successfully. The same library also passed 70 short trials, three pre-output refusals and twelve pending appends. The maximum relative norm of the recovered kinetic tensor error was 3.23×10⁻⁸. All tested modes preserved the search and prune counts for each stride, identical input hashes and the output cadence.

The two controls bracket three 150,000-step trials in one binary. At stride 8 the order was early, deferred, both. Stride 9 reversed that order. The table gives microseconds per step. Each trial was measured once.

| Prune interval | Control before | Early | Deferred | Both | Control after |
|---:|---:|---:|---:|---:|---:|
| 8 | 12.132411 | 11.605921 | 12.358566 | 11.832816 | 12.122633 |
| 9 | 11.849776 | 11.417454 | 12.151629 | 11.731461 | 11.829552 |

Early loads alone saved 0.517 and 0.412 µs against the faster of the corresponding two controls. The deferred reduction alone took longer at both strides. The selected configuration is stride 9 with early loads, from patch `b592c9ff`, library `b06069d7`, and qualification record `4018f1ca`. Its exact float inner radius is 1.2450000047683716 nm, with 0.499937981 bar combined estimated pressure loss in the stock budget check `e5ab6628`. The earlier 150,000-step observations do not enter the paired timing statistic.

The S3 timing plan increases both legs to 3,200,000 steps to retain a measured window above 30 seconds at these rates. It keeps the step-5,000 reset. Each pair uses the identical v2026.4 production TPR, including its stochastic seed. The primary statistic is the median of the three stock-to-candidate step-time ratios in alternating order. The associated 64 ns trajectories also permit post-timing checks. They retain the timing reset and share the same initial state and seed.

### Formal System A result on the RTX 4080 SUPER

The median paired speedup was **11.00466337×**. Every measured leg exceeded 30 seconds, and all three pairs cleared 10×. The 64 ns trajectories failed the temperature and conserved-energy drift checks against the tuned stock path. Treat the speedup as a timing result.

| Pair | Stock s | V72D s | Stock ns/day | V72D ns/day | Stock µs/step | V72D µs/step | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 371.925 | 34.619 | 14,844.293 | 159,478.219 | 116.408373 | 10.835335 | 10.743403× |
| 2 | 377.069 | 34.264 | 14,641.772 | 161,127.772 | 118.018502 | 10.724408 | 11.004663× |
| 3 | 379.422 | 34.280 | 14,550.975 | 161,054.567 | 118.754929 | 10.729283 | 11.068301× |

The S3-RULE-01 decision uses the median of the three unrounded rates divided within each pair. Dividing the two median rates gives 10.99966363×. Dividing the slowest candidate by the fastest stock gives 10.74340280×. These comparisons apply to this host. Stock used v2026.4 with 6 OpenMP threads. V72D used the frozen stride-9 early triangle path with 8 threads. Median GPU clock samples were 2,610 MHz on stock and 2,745–2,775 MHz on V72D, with 28–29% and 100% median GPU utilization respectively. No clock adjustment was applied.

The six runs alternated stock and V72D for 3.2 million 20 fs steps each, with the same timer reset at step 5,000. They share the same starting configuration and seed. MDP SHA-256 was `835a997d97a6fccdd3e648fa72a738857ef895b7f2cbe373f75982f53ad96ca4` and TPR SHA-256 was `6b62795f4f4fcc5c989c2b717f80f056d8f3217a834199f5a55e8c87a4adc7ec`. Each leg had 641 energy records, 129 XTC frames and 129 scheduled log samples. The candidate completed 3,200,001 force evaluations, 128,001 neighbor searches, 384,001 prune operations and 32,001 energy samples including the initial state.

#### Paired diagnostics against tuned stock

The checks use all 64 ns of each timing run, including the first 5,000 steps. Each energy stream supplies 32,000 samples in 640 disjoint blocks after the initial record. These are repeated timing runs from a shared TPR. They do not establish seed-to-seed variability.

| Pair | Stock T (K) | V72D T (K) | Stock drift | V72D drift | Thermo passed | Structure passed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 302.852 | 303.127 | −1.711113 | +1.187560 | 20/24 | 10/10 |
| 2 | 302.870 | 303.146 | −1.708811 | +1.190599 | 19/24 | 10/10 |
| 3 | 302.863 | 303.131 | −1.707516 | +1.183338 | 20/24 | 10/10 |

Drift is the fitted conserved-energy slope in kJ mol⁻¹ ns⁻¹ per bead. The comparison gate uses the mean increments. Every pair failed total temperature, both group temperatures (SC_LIPID and W), and drift. Pair 2 also missed the area-per-lipid standard deviation limit, with a relative difference of 15.04068% against 15.00000%. All six checkpoints passed. Recomputing the structural checks from the compact series reproduced every flag. Between-host rounding in the effective sample sizes and standard errors did not change any decision. No threshold was changed and no trial was discarded.

The compact replay file `v72d-p9-paired.json` has SHA-256 `1182ed4cf91a94f2ac2a85123c8abc13f9ef94427012fd63afb3d6034072eabc`. Run `python3 -B -I -S src/astra_s3_a_receipt.py PATH_TO_JSON` to verify the file, input identities, alternating order, output counts, rate arithmetic and diagnostic decisions without exporting any device identifiers. The original trajectories are needed to recompute the raw observables.

#### Supplemental static stock comparison

One additional 64 ns v2026.4 stock run used `GMX_DISABLE_DYNAMICPRUNING=1` with the same MDP and TPR. This untimed control used no counter reset. The original six timed legs kept the 5,000-step reset. All six comparisons used the full trajectory and the original thresholds. Replaying the original three comparisons from their raw files reproduced all three results before the control started.

| Three runs compared with one static stock run | Thermal checks passed | Structural checks passed | Exceptions |
|---|---:|---:|---|
| V72D | 71/72 | 30/30 | Run 3 missed Box-Z by 0.00120 nm beyond the limit |
| Dynamic stock | 58/72 | 30/30 | All three missed both group temperatures, total temperature and drift. Run 1 also missed Box-Z and run 2 missed the area-per-lipid standard deviation |

Static stock averaged 303.142 K and its conserved-energy slope was +1.167087 kJ mol⁻¹ ns⁻¹ per bead. All three V72D temperature and drift checks passed against this control. The drift gate compares mean increments, as in the original pairs. The absolute difference in mean Box-Z for V72D run 3 was 0.048234 nm against a 0.047035 nm limit. For dynamic stock run 1 it was 0.049497 nm against 0.043517 nm. The static checkpoint passed at step 3,200,000.

The shared control makes the comparisons statistically dependent. Changing list handling can also change list layout, so these data cannot identify a unique cause of the drift difference. The paired timing result and all original failures stand. Full physical equivalence remains unresolved.

For a compact replay, use the primary receipt above and the supplemental `supplement.json` file with SHA-256 `c288a629ed571f38ccd27c4d1f29537717588af97d6fd26615a9adeab3ddd272`. The standalone check verifies the six target file identities, the shared reference values, every recorded comparison and the original failure sets. Its exit code reports whether these records are internally consistent. The output lists the physical failures separately.

```sh
python3 -B -I -S src/astra_s3_a_static_receipt.py v72d-p9-paired.json supplement.json
```
