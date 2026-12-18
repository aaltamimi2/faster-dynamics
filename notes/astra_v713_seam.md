# V71.3 RF neighbor search at the periodic boundary

The 32,768-bead water regression is a missing-neighbor failure. On the exact frame that triggered it, V71.2 missed **219 neighbors of one water bead in both directions**. V71.3 recovered all 438 directed entries. The corrected build also finished the four 25,000-step tests of the original prepared input. These tests isolate one defect. They do not establish long-time sampling equivalence.

## Reproduction and mechanism

The reproducer uses the existing RF fixture, with its original random seed, TPR, step interval of 0.020 ps and checkpoint. Atom numbers in this note start at zero.

| Artifact | SHA-256 |
| --- | --- |
| Water MDP | cd9a4395a3f0c615b18730b4736b9d59f82ed6b39b5a837c8a11d10e28488bda |
| Water TPR | 7f87ae204cd96ad710ae1d95c901d492d116119f6b512d16fa931d4c02b64a5e |
| Water checkpoint at 4100 | 355f22a628df03b50d26d963c94be19babcc57a56f0526024eb0e2626e6792ef |
| V71.2 patch | 44edb1869755386a68b9fbaca945bc785c42f18433d8363fd123fc013b75c8f6 |
| V71.3 patch | bcbe3416bb76c370110caa9ee150eb266e9bd6abe0895e97ba2f5d4517e0ea7e |
| V71.3 library, sm_89 | 92daff961bef624d7f1d8e033881133dc6d53ab5f7e15a4a19064f5ea9d6abd5 |

1. At step 4100, bead 23523 has y = 15.8341703414917 nm. The box edge is 15.834171295166016 nm, one single-precision increment higher. The floating-point product of y and the rounded reciprocal of the edge is exactly 1.
2. The previous key calculation took the fractional part, resulting in cell 0 of 17. The original position still belongs to cell 16. The uniform strip search chose a periodic shift from the wrong cell and missed the bead in both directions. This affects list construction before the inner pruning pass.
3. An independent calculation on the saved positions gives the full step-4100 LJ energy as −805033.90154 kJ/mol. The failed build reported −804981.0625 kJ/mol, a difference of +52.83904 kJ/mol. Removing interactions incident on this bead from the reference reduces the discrepancy to −0.13916 kJ/mol. Beads 22471 and 23523 approached from 0.53139 to 0.31230 nm before the next search. The old list allowed a close contact that generated a large impulse when the pair entered the rebuilt list.
4. V71.3 uses the original stored coordinate to decide whether the atom is inside the primary image. For a coordinate in [0,L), the code clamps the integer key to the last valid subcell. The fallback for unwrapped images still uses the fractional part. The coarse grid separately reserves max(0.0001 nm, L × 2⁻¹⁹) in its dimension calculation to keep opposite rounding errors from excluding an in-range pair at an interior cell boundary. The force cutoff, acceptance distance, MDP and integrator stay unchanged.

The two changes are confined to the generated astra_device_list.cu translation unit relative to V71.2. The grid can change size near an integer transition, which can reorder sums. In particular the A box height approaches a transition near 11.288 nm. The offline clipping bound used for these fixtures covers sides up to 32 nm and radii up to 2 nm. Extrapolation to much larger boxes needs a new bound.

## Independent checks

The 16-case CUDA harness compares the production outer list with a direct minimum-image calculation at the same FP32 cutoff. It examines 1,073,741,824 ordered positions including the diagonal for the checkpoint case. Each of the three axes has five additional boundary and image tests. Both directions of the recovered pair were separately decoded from actual outer rows at 0.531392294329 nm.

| Test | V71.2 | V71.3 |
| --- | ---: | ---: |
| Missing directed entries at step 4100 | 438 | 0 |
| T at 4150, pruning every 10 steps | 359.0210 K | 299.8102 K |
| T at 4150, pruning every 4 steps | 359.0237 K | 299.8092 K |

The two checkpoint tests each advanced 50 steps. Three CUDA Graph trials and one direct trial started from the original TPR and advanced 25,000 steps each with a pruning interval of 10. All four ended at 299.0372 K. They share the same input and are correlated. A separate branched surfactant fixture ran 25,000 steps with the x edge changing from 15.63136 to 15.24646 nm.

On the original A and B benchmarks, the V71.3 versus V71.2 step-zero relative force L2 differences were 1.96 × 10⁻⁸ and 6.70 × 10⁻⁹. Both potential energies matched at EDR precision. This comparison measures the incremental change between the two builds.

## CUDA inspection

The sm_89 build contains machine code only. The inspection used cuobjdump on the actual device-list object and emitted supplemental compute_89 PTX separately, using the exact custom nvcc command from Ninja with the output mode and destination changed. There were three round-to-nearest reciprocals and divisions in PTX. For each of the three axes the compiled instructions included FRND.FLOOR and a separate subtraction for the noncanonical image path. The inspected object remained byte-identical.

The first inspection failed because the CMake compilation database omitted the custom command for this translation unit. Its empty SASS snippet is retained as evidence of that failed extraction. Use makeKeys-verified.sass and codecheck.json under provenance/s2/v713 for the verified result. No simulation proceeded on the failed inspection attempt.

## Coverage and release checks

Across the 16 cases the GPU brute-force checker examined 7,616,859,136 ordered positions per build. V71.2 missed 1,788 entries in seven cases. V71.3 recorded zero misses, extras, duplicates, malformed entries or wrong image shifts. An independent CPU pass over the checkpoint's XDR values compared every entry in the two focused rows. All 218 entries for bead 22471 and 219 entries for bead 23523 matched. Both rows were unambiguous at the outer boundary. The closest distance to that cutoff exceeded 0.00019 nm, and the largest discrepancy against the printed distances was below 5 × 10⁻¹² nm. These checks use the same saved state and distinct implementations.

The startup and restart suites on A and B and all ten fixture checks passed. The first supplemental run passed both negative tests and all four reset tests but stopped each signal test before append because the harness required md.gro immediately after SIGTERM. The pinned GROMACS source in src/gromacs/mdlib/trajectory_writing.cpp at line 163 writes that file only on a planned final step. The condition step_rel == ir->nsteps cannot hold on an interrupted indefinite run. The original 6/18 result is preserved separately.

With the same executables and schedule, the corrected test requires md.log, md.cpt, md.edr and md.xtc at both endpoints, absence of md.gro at interruption and its presence at finite completion. All 18 corrected checks passed. Twelve SIGTERM trials across the two releases returned status 1 as expected, then resumed with append and completed four neighbor-search intervals beyond the interrupted step with status 0. Both reset offsets, 137 and 5000, were checked on each benchmark over 26,031 steps.

| V71.3 maximum observed interval from signal | A | B |
| --- | ---: | ---: |
| Handler message | 2.646 ms | 3.781 ms |
| First checkpoint observation | 18.961 ms | 51.641 ms |
| Process exit | 103.531 ms | 154.303 ms |

The 100 ms criterion applies to the handler and first checkpoint observation. Process exit took longer. These are host observations at three delays per system. They provide no bound for other hosts or all possible interruption times.

| Receipt | SHA-256 |
| --- | --- |
| Original startup and restart batch | e637471e2917b66e8b7d6b3f65f4690d32de8ac13dc98573ccb0129381a695f0 |
| Original supplemental probes, failed | a3a6fc381c36d033d91bf9301f1e3440be5f79177040801237c07932f175fba1 |
| Corrected supplemental probes | 92dfadaaef8c9536c7abccb0c112c33694f81cf12360a212ddc576a7c518663d |
| Focused directed distances | f261ade0093d719d96bfdf6d263038c6bce41050dc21f78e23997f3e4eccbd4c |

## Paired release timing

One RTX 4080 SUPER ran all 18 legs. Each row uses three alternating V71.1 and V71.3 pairs on an identical input and graph configuration. T6-1 requires the median paired ns/day ratio to reach 0.98 and each paired ratio to reach 0.97. The three comparisons passed. A timings lasted at least 40.326 s and B timings at least 38.734 s after warmup. The timing readback found 481 EDR, 97 XTC and 97 log frames per A trial, and 61 EDR, 151 XTC and 31 log frames per B trial.

| System and inner prune stride | V71.1 median ns/day | V71.3 median ns/day | V71.3 µs/step | Median paired ratio | Lowest paired ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, 4 | 97,454.428 | 98,201.856 | 17.596 | 1.007688 | 1.003928 |
| A, 8 | 101,381.862 | 102,569.203 | 16.847 | 1.011712 | 1.010306 |
| B, 10 | 66,110.317 | 66,410.650 | 26.020 | 1.004543 | 0.987183 |

The first B pair slowed by 1.28%. This small three-pair sample supports retaining the seam repair at the specified regression limits. It does not establish a new speedup versus stock, equivalence of long-time ensembles or the absence of other boundary cases.

To replay the independent checks against a local copy of the raw receipts, run `python3 -B src/astra_v713_release.py` from the project root. The compact record has SHA-256 `abd3eb92db5871315ab890f06a9db70dbcb5db8f48b28cdc593613dd8e3dc2ba`. Paired trial digests are `9f1de82fcb04aaaf0b6defba7c661a6da973883cf42d3b6230be9b41e555c854` for A and `4434d0ddda017e427c2ed8565b74dc1a8221549da1d2f0e0ccbc9022964756e1` for B.
