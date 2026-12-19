# C04-D validation and restart diagnostics

**Decision on 19 December 2026.** Keep C04-D experimental. Both supplemental fixtures failed the conserved-energy check, all 12 restart comparisons failed their registered rule, and the patched timing comparison failed its output checks. This study produced no new stock comparison. The original MDP for SURF762 has SHA-256 `8f6bc5ac68f90911ac55089fe51c11ae67228e8b89e83ab65e2b745862fce1eb`.

## Controls and limits

The first suite passed 22 of 26 checks. It left F1, F2, F3 input construction and G6 unresolved. The supplemental suite staggered the synthetic water placements and kept the deliberately invalid F3 input separate. It passed six checks, including the expected G6 refusal on an excluded charged pair beyond the cutoff. The first suite remains in the record.

The two supplemental fixtures that ran for 25,000 steps had the following results. The last column uses the absolute change between the only two EDR endpoints over 0.5 ns. These data cannot provide a batch standard error.

| Fixture | Step-zero peak charged force error (kJ/mol/nm) | Step-zero maximum pressure error (bar) | Final Coulomb energy minus FP64 target (kJ/mol) | Conserved drift (kJ/mol/bead/ns) |
|---|---:|---:|---:|---:|
| F1s | 0.000209 | 0.00215 | −0.000165 | 0.740778 |
| F2s | 0.000230 | 0.00220 | −0.000391 | 0.742762 |

The drift limit was 0.22517647. Agreement with the electrostatics reference at the sampled states does not establish accuracy over the trajectory.

## Sensitivity to reference choice

The formal test used three uninterrupted repeats on each system. For every restarted value X, the permitted distance to repeat 1 was the maximum minus the minimum of those three uninterrupted values. The restarted run never contributed to the bound.

I replayed the 1,872 comparisons with the same restarted value and bound, changing only which uninterrupted value served as the reference. The first column of counts reproduces the registered result. The next two columns are descriptive. Each row combines append and noappend across steps 25,000, 50,000, 75,000 and 100,000, with 39 terms per frame and 312 comparisons per row. Each individual continuation still failed at least six checks with **all three** choices.

| System | Checkpoint step | Failed vs repeat 1 | Failed vs repeat 2 | Failed vs repeat 3 | Failed vs all three |
|---|---:|---:|---:|---:|---:|
| SURF762 | 7 | 84 | 79 | 84 | 30 |
| SURF762 | 50 | 69 | 101 | 80 | 28 |
| SURF762 | 5,600 (signal) | 59 | 84 | 85 | 24 |
| F2s | 7 | 69 | 65 | 71 | 20 |
| F2s | 50 | 45 | 71 | 57 | 17 |
| F2s | 9,000 (signal) | 87 | 76 | 88 | 35 |
| **Total** | | **413** | **476** | **465** | **154** |

Of the 413 original failures, 259 passed for at least one alternative reference. Across the full set, 687 outcomes depended on the choice. All 48 zero-width comparisons were for Lamb-System and passed. Multiple observables derive from the same physical quantities, and the two continuations start from one checkpoint. Treat these counts as correlated diagnostics. They do not change a gate or quantify the probability of restart bias.

Both signal-triggered checkpoints fell on the 50-step neighbor-search grid. The explicit step-7 runs test interruption between searches. In the separate SURF762 step-7 to step-8 comparison, 35 of 39 terms passed. Vir-XY, Vir-YX, Vir-XZ and Vir-ZX remained outside tolerance.

## Patched timing comparison

The medians were 30,080.476 ns/day for C03 and 29,945.901 ns/day for C04-D on the same device. The quotient of 0.995526 describes elapsed time only. C03 recorded stale Lamb-System values on 120 of 123 sampled rows. C04-D reported exactly 1 on all 123. All three paired comparisons remain invalid under the original output check.

The frozen C04-D patch has SHA-256 `b20cfb885d15993f5322cd96968f560150ca419709a51c9f771e93783e2b665c`. The restart receipt index has SHA-256 `1d123cee5b92c21664ad4c6937ad5967063766044ba377e3d3744cb346fac857`. The sensitivity replay reads the original energy records and checks all registered values, differences, bounds and failure labels before evaluating the two extra references.

## Where to find the measurements

The private archive separates binary and source (`01`), diagnostic proofs (`02`), ordinary fixtures (`03`), the deliberately invalid guard control (`04`), raw state captures (`05`), restart trajectories (`06`) and timing trajectories (`07`). Use `SHA256SUMS.txt` to verify the archives before reading them. The root manifest also records each regular member's hash, permissions and size.

In the diagnostic proofs, the path `provenance/d1/c04d02/receipts/` contains the three uninterrupted energy records per system, the six continuations per system, and the twelve files matching `*-floor-*.json`. The corresponding system keys are `C` and `F2`. The audit uses the latter for F2s. To reproduce each table row, load the three `<system>-rel-u{1,2,3}.json` files. For both output modes read `<system>-rel-<checkpoint>-<mode>.json`, using checkpoint names `i7`, `ns50` and `term`. Look up the same term in each file's `energy` map at the four absolute steps. For each reference in order, count a failure only when the absolute difference exceeds the original range. Count the intersection separately.

The source guard and supplemental records use `c04d01` and `c04d01s`. The first timing attempt under `c04d03` stopped before any trajectory because the loader's symbolic link failed a regular-file check. The six completed invocations are under `c04d03r`. The output reader checks the canonical library file for those runs.

## What the restart reconstructs

I independently recomputed the device's conversion from Cartesian coordinates into unsigned 32-bit fractional coordinates. The CPU implementation uses single-precision fused multiply-add and a compensated high and low 16-bit split. On ten neighbor-search frames covering 1,912,905 components, this calculation matched every recorded integer. The previous FP64 projection differed by one integer unit on 1,286 components. The compensated calculation also exactly predicted all four restarted position arrays after periodic wrapping, covering 765,162 components.

A match to the conversion does not imply a lossless checkpoint. The checkpoint stores Cartesian positions in single precision. Between neighbor searches the engine integrates a finer integer position, and for bonded types it updates a separate single-precision Cartesian position. The table compares the **live position immediately before checkpointing** to the **position actually restored**.

| System | Step | Components changed | Peak integer difference for packed-only beads | Peak integer difference for beads with a separate Cartesian position | Peak difference (nm) |
|---|---:|---:|---:|---:|---:|
| SURF762 | 7 | 267,221 / 271,449 | 314 | 1,258 | 0.00000644 |
| F2s | 7 | 108,444 / 111,132 | 369 | 661 | 0.00000250 |
| SURF762 | 50 | 0 / 271,449 | 0 | 0 | 0 |
| F2s | 50 | 0 / 111,132 | 0 | 0 | 0 |

At step 50 the uninterrupted path also converts through Cartesian positions for the neighbor search. Velocities matched exactly at all four boundaries. Atom slot order and the double-precision box still differed at each boundary, even though the single-precision box matched. These four captures explain the immediate position discrepancies. They do not establish equivalence of force accumulation or subsequent trajectories. The observer runs are separate from the twelve continuation comparisons above.
