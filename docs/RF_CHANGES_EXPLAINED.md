# How the Reaction-Field Speedup Works (Plain-English Guide)

This note walks through what we changed in GROMACS to build the frozen `V70` reaction-field (RF) engine, why each change was needed, and where the remaining time goes. Every simulation runs from the **exact same, unmodified `.mdp` and `.tpr` input files** as standard GROMACS, producing normal `.edr`, `.xtc`, `.log`, and `.cpt` outputs.

For build instructions, exact verification commands, and full validation audits, see [RF_SPEEDUP.md](RF_SPEEDUP.md) and [FINAL_REPORT.md](../FINAL_REPORT.md).

> **2026-12-18 update (`V71.3`):** This walkthrough describes the frozen `V70` architecture and benchmarks (`5fdd67b5…`). A subsequent audit found a 1-ULP periodic-boundary rounding bug in `V70`/`C03` (`subcell(t)`) affecting `uniformStrips` (`N >= 32,768`, `cellsPerRlist == 2`) only when a box edge falls in `[6.2483, 8)`, `[12.4966, 16)`, or `[24.9933, 32)` nm — so Systems A (`findFour`) and B (`[19.788, 20.322] nm`) were unaffected, while other boxes (e.g. a `32,768`-bead water box at `15.834 nm`) can lose pairs. Frozen `V70` stays immutable; for new neutral RF runs use [V71.3](../patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch) (`bcbe3416bb76…`), which adds any-point `-cpi`/preemption resume, fixes `Lamb-*`, and repairs the boundary rounding bug ([astra_v713_seam.md](../notes/astra_v713_seam.md)).

---

## The Short Version

On a single NVIDIA RTX 4070 Ti SUPER, standard GROMACS runs our two coarse-grained Martini 3 benchmarks largely **bound by waiting on the CPU**, not by doing physics on the GPU. On the smaller system, about four-fifths of every time step is spent outside GPU compute kernels; on the larger system, nearly three-fifths is.

Our unified `V70` build fixes this by keeping an entire neighbor-list cycle on the GPU inside reusable pre-recorded instruction batches (CUDA graphs), moving the few remaining CPU-only molecule updates and thermostat/barostat calculations onto the GPU, and replacing the general-purpose nonbonded force calculation with a leaner, memory-compact version built for neutral coarse-grained beads.

The result is a **single `V70` binary** that is **more than 5× faster** across all six benchmark pairings (three interleaved stock-versus-`V70` repeats each, 36 runs total, tested against GROMACS `main`, `v2026.4`, and `v2025.6`):

- **System A** — a small stratum corneum lipid bilayer (**5,259 beads**, 20 fs step, neighbor list rebuilt every 25 steps), including cholesterol molecules with rigid triangles and virtual sites: **6.12× to 6.30×** faster in paired timing (primary: **101,330 ns/day** vs. **16,564 ns/day**, or **17.1 µs/step** down from **104.3 µs/step**; **6.061×** counting full process startup and teardown).
- **System B** — a larger neutral surfactant micelle system in water (**67,566 beads**, 20 fs step, neighbor list rebuilt every 50 steps): **5.24× to 5.35×** faster in paired timing (primary: **57,903 ns/day** vs. **11,007 ns/day**, or **29.8 µs/step** down from **157.0 µs/step**; **5.233×** full process).

Because the GPU stops sitting idle between steps, it also does far more simulation work per watt of GPU power: energy efficiency (`ns/day/W`) improved by **2.64×** on System A and **2.46×** on System B.

---

## How Little of GROMACS We Actually Touched

Rather than rewriting GROMACS from the inside out, `V70` lives in **28 self-contained new files** inside `src/gromacs/gmx5x/` (packaged in [gromacs-05a553da8a-gmx5x-v70-rf.patch](../patches/gromacs-05a553da8a-gmx5x-v70-rf.patch) against base commit `05a553da8a`). Across all of upstream GROMACS, only **6 files** are edited — **30 changed lines in total**:

- 19 lines in `src/gromacs/CMakeLists.txt` to compile the new module (kept separate from stock fast-math flags so thermostat and periodic-box arithmetic stay exact).
- 2 lines in `src/gromacs/mdrun/md.cpp` to hand off to the fast path when a run explicitly opts in and meets every eligibility check.
- 4 lines in `src/gromacs/mdlib/energyoutput.{h,cpp}` so GROMACS's own energy writer can accept the constraint error measured on the GPU.
- 3 lines in `src/gromacs/mdlib/sim_util.cpp` to make the existing step-0 force-printing helper callable.
- 2 lines in `src/gromacs/nbnxm/nbnxm_gpu_data_mgmt.cpp` to zero-initialize an atom-data struct cleanly.

When the fast path is not enabled, GROMACS runs its normal code.

---

## What Did *Not* Work: Turning Off Electrostatics Alone

Both systems use reaction-field electrostatics with `epsilon_rf = 0` (GROMACS's notation for an infinitely conductive dielectric), yet **every single bead carries zero electric charge** (`q = 0`). Even so, unmodified GROMACS still runs its combined electrostatic-plus-Lennard-Jones GPU force kernel.

The most obvious first experiment was a minimal patch ([ablation-neutral-rf-elecnon-only.patch](../patches/ablation-neutral-rf-elecnon-only.patch)) that checks all charges are zero and switches only the kernel selector from reaction-field to "no electrostatics." Surprisingly, that ran **slightly slower** in isolation:

- System A median nonbonded kernel: **11.52 → 12.10 µs**.
- System B median nonbonded kernel: **36.67 → 41.07 µs**.

The lesson was clear: saving a few arithmetic operations on zero charges does not help when the GPU is already waiting on memory and on the CPU. To get a real speedup, we had to remove the waiting first, then shrink the data traffic.

---

## Change 1: Letting the GPU Run Whole Blocks of Steps Uninterrupted

In a normal GROMACS run, the CPU acts like a micromanager: for every single time step it queues up a handful of tiny GPU tasks, periodically rebuilds neighbor lists on the CPU, and pauses to synchronize and shuttle numbers back and forth across the PCIe bus. When a step only takes tens of microseconds, those tiny pauses add up to most of the wall clock — roughly **83.6 µs** of every **104.3 µs** step on System A, and **93.3 µs** of every **157.0 µs** step on System B.

`V70` breaks that loop by grouping an entire neighbor-list interval — **25 steps** on System A, **50 steps** on System B — into a **CUDA graph**. Think of a CUDA graph as a pre-recorded playlist of GPU instructions: once recorded, the CPU tells the GPU "play the next 25 steps" with a single call, and the GPU runs forces, updates, neighbor-list pruning, and coupling back-to-back without stopping to ask the CPU for permission.

Because almost every interval has the same pattern (only differing in whether it collects an energy sample, writes a trajectory frame, or removes center-of-mass drift), `V70` only needs to cache **3 to 4 graphs** per simulation and replay them millions of times. That wipes out per-step launch overhead and unnecessary CPU–GPU synchronization.

---

## Change 2: Keeping Cholesterol Updates Off the CPU (Why System A Jumped 6×)

System A is small enough that the GPU finishes its force math in about 20 µs, yet standard GROMACS needed **104.3 µs/step**. The culprit is cholesterol: in Martini 3, each cholesterol molecule uses rigid three-bond triangles (solved with the LINCS constraint algorithm) and out-of-plane **virtual sites** (massless beads whose positions are reconstructed from three parent beads, and whose forces must be spread back onto those parents).

Unmodified GROMACS does not support that combination inside its GPU coordinate-update path, so it falls back to running coordinate updates on the CPU. Every single step has to copy data off the GPU, update positions on the CPU, and copy them back — leaving the GPU sitting at just **32% utilization** and **56 W** of power.

In `V70`, we implemented those missing pieces directly on the GPU and fused them together: spreading forces from the virtual sites back to their three parents, stepping positions and velocities forward, solving each cholesterol's triangular constraint, and refreshing virtual-site positions all happen inside a single GPU pass that takes **4.51 µs/step**. With the CPU no longer touching positions every step, GPU utilization jumps from **32% to 100%** (130 W), cutting System A's step time from **104.3 µs** down to **17.1 µs**.

---

## Change 3: A Leaner Neighbor List and Force Kernel (Why System B Jumped 5.3×)

On System B, there are no cholesterol triangles or virtual sites, so standard GROMACS already updates coordinates on the GPU (reaching **64% utilization** and **133 W**). Removing CPU stalls still removes ~93 µs/step, but System B also has **67,566 beads**, so the nonbonded Lennard-Jones force calculation itself takes **38.9 µs/step** in stock GROMACS — already larger than the entire **31.4 µs/step** budget needed to hit 5×.

To shrink that GPU work, `V70` replaces GROMACS's general-purpose cluster nonbonded engine (NBNxM) with a compact, single-GPU layout tailored to neutral coarse-grained beads (after explicitly checking at startup that every bead has charge `q = 0`, so electrostatic math can safely be skipped):

1. **Spatial sorting on the GPU.** Every 50 steps, beads are reordered along a 3D space-filling curve (a Morton sort using a fast GPU radix sort) so beads that are physically close in the simulation box also sit next to each other in GPU memory. That makes memory reads far more cache-friendly.
2. **Integer fractional coordinates (Anton-style).** Instead of storing coordinates as floating-point nanometers and running extra periodic-boundary wrap checks on every pair distance, `V70` stores each bead's position inside the rectangular box as an unsigned 32-bit integer spanning `[0, 1)` of the box length. Subtracting two 32-bit integers automatically wraps across periodic boundaries using standard two's-complement overflow — giving exact nearest-image distances with no branches and slightly better uniform precision across the whole box than 32-bit floats.
3. **Compact 16-bit neighbor offsets.** Because beads are spatially sorted, a bead's neighbors have nearby array indices. Instead of storing a full 32-bit index for every neighbor in the pair list, `V70` stores a compact **16-bit circular offset** relative to the bead's own position (paired with a small duplicated ghost-padding slice so beads whose neighbors wrap across the end of the sorted array stay within the 16-bit range without extra bounds checks). That cuts the amount of neighbor-list data streamed from GPU memory in half.
4. **A two-level neighbor list with stock accuracy guarantees.** Every 50 steps, the GPU builds a wider *outer* list; every 10 steps (on System B), a fast synchronous GPU *pruning* pass (**5.52 µs/step** amortized) trims it down into a tight *inner* list containing only pairs close enough to cross the cutoff before the next prune. Crucially, we did **not** guess the buffer distances: both outer and inner cutoff radii are computed directly from GROMACS's own Verlet-buffer pressure-error formula (`calcVerletBufferSize`) so the combined pressure-error stays within GROMACS's tolerance. (In an exhaustive contact audit of 32.4 billion directed interactions on System B, only 0.574 parts per million were missed, all at ages 6–9 steps.)
5. **Overlapping bonded and nonbonded work.** While the GPU runs the Lennard-Jones force kernel (**16.80 µs/step**), it runs the bonded-interaction kernel (**4.05 µs/step**) alongside it in parallel, so most of the bonded cost is hidden underneath the nonbonded pass.

Together, these changes cut System B's nonbonded kernel time by **2.3×** — from **38.9 µs** down to **16.8 µs/step** — and push the GPU all the way to its **284 W** power limit (**100% utilization**, up from 133 W).

---

## Change 4: Thermostat, Barostat, and Energy Accounting on the GPU

Even if forces and updates live on the GPU, stopping every few steps to send energies to the CPU for temperature scaling, pressure scaling, or center-of-mass drift removal would break the CUDA graph and bring the CPU bottleneck right back.

`V70` moves all three onto the GPU:

- **Temperature coupling (`V-rescale`)**, using GROMACS's exact `ThreeFry2x64<64>` random-number generator on the device so the thermostat draws the exact same stochastic scaling factors as stock GROMACS.
- **Pressure coupling (`C-rescale`)**, supporting both isotropic (System B) and semi-isotropic (System A) box scaling.
- **Linear center-of-mass momentum removal (`Stop-CM`)**, computed cleanly from device-side reductions.

On System B, those reductions and thermostat updates are fused directly into the same GPU kernel that advances velocities and positions and zeroes the force buffer for the next step (**4.35 µs/step** total). On System A, where cholesterol constraints already perform the coordinate update, a single lightweight companion kernel handles the reduction and coupling (**1.50 µs/step**).

Whenever a step needs an energy entry logged, the GPU appends a compact **double-precision (FP64) energy record** into a small ring buffer in GPU memory — without interrupting the graph. Only when it is actually time to flush output to disk does the CPU pull those accumulated records back and replay them losslessly through GROMACS's own energy-output subsystem to write ordinary `.edr` and `.log` files.

---

## At a Glance: Everything Moved from CPU to GPU

- **Step-loop scheduling** — 25/50-step CUDA graphs instead of per-step CPU launches and syncs
- **Outer neighbor-list search** — full spatial sort and pair search on GPU
- **Virtual sites (`VSITE3OUT`)** — position construction and force spreading *(System A)*
- **Triangle constraints (LINCS)** — rigid cholesterol constraint solve *(System A)*
- **Position & velocity updates** — leap-frog integration *(System A; B was already on GPU)*
- **Kinetic energy & virial sums** — full reductions without CPU round-trips
- **`V-rescale` thermostat** — temperature scaling and `ThreeFry2x64` RNG draws
- **`C-rescale` barostat** — pressure calculation and box scaling (isotropic & semi-isotropic)
- **COM drift removal** — computing and subtracting linear center-of-mass velocity
- **Energy sample buffering** — storing FP64 snapshots in a GPU ring buffer between file writes

*(Still on CPU: reading the `.tpr` at startup and writing `.edr`/`.log`/`.xtc`/`.cpt` files at output boundaries. Already on GPU in stock GROMACS — rewritten for speed, not newly moved: Lennard-Jones forces, bonded forces, inner-list pruning, and System B's leap-frog.)*

---

## Before-and-After Time Breakdown (µs/step)

All values below are **µs/step** (smaller is faster). Stock **Moved** rows are 3-repeat median GROMACS CPU wallcycle times from the locked earlier stock baseline runs (`16,765 ns/day` A on `v2026.4`, `11,315 ns/day` B on `main`; summarized in [FINAL_REPORT.md](../FINAL_REPORT.md), raw `md.log` tables in the private archive). **Already on GPU** and all **`V70`** rows are Nsight GPU kernel times from [profile_kernels.tsv](../results/public_v70/profile_kernels.tsv).

### System A — Lipid bilayer (`103.1 → 17.1 µs/step`, `6.04×` locked; `104.3 → 17.1` paired)

| Item | Stock (µs) | `V70` GPU (µs) | Note |
|---|---:|---:|---|
| **Moved CPU → GPU** | | | |
| Constraints (LINCS) | 26.35 | *(fused)* | |
| Leap-frog update + `V/C-rescale` | 6.84 | *(fused)* | |
| Virtual-site construct | 6.66 | 0.19 | |
| Virtual-site spread | 6.42 | *(fused)* | |
| *→ Fused total (4 rows above)* | **46.27** | **4.70** | `4.51` fused update/LINCS/spread + `0.19` construct |
| Launch ops, waits, PCIe copies & rest\* | 46.72 | ~0 gap | Eliminated by 25-step CUDA graph |
| Outer neighbor search & sort | 9.04 | 2.27 | `findFour` + radix sort + pack |
| KE / virial / coupling / RNG / buffer\*\* | 0.99 | 2.24 | `1.50` reduce+couple + `0.57` RNG + `0.10` scale/COM + `0.07` snap |
| **Already on GPU (rewritten)** | | | |
| Nonbonded (LJ) | 11.58 | 5.47 | |
| Bonded | 4.96 | 3.50 | Runs overlapped with LJ in `V70` |
| Inner-list prune | 1.63 | 1.64 | |
| **Total elapsed wall / step** | **103.07** | **17.05** | `V70` kernel sum is `19.83` (overlap hides `~2.8 µs`) |

### System B — Neutral micelles (`152.7 → 29.8 µs/step`, `5.12×` locked; `157.0 → 29.8` paired)

| Item | Stock (µs) | `V70` GPU (µs) | Note |
|---|---:|---:|---|
| **Moved CPU → GPU** | | | |
| Launch ops, waits, PCIe copies & rest\* | 123.91 | ~0 gap | `64.53` state-copy wait + `21.36` NB wait + `21.19` launch + `9.31` buf + `7.52` rest |
| Outer neighbor search & sort | 20.57 | 3.68 | `1.87` strips + `0.88` search + `0.41` sort + `0.52` pack/u32 |
| KE / virial / coupling / RNG / buffer\*\* | 7.89 | 5.06 | Fused w/ leap-frog (`4.35`) + scale/COM (`0.39`) + RNG (`0.21`) + snap (`0.11`) |
| **Already on GPU (rewritten)** | | | |
| Nonbonded (LJ) | 38.89 | 16.80 | `ljI16Kernel` |
| Inner-list prune | 7.22 | 5.52 | |
| Bonded | 6.69 | 4.05 | Runs overlapped with LJ in `V70` |
| **Total elapsed wall / step** | **152.72** | **29.84** | `V70` kernel sum is `35.12` (overlap hides `~5.3 µs`) |

<sub>\* Stock CPU `Wait` rows include time spent waiting on stock GPU kernels (`20.69 µs` total on A, `63.73 µs` on B), so do not add the **Already on GPU** stock rows to the CPU **Moved** rows. Trajectory writing stayed on CPU (`0.06 µs` A, `0.34 µs` B).<br>\*\* Stock's separate GPU `reduceKernel` (`1.08 µs` A) and `leapFrog + reduce + scale` (`3.49 + 2.83 + 0.53 = 6.85 µs` B) ran concurrently inside `Wait` rather than under `Kinetic energy`, and GROMACS does not report `V-rescale`, `C-rescale`, or `Stop-CM` as separate wallcycle lines.</sub>

---

## Where the Next Speedup (10×) Has to Come From

`V70` already hits **6.1×** on System A and **5.3×** on System B, and the GPU is now running flat-out at **100% utilization** on both systems. Reaching **10×** on System B means cutting total step time from **29.8 µs/step** down to **15.7 µs/step** (one-tenth of stock's 157.0 µs).

The kernel profile on System B shows immediately why the next jump is harder and where the time sits:

- **Nonbonded Lennard-Jones forces:** **16.80 µs/step** (**56%** of the entire step — already slightly *larger* than the entire 15.7 µs budget for 10× on its own).
- **Inner neighbor-list pruning:** **5.52 µs/step** (18%).
- **Fused leap-frog update, force zeroing, and coupling:** **4.35 µs/step** (15%).
- **Bonded forces:** **4.05 µs/step** (mostly overlapped with the Lennard-Jones kernel).
- **Outer neighbor-list search, sorting, and coordinate packing** (amortized over 50 steps): **~3.7 µs/step**.

In short, there is almost no CPU overhead left to squeeze out. Reaching 10× on System B requires reducing the actual GPU memory traffic and work inside the nonbonded Lennard-Jones kernel itself — plus trimming inner-list pruning and the fused update/coupling step — while keeping the exact same `.mdp` physics. That optimization phase starts only after exhaustive RF validation is complete.

---

## Scope Limits & What Is Changing in `V71`

The frozen `V70` binary comes with a few important limits documented in full in [FINAL_REPORT.md](../FINAL_REPORT.md):

- It was verified on **one GPU** (an unshared RTX 4070 Ti SUPER) on **two neutral, rectangular-box, single-GPU Martini 3 systems** (no triclinic boxes, no nonzero charges, no multi-GPU domain decomposition). Any new GPU or system needs its own paired validation.
- **`V70` refuses checkpoint restarts (`-cpi`).** Checkpoint files written at the end of a run were verified against stock contents, not resumed from.
- In `V70`, the reported `Lamb-*` thermostat-multiplier column in `.edr` stays at `1.0` instead of recording the live per-step multiplier (physics is unaffected; only the logged column is stale).
- System A has a small disclosed residual offset in cholesterol improper dihedral energy (~−1.1 kJ/mol) and a collective order shift at prune stride `8` (which clears at stride `4`, still ~97k ns/day untimed); System B passed its 50 ns primary check and two of three 20 ns repeats while retaining one 20 ns merger failure (unmodified outer-list stock also merged on a 20 ns control).

**In progress (`V71`, not yet frozen in `patches/`):** Follow-up work is underway to make the RF path safe for real cluster use — adding preemption and checkpoint resume (`-cpi`, `SIGTERM`/`-maxh`, both `-append` and `-noappend`) at any arbitrary step, fixing the `Lamb-*` `.edr` column, removing the single-block constraint limit on scaled lipid bilayers, and running larger multi-seed and multi-GPU-architecture validation suites before pushing to 10×.

---

## Quick Code-Name Reference

If you open the `V70` patch or profile files ([profile_kernels.tsv](../results/public_v70/profile_kernels.tsv)), here is how the concepts above map to exact names in the code:

| Plain-English Concept | Name in the Code |
|---|---|
| GPU-resident fast-path entry & module | `src/gromacs/gmx5x/` (28 files), entered via `md.cpp` |
| System B Lennard-Jones force kernel (32-bit fractional coords + 16-bit offsets) | `ljI16Kernel` (16.80 µs/step on B) |
| System B synchronous inner-list pruning | `shortPruneKernel` (5.52 µs/step on B) |
| System B fused position/velocity update + force zeroing + coupling | `fusedLeapFrogZeroFAndCoupleFloat4Kernel` (4.35 µs/step on B) |
| System A fused virtual-site spread + leap-frog + cholesterol triangle LINCS | `constrainedUpdateTriKernel` (4.51 µs/step on A) |
| System A fused kinetic-energy reduction + thermostat/barostat coupling | `fusedReduceAndCoupleFloat4Kernel` (1.50 µs/step on A) |
| Compact double-precision energy snapshot replayed into `.edr`/`.log` | `RawEnergySample` → GROMACS `EnergyOutput` |
