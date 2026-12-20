# How much of a simulation step can stay on the GPU?

[Silent film](gmx5x_architecture_v6.mp4) · 2 min 54 s · [26 stills](contact_sheet_v6.png) · [Transition strips](transitions_v6.png)

Times give the start and end of each beat. A square follows the work. The CPU is on the left, the PCIe connection in the middle and the GPU on the right. Solid marks below them count steps that need the CPU. Hollow squares locate work on the GPU. The numbers at right count CPU steps for each job separately. Jobs can fall on the same step.

## A · Stock GROMACS 2026.4 · CPU + GPU split

### 00:00.0–00:07.0 · A1 · How does stock split a step across CPU and GPU?

Both processors are active. The CPU updates the particles and sends their positions to the GPU. The GPU computes pair and bonded forces and returns them to the CPU. The square makes two round trips.

### 00:07.0–00:12.0 · A2 · Stock can keep the update on the GPU

For inputs that support it, stock GROMACS can also update positions and velocities on the GPU. The update tile slides to the right. The two crossing paths disappear and the square loops inside the GPU.

### 00:12.0–00:18.0 · A3 · The CPU still launches every step

A hollow arrow from the CPU starts each step in this example. The launch row fills with 50 ticks. Each tick marks a step with CPU launch work. A step can involve many kernels.

### 00:18.0–00:24.5 · A4 · Twice every 5 steps, pressure control needs the CPU

The coupling row fills at steps 0, 4, 5, 9 and so on through 49. Pressure control runs every five steps. On the preceding step **only velocities** need to reach the host for this purpose. On the pressure step the CPU also needs the virial. The drawing uses one round-trip symbol for both cases. Scaling is shown on the return path. The 20 marks count CPU steps, including the preparation for the next block. The temperature interval here is ten steps.

### 00:24.5–00:30.5 · A5 · Every 50 steps, the neighbor search needs the CPU

At step zero the CPU receives positions, rebuilds the outer list of possible neighbors and returns the list. The three rows now read **50 launch, 20 coupling and 1 search** over 50 steps. Other inputs can use different schedules.

### 00:30.5–00:40.0 · A6 · Ten stock steps · CPU + GPU · five trips

The cursor advances from step 0 through 9. There is a search before the first lap and a coupling visit after it. Coupling also visits the CPU on steps 4, 5 and 9. These are five trips at steps **0, 0, 4, 5 and 9**, plus ten launches. Launches have their own row. The playback is schematic and measures nothing.

## B · Faster Dynamics · GPU-only loop · V71.4-SC13 · neutral Martini 3

### 00:40.0–00:46.0 · B1 · The neighbor search moves to the GPU

The search tile crosses to the GPU. Both list-transfer paths fade. A hollow square replaces the solid search mark. The CPU search count changes from 1 to 0.

### 00:46.0–00:52.0 · B2 · Temperature and pressure control move to the GPU

The coupling tile follows. The 20 host marks give way to ten hollow GPU marks spaced five steps apart. Pressure control still runs every five steps and temperature control every ten. The CPU coupling count changes from 20 to 0.

### 00:52.0–00:58.0 · B3 · One launch now covers all 50 GPU-only steps

A bracket labeled “One CUDA graph” spans all 50 cells. Only the first launch tick stays solid. The CPU submits one eligible interior block for this selected neutral Martini 3 input on a single NVIDIA GPU. The block contains neither the first nor the last step of the run and has no mid-block output. Other blocks can require more host work.

### 00:58.0–01:05.0 · B4 · A shorter list feeds the forces

Three rings around one particle distinguish the outer list, inner list and 1.1 nm force cutoff. Particles move and the inner list is refreshed. Four small filled squares mark refreshes at steps 10, 20, 30 and 40. Stock GROMACS prunes lists too. In this patch the GPU search feeds compact rows to the force calculation.

### 01:05.0–01:11.0 · B5 · Pair and bonded forces run side by side

The force tile splits. Two small squares follow separate paths. One waits until both results are ready before the update can proceed. The join is required. The amount of overlap depends on the step and code path. Stock can also overlap work.

### 01:11.0–01:19.0 · B6 · Same ten steps · GPU only · then all 50

One CPU launch precedes the playback. The first ten steps use the same ten frames per local lap as in A6, with **zero trips** to the CPU. The next 40 steps are compressed to two frames each. The GPU frame encloses the moving square, the search and the coupling. PCIe stays empty during the replay. This is the eligible interior block from B3. The ten-step sequences occupy 265 and 100 animation frames. Their duration measures neither latency nor speedup.

### 01:19.0–01:23.0 · B7 · The CPU keeps only setup and output

The setup and scheduled-output tiles reappear beside the remaining launch tile. A single arrow carries a snapshot back to the host. Scheduled output uses the pre-update state in the original particle order and occurs much less often than once per block here. The GPU-only description applies to the loop between host interventions.

## C · Solubilization pilot · earlier build V71.3

### 01:23.0–01:29.5 · C1 · A surfactant mixture on the GPU loop

A schematic periodic box illustrates SURF1345 mixed with SURF1369 in water. This neutral system contains 89,194 beads. The drawing illustrates the mixture. The next beat gives the measured counts.

### 01:29.5–01:35.0 · C2 · Its aggregates were still merging

At 250 ns five circles represent aggregates of 84, 82, 41, 32 and 31 molecules. At 350 ns three circles represent 115, 79 and 77. Circle area follows molecule count. Tail contacts closer than 0.60 nm across periodic boundaries connect molecules. A component counts at five or more molecules. The snapshots show continuing aggregation. Equilibrium remains unverified.

### 01:35.0–01:42.0 · C3 · One pilot, unequal timing windows

On an RTX 4080 SUPER, stock GROMACS 2026.4 recorded **7.77 µs/day** over 490,000 measured steps, or 9.8 ns. The earlier V71.3 pilot recorded **53.55 µs/day** over 350 ns. The stock control ended before the stabilization test passed. These two bars describe unequal windows and support no paired speedup estimate.

## D · 2×2 membranes · V71.4-SC13

### 01:42.0–01:50.0 · D1 · A 2×2 skin-lipid membrane

The box changes to an equilibrated Water_v4 stratum corneum bilayer. Water lies above and below the lipid layers. The cell measures 13.78814 × 13.78814 × 11.02716 nm. All **20,540 beads** enter the same periodic projection. Some are hidden behind nearer beads.

Dark blue marks headgroups and light stone marks hydrocarbon tails. The 384 XCER molecules contribute 4,992 beads, and the 384 LGA molecules contribute 2,688. Pale blue marks 9,404 water beads. **Gold with a dark center** identifies all nine beads of each of the 384 cholesterol molecules, 3,456 beads in total.

Each cholesterol has three real parent beads, C1, R2 and R1. Three distance constraints close their triangle. Five massless sites, ROH, R3, R4, R5 and R6, take their positions from those parents. C2 is a separate real tail bead. Across the cell that gives **1,152 constraints** and **1,920 virtual sites**.

### 01:50.0–01:55.5 · D2 · Stock updates this membrane on the CPU

The original map returns. “Triangles · virtual sites” appears under Update. The GPU computes forces. The CPU advances and constrains the coordinates. Two round trips show what crosses PCIe.

The production brief reports CPU update in all six archived stock 2026.4 runs for this larger membrane. The stock logs identify 1,152 constraints in triangles and an incompatible virtual-site type that prevents update groups. The combination matters for this membrane. The supported GPU update in A2 still applies to the simpler example.

### 01:55.5–02:00.0 · D3 · Faster Dynamics keeps the whole loop GPU-only

The update crosses to the GPU. The search, pair forces, bonded forces, constrained update and coupling share the outlined GPU lane. Setup, launch and scheduled output remain on the host.

### 02:00.0–02:10.0 · D4 · Moving virtual sites to the GPU

Follow the line from **Update** into the [three-panel detail](virtual_sites_v6.png). The loop keeps turning on the right. All three panels follow one cholesterol. Here blue denotes its three real parents and gold with a dark center denotes just its five virtual sites. The arrows show where contributions go. Their lengths and the enlarged trial step are illustrative. The timing of this diagram does not measure kernel runtime.

**1 GPU thread per triangle · in registers.** At setup the specialized path checks for independent rigid triangles. A supported `VS3OUT` site has zero mass, a single construction level, and three real parents in the same triangle. Nested sites fall outside this path. For Water_v4 the five sites share the ordered parents `i = C1`, `j = R2` and `k = R1`. In `constrainedUpdateTriKernel` one thread owns a triangle and all five sites during its local solve. It can then handle another triangle in the block-stride loop. No two triangles share a parent, so this calculation needs no synchronization between molecules. Global quantities still require reductions.

**1 · Spread.** Each virtual site has a force but no mass to advance. Before the parents move, `vs3OutSpread` applies the transpose of the construction Jacobian. Write `x_ij = x_j − x_i` and similarly for the other displacements, using the appropriate periodic images. For site force `f_v` and site-specific coefficients `a, b, c`, the parent increments are

```text
f_j = a f_v + c (x_ik × f_v)
f_k = b f_v + c (f_v × x_ij)
f_i = f_v − f_j − f_k
```

On virial steps the nonlinear correction, in the engine’s `−½ Δx ⊗ f` convention, is `−½ (x_ij ⊗ f_j + x_ik ⊗ f_k − x_iv ⊗ f_v)`. The increments accumulate on the parents and the site force clears to `f_v = 0`. A fan of arrows shows all three contributions for each site. The rings clear and one arrow per site remains as a reminder. When output is due before the update, a separate GPU pass, `spreadVs3OutKernel`, spreads the forces in time for the saved frame. The update skips the duplicate spread.

**2 · Constrain.** Leap-frog advances the three parents. The dashed triangle shows their previous positions. The trial positions move outward and settle at the rigid bond lengths. In `lincsTri` the three coupled constraints reduce to a 3×3 problem. For coupling matrix `A`, the order-eight recursion and triangle pass give the Neumann polynomial `P = I + A + … + A^16`. The thread evaluates it by doubling, projects the predicted displacement and applies two iterative length corrections. It updates velocities and, when requested, the constraint virial. Local coordinates and the solve stay in registers.

**3 · Rebuild.** From the constrained parents, `vs3OutPos` computes

```text
x_v = x_i + a x_ij + b x_ik + c (x_ij × x_ik)
```

The first leg of each gold ray finds the in-plane point. The second follows the signed contribution of the normal. This normal is perpendicular in three dimensions and is shown in projection. `vsSameImage` selects the periodic copy nearest the previous site position. Every 1,000 steps `vs3OutVel` also evaluates the analytic velocity. With `v_ij = v_j − v_i` and `v_ik = v_k − v_i`, that derivative is `v_i + a v_ij + b v_ik + c (v_ij × x_ik + x_ij × v_ik)`.

The ordinary fused update builds all five sites for the next force step. On barostat steps a separate GPU pass, `constructVs3OutKernel`, rebuilds the sites **after** scaling so they use the new coordinates and box. Center-of-mass removal also defers reconstruction. These exceptions keep both operations on the GPU.

### 02:10.0–02:16.5 · D5 · Short runs on one RTX 4090

The 20,540-bead membrane ran at **11.8–12.0 µs/day** in 5 ns stock 2026.4 runs and **51.2–52.5 µs/day** in 20 ns SC13 runs. These are descriptive ranges of segment rates. The six stock runs pool dynamic and single-list settings. Three patched runs used a four-step inner-list refresh. The two segments of each run share a trajectory.

### 02:16.5–02:26.5 · D6 · Two separate runs reached 1 µs

The long runs used a ten-step refresh and a different reference, archived stock **2025.4**. Hollow stock dots and filled SC13 dots share a zero line. The fitted slopes of conserved energy cover 2–1,000 ns at 1 ns spacing. Units are kilojoules per mole per bead per nanosecond.

| Bilayer | Beads | Stock 2025.4 | SC13 | Mean area per lipid, SC13 relative to stock |
|---|---:|---:|---:|---:|
| Water_v4 | 20,540 | +0.5988 | +0.6224 | +0.002% |
| SURF1319 | 23,210 | −0.4446 | +0.5206 | +0.020% |

The Water_v4 dots overlap. The SURF1319 slopes have **opposite signs**. A separate sensitivity calculation gives **+0.0184** for SURF1319. It subtracts the median of 13 positive stock slopes (+0.5027) from the median of all 20 patched slopes (+0.5211), using 50 ns intervals. Seven negative stock intervals with a 0.001 nm inner buffer are excluded. This changes both the sample and the statistic. The full-window sign difference remains. Penetration and chain order remain open.

## E · Earlier V71.3 survey · Stock CPU+GPU vs Patch GPU-only · neutral micelles

### 02:26.5–02:33.5 · E1 · One benchmark on four GPU models

A deposited 100 ns cell shows the neutral SURF1268 benchmark, distinct from the mixture in C. It contains 217 surfactant molecules and 65,179 water beads, 67,566 beads in total. All four winning stock configurations put the update on the GPU. The CPU still handles launches and coupling. These measurements used the earlier **V71.3** patch.

### 02:33.5–02:40.0 · E2 · One benchmark on four GPU models

The first two rows compare median throughput with both engines using the same physical board in each row. On the RTX 4090 the medians are **9.42** for stock and **79.05** for V71.3. On the RTX 5090 they are **8.31** and **92.77**. All rates are in microseconds of simulated time per day.

### 02:40.0–02:45.5 · E3 · One benchmark on four GPU models

The two lower rows used different hosts for stock and patch. The RTX 3090 medians are **6.63** and **38.36 µs/day**. The H100 NVL medians are **11.23** and **58.22 µs/day**. These rows have no paired ratio or interval.

### 02:45.5–02:54.0 · E4 · Same-board paired speedups

The final column appears only for the upper rows. The RTX 4090 estimate is **8.3×** with a 95% interval of **7.9–8.7**. The RTX 5090 estimate is **11.2×** with a 95% interval of **11.0–11.4**. Each estimate is the geometric mean of six ratios calculated within paired blocks. Dividing the displayed medians answers a different question. The four rows hold together through the end. **Timing only · production equivalence unverified.**

## Suggested caption beneath the player

> Stock GROMACS already runs forces on the GPU, and often the update too. What still sends a simulation back to the CPU? In one example schedule the CPU launches all 50 steps, pressure control needs it on 20 and the neighbor search on 1. Faster Dynamics moves the search and the coupling onto the GPU and submits the whole block with one launch. Motion in the diagram is schematic and measures nothing.
>
> The examples cover a neutral surfactant mixture and two larger membranes. Stock keeps the membrane update on the CPU because of its constraints. The current experimental patch is V71.4-SC13. The mixture pilot and the four-GPU survey used an earlier build, V71.3. Only the RTX 4090 and RTX 5090 comparisons used the same board for both engines. These comparisons measure speed. General production equivalence remains unverified.
