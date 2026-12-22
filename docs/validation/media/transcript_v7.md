# How much of a simulation step can stay on the GPU?

[Silent film](gmx5x_architecture_v7.mp4) · 2 min 54 s · [26 stills](contact_sheet_v7.png) · [Virtual-site GPU detail](virtual_sites_v6.png)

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

A bracket labeled “One CUDA graph” spans all 50 cells. Only the first launch tick stays solid. The CPU submits one eligible interior block for neutral Martini 3 reaction-field inputs on a single NVIDIA GPU. The block contains neither the first nor the last step of the run and has no mid-block output. Other blocks can require more host work.

### 00:58.0–01:05.0 · B4 · A shorter list feeds the forces

Three rings around one particle distinguish the outer list, inner list and 1.1 nm force cutoff. Particles move and the inner list is refreshed. Four small filled squares mark refreshes at steps 10, 20, 30 and 40. Stock GROMACS prunes lists too. In this patch the GPU search feeds compact rows to the force calculation.

### 01:05.0–01:11.0 · B5 · Pair and bonded forces run side by side

The force tile splits. Two small squares follow separate paths. One waits until both results are ready before the update can proceed. The join is required. The amount of overlap depends on the step and code path. Stock can also overlap work.

### 01:11.0–01:19.0 · B6 · Same ten steps · GPU only · then all 50

One CPU launch precedes the playback. The first ten steps use the same ten frames per local lap as in A6, with **zero trips** to the CPU. The next 40 steps are compressed to two frames each. The GPU frame encloses the moving square, the search and the coupling. PCIe stays empty during the replay.

### 01:19.0–01:23.0 · B7 · The CPU keeps only setup and output

The setup and scheduled-output tiles reappear beside the remaining launch tile. A single arrow carries a snapshot back to the host. Scheduled output uses the pre-update state in the original particle order and occurs much less often than once per block here.

## C · Neutral surfactants · stock GROMACS vs patch

### 01:23.0–01:29.5 · C1 · Surfactant systems on the GPU loop

A schematic periodic box illustrates neutral Martini 3 surfactant self-assembly in water. The benchmark suite spans **20 pure nonionic surfactants** paired against stock GROMACS (`67,325–91,677` beads) alongside **33 neutral binary surfactant mixtures**, all running reaction-field electrostatics.

### 01:29.5–01:35.0 · C2 · Zero engine bias across 20 surfactants

A parity plot compares the aggregate packing parameter `P` from patched GROMACS (`V71.4` / `V71.3`) against stock GROMACS across all 20 nonionic surfactants. Across the 16 non-flip systems, **mean `ΔP` (patched − stock) = `+0.0018`** and **median `|ΔP|` = `0.0198`**. Across the 12 same-morphology systems, the replicate seed-noise floor is **`σ_seed(P) = 0.0245`** (`σ_seed(ln P) = 0.0461`, shaded `±2σ` band around `y = x`). Four points with `|ΔP| = 0.12–0.24` (`SURF1492`, `SURF1314`, `SURF1499`, `SURF1205`) reflect single-seed morphology metastability (`bilayer ↔ rod` or `sphere ↔ bilayer`) rather than engine bias.

### 01:35.0–01:42.0 · C3 · 9.1× faster across 20 surfactants

Across all 20 nonionic surfactant systems on RTX 4090 GPUs, stock GROMACS 2026.4 achieves a median of **9.14 µs/day** (`7.04–9.26 µs/day`), while Faster Dynamics achieves a median of **83.87 µs/day** (`61.47–89.06 µs/day`), spanning **8.56×–9.69×** (median **9.14×**, geometric mean **9.13×** across separate RTX 4090 hosts).

## D · Skin-lipid membranes · V71.4-SC13

### 01:42.0–01:50.0 · D1 · A skin-lipid membrane

The schematic changes to an equilibrated stratum corneum skin-lipid bilayer (`20,540` beads). Water lies above and below the lipid layers. Dark blue marks headgroups, light stone marks hydrocarbon tails, pale blue marks `9,404` water beads, and gold with a dark center identifies all `384` cholesterol molecules (`3,456` beads). Across the cell, cholesterol introduces **1,152 triangle constraints** and **1,920 massless virtual sites**.

### 01:50.0–01:55.5 · D2 · Stock updates this membrane on the CPU

The CPU + GPU split returns with “Triangles · virtual sites” under CPU `Update`. The GPU computes forces while the CPU advances and constrains coordinates because stock GROMACS disables GPU update groups for this combination of constraint triangles and `VS3OUT` virtual sites.

### 01:55.5–02:00.0 · D3 · Faster Dynamics keeps the whole loop GPU-only

The constrained update crosses to the GPU. Search, pair forces, bonded forces, constrained update, virtual sites, and coupling stay inside the outlined GPU lane.

### 02:00.0–02:10.0 · D4 · Moving virtual sites to the GPU

One GPU thread owns one cholesterol triangle (`C1, R2, R1`) and its five massless `VS3OUT` sites (`ROH, R3, R4, R5, R6`) entirely in registers, running three steps with zero inter-molecule synchronization: **1 · Spread** (pull virtual-site forces onto the three parents via the cross-product Jacobian and accumulate the virial correction), **2 · Constrain** (leap-frog plus `3×3` triangular LINCS in registers), and **3 · Rebuild** (reconstruct all five out-of-plane virtual sites via cross product in the same periodic image).

### 02:10.0–02:16.5 · D5 · Membrane throughput on one RTX 4090

On one RTX 4090, the `20,540`-bead skin-lipid membrane runs at **11.8–12.0 µs/day** in stock GROMACS 2026.4 and **51.2–52.5 µs/day** in Faster Dynamics (`V71.4-SC13`).

### 02:16.5–02:26.5 · D6 · Nonionic RF runs pass across the board

Three verified nonionic Martini 3 reaction-field cohorts pass against stock GROMACS:
- **20 pure surfactants:** mean `ΔP = +0.0018`, `ΔBox ≤ 0.007%`, `ΔU ≤ 0.041%`.
- **33 neutral binary mixtures:** matched stock `ΔDensity = −0.012%`, `ΔU = +0.010%`, zero warnings.
- **Two 1 µs skin-lipid membranes:** mean area per lipid within **`+0.002%`** (pure membrane) and **`+0.020%`** (membrane + surfactant) of stock GROMACS.
Zero row overflows and zero nonfinite steps across all runs.

## E · Earlier V71.3 survey · Stock CPU+GPU vs Patch GPU-only · neutral micelles

### 02:26.5–02:33.5 · E1 · One benchmark on four GPU models

A deposited 100 ns cell shows the neutral `SURF1268` benchmark (`67,566` beads). All four winning stock configurations put the update on the GPU while the CPU handles launches and coupling.

### 02:33.5–02:40.0 · E2 · One benchmark on four GPU models

Same-board medians on RTX 4090 (**9.42** vs **79.05 µs/day**) and RTX 5090 (**8.31** vs **92.77 µs/day**).

### 02:40.0–02:45.5 · E3 · One benchmark on four GPU models

Different-host medians on RTX 3090 (**6.63** vs **38.36 µs/day**) and H100 NVL (**11.23** vs **58.22 µs/day**).

### 02:45.5–02:54.0 · E4 · Same-board paired speedups

Paired geometric-mean speedups with 95% intervals: **8.3× [7.9–8.7]** on RTX 4090 and **11.2× [11.0–11.4]** on RTX 5090. Neutral Martini 3 reaction-field · zero engine bias · zero overflows.
