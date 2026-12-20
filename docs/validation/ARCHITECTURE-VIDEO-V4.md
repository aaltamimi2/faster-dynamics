# Faster Dynamics for GROMACS · Architecture video V4

**GPU offloading, one bottleneck at a time** · 19 December 2026 · [V3](ARCHITECTURE-VIDEO-V3.md) · [Source snapshot](https://github.com/aaltamimi2/faster-dynamics/tree/d0f2dbd839a1b4958e629e28efd3a0d83a84d13b) · [Engineering guide](ENGINE.md)

**Open on stock GROMACS with the GPU already working.** Follow the data needed for the next step. Show stock’s GPU update and CUDA graph replay. Now watch what happens when the neighbor list needs rebuilding, pressure control needs the state, or the host has to launch more work. Each change in Faster Dynamics should resolve a problem the viewer has already seen.

**Stock already performed the position update on the GPU in all four closing comparisons.** Return to that point when the measured speedups appear. It explains why the film follows the rest of the step.

## Story and timing

| Time | What the viewer learns | What stays on screen |
|---|---|---|
| 00:00–00:42 | How stock GROMACS divides a step between CPU and GPU | Two stock modes on the same map, followed by the occasional trips back |
| 00:42–01:25 | How Faster Dynamics keeps more of the loop on the GPU | One change at a time on that same map, ending with a 50-step replay |
| 01:25–01:44 | How a changing surfactant mixture exercises neighbor search | The neutral solubilization pilot, aggregate counts and measured rates |
| 01:44–02:04 | How pressure control extends to a membrane | One 2×2 cell, short timings, then a separate long-run check |
| 02:04–02:36 | How throughput varies across GPU models | One common workload, four individual GPUs and two paired estimates |

**Replace V3’s opening and ending.** Keep its paper, type, gold marker, three lanes and understated motion. Spend the original 2:36 on the added applications and GPU comparisons. For the first 85 seconds keep the frame free of molecules, system badges, chemistry, box dimensions and system-specific timers. Drop the triangle, cholesterol and virtual-site sequence entirely. End with results still visible.

**One implementation to present.** V71.4-SC13 is the current experimental patch. The neutral mixture and four-GPU survey predate it. Put V71.3 in the source line of those results only. Never turn the version change into a product comparison, or attach the survey speedups to SC13.

## Cut sheet

1920 × 1080, 30 fps, silent, **4,680 frames**. Frame ranges start at zero and exclude the out frame. The second figure in the frame column budgets frames with meaningful motion, distributed within the cue. Copy in bold is the headline. The line above it stays fixed for each section. Other text in a row gives the new labels. Keep the map labels as specified below. On the application cards clear old labels at each cut. Keep timings, stage directions and cue IDs out of the picture.

### A · Stock GROMACS

Fixed line — **Stock GROMACS 2026.4**

| Cue · start | Frames · active | Screen copy | Direction |
|---|---|---|---|
| A1 · 00:00 | 0–180 · 105 | **How does GROMACS divide the work?**<br>CPU<br>PCIe<br>GPU<br>Schedule | Start with the map already drawn. The host decides what is due. Trace a launch to the GPU. |
| A2 · 00:06 | 180–360 · 120 | **The CPU updates positions after force offload**<br>Positions<br>Pair and bonded forces<br>Forces<br>Update | Send positions right, calculate forces, return forces left. The CPU advances positions and velocities. |
| A3 · 00:12 | 360–540 · 120 | **Stock can also update on the GPU**<br>GPU-resident mode | Move Update right in stock blue. Trace two ordinary steps on the GPU. Keep a faint outline of the CPU option. |
| A4 · 00:18 | 540–750 · 90 | **How often did stock use GPU updates?**<br>16 of 20 selected configurations<br>4 GPU models × 5 workloads | Show four rows of five squares. Fill the 16 GPU selections together. Keep the four CPU selections visible. |
| A5 · 00:25 | 750–930 · 120 | **A search can bring positions back**<br>Neighbor search<br>Positions<br>List | Trace a search step. The host rebuilds the outer list. Send list data right. Leave a small open square on this route. |
| A6 · 00:31 | 930–1110 · 120 | **Pressure control can bring data back**<br>Coupling<br>Velocities<br>Virial | On a different step trace the required state left. Mark this second route. The update stays on the GPU. |
| A7 · 00:37 | 1110–1260 · 105 | **Stock can replay a CUDA graph per step**<br>Launch<br>One eligible step | Bracket one ordinary step. Pulse the host launch for each eligible replay. Leave the two occasional routes visible. |

### B · Faster Dynamics

Fixed line — **Faster Dynamics · V71.4-SC13 · Selected neutral Martini 3 inputs**

| Cue · start | Frames · active | Screen copy | Direction |
|---|---|---|---|
| B1 · 00:42 | 1260–1440 · 120 | **Keep more updates on the GPU** | Recall the CPU route in A2. Merge its update outline into the existing GPU tile. Remove this return path for supported inputs. |
| B2 · 00:48 | 1440–1620 · 135 | **Build the neighbor list on the GPU**<br>Sort and search | Move the outer search right. Sort nearby sites into adjacent slots. Rebuild the list locally and remove its two transfer arrows. |
| B3 · 00:54 | 1620–1800 · 120 | **Trim the list before computing forces**<br>Outer list<br>Inner list<br>1.1 nm cutoff | Open the search tile. Prune the wider list to form the inner list. Retain both. Only pairs inside the force cutoff light up. |
| B4 · 01:00 | 1800–1980 · 135 | **Control temperature and pressure on the GPU** | Move Coupling to the GPU. Reduce the required quantities and rescale there when due. Close the host route. |
| B5 · 01:06 | 1980–2160 · 135 | **Overlap two force calculations**<br>Lennard-Jones<br>Bonded<br>Update waits for both | Split the force tile. The two branches meet at a barrier. Only the joined marker can advance positions. |
| B6 · 01:12 | 2160–2400 · 210 | **One launch can replay 50 steps**<br>Example schedule<br>20 fs per step<br>1 ps simulated | Bracket 50 steps. Send one launch. Run the strip below the map. Search, pruning and coupling still happen on schedule. |
| B7 · 01:20 | 2400–2550 · 90 | **The CPU handles setup and scheduled output**<br>Setup<br>Output | Jump explicitly to a scheduled write. Copy a snapshot back to the CPU. Keep the working state on the GPU. |

### C · Solubilization

Fixed line — **Solubilization pilot · Earlier build V71.3**

| Cue · start | Frames · active | Screen copy | Direction |
|---|---|---|---|
| C1 · 01:25 | 2550–2730 · 90 | **Two surfactants share one box**<br>SURF1345 + SURF1369<br>89,194 beads<br>Schematic | Match the search tile to a full periodic box. Color the two species separately. Show the water. |
| C2 · 01:31 | 2730–2910 · 90 | **The mixture was still changing**<br>250 ns · 5 aggregates<br>350 ns · 3 aggregates<br>Equilibrium unverified | Show the two endpoint counts independently. Underline the limit. Avoid inventing a path between clusters. |
| C3 · 01:37 | 2910–3120 · 90 | **One pilot, unequal timing windows**<br>RTX 4080 SUPER · µs/day<br>Stock 2026.4 · 9.8 ns<br>7.77<br>Pilot · 350 ns<br>53.55 | Align the two rate bars on a common zero. Keep both measured durations legible. The stock control did not stabilize. |

### D · Membrane

Fixed line — **2×2 membranes · V71.4-SC13**

| Cue · start | Frames · active | Screen copy | Direction |
|---|---|---|---|
| D1 · 01:44 | 3120–3300 · 90 | **The membrane plane and height scale separately**<br>Pressure coupling<br>Schematic | Recall the GPU coupling tile. Draw linked in-plane arrows and an independent normal arrow on the complete cell. |
| D2 · 01:50 | 3300–3510 · 90 | **Short runs · RTX 4090**<br>20,540 beads · µs/day<br>Stock 2026.4 · 5 ns<br>11.8–12.0<br>SC13 · 20 ns<br>51.2–52.5 | Use the same plot area for two observed ranges. Keep both run lengths visible. |
| D3 · 01:57 | 3510–3720 · 90 | **Two separate runs reached 1 µs**<br>Water_v4 · SURF1319<br>SURF1319 conserved-energy drift<br>Stock 2025.4 negative<br>SC13 positive<br>2–1,000 ns | Clear all rates and hardware. Tie the opposite drift signs to SURF1319 only. Hold the comparison through the cut. |

### E · Benchmarks

Fixed line — **Earlier V71.3 survey · GROMACS 2026.4 · Single GPU**

| Cue · start | Frames · active | Screen copy | Direction |
|---|---|---|---|
| E1 · 02:04 | 3720–3930 · 105 | **One benchmark across four GPU models**<br>Neutral micelles · SURF1268<br>67,566 beads | Introduce a separate benchmark input with its full cell. Recall A3 with its slate chip and loop icon. |
| E2 · 02:11 | 3930–4170 · 120 | **Different hosts · descriptive only**<br>Median µs/day<br>Stock<br>Patch<br>RTX 3090<br>6.63<br>38.36<br>H100 NVL<br>11.23<br>58.22 | Show two groups of bars on a common zero. Keep the different-host label fixed throughout. |
| E3 · 02:19 | 4170–4380 · 90 | **Same board for both engines**<br>RTX 4090<br>9.42<br>79.05<br>RTX 5090<br>8.31<br>92.77 | Keep the axis and column labels. Replace both rows and the heading as a unit. Each model used its own board. |
| E4 · 02:26 | 4380–4560 · 90 | **Stock already updated on the GPU**<br>Paired speedup · 95% CI<br>1×<br>8.3× [7.9–8.7]<br>11.2× [11.0–11.4] | Keep only the GPU names and survey line. Replace the rate axis with speedup. Reveal each interval with its dot. |
| E5 · 02:32 | 4560–4680 · 0 | **Stock already updated on the GPU**<br>Timing only · Production equivalence unverified | Keep both intervals and the historical build line. Add the qualification directly under the chart. Hold to the last frame. |

## Animation notes

### Make the offload visible

Use V3’s three lanes from frame 0 through 2549. Never pan or rebuild the map. A gold square follows the next data dependency. A **solid arrow** carries data, a **thin hollow arrow** submits work, and a **moving tile** changes where a calculation runs. Hide the square during a tile move. Reserve the terracotta edge for the patch from B1 onward. Motion is schematic throughout.

| Intervention | Before | What the animator changes | What still has to happen |
|---|---|---|---|
| Wider GPU update support | A2 transfers positions and forces each step. A3 already keeps both local for compatible stock runs. | In B1 briefly retrace A2 in outline. Merge that extra case into A3. Leave the force tiles exactly where stock put them. | Integrate velocities and positions. Preserve required constraints. Avoid suggesting every stock step crosses PCIe. |
| Outer search | In A5 mark the exceptional search step. The host needs current positions to rebuild the list. | B2 slides Search right. Wrap coordinates, reorder by spatial cell, build the buffered list and remap bonded indices in GPU memory. | The outer search still runs. The device now owns it. Preserve the original particle order for output. |
| Pair traffic | A buffered list includes pairs outside the force cutoff. | In B3 reuse V3’s rings. Contract the set of candidates, keeping the wide list. Light only the tested inner contacts. | Stock can prune too. The patch couples local search to compact rows. On the eligible packed path a 16-bit relative offset replaces a 32-bit index. Total traffic also includes coordinates and forces. |
| Coupling | A6 shows velocities and the virial going to the host around a pressure step on the illustrated path. | B4 brings the pressure and temperature reductions, scheduled random draws and scaling beside the update. Dim the last recurring data arrow. | Apply coupling at its prescribed step. Keep CPU launch and output paths. |
| Force scheduling | Both force contributions have to arrive. | B5 splits the tile on an eligible step. Run both streams together. Park the early finisher at a dark join bar. Reunite the marker before advancing. | The join is essential. Overlap depends on the path and step. Avoid implying stock always runs forces serially. |
| Launch overhead | A7 shows an eligible stock graph for a step. | B6 extends the bracket across an eligible block. Send one command through the center lane and advance the GPU schedule below it. | Per-step dependencies remain. Host scheduling, periodic status checks, file writes and checkpoints remain. |

These are explanatory layers of the combined implementation. Keep one playback speed for corresponding actions. Never assign seconds saved, cumulative speedups, idle percentages or isolated experimental effects to the tile moves. Leave the old 103.1 and 20.7 µs clocks in the engineering guide. They came from separate captures of a specific small membrane.

### Three passes to animate first

1. **A2 → A3, frames 180–540.** In A2, use 42 frames for positions, 18 for force evaluation, 42 for the return and 18 for the update. In A3, move the update for 36 frames. Two 42-frame local circuits follow. The color stays slate. Clear the transfer labels when the route closes. A4 replaces the mode label with the survey count. The four rows correspond to GPU models and the five columns to workloads. Use one outlined CPU cell and four solid GPU cells per row.
2. **A5 → B5.** Give each route its own moment. Replace Schedule with Launch at A7. Keep the search and coupling arrows faintly visible until their respective changes. Return the A2 outline for B1 only. B2 changes one tile, B3 opens and closes its detail, B4 changes one tile. At B5 spend 24 frames opening the fork, 60 on both streams, 24 on the remaining branch and 27 on the joined update. Keep the marker on the completed branch at the join until both are ready.
3. **B6 → B7.** At frame 2160 start a 10-frame launch. From 2170 up to 2370 advance a 50-cell strip, four frames per cell. Keep a single moving cursor. Use one amber search mark at offset 0 and sage inner-list marks at 0, 10, 20, 30 and 40. Light pressure control every fifth step. Let the completed bracket read for 30 frames. In B7 cut forward to an output event. Copy the appropriate pre-update snapshot to the host while retaining the live state on the device. Avoid depicting a write every 50 steps.

The B6 example uses one interior block of 50 successive 20 fs steps, or 1 ps. Offsets start at zero inside the block. This is a possible schedule with the graph enabled. First or final steps, a requested frame or a checkpoint can change submission. Search and output frequencies vary by input.

### Full systems and the change of scale

**C · Solubilization.** Pull the search tile into a periodic box. Show all the solvent and both surfactants, with solid front edges and dashed rear edges. Highlight a crowded region in place while the search outline passes over it. Keep the whole box visible. Use the neutral SURF1345 / SURF1369 mixture, 144 molecules of each. At C2 place two independent sets of five and three aggregate marks beneath the box. They report counts only. The reported counts cannot identify which clusters merged. Do not claim equilibrium, a rate of merging or a measured solubility.

**D · Membrane.** Match the frame of the box and bring back the coupling icon. The two in-plane arrows share one scale factor. The height uses a separate factor. Keep a single wide view of the 2×2 membrane in solvent. Stop the geometry lesson there. D2 is a short speed comparison. D3 is a separate experiment. Remove the RTX 4090 caption before D3. Put the two system names on one line, then align the two drift signs under SURF1319 alone. No clocks or wall-time projections.

**Asset rules.** The public pilot summary and larger-membrane tables contain no matching full-system frames. Default to the labeled full-box schematics in C1 and D1. If matching frames are supplied, verify system, run, time and box, then replace “Schematic” with the actual sample time. Keep the label for any remaining diagram. Never substitute the smaller membrane, tile it as simulated data or borrow the single-surfactant picture for the mixture. In E1 use the deposited [SURF1268 cell at 100 ns](../../results/public_samples_abc/system_B_sp2_surf1268_rf/) with [the established camera and solvent treatment](SYSTEMS.md). This is an illustrative trajectory of the benchmark system. Do not imply the picture was recorded during a speed trial.

## Frame design

Keep V3’s visual language. Use [the existing figure palette](tools/editorial.py), Liberation Sans, paper ground, dark text, slim rules, white tiles and flat chip icons. Use slate for stock, terracotta for the patch and gold for the dependency marker. Preserve open versus filled symbols and text labels for grayscale. No persistent menu, telemetry panel, power gauge or scrolling values.

| Area | Coordinates on the 1920 × 1080 master |
|---|---|
| Titles | Keep all essential text inside x = 96–1824 and y = 60–944. Fixed line 36 px at baseline 96. Headline 60 px at 170. Fine rule at 202. Left-align both. |
| Stage | CPU x = 96–704, PCIe x = 728–1000, GPU x = 1024–1824. All three span y = 232–732. Keep lane names at 40 px and tile labels at 36 px. Row centers at y = 350, 454, 558, 662 for search, launch or forces, update and coupling. |
| Tracks | Use the V3 slots at x = 636 and 1156, GPU return channel at x = 1064. Leave x = 1196–1776 for the GPU tile text. For B5 use x = 1104–1452 and 1468–1816. Reserve 60 px per tile for the marker and 18 px at the far edge, leaving 270 px for each name. Use a 32 px gold square with a 3 px dark outline. |
| Strip | Reserve y = 772–928 for one item at a time. Clear the 16/20 grid after A4. Use the strip for temporary path labels, B5’s join caption and B6’s ruler. Put the 50 cells at x = 460–1460, 20 px each. Clear it on B7. |
| Application views | Full cell in x = 104–860 and y = 245–916. Labels begin at x = 932. Keep the diagram label visible for the entire illustration. Allow the data comparison to occupy the full width on the next cut. |
| Charts | Direct labels at 40 px minimum, numeric readouts 52 px, rate ranges 60 px. Align numbers on the right. Keep units and stock release visible. Use a hard cut when a comparator or unit changes. |

For the stock map, keep lane names and named task tiles. Replace transient path labels on each cue. A3’s mode caption clears for A4. In B3 open the rings over the left two lanes for that cue only. Return to the same geometry. By B7 the CPU has Setup, Launch and Output. Keep Launch on the CPU even while the graph runs.

### Chart choreography

**C3 and D2.** Use two horizontal rows from x = 720 to 1440 on a 0–60 µs/day scale. Each µs/day spans 12 px. Rates are simulated time per day of wall time. For C3 plot the two individual rates. For D2 fill to each observed minimum and outline the extension to its maximum. Do not exaggerate the narrow stock range. Mouseover and pausing must be unnecessary.

**E1–E3.** Keep “Neutral micelles · SURF1268” from E1 until the end. Drop the bead count after E1. Give the two host classes their own shots. GPU names sit at x = 96. Put paired horizontal bars at y = 402 and 478 for the first model, 662 and 738 for the second. Use a shared zero at x = 492 and ten pixels per simulated µs/day through x = 1492. Align the two rate labels in columns ending at x = 1640 and 1824, under Stock and Patch, with matching swatches.

| Screen | GPU | Stock µs/day | Patch µs/day | Stock end x | Patch end x |
|---|---|---:|---:|---:|---:|
| E2 · Different hosts | RTX 3090 | 6.63 | 38.36 | 558.3 | 875.6 |
| E2 · Different hosts | H100 NVL | 11.23 | 58.22 | 604.3 | 1074.2 |
| E3 · Same board | RTX 4090 | 9.42 | 79.05 | 586.2 | 1282.5 |
| E3 · Same board | RTX 5090 | 8.31 | 92.77 | 575.1 | 1419.7 |

Plot unrounded rates. Land each pair of bars at its final length together, then move a small underline from the stock value to the patch value. Use separate beats for the two rows. Never tween a GPU name, bar endpoint or numerical value into another result. The H100 execution record identifies **NVL**. Avoid SXM, which came from the plan.

**E4–E5.** Keep the RTX 4090 and RTX 5090 rows. Remove the rate bars, unit and numbers together. Change to a paired estimate with a thin interval and a filled dot. Put the 1× reference at x = 492. Use `x = 492 + 80 × (gain − 1)`, with the interval text right-aligned at 1824. Markers land at x = 1072.4 and 1305.0. Use real interval widths. At frame 4560 add the limit in ink at 42 px and keep the result still through frame 4679. Avoid an end slate that displaces the numbers.

## Evidence for the edit

<details>
<summary>Stock controls and implementation checks</summary>

- **A1–A3, A5–A7.** The [GROMACS 2026.4 performance guide](https://manual.gromacs.org/2026.4/user-guide/mdrun-performance.html) describes force offload and GPU-resident execution. The [graph option](https://manual.gromacs.org/2026.4/user-guide/environment-variables.html) and [stock code review](../../notes/astra_gpu_pipeline.md) establish the eligible step and exceptions. The two paths are alternatives. Show a search or pressure event only when due. Stock can overlap work and prune lists too.
- **A4.** Count [the execution summary](../../results/public_4arch_stock_20261219/stock_vs_patched_4arch_comparison.json) under `speed`. There are 20 distinct host/workload rows. All 20 select GPU nonbonded work. Sixteen `stock_winner` strings contain `_ugpu_` and four contain `_ucpu_`. This is a count of selected settings, including supplemental and cross-host records. It is neither a fraction of elapsed time nor a count of complete paired trials.
- **B1–B5.** Follow [the SC13 patch](../../patches/gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch) through `scheduleFor`, `list.rebuild`, `remapBondedToSlots`, `list.prune`, `forkEvent`, `joinEvent.wait` and the update and coupling kernels. The [supported inputs](ENGINE.md#which-build-applies) are selected neutral Martini 3 runs on one NVIDIA GPU, with zero charge at each site, specific force forms, schedules and box constraints. Keep charged Ewald work outside this sequence.
- **B6–B7.** For a concrete example set the start to step 50 of a long run starting at zero, with graph execution enabled, no snapshot or reset, and the 50-step P10 schedule. Trace steps 50–99 through `makeSc13Schedule`, `computeStepFlags`, `buildEpochPlan`, `canGraphWholeEpoch`, `frameOffset`, `cudaGraphLaunch` and `advance`. The [two production rows](../../results/public_val_s6_20261219/segments/segments.tsv) have `native_nstlist=50`, `native_prune=10` and `dt_fs=20`. This demonstrates a supported replay, without claiming every block was graphed.

</details>

<details>
<summary>Application measurements, rates and uncertainty</summary>

**Solubilization.** The [neutral pilot](../../results/astra_s2/public/binary2_pilot_20261219/summary.json) used one 350 ns trajectory. Periodic tail contacts below 0.60 nm joined aggregates of at least five molecules. Component sizes were 84, 82, 41, 32 and 31 at 250 ns, then 115, 79 and 77 at 350 ns. The size-weighted mean rose from 63.95 to 84.35 between the two 13-frame halves. The [timing record](../../results/public_binary2_stock_20261219/rates.tsv) reports 7,774.478 and 53,549.426 ns/day. Stock ran for 20 ns, with 490,000 measured steps at 20 fs in its first segment. The pilot rate covers 350 ns. Both used the same RTX 4080 SUPER. The [stock control](SOLUBILIZATION.md#early-energy-comparisons) reached 14 of 16 stabilization checks. Use the absolute rates without a speedup claim.

**Membrane.** D2 uses the [M2 runs](../../results/public_val_s6_20261219/legs_all_55.tsv) for A2 on RTX 4090. Split `ns_day_log` into segments, divide by 1,000, pool S and L for stock and take P4 for SC13. Observed extrema are 11.7976–12.0233 and 51.1816–52.5407 µs/day. Three run IDs per arm. D3 switches to **M1R, P10**, one 1 µs trajectory for each membrane and an archived 2025.4 control. Keep these comparisons separate.

[Full-window fits](../../results/public_val_s6_20261219/m1r_vs_ref.tsv) use conserved energy over 2–1,000 ns on a 1 ns grid. Slopes below are in kJ mol⁻¹ bead⁻¹ ns⁻¹. Differences use unrounded values.

| Membrane | Stock 2025.4 | SC13 | Patch minus stock |
|---|---:|---:|---:|
| Water_v4 | +0.5988 | +0.6224 | +0.0236 |
| SURF1319 | −0.4446 | +0.5206 | +0.9653 |

The [sensitivity analysis](DRIFT.md#22-bilayers) for SURF1319 compares medians of all 20 patched 50 ns slopes with 13 positive-slope reference intervals. That gives +0.0184. Both the estimator and selection changed. Penetration and chain order remain open. Retain these details in the transcript.

**GPU survey.** E uses only B, the 67,566-bead neutral SURF1268 input. Its stock winners all include GPU update. Use [four-model rates](../../results/public_4arch_stock_20261219/stock_vs_patched_4arch_comparison.json), `speed`, `system=B`. Divide the engine medians by 1,000. [Execution notes](../../results/public_4arch_stock_20261219/README.md) identify the different hosts and the H100 model. Preserve the [audit note on conflicting metadata](AUDIT.md#different-hosts) in the transcript. These were individual GPU runs. They cannot show scaling across devices working together.

For E4 take [the paired estimates](../../release/figures/measured.csv) for R1 and K1, B only. From the [trial ledger](../../release/ledger.csv), match each P10 timing to S within the same block, board and TPR. Compute the mean of the six log throughput ratios and its Student t interval with five degrees of freedom. Exponentiate the three results. The quotient of the E3 medians is a different statistic.

| Paired board | Geometric mean | 95% interval | On screen |
|---|---:|---:|---|
| RTX 4090 | 8.25496× | 7.87052–8.65818 | 8.3× [7.9–8.7] |
| RTX 5090 | 11.16281× | 10.97141–11.35755 | 11.2× [11.0–11.4] |

Keep the complete [survey](AUDIT.md#single-gpu-throughput) available below the player. The short stock physical screens for B stabilized on zero of four hosts. The timing intervals have no bearing on physical equivalence.

</details>

<details>
<summary>Suggested caption and links beneath the player</summary>

> Stock GROMACS can already update positions on the GPU. What still takes a simulation back to the CPU? Follow a step as Faster Dynamics moves neighbor search and coupling onto the GPU, overlaps force calculations and submits a block of steps with one launch.
>
> The examples cover a neutral surfactant mixture and two larger membranes. The current experimental patch is V71.4-SC13. The mixture pilot and final single-GPU survey used an earlier build, V71.3. Stock used GPU updates for the neutral micelle benchmark on all four models. Only the RTX 4090 and RTX 5090 comparisons used the same board for both engines. Those comparisons measure speed. General production equivalence remains unverified.

[How it works](ENGINE.md) · [Surfactant pilot](SOLUBILIZATION.md) · [Membrane checks](DRIFT.md) · [Rates and pairing](AUDIT.md#single-gpu-throughput) · [Scope](ENGINE.md#which-build-applies)

</details>

## Release checks for the editor

- [ ] Watch muted at 960 × 540 and 640 × 360. Keep all units, intervals and build labels readable. Test grayscale, the stock-to-patch transition, and the last frame with controls visible.
- [ ] Check 25 cues, 4,680 frames and five sections. The first system appears at frame 2550. No molecule, membrane motif or system badge appears beforehand. Start E at 3720. Hold the final result from 4560 to the end.
- [ ] Keep each headline stable while its mechanism moves. Budget 0.5 s plus 0.35 s per new item, counting whitespace-separated words and numbers, including source lines on entry. The script peaks at 18 new items. Cap settled frames at 40 including persistent labels. If copy overruns, shorten it before reducing type.
- [ ] Aim for V3’s 50–60% moving frames. The motion budget totals 2,670 frames, about 57%. Measure the exported cut using V3’s grayscale difference threshold of 12/255. No still longer than five seconds. Use meaningful motion only. Do not introduce jitter to hit a quota.
- [ ] Show the silent cut once to five fresh viewers. Ask which work stock already offloads, which two host trips the patch can avoid, what the CPU still does, and which GPUs had paired controls. Four of five should answer each correctly. If viewers credit SC13 with the archived speedups, strengthen the survey line and repeat the check.
- [ ] Deliver the versioned MP4, a settled-frame contact sheet, a transition sheet for A2–A3 and B1–B7, a cue-timed descriptive transcript, and the motion and readability checks. Preserve earlier cuts.
