# Faster Dynamics for GROMACS · Architecture video V2

**Director’s brief · 19 December 2026** · [Engineering guide](ENGINE.md) · [Release presentation](PUBLIC-RELEASE-STYLE-2.md) · [Evidence snapshot](https://github.com/aaltamimi2/faster-dynamics/tree/d69ee95748d2a774422bcaf20cb3a4f7919fcb7b)

**Follow one gold square.** When stock GROMACS runs the small bilayer, forces return to the CPU for the update. In Faster Dynamics the square starts from exactly the same place, turns down into the update on the GPU and stays there for the next step. The viewer should be able to trace that difference with a finger, even with the words covered.

Keep V1’s quiet scientific illustration style, silent playback and **2:36 runtime**. Use the small neutral bilayer to explain the handoff. Introduce the larger bilayer explicitly for the speed test. Give the uncertainty in the final result a shot of its own. V71.4-SC13 is the only patch presented to viewers.

## Where V1 loses the reader

I reviewed the supplied `gmx5x_architecture.mp4` against all 20 samples in `contact_sheet.webp`. These are the first changes I would make in the edit.

| V1 playback | What competes for attention | V2 decision |
|---|---|---|
| 00:00–00:05 | Roughly 99 words, values and labels cover two systems, a step conversion and a timing chart. A viewer can still be reading the title when the page disappears. | Open on a question. Introduce the box next. Save the arithmetic until the viewer has seen one round trip. |
| 00:28–00:36 | The gold square moves left as the CPU rows change, the GPU dims and timers shift below. | Finish the crossing. Then show why this update runs on the CPU. Return to the same map for the wait. |
| 01:06–01:15 | The clearest idea in the film is the work moving right. Four migrating tiles, a utilization gauge and shrinking bars divide the eye. | Give the moving update tile the whole scene. |
| 01:35 and 02:09–02:14 | At 01:35 the two bars briefly look equal while the labels indicate 156.99 and 29.84 µs. Later the triangle and release chronology advance together. | Present measured marks at final size. Let the triangle explain geometry on its own. |
| 02:15–02:36 | Four different comparisons race. The last ten seconds contain about 154 words, values and labels. The drift warning competes with six bullets and two rate cards. | Hold one comparison. Separate completion, drift and release status into three shots. |

Counts include repeated navigation, values and units. Count whitespace-separated items containing a letter or number, ignoring bare symbols. Even after removing the panel letter and chapter strip, the opening and closing frames still carry about 85 and 140 items. V2 brings those frames down to **9 and 11**.

## Cut sheet

**Master** · 1920 × 1080 · 30 fps · 4,680 frames · silent · 19 shots. Read times as minutes and seconds. The out time starts the next shot. Count frames from zero. Each line break in the copy column separates text elements. This is **all visible text**, including lane labels. Keep shot IDs, production notes and counts off screen.

**Reading budget.** Finish the one action in the entry time. Then lock the complete composition for the hold. Allow one second to orient plus half a second per item. Reserve two additional seconds on the timing chart and one on the drift comparison. The script contains 185 items across 19 shots, counting repeated labels. Seventeen shots have 11 or fewer items. Keep the data and text still long enough to read. Test the pacing at normal speed.

### The return trip

| Shot | In–out | Exact screen copy | Entry → still hold | Items | Direction |
|---|---|---|---|---:|---|
| 01 | 00:00–00:07 | Faster Dynamics for GROMACS<br>Why is the GPU waiting? | 1 → 6 s | 9 | Start on the chip outline from V1. The gold square stops at a gap in the return path. Hold the question. |
| 02 | 00:07–00:15 | A neutral Martini 3 bilayer<br>5,259 beads<br>96 cholesterol molecules | 0.5 → 7.5 s | 10 | Reveal the full periodic box. Keep the gold cholesterol sites and the water. |
| 03 | 00:15–00:23 | Stock GROMACS 2026.4<br>CPU<br>PCIe<br>GPU<br>Positions | 1.5 → 6.5 s | 7 | Establish the lanes. One gold square travels right. Park it in the GPU. |
| 04 | 00:23–00:29 | The GPU calculates forces<br>CPU<br>PCIe<br>GPU | 1 → 5 s | 7 | Light a single force tile on the right. Keep the square fixed. Reveal the two force arrows together. |
| 05 | 00:29–00:36 | Forces return to the CPU<br>CPU<br>PCIe<br>GPU | 1.5 → 5.5 s | 8 | The gold square crosses to the left. Leave the return arrow visible. |
| 06 | 00:36–00:44 | The CPU enforces cholesterol constraints<br>Fixed distances<br>Virtual site | 1 → 7 s | 9 | Give the V1 triangle the whole panel. Outline the three edges. Point to the constructed site with a dotted line. |
| 07 | 00:44–00:52 | The GPU waits for new positions<br>CPU<br>PCIe<br>GPU<br>Update | 1.5 → 6.5 s | 10 | Restore the map. Stop the marker at the update. A gap in the path shows where the next positions are needed. |
| 08 | 00:52–00:59 | 1 µs of simulation<br>50 million steps × 20 fs | 0 → 7 s | 9 | Give the arithmetic the full width. Retain a small return arrow. No counter. |

### Keep the next step on the GPU

| Shot | In–out | Exact screen copy | Entry → still hold | Items | Direction |
|---|---|---|---|---:|---|
| 09 | 00:59–01:08 | Faster Dynamics moves the update<br>CPU<br>PCIe<br>GPU<br>Update | 2 → 7 s | 9 | Return to 07. Slide just the update tile onto the GPU. Keep the force tile fixed. |
| 10 | 01:08–01:16 | New positions stay on the GPU<br>CPU<br>PCIe<br>GPU | 1.5 → 6.5 s | 9 | Repeat the start of 05. This time the square turns into the update and loops back to forces inside the GPU. |
| 11 | 01:16–01:24 | The GPU trims the neighbor list<br>Candidates<br>Nearby pairs | 1.5 → 6.5 s | 9 | Use the concentric rings alone. Fade distant candidates while keeping the outer boundary visible. |
| 12 | 01:24–01:32 | Both force calculations must finish<br>Lennard-Jones<br>Bonded<br>Update | 2 → 6 s | 8 | Run two short tracks to one join. The update waits for both. |
| 13 | 01:32–01:40 | One launch starts several steps<br>CPU<br>PCIe<br>GPU<br>CUDA graph | 1.5 → 6.5 s | 10 | One launch arrow reaches a bracket around several unnumbered step outlines on the GPU. |
| 14 | 01:40–01:47 | The CPU handles setup and output<br>CPU<br>PCIe<br>GPU | 1 → 6 s | 9 | Keep the loop visible on the right. Illuminate the host file icon once. |

### One comparison and its limits

| Shot | In–out | Exact screen copy | Entry → still hold | Items | Direction |
|---|---|---|---|---:|---|
| 15 | 01:47–01:55 | Testing a larger bilayer<br>2×2 · 20,540 beads<br>Faster Dynamics V71.4-SC13 | 1 → 7 s | 10 | Introduce the larger box with a plan view. Draw four equal tiles as a scale diagram. |
| 16 | 01:55–02:09 | 2×2 bilayer · RTX 4090<br>Short runs · simulated µs/day<br>Stock GROMACS 2026.4 · 5 ns<br>11.8–12.0<br>V71.4-SC13 · 20 ns<br>51.2–52.5 | 0 → 14 s | 18 | Show both rows together at final length. No race. |
| 17 | 02:09–02:18 | Separate 2×2 runs reached 1 µs<br>V71.4-SC13<br>Water_v4<br>SURF1319 | 1 → 8 s | 9 | Remove the chart. Show a pair of equally sized cell outlines. No rates or relative finish times. |
| 18 | 02:18–02:28 | SURF1319 drift had opposite signs<br>Conserved energy · 2–1,000 ns<br>GROMACS 2025.4 · Negative<br>V71.4-SC13 · Positive | 0.5 → 9.5 s | 14 | Keep SURF1319 in focus. Reveal both signs together beside their words. Use matching type sizes and no trend lines. |
| 19 | 02:28–02:36 | Faster Dynamics<br>Experimental · Neutral Martini 3<br>Production equivalence remains unverified<br>github.com/aaltamimi2/faster-dynamics | 0 → 8 s | 11 | Give the production warning the same type size as the title. Hold to the last frame. |

## Keep the look

Reuse V1’s paper, fine rules, flat diagrams, chip icons, square-ended bars and left-aligned titles. Keep its typeface and weights. For a rebuild, use Liberation Sans and the [figure kit](tools/editorial.py) palette.

| Element | Direction at 1920 × 1080 |
|---|---|
| Ground and type | Paper `#FAF9F5`, ink `#1F1E1D`, rule `#D1CFC5`. Stock slate `#557795`, patch terracotta `#E08057`. Use fills for comparison, dark text on paper for values. |
| Focus | Keep V1’s gold `#F0D174` square with a dark outline. Use sage `#D5E3C2` for retained neighbors. One moving target. Direction, shape and direct labels should carry the meaning in grayscale. |
| Grid | Keep text within x = 112–1,808 and y = 84–944. Title at x = 112, 72 px, one line. Rule at y = 204. Primary numbers 80 px, labels 56 px, minimum 52 px including the URL. Leave the lower edge clear of player controls. |
| Map | CPU x = 112–752, PCIe x = 784–1,136, GPU x = 1,168–1,808. All three occupy y = 260–912. Keep icons and labels pinned. Use dark 4 px paths and 32 px markers. |
| Rhythm | Remove the persistent chapter menu, subtitles that restate the heading, bottom timer strips, version footer and decorative ticks. Carry cuts with a shared object in a fixed place. Silence should work without narration. |

### The transition to get right

Build shots **05, 07, 09 and 10** together before polishing anything else. Reuse the same coordinates, scale and timings. The square traces a data dependency. The larger rectangular tile represents where work runs.

1. **05 · Return.** Start at the right-hand force tile (1,488, 504). After 9 frames of stillness, move the square to (432, 504) over 36 frames. Leave a left-pointing arrow on the hold.
2. **07 · Wait.** Continue down to the CPU update at (432, 752). Show the open path back to the force tile. The unlit GPU tile means the next force evaluation needs positions. Avoid implying a measured utilization level.
3. **09 · Move the work.** Restore the last map without the packet. At frame 1,770, hold for 12 frames, move the update rectangle horizontally to (1,488, 752) over 36, then settle its terracotta edge over 12. Leave the CPU outline intact. Hold frames 1,830–2,039 still. This is a change of execution location, never a runtime copy of code over PCIe.
4. **10 · Replay.** Repeat the 9 + 36 frame rhythm from 05. The square now goes down through the GPU update and back along an inside loop. Leave the closed arrow on screen. Keep the PCIe lane empty for this ordinary step. Shots 13–14 bring the host back for launches and I/O.

The map shows dependencies. Path lengths and movement durations have no timing scale. On 12, the shorter force path stops at the join until the longer one arrives. On 13, show an eligible group of steps. Output and checkpoint boundaries can interrupt replay. [Check the loop](ENGINE.md#what-runs-where) and the [SC13 implementation](../../patches/gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch) at `joinEvent.wait`, `launchConstrainedUpdateA` and `cudaGraphLaunch`.

### The only performance chart

Give **shot 16** the full frame. Place the GPU and unit lines above the two rows. Stack the engine name and run length at the left of each row, dropping the separator dot at a line break. Right-align the range against x = 1,808. Use 56 px for both engine labels and 80 px for both ranges. Place the plot between x = 800 and 1,400, with the printed ranges to its right.

Use a common scale from zero to 60 µs/day. For each range draw a solid bar from zero to the minimum and an outlined extension to the maximum. Keep a visible end cap. Map a rate `v` to `800 + 10 × v`. Use unrounded inputs for geometry and one decimal for labels. The narrow stock interval may span only a few pixels. Keep the printed range legible. Never widen it for visibility. Both bars appear complete on the first frame. The ranges describe observed segment rates. Omit ratio badges and confidence intervals. Keep P4 and P10 in the description as refresh settings so viewers see a single patch name.

## Handoff to the editor

<details>
<summary>Where each of the 20 V1 samples goes</summary>

The first column refers to the supplied contact sheet. The times in its headers are sample points. Use the cut sheet above for the V2 edit.

| V1 samples | Keep in motion | Move to the accompanying notes |
|---|---|---|
| 01–02 · Benchmarks and clocks | 01–03 and 08, one cell and the 20 fs conversion | [Overlapping CPU and GPU timers](ENGINE.md#where-each-step-goes) |
| 03–05 · Search, forces and return | 03–07 and 11, one dependency per shot | [Individual kernel durations](data/neutral-kernels.csv) |
| 06 · Pressure coupling | Reserve for a separate micelle example | [Why B already used GPU update and still needed the host](ENGINE.md#a-step-in-stock-gromacs) |
| 07–08 · Repetition and projections | 07–08, one wait multiplied by 50 million steps | Keep projected minutes out of measured results. |
| 09–10 · Work moves and graph replay | 09–10 and 13–14, the core of the film | [Graph schedules and exceptions](ENGINE.md#how-the-patch-changes-that-sequence) |
| 11–13 · Lists, streams and power | 11–12, one prune and one force join | Retire the two calendars and the live power meter. Keep historic readings tied to their original builds. |
| 14–17 · Algorithm gallery | 11–12, reuse the list rings and the force tracks separately | [Reaction-field test, sorting, wrapping, offsets and missed contacts](ENGINE.md#building-the-neutral-neighbor-list) |
| 18 · Triangles and release history | 06, triangle only | [Bilayer experiments](ENGINE.md#optimizing-the-bilayer) and [build history](ENGINE.md#which-build-applies) |
| 19 · Race | 15–16, one current comparison | [Historical comparisons and controls](AUDIT.md) |
| 20 · Results and scope | 17–19, completion, disagreement, limits | [Long-run evidence and open checks](../../results/public_val_s6_20261219/README.md) |

</details>

<details>
<summary>Source checks and suggested description for publication</summary>

- **02.** Use the complete [System A cell](SYSTEMS.md) from the [deposited example](../../results/public_samples_abc/system_A_sc_membrane_cg/) with box edges and solvent. The original V71.3 snapshot illustrates the small system. For 15 and 17, use empty schematic outlines unless the actual larger frames are available. Never tile the earlier picture to stand in for a measured 2×2 frame.
- **16.** In the [55-run table](../../results/public_val_s6_20261219/legs_all_55.tsv), filter `module=M2` and `system=A2`. Pool stock 2026.4 S and L for the displayed stock range. Use SC13 P4 for the patch. Split `ns_day_log` by semicolon, divide by 1,000 and take extrema. Stock spans 11.7976–12.0233 and SC13 spans 51.1816–52.5407 µs/day. Three run IDs per arm. Segments within runs share a trajectory. Label these short timings as descriptive.
- **17–18.** M1R used SC13 P10, one 1 µs trajectory per system. Compare conserved-energy slopes to archived stock **2025.4** using [the full-window rows](../../results/public_val_s6_20261219/m1r_vs_ref.tsv) for `drift_2ns_1us_1ns_grid` and `Conserved En. b m1r_log vs ref_log`. Keep this comparator separate from the 2026.4 speed test. Do not transfer the earlier V70 or V71.3 speedups to SC13.

**Suggested video description**

> A small Martini 3 membrane illustrates why the next force calculation can wait for the CPU. Faster Dynamics keeps the update on one GPU. The opening cell is an earlier V71.3 snapshot. Neutral micelles already used GPU updates in the stock profile. The engine guide explains their different bottlenecks. The RTX 4090 chart shows logged ranges from separate short runs on a larger bilayer. The stock GROMACS 2026.4 runs lasted 5 ns each across two list settings. The V71.4-SC13 runs lasted 20 ns each with the inner list refreshed every four steps (P4).
>
> Two separate 1 µs simulations used a ten-step refresh (P10). From 2 to 1,000 ns, the fitted conserved-energy slopes differed from stock GROMACS 2025.4 by +0.0236 for Water_v4 and +0.9653 for SURF1319, in kJ mol⁻¹ bead⁻¹ ns⁻¹, patch minus stock. For SURF1319, stock gave −0.4446 and the patch gave +0.5206. Comparing medians of 50 ns slopes instead, using all 20 patch intervals and 13 positive-slope stock intervals, gives +0.0184. Penetration and chain order still need checking. The patch remains experimental.

Attach [the engine walkthrough](ENGINE.md), [timings](../../results/public_val_s6_20261219/legs_all_55.tsv) and [drift comparison](../../results/public_val_s6_20261219/m1r_vs_ref.tsv) alongside the player. Put this context in the description and accessible transcript. Keep it off the animation.

</details>

## Review at normal speed

- [ ] Check the final encoded movie at 960 × 540 and 640 × 360 with controls visible. The smallest 52 px text should display at about 26 and 17 px respectively. Check the µ, range dashes, version numbers and full URL. Watch once in grayscale.
- [ ] Verify 4,680 frames at 30 fps. Count the visible text again after export. Every shot gets its full still hold. No residual motion, counter, fade or extra copy intrudes. Check the entry and exit frames of 16 for honest bar lengths.
- [ ] Show the silent cut once, without pausing, to five fresh viewers including two outside the engine team. Ask where the forces went before, where the update runs now, which side was faster and what remains uncertain. Ask which shot they wanted to pause.
- [ ] Aim for four of five to explain the handoff and identify the faster row. All five should recognize that completion leaves accuracy questions open. If two people flag the same shot, remove the least important label or move a detail into the description. Keep the type size and rerun the test.
- [ ] Check for the opposite problem too. If viewers finish early and lose interest, let the main action take more of that shot, preserving its reading budget. Keep the diagram free of secondary motion.

**Editor deliverables** · A versioned MP4, a contact sheet with one settled frame per shot, a timestamped text alternative describing the actions, and the playback-test notes. Preserve V1 for comparison. This brief changes only the production plan.
