# Faster Dynamics for GROMACS · Architecture video V3

**Director’s brief · 19 December 2026** · [V2 brief](ARCHITECTURE-VIDEO-V2.md) · [Engineering guide](ENGINE.md) · [Release presentation](PUBLIC-RELEASE-STYLE-2.md) · [Evidence snapshot](https://github.com/aaltamimi2/faster-dynamics/tree/258df0dc2ea00c847b2ad692e7cf9acee145f8bb)

**Keep the map on screen and keep the square moving.** V1 showed everything at once. V2 answered with a new card every eight seconds, and the names and measurements left with the clutter. V3 brings them back one at a time on a single map that never resets. While stock GROMACS runs, the gold square stops wherever stock waits. Once the update moves to the GPU, it stops once, for output. A viewer should feel that difference before reading a number.

Keep V1’s quiet scientific illustration style and silent playback. Cut the runtime from 2:36 to **2:04**. V71.4-SC13 stays the only patch on screen. Every value shown is already published in this repository.

## Where V2 loses the viewer

I reviewed `gmx5x_architecture.mp4` and `gmx5x_architecture_v2.mp4` frame by frame, with both contact sheets and `transcript_v2.md`. V2 followed its brief exactly. The brief overcorrected.

| Measure | V1 | V2 | V3 target |
|---|---:|---:|---:|
| Frames that differ from the one before | 87% | 12% | 50–60% |
| Longest full stop before the end card | 1.5 s | 14.0 s | 5 s |
| Average full stop | 0.1 s | 5.3 s | Under 2 s |
| Text items on a settled frame | 99–154 | 7–18 | 9–48 |
| First measured value | 00:00 | 01:55 | 00:29 |
| Measured values shown | On every frame | 2 ranges | 20 |
| Compositions to learn | 20 panels | 19 cards | 5 |
| Runtime | 2:36 | 2:36 | 2:04 |

- **A slide show.** Each V2 shot plays about one second of motion and then freezes for five to seven. Motion fills 19 of 156 seconds.
- **An empty stage.** The three-lane map is on screen for 61 seconds across eight shots. It never holds more than two tiles. Only “Update”, “Positions” and “CUDA graph” are named. The square that carries the story covers 0.05% of the frame.
- **No evidence until the end.** Shots 03–14 say what happens. They never say how long it takes or how often. Shots 08, 15 and 17 hold text beside an arrow or empty outlines.
- **A reading budget set too low.** One second plus half a second per item is about 120 words per minute. BBC subtitle guidance targets 160–180. The budget also recounts “CPU”, “PCIe” and “GPU” at every cut, 24 of the film’s 185 items. A fluent reader finishes most cards with about half the hold still to run.

**Keep what V2 got right.** One gold square carries the story. One patch name appears. The chart shows descriptive ranges without a ratio. Completion, drift and release status stay separate. The limits get the last word. The lower edge stays clear of player controls.

<details>
<summary>How these were measured</summary>

A frame counts as changed when any pixel’s gray level differs from the previous frame by more than 12 of 255. A full stop is a run of unchanged frames. Each film has 4,680 frames. V1 has 4,070 changed frames and its longest stop lasts 44. V2 has 562 changed frames in 24 bursts. Its stops average 158 frames and the longest lasts 419, in shot 16.

Item counts follow the V2 convention: whitespace-separated items containing a letter or number, with repeated labels included. The V1 counts are the opening and closing frames reported in the V2 brief. The V2 square measures 32 × 32 px. At most 3,470 pixels change per frame while it crosses the map.

</details>

## Five decisions

1. **One map, built once.** The lanes appear at 00:10 and stay until 01:23. A tile arrives when the square first reaches it and then persists. Nothing on the map is redrawn when the headline changes. A label the viewer has already read costs nothing.
2. **Names and numbers return, one beat at a time.** Every tile is named. Stock gets its measured step. The patch gets its logged list schedule. A small line above the headline names the build behind each measurement and the board behind each timing. No V70, V71.3 or C03 value appears.
3. **The square sets the rhythm.** In the stock scene it parks in a slot and the idle tile goes dark. From 00:50 to 01:23 it laps the GPU loop, even while the text changes. It rests once, for 12 frames, when the host writes output. Lap times are schematic. Only the bars and the table carry measurements.
4. **Details open from their tile.** The cholesterol triangle and the neighbor rings unfold from the tile they explain onto one detail stage at the left, then fold back. The rest of the map stays visible.
5. **A measured mark never passes through a false value.** Bars appear whole or grow in true proportion. Each number lands once. Use no counters.

**Reading budget.** Count only the items that are new in a beat. Allow half a second plus 0.35 s per new item, about 170 words per minute. Reading may overlap the square’s travel. It may not overlap another text change. B1 borrows from B2, where the first crossing is slow and nothing else changes. No beat adds more than 28 items. No frame holds more than 48.

## Cut sheet

**Master** · 1920 × 1080 · 30 fps · 3,720 frames · 2:04 · silent · 6 scenes · 19 beats. Count frames from zero. The out frame starts the next beat. Each line break in the copy column separates text elements. The **kicker** is the 32 px line above the headline. It changes only with the scene. The copy column lists every new text element. Lane names, tile labels and bar labels persist until their scene ends or the direction removes them. Keep beat IDs, frame numbers and counts off screen.

### A · The system

Frames 0–300 · Kicker: Faster Dynamics for GROMACS

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| A1 | 0–105 | 00:00.0 | Why is the GPU waiting? | | 9 | Frame 0 is a finished poster: the full periodic cell at the left with its water and gold cholesterol sites, the kicker and the question. The player shows this frame before playback starts. Turn the cell 12° across the scene if the renderer can redraw it per frame. |
| A2 | 105–300 | 00:03.5 | | Neutral Martini 3 bilayer<br>5,259 beads<br>96 cholesterol molecules<br>1 µs = 50 million steps of 20 fs | 17 | Add one line at frames 105, 140, 175 and 225. Pulse the cholesterol sites once with their line. From 285 the cell shrinks into a badge at the top right. |

### B · One stock step

Frames 300–1,290 · Kicker: Stock GROMACS 2026.4 · RTX 4070 Ti SUPER · average step

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| B1 | 300–480 | 00:10.0 | One step of stock GROMACS | CPU<br>PCIe<br>GPU<br>Update and constraints | 20 | Wipe in the three lanes. The update tile appears on the CPU with the square in its slot. |
| B2 | 480–585 | 00:16.0 | | Positions<br>Pair and bonded forces | 5 | The square crosses PCIe in 36 frames. The force tile appears and lights. |
| B3 | 585–645 | 00:19.5 | | Forces | 1 | The square returns in 36 frames. The force tile goes dark. |
| B4 | 645–855 | 00:21.5 | Cholesterol keeps the update on the CPU | Fixed distances<br>Virtual site | 11 | The update tile opens onto the detail stage. One site moves, the triangle restores its three lengths, then the virtual site is rebuilt. The GPU lane stays in view, dark. |
| B5 | 855–1,140 | 00:28.5 | The GPU waits for new positions | Neighbor search<br>CPU timers<br>103.1 µs<br>GPU kernel sum<br>20.7 µs<br>Launch, copy and wait 46.7<br>Update 46.3<br>Search 9.0 | 26 | Both bars appear whole. One more lap tints each segment as the square reaches that work. |
| B6 | 1,140–1,290 | 00:38.0 | Fifty million round trips per microsecond | | 6 | Three laps at a steady 42 frames. The square ends parked on the CPU. |

### C · The same step with Faster Dynamics

Frames 1,290–2,490 · Kicker: V71.4-SC13 · same bilayer

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| C1 | 1,290–1,470 | 00:43.0 | Faster Dynamics moves the update and the search | Setup<br>Launch<br>Output | 14 | Fade the stock timers first. Slide the update tile to the GPU, then the search tile. Each gains a terracotta edge. Dim host tiles fill the empty CPU rows. |
| C2 | 1,470–1,650 | 00:49.0 | New positions stay on the GPU | Steps | 7 | Fade the PCIe tracks. The square leaves the update, reaches the forces and returns inside the GPU. One 48-frame lap, then 24 frames per lap without a pause. An empty 25-cell ruler under the map gains one cell per lap. |
| C3 | 1,650–1,860 | 00:55.0 | The update waits for both force streams | Pair forces<br>Bonded forces | 11 | Split the force tile. On one 90-frame lap the square divides, the bonded half waits at the join and the two merge before the update. |
| C4 | 1,860–2,124 | 01:02.0 | One search serves 25 steps | Search · 1.41 nm<br>every 25 steps<br>List refresh · 1.15 nm<br>every 4 steps<br>Force cutoff · 1.10 nm<br>every step | 24 | The search tile opens onto the detail stage with three rings drawn to scale. The ruler gains its search and refresh marks as their rows appear. The loop keeps running at the right. |
| C5 | 2,124–2,396 | 01:10.8 | One launch replays 25 steps | 25 steps<br>Search<br>List refresh<br>1 launch | 12 | Three more laps complete the first block of 25. One arrow crosses PCIe. The ruler clears and 25 laps of 8 frames fill it again. |
| C6 | 2,396–2,490 | 01:19.9 | The CPU handles setup and output | | 6 | The square rests while the Output tile lights. A second launch follows and the loop runs into the dissolve. |

### D · Speed on a larger bilayer

Frames 2,490–2,790 · Kicker: 2×2 bilayer · 20,540 beads · RTX 4090

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| D1 | 2,490–2,790 | 01:23.0 | Short runs on a larger bilayer | Simulated µs per day<br>Stock GROMACS 2026.4<br>5 ns runs<br>11.8–12.0<br>V71.4-SC13<br>20 ns runs<br>51.2–52.5 | 28 | The badge becomes four empty outlines. Both bars grow together in true proportion over 36 frames and the ranges land with them. |

### E · Two runs to 1 µs

Frames 2,790–3,510 · Kicker: V71.4-SC13 · RTX 4090 · separate 1 µs runs

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| E1 | 2,790–3,060 | 01:33.0 | Both 2×2 bilayers reached 1 µs | Wall time<br>Water_v4<br>20,540 beads<br>28.7 min<br>SURF1319<br>23,210 beads<br>31.0 min | 25 | Draw the table rules. Fill the first column one row at a time. |
| E2 | 3,060–3,240 | 01:42.0 | Area per lipid differed by at most 0.020% | Area per lipid vs stock 2025.4<br>+0.002%<br>+0.020% | 16 | Add the second column one value at a time. |
| E3 | 3,240–3,510 | 01:48.0 | SURF1319 drift had opposite signs | Conserved-energy slope · 2–1,000 ns<br>0<br>kJ mol⁻¹ bead⁻¹ ns⁻¹<br>Stock 2025.4<br>V71.4-SC13<br>+0.5988<br>+0.6224<br>−0.4446<br>+0.5206 | 21 | Add a dot plot on one axis with a zero line. The Water_v4 pair lands together. The SURF1319 stock dot lands left of zero, then the patch dot lands right of it. |

### F · Status

Frames 3,510–3,720 · No kicker or headline

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| F1 | 3,510–3,720 | 01:57.0 | | Faster Dynamics<br>Experimental · Neutral Martini 3 · one NVIDIA GPU<br>Production equivalence remains unverified<br>Structural checks remain open<br>github.com/aaltamimi2/faster-dynamics | 18 | Set the production warning at the title’s size. Hold to the last frame. |

The film adds 277 items in 124 seconds. If the 2:36 slot is fixed, lengthen the holds in D, E and F. Add no beats.

## Stage and look

Reuse V1’s paper, fine rules, flat tiles, chip icons, square-ended bars and left-aligned titles. Colors below use the names in the [figure kit](tools/editorial.py). Where this brief is silent, the V2 brief still applies.

| Element | Direction at 1920 × 1080 |
|---|---|
| Color | PAPER ground, INK text, MUTED kickers and units, EDGE strokes, RULE hairlines. SURFACE lanes. WHITE for the PCIe lane and resting tiles. STRAW for the tile or bar segment the square is in. MIST for a stock bar at rest. SLATE for stock and TERRA for the patch in the chart and dot plot. A 10 px TERRA left edge marks a tile that moved. SAGE marks a list refresh. The square is GOLD with a 3 px INK outline. |
| Type | Liberation Sans Regular. Headline 60 px. Lane names and row names 40 px. Tile labels and bar values 36 px. Kicker, bar labels, table heads and units 32 px. Chart ranges 72 px, table values 48 px, the opening bead count 80 px. Nothing under 32 px. |
| Frame | Keep text within x = 96–1,824 and y = 60–944. Kicker baseline y = 96. Headline baseline y = 164, at most 1,560 px wide. Split the rule at y = 200 into x = 96–687, 699–1,249 and 1,261–1,824 for stock, patch and evidence. Draw the current segment in 3 px INK and the others in 2 px RULE. System badge at x = 1,728–1,824, y = 56–168. |
| Map | Lanes span y = 232–724 with a 64 px header. CPU x = 96–704, PCIe x = 728–1,000, GPU x = 1,024–1,824. Three rows at y = 324–420, 456–552 and 588–684 hold search, forces and update. CPU tiles span x = 120–680 with the slot at x = 636. GPU tiles span x = 1,112–1,800 with the slot at x = 1,156 and the label from x = 1,196. The split force tiles span x = 1,112–1,444 and 1,468–1,800, with the second slot at x = 1,512. A slot is a 36 px RULE outline. The search and host tiles have none. |
| Paths | 4 px EDGE lines with arrowheads. Positions track y = 490. Forces track y = 518. GPU loop channel x = 1,064. Fork y = 438. Join bar y = 570. |
| Detail stage | x = 96–1,000, y = 232–724. WHITE with an EDGE outline. It covers the CPU and PCIe lanes. A panel grows from its tile in 15 frames, keeps the tile’s label as its title and closes the same way. |
| Strip | Below the map. Rows at y = 792–840 and 876–924, starting at x = 420. Row labels at x = 96. Scene B puts the stock timers here. Scene C puts the step ruler here. |
| Opening and status | Opening cell within x = 96–560, y = 248–928. Fact lines from x = 760 at baselines y = 340, 470, 552 and 730. Status lines from x = 96 at baselines y = 340, 412, 620, 692 and 900, with no badge. |
| Motion | Move the square at constant speed along straight segments. Ease tiles and panels in and out. Crossfade text in 8 frames at the first frame of a beat. Use a 10-frame dissolve into B, D, E and F. C continues from B on the same map. No bounce, blur, zoom or camera move. |

**The square.** It marks which calculation needs data next. A tile is STRAW while the square sits in its slot and WHITE otherwise. The square is 32 px. Its two halves in the split loop are 22 px.

| Path | Waypoints |
|---|---|
| Stock, out | (636, 636) → (636, 490) → (1,156, 490) → (1,156, 504) |
| Stock, back | (1,156, 504) → (1,156, 518) → (592, 518) → (592, 636) → (636, 636) |
| GPU lap | (1,156, 636) → (1,064, 636) → (1,064, 438) → (1,156, 438) → (1,156, 504) → (1,156, 636) |
| Pair half | (1,156, 438) → (1,156, 504) → (1,156, 570) |
| Bonded half | (1,156, 438) → (1,512, 438) → (1,512, 504) → (1,512, 570) → (1,196, 570) |

### Build these three sequences first

Reuse the same coordinates and timings in every later beat.

**1 · The stock lap, B1–B3 and B5–B6**

1. **B1.** Wipe in the lanes over frames 300–310. The update tile fades in at 360. The square enters its slot at 390.
2. **B2 · Out.** From 480 the square takes 36 frames. The positions track draws behind it and keeps its label. The force tile fades in at 500 and lights at 516.
3. **B3 · Back.** From 585 the square takes 36 frames. The force tile goes dark on the first frame. That dark tile is the point of the scene.
4. **B5 · Timers.** The search tile fades in at 861. Row one appears whole at 885 with its four empty segments and 103.1 µs. Row two appears at 945. Then replay the lap. Out over 990–1,026: on arrival the wait segment and the GPU bar turn STRAW and “Launch, copy and wait 46.7” appears. Back over 1,050–1,086: both relax to MIST, the update segment turns STRAW and “Update 46.3” appears. At 1,104 the search tile and its segment pulse once and “Search 9.0” appears above the segment with a tick.
5. **B6 · Again.** Three laps of 42 frames from 1,152: 18 out, 3 in the slot, 18 back, 3 in the slot. Tiles and segments light in step. Keep the pace constant. The square is parked on the CPU by 1,278.

Draw both bars at 10 px per µs from x = 420. The segment boundaries fall at x = 887.2, 977.6 and 1,440.3. The bar ends at 1,450.7. The GPU bar ends at 626.9. Print each value 24 px to the right of its bar. The rows come from separate captures and overlap in time. Never stack them or nest one inside the other.

**2 · Move the work and close the loop, C1–C3**

1. **C1.** At 1,290 change the kicker and headline, ink the second rule segment and fade the strip and the square. Slide the update tile to GPU row three over 1,326–1,362 and settle its edge by 1,374. Slide the search tile to GPU row one over 1,386–1,422 and settle its edge by 1,434. Each leaves a dashed RULE outline behind. At 1,440 the outlines fade and three dim host tiles take the CPU rows, with a SURFACE fill, FAINT outline and GRAY text. The slides show where work runs. Nothing crosses PCIe as data, so keep the square hidden.
2. **C2.** Fade both PCIe tracks over 1,476–1,488. The square fades into the GPU update slot at 1,494, and the empty ruler appears under the map with the label “Steps”. The first lap takes 48 frames from 1,506 and draws the loop arrow behind it. From 1,554 every lap takes 24 frames with no dwell. The ruler’s underline grows by one cell as each lap ends.
3. **C3.** The slow lap runs over 1,674–1,764. Split the force tile over 1,676–1,688 while the square climbs the channel. Extend the fork to x = 1,512 and add the join bar by 1,694. The square reaches the fork at 1,698 and becomes two markers. Both sit in their slots by 1,710. The bonded marker leaves at 1,716 and waits on the bar at (1,196, 570) from 1,731. The pair marker leaves at 1,746 and reaches the join at 1,752. They merge and reach the update slot by 1,761. Later laps keep the split at 24 frames.

**3 · One launch, C5–C6**

1. By frame 2,124 the square has completed 22 laps. Three more fill the ruler by 2,196. “25 steps” and the legend appear at 2,124.
2. The Launch tile lights and one arrow wipes from (680, 504) to (1,064, 504) over 2,184–2,196, with “1 launch” above it. The arrow fades to FAINT and stays.
3. At 2,196 the underline clears. Replay 25 laps of 8 frames over 2,196–2,396. The search tile pulses PEACH on lap 0 and SAGE on laps 4, 8, 12, 16, 20 and 24.
4. At 2,396 the square rests in the update slot. The Output tile lights for 24 frames and the labels “Setup” and “Output” turn from GRAY to INK. The arrow wipes again over 2,396–2,408. A third block starts at 2,408 and the dissolve to D begins mid-block. Scheduled output is far rarer than one block. Say so in the transcript.

The ruler has 25 cells of 44 px over x = 420–1,520, y = 792–840. From C4 the left half of cell 0 is TERRA and the right half of cells 0, 4, 8, 12, 16, 20 and 24 is SAGE. The underline is 6 px INK at y = 852. Place “Steps” at x = 96 and “25 steps” at x = 1,544. Center “1 launch” at x = 864 above the arrow. Put the legend at y = 900.

### The two detail panels

**B4 · Triangle.** Place the three sites at (230, 630), (530, 630) and (380, 380). Draw the edges over frames 670–694. One site advances 18 px over 706–718 and the edges turn TERRA. Over 718–736 all three sites shift until the edges return to INK. Then “Fixed distances” appears. Over 760–778 a dotted guide runs from (400, 525) to the constructed site at (600, 470), and “Virtual site” appears. Hold to 840 and close by 855. This is a schematic. Give the triangle no dimensions.

**C4 · Rings.** Center them at (330, 478). At 134.75 px per nm the radii are 190, 155 and 148 px. The refresh band is 7 px wide because the logged buffer is that thin. Do not widen it. Give each ring a two-line row from x = 612 with a 24 px swatch at x = 572: name and radius at 36 px, cadence at 32 px in MUTED. Fill the outer annulus PEACH, the refresh band SAGE and the cutoff disc STRAW, and reuse those fills for the swatches.

Open the panel over frames 1,866–1,881. The outer ring and its candidates appear by 1,902 with the first row, and the TERRA mark lands in cell 0 of the ruler. The refresh band appears by 1,968 with the second row, candidates outside it turn pale and the seven SAGE marks land on the ruler. The cutoff disc and its neighbor lines appear by 2,034 with the third row. Over 2,058–2,082 one candidate in the band drifts inside the cutoff and gains a line. It was already on the list. Close the panel over 2,109–2,124. The loop never leaves the screen.

### The chart and the table

**D1 · Chart.** Map a rate `v` to x = 720 + 12 × `v`. Bars span y = 420–500 and 680–760. Draw each solid from zero to the minimum, with an outlined extension and end cap at the maximum. Stock ends at x = 861.6 and 864.3. SC13 ends at 1,334.2 and 1,350.5. Grow both bars over frames 2,550–2,586 with one shared scale factor. The two lengths keep their true ratio on every frame. Print the ranges at 72 px on frame 2,586, right-aligned at x = 1,824. Row names sit at x = 96, with the caption above the zero line at x = 720. Add the run lengths under the names at 2,640. Show no ratio badge and no confidence interval.

**E1–E3 · Table.** Column heads sit at x = 456, 760 and 1,240. Rules run at y = 334, 566 and 798. Row baselines are y = 462 and 694. The dot plot puts zero at x = 1,480 with 400 px per unit. Dots have a 12 px radius. Stock is a hollow SLATE ring. SC13 is filled TERRA. Print the stock slope above its dot and the patch slope below. Unrounded centers fall at x = 1,719.5 and 1,729.0 for Water_v4 and at 1,302.2 and 1,688.3 for SURF1319. The Water_v4 dots overlap. Leave them overlapping. Print no stock time beside the wall times.

In E1 the rules and first column head appear at frame 2,800. The Water_v4 row follows at 2,820 and its time at 2,850. The SURF1319 row follows at 2,895 and its time at 2,925. In E2 the column head appears at 3,068 and the values at 3,105 and 3,150. In E3 the column head, zero line, unit and legend appear at 3,248. The Water_v4 pair lands at 3,300, the SURF1319 stock dot at 3,345 and the patch dot at 3,390.

## Handoff to the editor

<details>
<summary>Where each of the 19 V2 shots goes</summary>

| V2 shots | V3 beats | What changes |
|---|---|---|
| 01–02 · Question and cell | A1–A2 | One scene. The question sits over the cell from frame 0. |
| 03–05 · Positions, forces, return | B1–B3 | One continuous lap on a map that stays. |
| 06 · Constraints | B4 | Opens from the update tile. The constraint acts on screen. |
| 07 · The wait | B5 | Gains the stock timers. |
| 08 · Arithmetic | A2 and B6 | The line moves to the opening. The laps show the repetition. |
| 09 · Move the update | C1 | The search moves too. Host tiles fill the vacated rows. |
| 10 · Resident loop | C2 | The loop continues to the end of the scene. |
| 11 · Neighbor list | C4 | Gains logged radii and cadence. |
| 12 · Force join | C3 | Plays in place on the map. |
| 13 · Graph launch | C5 | Gains a 25-step ruler with the search and refresh marks. |
| 14 · Host work | C6 | Shares the map with the running loop. |
| 15–16 · Larger bilayer and chart | D1 | One scene. The badge carries the change of system. |
| 17–18 · Completion and drift | E1–E3 | One table. Gains wall time, area per lipid and the four slopes. |
| 19 · Status | F1 | Adds the open structural checks. |

**Back from V1.** Named work tiles. The stock step timers from samples 02–05. The list rings from sample 17, now with SC13 values. The 25-step cycle from samples 11–12. Wall times and area per lipid from sample 20.

**Still out.** Every V70 per-step timing. The GPU-use gauge and power readings. Kernel-by-kernel durations. The algorithm gallery. Release history. Projected wall times. Ratio badges. The micelle system.

</details>

<details>
<summary>Source checks</summary>

- **A.** Use the complete [System A cell](SYSTEMS.md) from the [deposited example](../../results/public_samples_abc/system_A_sc_membrane_cg/), as in V2. In D and E the badge shows four empty outlines. Never tile the earlier picture.
- **B5 · CPU timers.** Use the stock A column of the [CPU timer table](ENGINE.md#what-the-cpu-timers-cover) and the [System A breakdown](../RF_CHANGES_EXPLAINED.md). Launches, waits and copies take 46.72 µs. Outer search and sort take 9.04. The update takes 46.27, the sum of LINCS 26.35, leap-frog 6.84, virtual-site construction 6.66 and spreading 6.42. Energy, coupling and trajectory output take the last 1.05. The total is 103.07. Leave that last sliver unlabeled.
- **B5 · GPU kernel sum.** In [the kernel table](data/neutral-kernels.csv) filter `system=A`, `stock=v2026.4` and `arm=Stock`. Sum `us_per_step` to get 20.687. Kernels on separate streams can overlap, so this is a sum of durations. Keep the 104.32 µs paired elapsed median out of this strip. It comes from different trials.
- **C4–C5 · Schedule.** In [the segment table](../../results/public_val_s6_20261219/segments/segments.tsv) filter `module=M2`, `system=A1`, `arm=P4` and `build=sc13`. The logs give `native_nstlist=25`, `native_prune=4`, an outer radius of 1.411 nm and inner radii of 1.153–1.154 nm. The 1.1 nm cutoff is fixed in `scheduleFor`. In the [SC13 patch](../../patches/gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch) a block spans one search period. `canGraphWholeEpoch` allows a whole-block graph only without a first step, a last step or mid-block output. `cudaGraphLaunch` replays it.
- **D1.** Unchanged from V2. In the [55-run table](../../results/public_val_s6_20261219/legs_all_55.tsv) filter `module=M2` and `system=A2`. Stock pools S and L across six run IDs and spans 11.7976–12.0233 µs/day. SC13 P4 has three run IDs and spans 51.1816–52.5407. Segments within a run share a trajectory.
- **E1.** M1R used SC13 P10 with one trajectory per system. The same table logs 50,156.6 and 46,459.5 ns/day. Wall minutes are 1,440,000 divided by those rates. These rates stand alone and have no matched stock run. V1 attributed them to the RTX 4090. The public records name the board for M2 only. Confirm it from the M1R logs. If they name another board, change the kicker. If they name none, drop the wall-time column and keep E1 as a statement of completion.
- **E2–E3.** In [the comparison table](../../results/public_val_s6_20261219/m1r_vs_ref.tsv) use `APL` in window `2ns_1us` and `Conserved En. b m1r_log vs ref_log` in window `drift_2ns_1us_1ns_grid`. The reference is archived stock 2025.4. Keep it apart from the 2026.4 speed test.
- **Type.** Liberation Sans has no superscript minus. Set each exponent as a raised −1 at 60% size, or the unit prints as boxes. Check µ, ×, − and the range dashes in the encoded file.

</details>

<details>
<summary>Suggested description for publication</summary>

> A small Martini 3 membrane shows why the next force calculation can wait for the CPU, and what changes when Faster Dynamics keeps the update on one GPU. The opening cell is an earlier V71.3 snapshot. Neutral micelles already used GPU updates in the stock profile. The engine guide explains their different bottlenecks.
>
> The stock step times are averages for GROMACS 2026.4 on an RTX 4070 Ti SUPER. The CPU timers and GPU kernel durations come from separate captures and overlap in time. The 46.3 µs update covers constraints, leap-frog and virtual-site work. The film shows no per-step timing for the patch.
>
> The list radii and the 25-step schedule come from V71.4-SC13 logs for the same bilayer with the inner list refreshed every four steps (P4). A CUDA graph replays a whole 25-step block only when the block has no first step, last step or mid-block output. Lap times in the animation are schematic.
>
> The RTX 4090 chart shows logged ranges from separate short runs on a larger bilayer. The stock GROMACS 2026.4 runs lasted 5 ns each across two list settings. The V71.4-SC13 runs lasted 20 ns each with P4.
>
> Two separate 1 µs simulations used a ten-step refresh (P10) and a 50-step search. Their wall times follow from logged rates of 50.16 and 46.46 µs/day and have no matched stock run. Area per lipid and drift are compared with archived stock GROMACS 2025.4 over 2–1,000 ns. The fitted conserved-energy slopes differed by +0.0236 for Water_v4 and +0.9653 for SURF1319, in kJ mol⁻¹ bead⁻¹ ns⁻¹, patch minus stock. Comparing medians of 50 ns slopes instead, using all 20 patch intervals and 13 positive-slope stock intervals, gives +0.0184 for SURF1319. Penetration and chain order still need checking. The patch remains experimental.

Attach [the engine walkthrough](ENGINE.md), [stock kernels](data/neutral-kernels.csv), [list schedules](../../results/public_val_s6_20261219/segments/segments.tsv), [timings](../../results/public_val_s6_20261219/legs_all_55.tsv) and [drift comparison](../../results/public_val_s6_20261219/m1r_vs_ref.tsv) alongside the player. Write the transcript in the V2 format, keyed by beat.

</details>

## Review at normal speed

- [ ] Verify 3,720 frames at 30 fps. Frame 0 is a complete poster. The end card holds for the last 200 frames.
- [ ] Run the frame-difference count from the first section. Between 50% and 60% of frames change. No stop before the end card exceeds 150 frames. Every frame changes between 1,506 and 2,490, and the square rests there only over 2,396–2,408.
- [ ] Count the text again after export. No frame exceeds 48 items and no beat adds more than 28. No number changes value on screen. Step through frames 2,550–2,586 and check that the two bars keep their ratio.
- [ ] Trace every number to the source checks. Each timing sits under a kicker that names its build and board. No V70, V71.3 or C03 value appears.
- [ ] Watch at 960 × 540 and 640 × 360 with controls visible. The 32 px text displays at 16 and about 11 px. Tile labels display at 18 and 12 px and must read at both sizes. Watch once in grayscale. The square in its slot must identify the lit tile without color.
- [ ] Show the silent cut once, without pausing, to five fresh viewers including two outside the engine team. Ask the V2 questions: where the forces went before, where the update runs now, which side was faster and what remains uncertain. Then ask how much of the stock step was GPU kernel time and how many steps one launch covers.
- [ ] Aim for four of five to explain the handoff and identify the faster row. Three of five should recall that GPU kernels filled a small part of the stock step. All five should recognize that completion leaves accuracy questions open.
- [ ] Ask which moment felt slow and which they wanted to pause. If two people want to pause the same beat, remove its least important label. Start with “Search 9.0”, then the two bead counts in the table. If two people call the same beat slow, shorten its hold and keep its motion.

**Editor deliverables** · `gmx5x_architecture_v3.mp4`. A contact sheet with one settled frame per beat. A transition sheet with six frames each from B2–B3, C1, C3 and C5. A timestamped transcript keyed by beat. The frame-difference results and the playback-test notes. An updated `SHA256SUMS.txt`. Preserve V1 and V2 for comparison. This brief changes only the production plan.
