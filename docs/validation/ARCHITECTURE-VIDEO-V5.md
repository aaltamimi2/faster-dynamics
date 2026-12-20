# Faster Dynamics for GROMACS · Architecture video V5

**Director’s brief · 19 December 2026** · [V4](ARCHITECTURE-VIDEO-V4.md) · [V3](ARCHITECTURE-VIDEO-V3.md) · [Engineering guide](ENGINE.md) · [Source snapshot](https://github.com/aaltamimi2/faster-dynamics/tree/b064a43b17f81c448a7525ece87c326fcf40afee)

**Count the steps that need the CPU, then take them away one at a time — contrasting Stock (CPU + GPU) against Faster Dynamics (GPU-only loop).** V4 put the story in the right order: stock GROMACS first, then Faster Dynamics, the surfactant mixture, the membrane and the GPU survey. V5 keeps that order and gives the offload a scoreboard. A three-row chart under the map counts how many of 50 steps send work back to the CPU. Stock fills it, showing why even stock’s GPU-update mode remains a hybrid **CPU + GPU** split. Each change in Faster Dynamics empties one row until the CPU lane goes quiet and the GPU lane runs a **GPU-only** step loop. Then the same ten steps play twice, so the viewer feels the difference before any benchmark appears.

Keep V4’s 2:36 runtime, its build attributions and its limits. For the first 83 seconds the frame holds no molecule, system name or timing. Every count in that stretch comes from one example schedule.

## What changes from V4

No V4 cut was supplied, so this reviews its plan. Its order, sources and caveats carry over. Six things change.

| | V4 | V5 |
|---|---|---|
| Showing the offload | Each trip to the CPU is traced once. Nothing on screen counts them. The 50-step ruler arrives at 01:12, and no quantity changes when a bottleneck goes. | A chart counts the steps that need the CPU. It appears at 00:14 and stays until 01:23. Each removal changes one row: 1 → 0, 20 → 0, 50 → 1. |
| Feeling the difference | The square traces each route in its own cue. | The same ten steps play twice. Stock leaves the GPU five times. The patch never leaves. |
| First bottleneck | “Keep more updates on the GPU” opens the patch section. The closing headline then says stock already updated on the GPU. | The patch section starts from stock’s GPU-resident loop and removes what still goes back: search, coupling, launch. The CPU-update case moves to the membrane, where it applies. |
| Stock survey count | “16 of 20 selected configurations” at 00:18 brings GPU models and workloads into the system-agnostic half. | Dropped. The benchmark section makes the point for the one workload it shows. |
| Membrane lesson | D1 explains how the barostat scales the plane and the height. | D1 and D2 show what was offloaded: the constrained update. |
| Ending | The last frame shows two of the four GPU models. | One chart builds to all four and holds to the end. |

**Keep from V4.** One map that never pans. A gold square for the next data dependency. A solid arrow for data, a thin hollow arrow for a launch and a moving tile for a change of place. A fixed source line per section. V71.3 named on the mixture and the survey, and SC13 on everything else. Rates without a speedup on the mixture. NVL for the H100. Schematic boxes until matching frames are supplied. No clocks, idle percentages or per-change timings in the first two sections.

## Story and timing

| Time | What the viewer learns | What stays on screen |
|---|---|---|
| 00:00–00:40 | How stock GROMACS splits a step, and what still returns to the CPU | The map, then the chart filling to 50, 20 and 1 |
| 00:40–01:23 | How Faster Dynamics removes each return | The same map and chart, one row changing per beat |
| 01:23–01:42 | That the loop runs a changing surfactant mixture | One box, its aggregates, two measured rates |
| 01:42–02:08 | What the membrane adds: an update stock keeps on the CPU | The map once more, then short rates and the 1 µs check |
| 02:08–02:36 | How throughput compares on four GPU models | One chart that builds to four rows |

## Cut sheet

**Master** · 1920 × 1080 · 30 fps · 4,680 frames · 2:36 · silent · 5 sections · 24 beats. Count frames from zero. The out frame starts the next beat. Each line break in the copy column separates text elements. The **fixed line** is the 36 px line above the headline. It changes only with the section. The copy column lists every new text element. Map labels, chart rows and tallies persist until the direction removes them. An empty headline cell keeps the previous headline. Keep beat IDs, frame numbers and counts off screen.

### A · Stock GROMACS (CPU + GPU)

Frames 0–1,200 · Fixed line: Stock GROMACS 2026.4 · CPU + GPU split

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| A1 | 0–210 | 00:00.0 | How does stock split a step across CPU and GPU? | CPU<br>PCIe<br>GPU<br>Update<br>Pair and bonded forces<br>Positions<br>Forces | 22 | Frame 0 is a finished poster of the map. Forces run on the GPU and the update on the CPU. Both lanes stay visibly active (`SLATE` CPU accent). The square makes two round trips. |
| A2 | 210–360 | 00:07.0 | Stock can keep the update on the GPU | | 8 | Slide the update tile to the GPU with a slate edge. Fade the two tracks. The square now laps inside the GPU. |
| A3 | 360–540 | 00:12.0 | The CPU still launches every step | Launch<br>50 steps · example schedule<br>CPU steps<br>Launch<br>50 | 15 | A hollow arrow from the Launch tile starts each lap. The chart appears. Its first row fills with 50 ticks. |
| A4 | 540–735 | 00:18.0 | Twice every 5 steps, pressure control needs the CPU | Coupling<br>Velocities<br>Scaling<br>Coupling<br>20 | 14 | Trace one trip: velocities to the CPU, scaling back to the update. The second row fills with 20 marks in pairs. |
| A5 | 735–915 | 00:24.5 | Every 50 steps, the neighbor search needs the CPU | Neighbor search<br>Positions<br>List<br>Search<br>1 | 15 | Trace one trip: positions to the CPU, the list back to the forces. The third row gets one mark. |
| A6 | 915–1,200 | 00:30.5 | Ten stock steps · CPU + GPU · five trips | | 8 | Play steps 0–9 under a cursor. The square leaves the GPU for the search at step 0 and for coupling at steps 0, 4, 5 and 9. |

### B · Faster Dynamics (GPU-Only Loop)

Frames 1,200–2,490 · Fixed line: Faster Dynamics · GPU-only loop · V71.4-SC13 · neutral Martini 3

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| B1 | 1,200–1,380 | 00:40.0 | The neighbor search moves to the GPU | 0 | 18 | Slide the search tile to the GPU with a terracotta edge. Its chart mark turns hollow. The tally reads 1 → 0. |
| B2 | 1,380–1,560 | 00:46.0 | Temperature and pressure control move to the GPU | 0 | 9 | Slide the coupling tile to the GPU. Ten marks vanish and ten turn hollow. The tally reads 20 → 0. |
| B3 | 1,560–1,740 | 00:52.0 | One launch now covers all 50 GPU-only steps | One CUDA graph<br>1 | 12 | Forty-nine ticks fade. A bracket spans the chart. The tally reads 50 → 1. The CPU lane softens to quiet `PAPER` with a faint dashed outline while the GPU lane gains a crisp `3 px` `TERRA` frame. |
| B4 | 1,740–1,950 | 00:58.0 | A shorter list feeds the forces | Outer list<br>Inner list<br>1.1 nm cutoff | 13 | The search tile opens onto the detail stage. Three rings, no scale. Four sage refresh marks land on the chart. |
| B5 | 1,950–2,130 | 01:05.0 | Pair and bonded forces run side by side | Pair forces<br>Bonded forces | 12 | Split the force tile. On one slow lap the square divides, the early half waits at the join and the two merge before the update. |
| B6 | 2,130–2,370 | 01:11.0 | Same ten steps · GPU only · then all 50 | | 9 | One launch. Steps 0–9 at the pace of A6, with zero CPU trips (PCIe lane stays completely empty, GPU lane framed in `TERRA`). Then steps 10–49 at speed. |
| B7 | 2,370–2,490 | 01:19.0 | The CPU keeps only setup and output | Setup<br>Scheduled output | 10 | Two host tiles appear. One solid arrow copies a snapshot to the output tile. The GPU-only loop keeps running. |

### C · Solubilization

Frames 2,490–3,060 · Fixed line: Solubilization pilot · earlier build V71.3

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| C1 | 2,490–2,685 | 01:23.0 | A surfactant mixture on the GPU loop | SURF1345 + SURF1369<br>89,194 beads<br>Schematic | 17 | Match the GPU search tile to a full periodic box with water and two surfactant colors. |
| C2 | 2,685–2,850 | 01:29.5 | Its aggregates were still merging | 250 ns · 5 aggregates<br>350 ns · 3 aggregates<br>Equilibrium unverified | 15 | Two rows of circles beside the box, sized by molecule count. Draw no path between the rows. |
| C3 | 2,850–3,060 | 01:35.0 | One pilot, unequal timing windows | RTX 4080 SUPER · µs/day<br>Stock 2026.4 · 9.8 ns<br>7.77<br>V71.3 pilot · 350 ns<br>53.55 | 19 | Replace the circles with two bars on a shared zero. Both grow together in true proportion. Print no ratio. |

### D · Membrane

Frames 3,060–3,855 · Fixed line: 2×2 membranes · V71.4-SC13

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| D1 | 3,060–3,225 | 01:42.0 | Stock updates this membrane on the CPU | Constraints | 11 | The map returns exactly as in A1 (active `CPU + GPU` split). The square makes two round trips. One small label gives the reason. *(Verified in 6/6 M2 A2 stock logs: CPU update & 1,152 triangle constraints.)* |
| D2 | 3,225–3,360 | 01:47.5 | Faster Dynamics keeps the whole loop GPU-only | | 8 | Slide the update tile to the GPU with a terracotta edge. The CPU lane quiets, the GPU lane frames in `TERRA`, the rest of the B7 map fades in around it and the GPU-only loop closes. |
| D3 | 3,360–3,555 | 01:52.0 | Short runs on one RTX 4090 | 20,540 beads · µs/day<br>Stock 2026.4 · 5 ns<br>11.8–12.0<br>SC13 · 20 ns<br>51.2–52.5 | 18 | Two observed ranges on a shared zero. Solid to the minimum, outlined to the maximum. |
| D4 | 3,555–3,855 | 01:58.5 | Two separate runs reached 1 µs | Water_v4<br>SURF1319<br>Conserved-energy slope · 2–1,000 ns<br>0<br>kJ mol⁻¹ bead⁻¹ ns⁻¹<br>Stock 2025.4<br>SC13<br>+0.5988<br>+0.6224<br>−0.4446<br>+0.5206<br>Opposite signs | 26 | A dot plot on one axis with a zero line. The Water_v4 pair lands together. The SURF1319 dots land on opposite sides of zero. |

### E · Benchmarks

Frames 3,855–4,680 · Fixed line: Earlier V71.3 survey · Stock CPU+GPU vs Patch GPU-only · neutral micelles

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| E1 | 3,855–4,065 | 02:08.5 | One benchmark on four GPU models | Stock still needs CPU launches and coupling | 22 | Show the deposited SURF1268 cell. Draw a small slate loop beside the line to recall A2–A6 (GPU update active, yet CPU+GPU split remains). |
| E2 | 4,065–4,260 | 02:15.5 | | Same board<br>Median µs/day<br>Stock<br>Patch<br>RTX 4090<br>9.42<br>79.05<br>RTX 5090<br>8.31<br>92.77 | 14 | Clear the cell. Build the chart one row at a time. Each row’s two bars grow together (`SLATE` Stock CPU+GPU vs `TERRA` Patch GPU-only). |
| E3 | 4,260–4,425 | 02:22.0 | | Different hosts<br>RTX 3090<br>6.63<br>38.36<br>H100 NVL<br>11.23<br>58.22 | 10 | Add a second group under its own label. Same axis, same marks. |
| E4 | 4,425–4,680 | 02:27.5 | Paired speedup on the same board | 95% interval<br>8.3× [7.9–8.7]<br>11.2× [11.0–11.4]<br>Timing only · production equivalence unverified | 17 | Add the paired estimates beside the two same-board rows only. Add the limit under the chart. Hold all four rows to the last frame. |

The film adds 331 items in 156 seconds. No beat adds more than 26. No frame holds more than 48.

## The map and the chart

Reuse V3’s paper, type, flat tiles, chip icons and gold square. Colors use the names in the [figure kit](tools/editorial.py).

| Element | Direction at 1920 × 1080 |
|---|---|
| Titles | Keep text within x = 96–1,824 and y = 60–944. Fixed line 36 px in MUTED at baseline 96. Headline 60 px at baseline 170. Split the rule at y = 202 into five segments, x = 96–527, 539–1,002, 1,014–1,218, 1,230–1,516 and 1,528–1,824. Draw the current section in 3 px INK and the rest in 2 px RULE. |
| Type | Liberation Sans Regular. Lane names and row names 40 px. Tile labels and tallies 36 px. Track labels, chart labels, units and column heads 32 px. Ranges 72 px, single rates 60 px, survey rates 44 px. Nothing under 32 px. |
| Lanes | CPU x = 96–704, PCIe x = 728–1,000, GPU x = 1,024–1,824. All span y = 232–732 with a 64 px header. In Section A and D1 (Stock CPU+GPU), both CPU and GPU use SURFACE fill with a `SLATE` accent on CPU (`2 px` top bar) and `WHITE` for PCIe. From B3 through B6 and D2 (GPU-only loop), soften the CPU lane to `PAPER` fill with a faint dashed `RULE` outline and frame the GPU lane in a crisp `3 px` `TERRA` border so the visual contrast between hybrid CPU+GPU and GPU-only execution is immediate even without reading text. |
| Rows | Four rows at y = 324–400, 424–500, 524–600 and 624–700: search, forces, update, coupling. Launch sits on the CPU in row two. |
| Tiles | CPU tiles span x = 120–600 with the slot at x = 556. GPU tiles span x = 1,112–1,800 with the slot at x = 1,156 and the label from x = 1,196. Split force tiles span x = 1,112–1,444 and 1,468–1,800, with the second slot at x = 1,512. A slot is a 36 px RULE outline. Launch, setup, output and the GPU search and coupling tiles have none. |
| Edges | A 10 px left edge marks a tile that moved. SLATE means stock moved it. TERRA means Faster Dynamics moved it. The force tile never moved and has none. |
| Detail stage | x = 96–1,000, y = 232–732. WHITE with an EDGE outline. It covers the CPU and PCIe lanes during B4 only. A connector at y = 362 ties it to the search tile. It carries no title. |
| Chart | Header baseline y = 764. Rows at y = 784–820, 836–872 and 888–924. Step `i` starts at x = 420 + 24 × `i`. Row labels at x = 96. Tallies right-aligned at x = 1,824. |
| Motion | The square moves at constant speed along straight segments. Tiles and panels ease in and out. Text crossfades in 8 frames at the first frame of a beat. Dissolve for 10 frames into C, D, D3, D4 and E. No bounce, blur, zoom or camera move. |

**Grammar.** A solid 4 px EDGE arrow carries data. A thin hollow arrow submits work. A moving tile changes where a calculation runs. Hide the square while a tile moves. A tile is STRAW while the square sits in its slot. A tile without a slot pulses STRAW when its scheduled work is due. Motion on the map is schematic. Lap and trip durations carry no measured timing.

| Path | Waypoints |
|---|---|
| Positions, A1 and D1 | (556, 562) → (652, 562) → (652, 448) → (1,156, 448) → (1,156, 462) |
| Forces, A1 and D1 | (1,156, 462) → (1,156, 476) → (676, 476) → (676, 562) → (556, 562) |
| GPU lap | (1,156, 562) → (1,064, 562) → (1,064, 412) → (1,156, 412) → (1,156, 462) → (1,156, 562) |
| Launch | Hollow, (600, 462) → (1,064, 462) |
| Coupling trip, out | (1,156, 562) → (1,064, 562) → (1,064, 648) → (556, 648) → (556, 662) |
| Coupling trip, back | (556, 662) → (556, 676) → (1,156, 676) → (1,156, 562) |
| Search trip, out | (1,156, 562) → (1,064, 562) → (1,064, 354) → (556, 354) → (556, 362) |
| Search trip, back | (556, 362) → (556, 382) → (1,156, 382) → (1,156, 462) |
| Pair half, B5 | (1,156, 412) → (1,156, 462) → (1,156, 512) |
| Bonded half, B5 | (1,156, 412) → (1,512, 412) → (1,512, 462) → (1,512, 512) → (1,196, 512) |
| Snapshot, B7 | Solid, (1,112, 562) → (600, 562) |

Center the track labels at x = 864. “Positions” and “Forces” sit at baselines 434 and 514 in A1. “Velocities” and “Scaling” sit at 634 and 712. In A5 “Positions” and “List” sit at 340 and 416.

**The chart.** It counts, for one example schedule, the steps out of 50 on which a job needs the CPU. The schedule searches every 50 steps, refreshes the inner list every 10, couples pressure every 5 and temperature every 10.

| Row | Stock marks | After Faster Dynamics | Tally |
|---|---|---|---|
| Launch | A 4 px SLATE tick in every cell | One SLATE tick in cell 0 | 50 → 1 |
| Coupling | A 20 px SLATE block in cells 0, 5, 10 … 45 and in the cell before each, 4, 9 … 49 | A hollow TERRA square in cells 0, 5, 10 … 45 | 20 → 0 |
| Search | A SLATE block in cell 0 | A hollow TERRA square in cell 0. From B4, SAGE squares in cells 10, 20, 30 and 40 | 1 → 0 |

SLATE and solid means the step needs the CPU. Hollow TERRA or SAGE means the work still happens, on the GPU. Print the header “50 steps · example schedule” at x = 420 and “CPU steps” right-aligned at x = 1,824. A tally changes once, in one 8-frame crossfade, and keeps its old value beside the arrow. Never count down. The B3 bracket is a 2 px EDGE line at y = 776 across x = 420–1,620, with “One CUDA graph” centered at x = 1,200 on the header baseline. The playback cursor is a 3 px INK line from y = 780 to 930.

**Reading budget.** Use V3’s rule. Count only items new in a beat. Allow half a second plus 0.35 s per new item. Reading may overlap the square’s travel and never another text change. The loop idles at 16 frames per lap. At each new headline let the lap finish and hold the square in the update slot for 24 frames. When the map returns in D1, its lanes and tiles are recognized, not read. Count only the new label.

### Build these three sequences first

**1 · Stock trips and the chart, A1–A5**

1. **A1.** The first round trip leaves at frame 24. Each leg takes 36 frames, with 12 in the force slot. The second leaves at 126 with 30-frame legs. The square is parked on the CPU by 195.
2. **A2.** Fade the track labels over 216–228. Slide the update tile over 234–270 and settle its SLATE edge by 282. The square appears in the GPU update slot at 288. Its first lap takes 24 frames from 294 and draws the loop arrow. Later laps take 16.
3. **A3.** The Launch tile fades in over 384–392. From 396 every lap starts with a 6-frame pulse of the hollow arrow. The chart header and first row label appear at 426. Fifty ticks wipe in from left to right over 438–462. The tally lands at 462.
4. **A4.** The coupling tile fades in over 564–572. The trip out runs over 582–618, the square rests 12 frames and returns over 630–666. Each label appears as its leg starts. Twenty marks wipe in over 672–696 and the tally lands at 696. Both tracks relax to FAINT at 702 and stay.
5. **A5.** The search tile fades in over 759–767. The trip out runs over 777–813, the square rests 12 frames and returns over 825–861. One mark and the tally land at 867. Both tracks relax to FAINT at 873.

**2 · The two playbacks, A6 and B6**

1. **A6.** The cursor appears at cell 0 at frame 927. Playback runs over 930–1,195: ten laps of 10 frames and five trips of 33 frames, 14 out, 5 in the slot and 14 back. Every step starts with a launch pulse. Step 0 takes the search trip before the forces and the coupling trip after the update. Steps 4, 5 and 9 take the coupling trip after the update. The cursor advances as each step ends. Brighten a faint track to EDGE while the square is on it.
2. **B6.** The cursor returns to cell 0 at 2,142. One launch arrow wipes over 2,148–2,160 and fades to FAINT. Steps 0–9 run over 2,160–2,260 at 10 frames each. Steps 10–49 run over 2,260–2,340 at 2 frames each. The search tile pulses at cell 0 and at each sage mark. The coupling tile pulses at each hollow mark. The square never leaves the GPU lane.
3. The same ten steps take 265 frames in A6 and 100 in B6. That contrast comes from path length at one marker speed. State in the transcript that it measures nothing.

**3 · Six changes to the map, B1–B5 and B7**

1. **B1.** Change the fixed line and headline at 1,200 and ink the second rule segment. Slide the search tile from CPU row one to GPU row one over 1,236–1,272 and settle its TERRA edge by 1,284. Fade both faint search tracks with it. The chart mark turns hollow over 1,290–1,302 and the tally becomes 1 → 0.
2. **B2.** Slide the coupling tile from CPU row four to GPU row four over 1,416–1,452, edge by 1,464. Fade its tracks. Over 1,470–1,494 the ten marks in cells 4, 9 … 49 fade and the other ten turn hollow. The tally becomes 20 → 0 at 1,494.
3. **B3.** Launch stays on the CPU. Fade 49 ticks from right to left over 1,596–1,632. Draw the bracket and its label over 1,632–1,640. The tally becomes 50 → 1 at 1,640. The hollow arrow pulses once more at 1,650, fades to FAINT and stays. Later laps start without it.
4. **B4.** Open the panel over 1,764–1,779. The outer disc and its candidates appear by 1,800, the inner band by 1,836 and the cutoff disc with its neighbor lines by 1,872, each with its label. The four SAGE marks land with the inner band. Over 1,884–1,908 one candidate in the band drifts inside the cutoff and gains a line. Close over 1,929–1,944. Center the rings at (330, 500) with radii of 190, 150 and 120 px in PEACH, SAGE and STRAW. They are schematic. Print no radius except the 1.1 nm cutoff.
5. **B5.** Split the force tile over 1,974–1,986 and add the fork and the join bar at y = 512 by 1,992. The slow lap runs over 1,998–2,070. The square divides at the fork at 2,016 into two 22 px markers. The bonded marker leaves its slot at 2,032 and waits on the bar from 2,044. The pair marker leaves at 2,056. They merge and reach the update slot by 2,066. Later laps keep the split.
6. **B7.** Setup fades in on CPU row one and “Scheduled output” on CPU row three over 2,394–2,402. The snapshot arrow wipes over 2,412–2,430 and fades to FAINT. Show one write. Do not repeat it every block.

### Applications and benchmarks

**C · Mixture.** Draw the box in x = 96–736, y = 246–886 with “Schematic” at baseline 926. Text and data start at x = 820. In C1 the species line sits at 40 px on baseline 330 and the bead count at 72 px on baseline 440. They appear at frames 2,520 and 2,550. In C2 the first row lands at 2,700 and the second at 2,745, with labels at baselines 300 and 560 and circles centered on y = 400 and 670. Give each circle a radius of 6 × √n px for n molecules, in STRAW with an EDGE outline, 24 px apart. The sizes are 84, 82, 41, 32 and 31, then 115, 79 and 77. “Equilibrium unverified” appears at 2,790. In C3 map a rate `v` to x = 820 + 12 × `v`. Bars span y = 400–460 and 580–640 and end at x = 913.3 and 1,462.6, with each row label just above its bar and the unit line at baseline 300. They grow over 2,890–2,926 with one shared scale factor. Print the rates at 60 px on frame 2,926, right-aligned at x = 1,824.

**D · Membrane.** D1 reuses A1’s map, paths and labels. Put “Constraints” at 32 px in MUTED under the update tile, baseline 640. The two round trips run over 3,090–3,210 with 24-frame legs. In D2 the tile slides over 3,243–3,279 and the label fades with it. This one word is the film’s only mention of constraints. Show no triangle, virtual site or membrane close-up. D3 maps a rate `v` to x = 720 + 12 × `v`, with bars at y = 420–500 and 680–760 ending at x = 861.6 and 864.3 for stock and 1,334.2 and 1,350.5 for SC13. They grow over 3,400–3,436. Row names sit at x = 96 and the unit line at x = 720, baseline 320. Print the ranges at 72 px, right-aligned at x = 1,824. D4 puts zero at x = 1,000 with 600 px per unit, and rows at y = 450 and 660. The column head sits at x = 640, baseline 310. The legend and unit share baseline 890. Dots have a 12 px radius. Stock is a hollow SLATE ring. SC13 is filled TERRA. Print the stock slope above its dot and the patch slope below. Centers fall at x = 1,359.3 and 1,373.5 for Water_v4 and at 733.2 and 1,312.4 for SURF1319. Leave the Water_v4 dots overlapping. The Water_v4 pair lands at 3,615, the SURF1319 stock dot at 3,660, the patch dot at 3,705 and “Opposite signs” at 3,735.

**E · Survey.** In E1 place the deposited cell in x = 96–736, y = 246–886 and the line at x = 820. From E2 the GPU names sit at x = 96 at 40 px. Bars share a zero at x = 420 with 7 px per µs/day. Each row stacks a 28 px SLATE bar over a 28 px TERRA bar. Print both rates at 44 px on the row’s center line, right-aligned at x = 1,250 and 1,400 under “Stock” and “Patch”. Print the paired estimates at 40 px, right-aligned at x = 1,824. Put the limit at 40 px, baseline 840.

| Row | Bars at y | Stock µs/day | Patch µs/day | Stock end x | Patch end x | Lands at frame |
|---|---|---:|---:|---:|---:|---:|
| RTX 4090 | 316–344, 350–378 | 9.42 | 79.05 | 486.0 | 973.3 | 4,130 |
| RTX 5090 | 406–434, 440–468 | 8.31 | 92.77 | 478.2 | 1,069.4 | 4,190 |
| RTX 3090 | 566–594, 600–628 | 6.63 | 38.36 | 466.4 | 688.6 | 4,320 |
| H100 NVL | 656–684, 690–718 | 11.23 | 58.22 | 498.6 | 827.5 | 4,375 |

Each row’s two bars grow for 30 frames with one shared scale factor and the rates land with them. “Same board” sits above the first two rows at baseline 290 and “Different hosts” above the last two at baseline 540. “Median µs/day” sits at x = 420 on the first of those baselines, with “95% interval” right-aligned at x = 1,824. In E4 the two intervals land at frames 4,449 and 4,485 and the limit at 4,530. Give the different-host rows no ratio. Never tween a GPU name, bar or number into another result.

## Evidence for the edit

<details>
<summary>Stock behavior and the example schedule</summary>

- **A1–A2.** Force offload and GPU-resident update are alternatives in stock 2026.4. V4’s stock references still apply.
- **A3.** The host starts every stock step. With stock CUDA graphs an eligible step replays one captured graph. Graph capture resets on search and virial steps. See the [stock path audit](../../notes/astra_gpu_pipeline.md).
- **A4.** The same audit reads the 2026.4 MD loop for the neutral micelle input, where GPU update is active. With `nstpcouple = 5` and `nsttcouple = 10`, the pressure step and the step before it need velocities at the host, and the pressure step also needs the virial. That gives 20 of 50 steps. The [engineering guide](ENGINE.md#a-step-in-stock-gromacs) says the same in prose. On the step before a pressure step only velocities travel. Draw the same round trip for both and say so in the transcript. If a fresh reading of `md.cpp` disagrees, mark the pressure steps only, print 10 and change the A4 headline to “Every 5 steps”.
- **A5.** Stock rebuilds the outer list on the host. The [CPU timer table](ENGINE.md#what-the-cpu-timers-cover) carries the host search cost for both systems. Show no cost in the film.
- **Schedule.** The cadence is the SC13 schedule for 50-step inputs: `nstlist 50`, `nsttcouple 10`, `nstpcouple 5`, with the inner list refreshed every 10 steps. The two [1 µs rows](../../results/public_val_s6_20261219/segments/segments.tsv) log `native_nstlist=50` and `native_prune=10`. Other inputs use other cadences. Keep “example schedule” on screen.
- **A6.** Trips in steps 0–9 follow from the schedule: one search at step 0 and coupling at steps 0, 4, 5 and 9. Launches are not counted as trips.

</details>

<details>
<summary>Faster Dynamics changes</summary>

- **B1–B5.** Follow the [SC13 patch](../../patches/gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch) through `scheduleFor`, `list.rebuild`, `list.prune`, `forkEvent`, `joinEvent.wait` and the update and coupling kernels, as in V4. The [supported inputs](ENGINE.md#which-build-applies) are selected neutral Martini 3 runs on one NVIDIA GPU.
- **B3 and B6.** `buildEpochPlan` makes one block per search period. `canGraphWholeEpoch` allows a whole-block graph only without a first step, a last step or mid-block output. `cudaGraphLaunch` replays it. The film shows one eligible interior block. Say so in the transcript.
- **B4.** Stock prunes lists too. The patch couples a GPU search to compact rows. Claim a shorter list for the force kernel and nothing about stock.
- **B5.** The join is required. Overlap depends on the path and the step. Do not imply stock always runs the two in series.
- **B7.** Output needs the pre-update state in original particle order. Scheduled output is far rarer than one block.

</details>

<details>
<summary>Application and survey numbers</summary>

**Mixture.** The [neutral pilot](../../results/astra_s2/public/binary2_pilot_20261219/summary.json) has 89,194 beads and one 350 ns trajectory on V71.3. Aggregate sizes at the 0.60 nm contact cutoff were 84, 82, 41, 32 and 31 at 250 ns and 115, 79 and 77 at 350 ns. The [timing record](../../results/public_binary2_stock_20261219/rates.tsv) gives 7,774.478 and 53,549.426 ns/day on one RTX 4080 SUPER. The stock rate covers 490,000 steps, 9.8 ns. The stock control ended with `stabilized=false`. Show both rates and no speedup.

**Membrane.** Stock 2026.4 rejects GPU update for triangular constraints and virtual sites, and `mdrun` reported both on the 1×1 membrane. See the [stock path audit](../../notes/astra_gpu_pipeline.md). The SC13 patch admits a semi-isotropic input only with constraints, through `constrained == !isotropic` in `optionsFor`. **Verified directly in all 6/6 archived M2 A2 stock `2026.4` logs (`core.A2.D01..D03.NPT.20fs.{S,L}`):** every segment logs `"PP task will update and constrain coordinates on the CPU"` and `"1152 constraints are involved in constraint triangles"`. Therefore **D1 and D2 are confirmed and retained** (with the single word `"Constraints"` in D1). D3 uses the [M2 runs](../../results/public_val_s6_20261219/legs_all_55.tsv) for A2 on one RTX 4090. Stock pools S and L and spans 11.7976–12.0233 µs/day. SC13 P4 spans 51.1816–52.5407. D4 uses [the comparison table](../../results/public_val_s6_20261219/m1r_vs_ref.tsv), quantity `Conserved En. b m1r_log vs ref_log`, window `drift_2ns_1us_1ns_grid`. The reference is archived stock 2025.4. Mean area per lipid differed by +0.002% and +0.020% over the same window. The [sensitivity analysis](DRIFT.md#22-bilayers) gives +0.0184 for SURF1319. Penetration and chain order remain open. Keep these three facts in the transcript.

**Survey.** Use [the four-model summary](../../results/public_4arch_stock_20261219/stock_vs_patched_4arch_comparison.json), `speed`, `system=B`, and divide the medians by 1,000. All four `stock_winner` strings contain `_ugpu_`. The RTX 4090 and RTX 5090 rows used the same board for both engines. The RTX 3090 and H100 NVL rows used a different stock host. The [paired estimates](../../release/figures/measured.csv) are 8.25496× [7.87052, 8.65818] and 11.16281× [10.97141, 11.35755]. They are geometric means of six within-block ratios. Dividing the medians gives a different number. All eight complete cells are labeled timing only.

**Type.** Liberation Sans has no superscript minus. Set each exponent as a raised −1 at 60% size. Check µ, ×, −, → and the range dashes in the encoded file.

</details>

<details>
<summary>Suggested caption beneath the player</summary>

> Stock GROMACS already runs forces on the GPU, and often the update too. What still sends a simulation back to the CPU? In one example schedule the CPU launches all 50 steps, pressure control needs it on 20 and the neighbor search on 1. Faster Dynamics moves the search and the coupling onto the GPU and submits the whole block with one launch. Motion in the diagram is schematic and measures nothing.
>
> The examples cover a neutral surfactant mixture and two larger membranes. Stock keeps the membrane update on the CPU because of its constraints. The current experimental patch is V71.4-SC13. The mixture pilot and the four-GPU survey used an earlier build, V71.3. Only the RTX 4090 and RTX 5090 comparisons used the same board for both engines. These comparisons measure speed. General production equivalence remains unverified.

[How it works](ENGINE.md) · [Surfactant pilot](SOLUBILIZATION.md) · [Membrane checks](DRIFT.md) · [Rates and pairing](AUDIT.md#single-gpu-throughput) · [Scope](ENGINE.md#which-build-applies)

</details>

## Release checks for the editor

- [ ] Check 24 beats, 4,680 frames and five sections. Frame 0 is a complete poster. No molecule, system name or timing appears before frame 2,490. All four GPU rows hold from 4,538 to the end.
- [ ] Freeze the chart at 915 and at 2,370. The first reads 50, 20 and 1. The second reads 50 → 1, 20 → 0 and 1 → 0, with one solid tick left in the launch row.
- [ ] Step through A6 and B6. A6 shows five trips, at steps 0, 0, 4, 5 and 9. In B6 the square stays inside the GPU lane.
- [ ] Count the text after export. No beat adds more than 26 items and no frame holds more than 48. No tally counts down. No bar pair loses its ratio while it grows.
- [ ] Measure motion with V3’s threshold of 12/255. Aim for 58–65% changed frames. No still longer than five seconds before the final hold. Add no jitter to reach the figure.
- [ ] Watch muted at 960 × 540 and 640 × 360 with controls visible. Tile labels and tallies must read at both sizes. Watch once in grayscale. Solid and hollow chart marks must stay distinct.
- [ ] Show the silent cut once to five fresh viewers. Ask what stock already runs on the GPU, which three jobs still needed the CPU, how often each came up, what the CPU still does and which GPUs had paired controls. Four of five should answer each. If viewers credit SC13 with the survey speedups, strengthen the fixed line and test again.
- [ ] Deliver the versioned MP4, a contact sheet with one settled frame per beat, a transition sheet for A4–A6 and B1–B6, a beat-timed transcript and the motion and readability results. Preserve earlier cuts.
