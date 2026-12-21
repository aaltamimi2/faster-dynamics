# Faster Dynamics for GROMACS · Architecture video V7

**Director’s brief · 20 December 2026**

## Cut sheet

**Master** · 1920 × 1080 · 30 fps · 5,220 frames · 2:54 · silent · 5 sections · 26 beats.

### A · Stock GROMACS (CPU + GPU)

Frames 0–1,200 · Fixed line: Stock GROMACS 2026.4 · CPU + GPU split

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| A1 | 0–210 | 00:00.0 | How does stock split a step across CPU and GPU? | CPU<br>PCIe<br>GPU<br>Update<br>Pair and bonded forces<br>Positions<br>Forces | 26 | Identical to V6. |
| A2 | 210–360 | 00:07.0 | Stock can keep the update on the GPU | | 8 | Identical to V6. |
| A3 | 360–540 | 00:12.0 | The CPU still launches every step | Launch<br>50 steps · example schedule<br>CPU steps<br>Launch<br>50 | 15 | Identical to V6. |
| A4 | 540–735 | 00:18.0 | Twice every 5 steps, pressure control needs the CPU | Coupling<br>Velocities<br>Scaling<br>Coupling<br>20 | 14 | Identical to V6. |
| A5 | 735–915 | 00:24.5 | Every 50 steps, the neighbor search needs the CPU | Neighbor search<br>Positions<br>List<br>Search<br>1 | 15 | Identical to V6. |
| A6 | 915–1,200 | 00:30.5 | Ten stock steps · CPU + GPU · five trips | | 7 | Identical to V6. |

### B · Faster Dynamics (GPU-Only Loop)

Frames 1,200–2,490 · Fixed line: Faster Dynamics · GPU-only loop · V71.4-SC13 · neutral Martini 3

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| B1 | 1,200–1,380 | 00:40.0 | The neighbor search moves to the GPU | 0 | 16 | Identical to V6. |
| B2 | 1,380–1,560 | 00:46.0 | Temperature and pressure control move to the GPU | 0 | 9 | Identical to V6. |
| B3 | 1,560–1,740 | 00:52.0 | One launch now covers all 50 GPU-only steps | One CUDA graph<br>1 | 12 | Identical to V6. |
| B4 | 1,740–1,950 | 00:58.0 | A shorter list feeds the forces | Outer list<br>Inner list<br>1.1 nm cutoff | 13 | Identical to V6. |
| B5 | 1,950–2,130 | 01:05.0 | Pair and bonded forces run side by side | Pair forces<br>Bonded forces | 12 | Identical to V6. |
| B6 | 2,130–2,370 | 01:11.0 | Same ten steps · GPU only · then all 50 | | 8 | Identical to V6. |
| B7 | 2,370–2,490 | 01:19.0 | The CPU keeps only setup and output | Setup<br>Scheduled output | 10 | Identical to V6. |

### C · Surfactants

Frames 2,490–3,060 · Fixed line: Neutral surfactants · stock GROMACS vs patch

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| C1 | 2,490–2,685 | 01:23.0 | Surfactant systems on the GPU loop | 20 pure surfactants · binary pairs<br>67k–92k beads<br>Neutral Martini 3 · reaction-field<br>Schematic | 23 | Keep exact V6 periodic schematic box on left; update scope to full 20-surfactant + binary nonionic RF benchmark. |
| C2 | 2,685–2,850 | 01:29.5 | Zero engine bias across 20 surfactants | Packing parameter P<br>Stock P<br>Patched P<br>0.2<br>0.5<br>0.7<br>Mean ΔP (16 non-flip)<br>+0.0018<br>Median \|ΔP\|<br>0.0198<br>Seed noise σ<br>0.0245<br>16 matched<br>4 seed flips | 31 | Replace old merging-circles slide with real 20-system Patched P vs Stock P parity scatter from bench20 (16 matched TERRA points hugging y=x inside ±2σ band; 4 single-seed morphology flips in GOLD/SLATE rings). |
| C3 | 2,850–3,060 | 01:35.0 | 9.1× faster across 20 surfactants | RTX 4090 · median µs/day (20 systems)<br>Stock 2026.4<br>9.14<br>Faster Dynamics<br>83.87<br>8.6×–9.7× · range 61.5–89.1 vs 7.0–9.3 µs/day | 23 | Clean µs/day bar chart across all 20 bench20 systems on RTX 4090; no ns duration clutter; emphasize throughput speedup. |

### D · Membrane

Frames 3,060–4,395 · Fixed line: Skin-lipid membranes · V71.4-SC13

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| D1 | 3,060–3,300 | 01:42.0 | A skin-lipid membrane | Schematic<br>Lipids · cholesterol · water<br>20,540 beads<br>384 cholesterols<br>1,152 constraints<br>1,920 virtual sites | 18 | Same equilibrated bilayer visual as V6; drop 2×2 internal lingo and replace Water_v4 cell with Schematic. |
| D2 | 3,300–3,465 | 01:50.0 | Stock updates this membrane on the CPU | Triangles · virtual sites | 10 | Identical to V6. |
| D3 | 3,465–3,600 | 01:55.5 | Faster Dynamics keeps the whole loop GPU-only | | 7 | Identical to V6. |
| D4 | 3,600–3,900 | 02:00.0 | Moving virtual sites to the GPU | 1 GPU thread per triangle · in registers<br>1 · Spread<br>Forces → parents<br>2 · Constrain<br>Leap-frog + LINCS<br>3 · Rebuild<br>Via cross product | 26 | Identical to V6. |
| D5 | 3,900–4,095 | 02:10.0 | Membrane throughput on one RTX 4090 | 20,540 beads · µs/day<br>Stock 2026.4<br>11.8–12.0<br>Faster Dynamics<br>51.2–52.5 | 15 | Clean µs/day range bars on one RTX 4090 without ns duration clutter. |
| D6 | 4,095–4,395 | 02:16.5 | Nonionic RF runs pass across the board | 20 pure surfactants<br>Mean ΔP +0.0018 · ΔBox ≤ 0.007% · ΔU ≤ 0.041%<br>33 neutral binary mixtures<br>ΔDensity −0.012% · ΔU +0.010% · 0 warnings<br>Two 1 µs skin-lipid membranes<br>Area per lipid +0.002% and +0.020% vs stock<br>PASS<br>Zero overflows · zero nonfinite steps · neutral Martini 3 reaction-field | 43 | Clean 3-row nonionic RF validation pass scorecard replacing Opposite signs; zero mention of charge or future work. |

### E · Benchmarks

Frames 4,395–5,220 · Fixed line: Earlier V71.3 survey · Stock CPU+GPU vs Patch GPU-only · neutral micelles

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| E1 | 4,395–4,605 | 02:26.5 | One benchmark on four GPU models | Stock still needs CPU launches and coupling | 23 | Identical to V6. |
| E2 | 4,605–4,800 | 02:33.5 | | Same board<br>Median µs/day<br>Stock<br>Patch<br>RTX 4090<br>9.42<br>79.05<br>RTX 5090<br>8.31<br>92.77 | 14 | Identical to V6. |
| E3 | 4,800–4,965 | 02:40.0 | | Different hosts<br>RTX 3090<br>6.63<br>38.36<br>H100 NVL<br>11.23<br>58.22 | 10 | Identical to V6. |
| E4 | 4,965–5,220 | 02:45.5 | Same-board paired speedups | 95% interval<br>8.3× [7.9–8.7]<br>11.2× [11.0–11.4]<br>Neutral Martini 3 reaction-field · zero engine bias · zero overflows | 18 | Hold all four rows byte-identical from 5,078 through 5,219; clean scope line matching verified nonionic RF status. |
