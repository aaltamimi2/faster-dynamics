# Faster Dynamics for GROMACS · Architecture video V6

**Director’s brief · 19 December 2026** · [V5](ARCHITECTURE-VIDEO-V5.md) · [V4](ARCHITECTURE-VIDEO-V4.md) · [V3](ARCHITECTURE-VIDEO-V3.md) · [Engineering guide](ENGINE.md)

**Keep V5 intact, with only two targeted additions in Section D (Membrane):** (1) open Section D at `01:42` by showing the **actual equilibrated `2×2` stratum corneum membrane cell** (`Water_v4`, `20,540` beads, `384` cholesterols highlighted in `GOLD`) to clarify the transition from the surfactant mixture, and (2) add a crisp **algorithmic description of how nonlinear `VS3OUT` virtual sites (and their cholesterol parent triangles) were moved from CPU to GPU** inside a detail stage tied directly to the GPU `Update` tile.

Everything else from V5 — Sections **A**, **B**, **C**, the membrane timing/drift plates (now **D5–D6**), and all of Section **E** (`Same-board paired speedups`, four-GPU closing chart, qualifiers, and holds) — stays unchanged.

## What changes from V5

| | V5 | V6 |
|---|---|---|
| Transition at `01:42` (Section D opening) | `D1` jumps directly from the `C3` surfactant mixture bars back to the abstract CPU/PCIe/GPU map with `"Constraints"`. | New **`D1`** (`01:42.0–01:50.0`) shows the **actual `2×2` `Water_v4` stratum corneum bilayer cell** (`20,540` beads, `384` gold cholesterols with dark center marks, `1,152` triangle constraints, `1,920` virtual sites) before returning to the map in `D2` (`"Triangles · virtual sites"`). |
| Virtual-site GPU offload algorithm | V5 explicitly omitted triangles and virtual sites (`D1` showed only `"Constraints"`). | New **`D4`** (`02:00.0–02:10.0`) opens a `WHITE` detail stage over CPU+PCIe tied at `y = 562` to GPU `Update` (same grammar as `B4`), animating how **one GPU thread per cholesterol triangle in registers** runs **`1 · Spread`** (`Forces → parents` + virial), **`2 · Constrain`** (`Leap-frog + LINCS`), and **`3 · Rebuild`** (`Via cross product`, placing all 5 out-of-plane `VS3OUT` sites) while the GPU-only loop keeps lapping on the right. |
| Runtime & E4 headline | `2:36` (`4,680` frames, `24` beats); E4 headline shortened in edit to keep `48` items. | **`2:54` (`5,220` frames, `26` beats)**; `Same-board paired speedups` is locked directly in the cut sheet (`385` total new items; exact `New` column sums match script counts; zero brief-vs-render mismatch). |

**Keep verbatim from V5.** Sections `A1–A6` (`0–1,200`), `B1–B7` (`1,200–2,490`), and `C1–C3` (`2,490–3,060`) are unchanged in content, layout, copy, motion, and chart freezes (`915` and `2,370`). No molecule, system name, or timing appears before frame `2,490`. All palette tokens (`editorial.py`), typography (`Liberation Sans Regular`, `32–72 px`), lane framing (active `SLATE` CPU+GPU vs quiet dashed `PAPER` CPU + `3 px` `TERRA` GPU-only frame), build attributions (`V71.3` vs `V71.4-SC13`), and scientific caveats carry over unchanged.

## Story and timing

| Time | What the viewer learns | What stays on screen |
|---|---|---|
| 00:00–00:40 | How stock GROMACS splits a step, and what still returns to the CPU | The map, then the chart filling to 50, 20 and 1 |
| 00:40–01:23 | How Faster Dynamics removes each return | The same map and chart, one row changing per beat |
| 01:23–01:42 | That the loop runs a changing surfactant mixture | One box, its aggregates, two measured rates |
| 01:42–02:26.5 | The actual 2×2 membrane, why stock runs its update on CPU, how GPU virtual sites work, short rates and the 1 µs check | The real 2×2 bilayer cell, the map, the GPU virtual-site algorithm stage, then short rates and the 1 µs dot plot |
| 02:26.5–02:54 | How throughput compares on four GPU models | One chart that builds to four rows |

## Cut sheet

**Master** · 1920 × 1080 · 30 fps · 5,220 frames · 2:54 · silent · 5 sections · 26 beats. Count frames from zero. The out frame starts the next beat. Each line break in the copy column separates text elements. The **fixed line** is the 36 px line above the headline. It changes only with the section. The copy column lists every new text element. Map labels, chart rows and tallies persist until the direction removes them. An empty headline cell keeps the previous headline. Keep beat IDs, frame numbers and counts off screen.

### A · Stock GROMACS (CPU + GPU)

Frames 0–1,200 · Fixed line: Stock GROMACS 2026.4 · CPU + GPU split

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| A1 | 0–210 | 00:00.0 | How does stock split a step across CPU and GPU? | CPU<br>PCIe<br>GPU<br>Update<br>Pair and bonded forces<br>Positions<br>Forces | 26 | Identical to V5. Frame 0 is a finished poster of the map. Forces run on the GPU and the update on the CPU. Both lanes stay visibly active (`SLATE` CPU accent). The square makes two round trips. |
| A2 | 210–360 | 00:07.0 | Stock can keep the update on the GPU | | 8 | Identical to V5. Slide the update tile to the GPU with a slate edge. Fade the two tracks. The square now laps inside the GPU. |
| A3 | 360–540 | 00:12.0 | The CPU still launches every step | Launch<br>50 steps · example schedule<br>CPU steps<br>Launch<br>50 | 15 | Identical to V5. A hollow arrow from the Launch tile starts each lap. The chart appears. Its first row fills with 50 ticks. |
| A4 | 540–735 | 00:18.0 | Twice every 5 steps, pressure control needs the CPU | Coupling<br>Velocities<br>Scaling<br>Coupling<br>20 | 14 | Identical to V5. Trace one trip: velocities to the CPU, scaling back to the update. The second row fills with 20 marks in pairs. |
| A5 | 735–915 | 00:24.5 | Every 50 steps, the neighbor search needs the CPU | Neighbor search<br>Positions<br>List<br>Search<br>1 | 15 | Identical to V5. Trace one trip: positions to the CPU, the list back to the forces. The third row gets one mark. |
| A6 | 915–1,200 | 00:30.5 | Ten stock steps · CPU + GPU · five trips | | 7 | Identical to V5. Play steps 0–9 under a cursor. The square leaves the GPU for the search at step 0 and for coupling at steps 0, 4, 5 and 9. |

### B · Faster Dynamics (GPU-Only Loop)

Frames 1,200–2,490 · Fixed line: Faster Dynamics · GPU-only loop · V71.4-SC13 · neutral Martini 3

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| B1 | 1,200–1,380 | 00:40.0 | The neighbor search moves to the GPU | 0 | 16 | Identical to V5. Slide the search tile to the GPU with a terracotta edge. Its chart mark turns hollow. The tally reads 1 → 0. |
| B2 | 1,380–1,560 | 00:46.0 | Temperature and pressure control move to the GPU | 0 | 9 | Identical to V5. Slide the coupling tile to the GPU. Ten marks vanish and ten turn hollow. The tally reads 20 → 0. |
| B3 | 1,560–1,740 | 00:52.0 | One launch now covers all 50 GPU-only steps | One CUDA graph<br>1 | 12 | Identical to V5. Forty-nine ticks fade. A bracket spans the chart. The tally reads 50 → 1. CPU softens to quiet dashed `PAPER`; GPU gains a crisp `3 px` `TERRA` frame. |
| B4 | 1,740–1,950 | 00:58.0 | A shorter list feeds the forces | Outer list<br>Inner list<br>1.1 nm cutoff | 13 | Identical to V5. The search tile opens onto the detail stage. Three rings, no scale. Four sage refresh marks land on the chart. |
| B5 | 1,950–2,130 | 01:05.0 | Pair and bonded forces run side by side | Pair forces<br>Bonded forces | 12 | Identical to V5. Split the force tile. On one slow lap the square divides, the early half waits at the join and the two merge before the update. |
| B6 | 2,130–2,370 | 01:11.0 | Same ten steps · GPU only · then all 50 | | 8 | Identical to V5. One launch. Steps 0–9 at the pace of A6, with zero CPU trips (PCIe stays empty, GPU framed in `TERRA`). Then steps 10–49 at speed. |
| B7 | 2,370–2,490 | 01:19.0 | The CPU keeps only setup and output | Setup<br>Scheduled output | 10 | Identical to V5. Two host tiles appear. One solid arrow copies a snapshot to the output tile. The GPU-only loop keeps running. |

### C · Solubilization

Frames 2,490–3,060 · Fixed line: Solubilization pilot · earlier build V71.3

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| C1 | 2,490–2,685 | 01:23.0 | A surfactant mixture on the GPU loop | SURF1345 + SURF1369<br>89,194 beads<br>Schematic | 17 | Identical to V5. Match the GPU search tile to a full periodic box with water and two surfactant colors. |
| C2 | 2,685–2,850 | 01:29.5 | Its aggregates were still merging | 250 ns · 5 aggregates<br>350 ns · 3 aggregates<br>Equilibrium unverified | 15 | Identical to V5. Two rows of circles beside the box, sized by molecule count. Draw no path between the rows. |
| C3 | 2,850–3,060 | 01:35.0 | One pilot, unequal timing windows | RTX 4080 SUPER · µs/day<br>Stock 2026.4 · 9.8 ns<br>7.77<br>V71.3 pilot · 350 ns<br>53.55 | 19 | Identical to V5. Replace the circles with two bars on a shared zero. Both grow together in true proportion. Print no ratio. |

### D · Membrane

Frames 3,060–4,395 · Fixed line: 2×2 membranes · V71.4-SC13

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| D1 | 3,060–3,300 | 01:42.0 | A 2×2 skin-lipid membrane | Water_v4 cell<br>Lipids · cholesterol · water<br>20,540 beads<br>384 cholesterols<br>1,152 constraints<br>1,920 virtual sites | 21 | **NEW.** Dissolve cleanly from C3 into the actual equilibrated `Water_v4` 2×2 stratum corneum bilayer cell (`13.79 × 13.79 × 11.03 nm`, all `20,540` beads, zero dropped particles, `GOLD` cholesterol with dark `EDGE` center dot, `SLATE` heads, `STONE` tails, `MIST` water) on the left with inline swatch and counts on the right. |
| D2 | 3,300–3,465 | 01:50.0 | Stock updates this membrane on the CPU | Triangles · virtual sites | 10 | Dissolve to the A1 map (active `CPU + GPU` split). Two round trips over `3,330–3,450`. One small `MUTED` label under CPU `Update` names both stock blockers verified in the `Water_v4` & M2 A2 stock logs. |
| D3 | 3,465–3,600 | 01:55.5 | Faster Dynamics keeps the whole loop GPU-only | | 7 | Slide `Update` to the GPU with a `TERRA` edge (`3,483–3,519`); fade the label with it. CPU quiets to dashed `PAPER`, GPU frames in `3 px` `TERRA`, the rest of the B7 GPU-only map fades in and the loop closes. |
| D4 | 3,600–3,900 | 02:00.0 | Moving virtual sites to the GPU | 1 GPU thread per triangle · in registers<br>1 · Spread<br>Forces → parents<br>2 · Constrain<br>Leap-frog + LINCS<br>3 · Rebuild<br>Via cross product | 26 | **NEW.** Open the `WHITE` detail stage over CPU+PCIe tied at `y = 562` to GPU `Update` (same grammar as `B4`) while the GPU-only loop keeps lapping on the right. Animate one cholesterol parent triangle (`3` `SLATE` beads) + its `5` `GOLD` `VS3OUT` virtual sites sequentially through `1 · Spread` (`TERRA` force arrows inward onto parents), `2 · Constrain` (`leap-frog` + rigid `3×3` triangle LINCS snap), and `3 · Rebuild` (`GOLD` out-of-plane cross-product construction rays). Close over `3,879–3,894`. |
| D5 | 3,900–4,095 | 02:10.0 | Short runs on one RTX 4090 | 20,540 beads · µs/day<br>Stock 2026.4 · 5 ns<br>11.8–12.0<br>SC13 · 20 ns<br>51.2–52.5 | 18 | Identical to V5 `D3` (+540 frames). Two observed ranges on a shared zero. Solid to minimum, outlined to maximum. |
| D6 | 4,095–4,395 | 02:16.5 | Two separate runs reached 1 µs | Water_v4<br>SURF1319<br>Conserved-energy slope · 2–1,000 ns<br>0<br>kJ mol⁻¹ bead⁻¹ ns⁻¹<br>Stock 2025.4<br>SC13<br>+0.5988<br>+0.6224<br>−0.4446<br>+0.5206<br>Opposite signs | 26 | Identical to V5 `D4` (+540 frames). Dot plot on one axis with zero line. Water_v4 pair overlaps; SURF1319 dots land on opposite sides of zero. |

### E · Benchmarks

Frames 4,395–5,220 · Fixed line: Earlier V71.3 survey · Stock CPU+GPU vs Patch GPU-only · neutral micelles

| Beat | Frames | Starts | Headline | New screen copy | New | Direction |
|---|---|---|---|---|---:|---|
| E1 | 4,395–4,605 | 02:26.5 | One benchmark on four GPU models | Stock still needs CPU launches and coupling | 23 | Identical to V5 `E1` (+540 frames). Show the deposited SURF1268 cell and slate mini-loop recalling A2–A6. |
| E2 | 4,605–4,800 | 02:33.5 | | Same board<br>Median µs/day<br>Stock<br>Patch<br>RTX 4090<br>9.42<br>79.05<br>RTX 5090<br>8.31<br>92.77 | 14 | Identical to V5 `E2` (+540 frames). Clear the cell. Build the chart one row at a time (`SLATE` Stock vs `TERRA` Patch). |
| E3 | 4,800–4,965 | 02:40.0 | | Different hosts<br>RTX 3090<br>6.63<br>38.36<br>H100 NVL<br>11.23<br>58.22 | 10 | Identical to V5 `E3` (+540 frames). Add the second group under its own label. Same axis, same marks. |
| E4 | 4,965–5,220 | 02:45.5 | Same-board paired speedups | 95% interval<br>8.3× [7.9–8.7]<br>11.2× [11.0–11.4]<br>Timing only · production equivalence unverified | 14 | Identical to V5 `E4` (+540 frames). Add paired estimates beside the two same-board rows only, add the limit under the chart, hold all four rows byte-identical from `5,078` through `5,219` (`142` frames). |

The film adds **385** items in 174 seconds across 26 beats. No beat adds more than **26**. No frame holds more than **48**.

## V6 Geometry, Visuals & Timing Details

All V5 coordinates, colors, typography (`32–72 px`), lanes, tiles, paths, and chart specifications remain unchanged except the following V6 updates:

| Element | V6 Specification at 1920 × 1080 |
|---|---|
| 5-segment progress rule (`y = 202`) | Proportional to the 5,220-frame section lengths (`1200 / 1290 / 570 / 1335 / 825`): `x = 96–482`, `494–909`, `921–1,104`, `1,116–1,546`, `1,558–1,824`. Active section `3 px` `INK`, rest `2 px` `RULE`. |
| 10-frame section/plate dissolves | At beat starts **`2,490` (`C1`), `3,060` (`D1`), `3,300` (`D2`), `3,900` (`D5`), `4,095` (`D6`), and `4,395` (`E1`)**. |
| **`D1` actual `2×2` membrane cell (`3,060–3,300`)** | Place the orthographic periodic box in `x = 96–736, y = 246–886` (`640 × 640`, exact same slot as `C1` and `E1`) with `"Water_v4 cell"` (`32 px` `MUTED`) centered under it at baseline `926`. Render **all `20,540` beads** from the equilibrated `systems/cs2_Water_protB_v4/npt.gro` snapshot (`13.78814 × 13.78814 × 11.02716 nm`, raw SHA-256 `a7892809ebb87276d6d6632b8390bfd007d7cfc1c23ead7f2df2859b5831e4a7`), zero dropped beads, zero per-residue recentering, using `ANGLES = (21, -11)` (horizontal bilayer with water above & below): `W` (`9,404`) in `MIST`, `XCER`/`LGA` tails in `STONE`, headgroups (`COH, OH1, AM2, COOH`) in `SLATE`, and `CHOL` (`3,456` beads / `384` molecules) in **`GOLD`** with an `EDGE` center dot (`0.25 r`) so cholesterol stays distinct in grayscale. Right-hand copy starts at `x = 820`: `Lipids · cholesterol · water` (`40 px`, baseline `320`) + `20,540 beads` (`72 px`, baseline `420`) fade in at `3,090`; a `GOLD`+dot bead swatch alongside `384 cholesterols` (`40 px`, baseline `525`) fades in at `3,130`; `1,152 constraints` (`36 px` `MUTED`, baseline `590`) and `1,920 virtual sites` (`36 px` `MUTED`, baseline `640`) fade in at `3,170`. |
| **`D2` & `D3` map (`3,300–3,600`)** | `D2` reuses `A1`'s map with `"Triangles · virtual sites"` (`32 px` `MUTED`, baseline `640`) under CPU `Update`; two round trips run over `3,330–3,450` (24-frame legs, 12-frame parks). In `D3`, `Update` slides CPU → GPU over `3,483–3,519` (`TERRA` left edge settled by `3,531`, label fades with it), CPU softens to dashed `PAPER`, GPU gains `3 px` `TERRA` frame, full B7 GPU-only map fades in and starts lapping (`3,530–3,594`). |
| **`D4` virtual-site GPU detail stage (`3,600–3,900`)** | Detail stage `x = 96–1,000, y = 232–732` (`WHITE`, `EDGE` outline — exact `B4` footprint!) eases open over `3,612–3,627`, with a horizontal connector at `y = 562` tying into the GPU `Update` tile (`x = 1,000 → 1,112`) while the GPU-only loop continues lapping cleanly on the right (`3,624–3,880`). Stage header `"1 GPU thread per triangle · in registers"` (`32 px` `MUTED`, centered at `x = 548`, baseline `278`) fades in at `3,627`. Three equal diagram panels sit across `y = 306–590` centered at `x = 256, 548, 840` (`260 × 284 px` `SURFACE` panels with `RULE` outlines, leaving `>= 31 px` clear gutters between all labels below on `WHITE`, titles at `36 px` `INK` baseline `642`, sub-labels at `32 px` `MUTED` baseline `688`):<br>1. **`1 · Spread` / `Forces → parents`** (`3,636–3,690`): Show one cholesterol's 3-bead `SLATE` parent triangle `(C1, R2, R1)` and 5 `GOLD`+dot massless `VS3OUT` beads; animate crisp `TERRA` force arrows pulling inward from the 5 virtual sites onto the 3 parent vertices while the virtual-site force rings clear (`f_v → 0`).<br>2. **Connector arrow `1 → 2`** wipes `3,690–3,698`; **`2 · Constrain` / `Leap-frog + LINCS`** (`3,698–3,756`): Animate the 3 `SLATE` parent vertices stepping from dashed ghost positions and snapping onto their 3 rigid `EDGE` triangle bond lengths in registers (highlighting the closed triangle in `STRAW`/`EDGE`).<br>3. **Connector arrow `2 → 3`** wipes `3,756–3,764`; **`3 · Rebuild` / `Via cross product`** (`3,764–3,828`): From the updated constrained triangle, draw the perpendicular cross-product normal glyph (`x_ij × x_ik`) and animate `GOLD` construction rays placing all 5 out-of-plane `VS3OUT` beads in the same periodic image for the next force step.<br>Close the detail stage over `3,879–3,894` before the 10-frame dissolve to `D5` at `3,900`. |
| **`D5`, `D6`, `E1–E4` shifted cues** | Shift all V5 cue frames in `D3` → `D5`, `D4` → `D6`, and `E1–E4` by exactly **`+540` frames**: `D5` bars grow `3,940–3,976`; `D6` dots land at `4,155 / 4,200 / 4,245 / 4,275`; `E2–E3` bars land at `4,670 / 4,730 / 4,860 / 4,915`; `E4` intervals land at `4,989` and `5,025`, limit at `5,070`, final 142-frame byte-identical hold **`5,078–5,219`**. |

## Evidence for V6 additions

- **Equilibrated `2×2` membrane (`D1`):** `systems/cs2_Water_protB_v4/npt.gro` (staged from `inputs_sc_13nm_bilayer_20261219`, raw SHA-256 `a7892809ebb87276d6d6632b8390bfd007d7cfc1c23ead7f2df2859b5831e4a7`, `13.78814 × 13.78814 × 11.02716 nm`): `20,540` beads = `384 XCER` (`4,992` beads) + `384 CHOL` (`3,456` beads) + `384 LGA` (`2,688` beads) + `9,404 W`. From `martini_v3.0.0_sterols_v1_posres.itp` and `systems/cs2_Water_protB_v4/reference_1us/prod.log`: each `CHOL` has `3` triangle constraints (`C1–R2`, `C1–R1`, `R2–R1` → `1,152` constraints in triangles) and `5` massless `VS3OUT` virtual sites (`ROH, R3, R4, R5, R6` → `1,920` `Virtual Site 3out` sites). Stock GROMACS logs `"Update groups can not be used for this system because an incompatible virtual site type is used"`, `"1152 constraints are involved in constraint triangles"`, and `"PP task will update and constrain coordinates on the CPU"`.
- **Virtual-site GPU offload algorithm (`D4`):** Directly from [patches/gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch](../../patches/gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch) (`vs3OutPos`, `vsSameImage`, `vs3OutVel`, `vs3OutSpread`, `constructVs3OutKernel`, `spreadVs3OutKernel`, `lincsTri`, `constrainedUpdateTriKernel`):
  - **Setup check:** Every virtual site must be massless, single-level (no nesting), and constructed exclusively from real atoms of a single rigid parent triangle (`C1, R2, R1`). Because triangles do not share atoms, **one GPU thread owns one cholesterol triangle and its five attached virtual sites entirely in registers** (zero inter-molecule synchronization).
  - **Stage 1 · Spread (`vs3OutSpread`):** Pull each virtual-site force `f_v` onto parent beads `(i, j, k)` using the exact cross-product Jacobian (`f_j`, `f_k`, `f_i = f_v − f_j − f_k`), accumulate the nonlinear virial correction `−½ (x_ij ⊗ f_j + x_ik ⊗ f_k − x_iv ⊗ f_v)` on virial steps, and clear `f_v = 0`.
  - **Stage 2 · Constrain (`lincsTri`):** Advance the 3 parent beads with leap-frog and solve their `3×3` triangular LINCS constraints (Neumann polynomial `P` + iterative length correction) and velocity/constraint-virial updates in registers.
  - **Stage 3 · Rebuild (`vs3OutPos` + `vsSameImage`):** Construct all 5 virtual-site positions from the updated parent triangle via `x_v = x_i + a x_ij + b x_ik + c (x_ij × x_ik)` in the same periodic image (and analytic velocities every 1,000 steps). On barostat box-scaling steps, reconstruction defers to a separate post-scaling GPU pass (`constructVs3OutKernel`) so virtual sites match the scaled box; pre-update output steps use the matching separate spread pass (`spreadVs3OutKernel`) so saved forces stay spread. Keep all of these exact details in `transcript_v6.md`.
- **All V5 evidence** for `A`, `B`, `C`, `D5–D6` (`D3–D4`), and `E` applies verbatim.

## Release checks for the editor

- [ ] Check 26 beats, 5,220 frames (`174.00 s`), five sections. Frame 0 is a complete poster. No molecule, system name or timing appears before frame 2,490. All four GPU rows hold byte-identical from `5,078` through `5,219` (`142` frames).
- [ ] Freeze the chart at `915` (`50, 20, 1`) and `2,370` (`50 → 1, 20 → 0, 1 → 0`, one solid tick left in Launch). Verify `A6` five CPU trips (`0, 0, 4, 5, 9`) and `B6` empty PCIe (`min_bus_luma >= 235`).
- [ ] Verify `D1` renders all `20,540` beads of the exact equilibrated `Water_v4` `2×2` cell (`a7892809…`, zero clipping, `GOLD`+dot cholesterol visible in grayscale) and `D4` animates all three GPU virtual-site stages (`1 · Spread`, `2 · Constrain`, `3 · Rebuild`) inside the detail stage tied at `y = 562` to GPU `Update` while the GPU-only loop keeps lapping on the right.
- [ ] Count text after export: `385` total new items, no beat adds more than `26`, no frame holds more than `48`, zero collisions/clips, minimum `32 px` type floor (`32.4 px` raised `−1` exponents in `D6`).
- [ ] Measure motion with the `12/255` pixel threshold: `58–65%` changed frames, no still longer than `5.0 s` before frame `5,078`, zero artificial jitter.
- [ ] Verify scaled playback (`960 × 540`, `640 × 360`, grayscale with controls), `2/4/5`-worker byte-identical reproducibility, privacy scan, negative tests, and preserve V1, V2, and V5 completely untouched.
- [ ] Show the silent cut once to five fresh viewers (adding one check on how virtual sites stay on the GPU: spread forces → constrain triangle → rebuild sites) using the rubric in `qa/playback_verification_v6.md`.
