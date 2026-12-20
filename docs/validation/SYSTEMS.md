[Faster Dynamics](../../README.md) / [Benchmarks](README.md) / Systems

# What was simulated

Each cell includes every solvent bead and counterion. Use the printed box lengths to compare sizes because the three views have different scales.

[A · Skin lipids](#a--skin-lipid-bilayer) · [B · Neutral micelles](#b--neutral-micelles) · [C · Ionic micelles](#c--ionic-micelles)

<picture>
  <source media="(max-width: 660px)" srcset="figures/systems-narrow.png">
  <img src="figures/systems.png" alt="At 100 ns the bilayer has 5,259 sites and the neutral surfactant box has 67,566. The ionic box at 20 ns includes 90,483 sites, with 578 chloride counterions. Each cell includes all water beads.">
</picture>

These [deposited frames](../../results/public_samples_abc/) show individual trajectories. A is the earlier 1×1 bilayer. The 2×2 study did not deposit coordinates.

<details>
<summary>Composition and box lengths</summary>

| System | Contents of one box | Total sites | Final box lengths, nm | Recorded interval |
|---|---|---:|---|---:|
| A · Stratum corneum | 96 ceramides, 96 cholesterol, 96 neutral fatty acids, 2,475 W | 5,259 | 6.967 × 6.967 × 11.149 | 0–100 ns |
| B · Neutral surfactant | 217 SURF1268, 65,179 W | 67,566 | 20.060 × 20.060 × 20.060 | 0–100 ns |
| C · Ionic surfactant | 289 SURF762, 578 chloride, 85,570 W | 90,483 | 21.995 × 21.995 × 21.995 | 0–20 ns |

Counts include virtual sites. Pale blue dots show water. Solid edges face the viewer and dashed edges lie behind the contents. These examples represent neither average structures nor a random sample of the 20-system screen.

</details>

## What changes over a trajectory

A and B show V71.3 through 100 ns. C shows C04-D through 20 ns. Water is hidden. C04-D failed synthetic drift and restart checks.

[A · Skin lipids](#a--skin-lipid-bilayer) · [B · Neutral micelles](#b--neutral-micelles) · [C · Ionic micelles](#c--ionic-micelles)

<picture>
  <source media="(max-width: 660px)" srcset="figures/timepoints-narrow.png">
  <img src="figures/timepoints.png" alt="First, midpoint and final saved frames for each full cell, with water hidden. The neutral series cover 0, 50 and 100 ns. The ionic series covers 0, 10 and 20 ns. Camera angles stay fixed within each series.">
</picture>

Each series keeps the camera and fractional origin fixed as its box evolves. The first saved frames of B and C already contain aggregates. Overlap in a projection cannot establish a merger, equilibration or a rate.

### A · Skin lipid bilayer

The membrane contains 96 ceramides, 96 cholesterol molecules and 96 fatty acids. Pressure coupling lets the membrane plane and the normal respond separately. Check area per lipid, thickness, chain order and cholesterol tilt. An average temperature can hide uneven heating between lipids and water.

<details>
<summary>Lipids and temperature groups</summary>

Each XCER ceramide has 13 sites, each cholesterol nine and each protonated lignoceric acid seven. The 2,784 lipid sites form the membrane. **Warm gray** marks the hydrocarbon regions. **Slate blue** marks ceramide and acid head sites COH, OH1, AM2 and COOH. **Gold** marks all cholesterol sites, including virtual sites. The long axis is normal to the membrane.

Two temperature groups separate lipids from water. Semi-isotropic pressure coupling allows the lateral area and normal dimension to respond differently. Inspect area per lipid and its variance, thickness, chain order, cholesterol orientation and temperature partition. An average temperature alone can conceal uneven heating.

</details>

[Topology](../../benchmarks/sc_membrane_1x1_cg/system.top) · [Reference settings](../../benchmarks/sc_membrane_1x1_cg/mdp/05_prod_unrestr.mdp) · [Coordinate, trajectory and energy files](../../results/public_samples_abc/system_A_sc_membrane_cg/)

### B · Neutral micelles

Water accounts for 96.47% of the sites. All 11 sites on each SURF1268 molecule have zero charge. A single fusion can change the largest aggregate and the free-monomer fraction even when local radial distributions look similar. A rate estimate needs full trajectories and independent starts.

<details>
<summary>SURF1268 head and tail</summary>

Each SURF1268 molecule has four hydrocarbon sites C01–C04 in **warm gray**, six E05–E10 sites in **slate blue** and a terminal P11 in **pale green**. All 11 sites carry zero charge. Solvent occupies 96.47% of the bead count. This makes the water-dominated pair calculation a large part of each step.

</details>

[Topology](../../benchmarks/sp2_surf1268_rf/surf/SURF1268.itp) · [Reference settings](../../benchmarks/sp2_surf1268_rf/prod.mdp) · [Coordinate, trajectory and energy files](../../results/public_samples_abc/system_B_sp2_surf1268_rf/)

### C · Ionic micelles

Two positive sites per SURF762 molecule and 578 chloride ions give zero net charge. The input requests PME. The recorded C04-D trajectory used [sparse Ewald](ENGINE.md#how-c03-computes-electrostatics). Check counterion association, headgroup correlations, forces, virial and both parts of the electrostatic energy alongside aggregation.

<details>
<summary>SURF762 charges and tails</summary>

Each SURF762 molecule contains 15 sites. The two **terracotta** sites Q05 and Q10 each carry +1 elementary charge. **Slate blue** identifies the linker sites R07, R08, R15, C06 and C09. **Warm gray** marks the tails. The **navy** chloride ions balance the +578 total charge on the surfactants.

</details>

[Topology](../../benchmarks/sp2_surf762_pme/surf/SURF762.itp) · [Reference settings](../../benchmarks/sp2_surf762_pme/prod.mdp) · [Coordinate, trajectory and energy files](../../results/public_samples_abc/system_C_sp2_surf762_pme/)

## Additional neutral controls

<picture>
  <source media="(max-width: 660px)" srcset="figures/fixtures-narrow.png">
  <img src="figures/fixtures.png" alt="Before equilibration the water and DMSO fixtures each have 32,768 beads. The branched Y8 fixture has 49,152. Each cell uses its measured seed-317101 box lengths.">
</picture>

These are [generated starting coordinates](../../validation/inputs/build_cg_fixtures.py) for water, DMSO and synthetic Y8, using seed 317101. They illustrate the speed-suite compositions before equilibration. Their identity with a specific production TPR is unverified.

The initial water density of 997 kg/m³ was an input choice. The [mixture densities](DRIFT.md#temperature-pressure-and-density) cannot establish equilibrated bulk-water density.

<details>
<summary>Control mixtures and density</summary>

*The renderings show full initial periodic cells.* **w** *Water sites appear in pale blue.* **m** *Gold marks both sites of each DMSO molecule.* **y** *Slate blue marks the polar sites and warm gray the tails of Y8.*

| ID | Composition | Sites | Initial density, kg/m³ | Purpose |
|---|---|---:|---:|---|
| W32768 | 32,768 Martini water beads | 32,768 | 997.00 | Test the large-list threshold and pure-water behavior. |
| M | 1,024 two-site DMSO plus 30,720 W | 32,768 | 749.06 | Hold site count fixed while adding bonds and a second species. |
| Y | 256 eight-site Y8 plus 47,104 W | 49,152 | 749.06 | Test a branched topology and new packing. Y8 is synthetic. |

M and Y start with box lengths enlarged by 10% relative to the reference packing. Their lower initial densities follow from the larger volume.

</details>

## Which records belong together

The full GRO files include water. The B and C trajectories store only `NONWATER`, so use their matching reduced structures for trajectory analysis. Energy normalization uses the full site count.

The [sample description](../../results/public_samples_abc/README.md) reports 21 ns for C. The final saved energy and trajectory frames are at step 1,000,000, or **20.000 ns**. The plots end there.

<details>
<summary>Run IDs and matching files</summary>

| Sample and run identifier | Energy samples | Coordinate frames | Matched structure for the trajectory |
|---|---|---|---|
| A · V71.3 P4 · `ensemble.R1.A.01.04.P4.1g` | 1,001 every 100 ps | 201 every 500 ps | `system_A_100ns.gro`, 5,259 sites |
| B · V71.3 P10 · `ensemble.R1.B.01.01.P10.1g` | 201 every 500 ps | 501 every 200 ps | `system_B_100ns_nonwater.gro`, 2,387 sites |
| C · C04-D · `C04D-03r/trials/1-C04D` | 41 every 500 ps | 101 every 200 ps | `system_C_21ns_nonwater.gro`, 4,913 sites |

The two neutral records correspond to valid ensemble rows in the [ledger](../../release/ledger.csv). C comes from the separate [charged diagnostics](../../results/astra_s2/public/c04d_pme_20261219/summary.json).

All three inputs use a 20 fs step, 1.1 nm real-space cutoffs, V-rescale and C-rescale, with a 1 bar target. A targets 303.15 K and uses a 25-step outer list. B and C target 300 K with isotropic pressure coupling and a 50-step outer list. Reference MDPs can specify different default lengths from the executed runs.

</details>

## How the views were made

Each box uses an orthographic projection. The endpoint view retains solvent. The optional close-ups below select a single component for each micelle system and hide water and ions.

<details>
<summary>Cameras and box boundaries</summary>

For B and C the whole-box renderer takes the largest projected gap in the endpoint surfactant coordinates along each axis and places the periodic boundary at its midpoint. It applies that one fractional translation to **every** site, including all water and ions, before wrapping the coordinates into the primary cell. A keeps its original origin. Each trajectory series uses the same fractional shift for all three times. An orthographic camera projects the eight measured box corners. Three dashed edges meet at the farthest vertex. The other nine edges are solid. Solutes occlude one another by their front depth. At the endpoints, opaque water dots sit behind the solutes. A fixed upper-left light direction selects flat tones. Display radii and water dot sizes serve only to make the sites legible.

[Camera and origin values](data/views.csv) · [Whole-box renderer](tools/boxes.py) · [Frame checks](tools/frames.py)

</details>

<details>
<summary>Optional molecular close-ups</summary>

<picture>
  <source media="(max-width: 660px)" srcset="figures/closeups-narrow.png">
  <img src="figures/closeups.png" alt="Endpoint detail of the 288 lipids in A, 146 surfactants from one component in B and 31 from one component in C. Each panel has its own 1 nm bar. Water and chloride are hidden.">
</picture>

These close-ups show all 288 lipids in A and one selected component in each surfactant system. For B and C the renderer joins molecules if any pair of designated tail beads lies within 0.60 nm using minimum-image distances. It unwraps the largest connected component by propagating periodic shifts along the contact graph. B uses sites 1–4. C uses 1–4 and 11–14. The display omits ions and water. The component sizes depend on the selection and on the single recorded time.

[Exact molecule indices](data/closeup-selection.csv) · [Rendering and selection code](tools/systems.py)

</details>

[Engine changes](ENGINE.md) · [Energy measurements](DRIFT.md) · [Reproduce the figures](REPRODUCE.md)
