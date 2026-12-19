# Representative Public Samples for Systems A, B, and C

Lightweight representative post-simulation coordinate (`.gro`), compressed trajectory (`.xtc`), and raw energy (`.edr`) files extracted from our verified patched-engine runs for visualization and independent energy/drift inspection.

Matching force-field parameters, topologies, and `.mdp` files live in `benchmarks/sc_membrane_1x1_cg/`, `benchmarks/sp2_surf1268_rf/`, and `benchmarks/sp2_surf762_pme/`. (Binary `.tpr` files are omitted to keep the repository lightweight and version-independent; `.gro` + `.xtc` + `.edr` load directly in VMD, PyMOL, ChimeraX, MDAnalysis, `pyedr`/`panedr`, and `gmx energy`.)

| System | Engine & Run Provenance | Full Box `.gro` | Trajectory `.xtc` (matched `.gro`) | Energy `.edr` |
|---|---|---:|---|---|
| **System A** (`sc_membrane_1x1_cg`, SC lipid bilayer + W) | `V71.3` (`P4`, `100 ns`, `dt=20 fs`, `ensemble.R1.A.01.04.P4.1g`) | `system_A_100ns.gro` (`5,259` beads, `355 KB`) | `system_A_100ns.xtc` (`5,259` beads = `System`, `201` frames, `4.8 MB`; pair with `system_A_100ns.gro`) | `system_A_100ns.edr` (`1,001` frames, `564 KB`) |
| **System B** (`sp2_surf1268_rf`, neutral surfactant RF) | `V71.3` (`P10`, `100 ns`, `dt=20 fs`, `ensemble.R1.B.01.01.P10.1g`) | `system_B_100ns.gro` (`67,566` beads, `4.5 MB`) | `system_B_100ns.xtc` (`2,387` beads = `NONWATER`, `501` frames, `5.2 MB`; pair with `system_B_100ns_nonwater.gro`) | `system_B_100ns.edr` (`201` frames, `105 KB`) |
| **System C** (`sp2_surf762_pme`, charged surfactant PME) | `C04-D` (`PME`, `1.05M` steps = `21 ns` run; saved `.xtc`/`.edr` end at `20.0 ns`, `dt=20 fs`, `C04D-03r/trials/1-C04D`) | `system_C_21ns.gro` (`90,483` beads, `6.0 MB`) | `system_C_21ns.xtc` (`4,913` beads = `NONWATER`, `2.2 MB`, `0–20 ns`; pair with `system_C_21ns_nonwater.gro`) | `system_C_21ns.edr` (`41` frames, `0–20 ns`, `23 KB`) |

### Loading Note for Systems B & C
Systems B and C write `compressed-x-grps = NONWATER` (surfactant + counterions, excluding Martini `W` water beads) to `.xtc`. Pair `system_B_100ns.xtc` with `system_B_100ns_nonwater.gro` (`2,387` beads) and `system_C_21ns.xtc` with `system_C_21ns_nonwater.gro` (`4,913` beads) for exact atom-count alignment in VMD / MDAnalysis, or open `system_B_100ns.gro` / `system_C_21ns.gro` for full-box solvent snapshots.
