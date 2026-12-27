# AA-v3 interface contract, version 2

ORION, 2026-12-24. Agreed with ATLAS (short-range forces), SOLIS (PME, coupling) and KIRA (bonded terms, constraints, topology).
The C++ half is `aa_v3_types.hpp`. If text and header differ, the header counts. Version 2 adds tilted boxes, everything else is as in version 1.

## 1. Files

| Lane | Files | Gives |
|---|---|---|
| ATLAS | `aa_v3_shd_list.cuh`, `aa_v3_solute_shd.cuh`, `aa_v3_water4_shd.cuh` | brick lists, all pair forces |
| SOLIS | `aa_v3_pme_scalable.cuh`, `aa_v3_barostat_semiiso.cuh` | PME, thermostat, barostat, removal of COM motion |
| KIRA | `aa_v3_topology_loader.hpp`, `aa_v3_bonded_ff.cuh`, `aa_v3_lincs_general.cuh`, `aa_v3_settle4.cuh` | `AaSystem`, bonded terms, update with constraints |
| ORION | `aa_v3_types.hpp`, `aa_v3_tilt.hpp` (box with a tilt), `aa_v3_engine.cuh` (step loop), `aa_v3_fp64_ref.hpp`, `tests/aa_v3_*` | shared types, order of the launches, reference, tests |

- Namespace `gmx5x::aa::v3`. Sealed AA-V2 files are included, never edited or copied.
- `src/` compiles with nvcc 12.2, C++17, for sm_70 to sm_90, without fast math, and has to give 0 warnings and 0 spills.

## 2. Units, orders, images

1. Units: nm, ps, kJ/mol, e, g/mol. Virial: Xi_ab = -1/2 sum dr_a F_b in the order xx, yy, zz, xy, xz, yz.
2. **Solute** means every atom that isn't water, salt included. `S.xq`, `S.vm`, `S.fNb` and `S.fPme` keep the input order for the whole run. ATLAS and SOLIS keep their own order private.
3. **Waters** are moved as whole molecules at a rebuild. `W.origIdx` holds their number in the input. Nobody moves them at any other point of a step.
4. A water is whole in memory at all times: H1 and H2 lie beside their O. It may stick out of the box.
5. A solute atom may be in any periodic image, also within one molecule. So bonded terms, constraints and writers take the nearest image. At a rebuild ATLAS puts whole units (an atom with its hydrogens) back into the box. Between two rebuilds nobody changes an image.
6. **Box:** a = (ax, 0, 0), b = (xy ax, by, 0), c = (xz ax, yz by, cz), as GROMACS writes it. `AaBoxState` holds ax, by, cz and their inverses. The three ratios `AaTilt` (`AaSystem::tilt`)
   never change during a run, because every barostat scales x and y alike; they are kernel arguments. All three 0 is a rectangular box, with the same bits and the same speed as before.
7. The rectangular block ax * by * cz fills space like the tilted box does, only its neighbours are shifted. Lists, bricks and "back into the box" mean this block.
8. The nearest image is `aaTiltImage`: along z, then y, then x. It is right for distances below half of the smallest of ax, by and cz. Nobody takes images along single axes in any other way.
   Whole box vectors as a shift: `aaTiltShift`. Fractions of a, b, c: `aaTiltFraction`. Forces along fractions, and wave vectors: `aaTiltForce`.

## 3. Water with three or four sites

- `AaWaterModel` describes both. With 4 sites, O has Lennard-Jones and no charge, M has charge and no mass.
- **The M site is never stored.** Each kernel computes it with `aaMSite` from O, H1 and H2, and gives its force back with `aaSpreadM` before writing. `fNb` and `fPme` never have a fourth site.
- The site is linear in its three atoms, so moving the force changes no virial. Nothing needs a correction.
- `ljOnH = 1` is the TIP3P of CHARMM, with Lennard-Jones on the hydrogens. CHARMM36m needs it. In ATLAS's kernels it's a compile-time branch.
- Outputs in input order contain M: positions from `aaMSite`, velocities and forces 0.

## 4. Who computes what

Each term has exactly one owner.

| Term | Owner | Energy goes to |
|---|---|---|
| Lennard-Jones, r < rc, pairs that aren't excluded | ATLAS | `kEnerLjSr` |
| Coulomb, direct part, the same pairs: qq (erfc(br)/r - erfc(b rc)/rc) | ATLAS | `kEnerCoulSr` |
| Excluded pairs, 1-4 pairs included: -qq erf(br)/r | ATLAS | `kEnerCoulExcl` |
| Self energy, and the background of a net charge with its virial, as in AA-V2 | ATLAS | `kEnerCoulSelf`, `kEnerCoulBackground` |
| Mesh part | SOLIS | `kEnerPmeRecip` |
| 1-4 pairs, plain LJ and plain Coulomb with their own parameters | KIRA | `kEnerLj14`, `kEnerCoul14` |
| Bonds, angles, periodic dihedrals (types 1, 9) and impropers (type 4) | KIRA | `kEnerBond`, `kEnerAngle`, `kEnerDihProp`, `kEnerDihImp` |
| Urey-Bradley (both parts), Ryckaert-Bellemans, impropers of type 2, CMAP, position restraints, dihedral restraints | KIRA | `extra[...]` |
| Tail correction of the LJ energy and pressure | the step loop in the records, SOLIS in the barostat | `kExtraDispCorr` |

- Excluded pairs of a 4-site water are H1-H2, M-H1 and M-H2.
- An excluded pair further apart than rc would lose its correction. ATLAS raises `kFlagSoluteList` in that case.
- A pair of atoms counts as in range if its FP32 distance is below rc, as in AA-V2.

## 5. Bonded terms

- Forms and signs are those of the GROMACS manual. The sealed evaluators in `aa_bonded.cuh` stay in use for the terms they have.
- Ryckaert-Bellemans: V = sum of c[n] cos^n(phi - 180 degrees), n = 0 to 5. The loader converts type 5 as grompp does.
- Position restraints: the reference is x0 + `aaTiltShift(frac)`, dx the nearest image of x minus that, and the virial -1/2 (dx + x0) f. `refcoord-scaling` no: frac = 0; all: x0 = 0;
  com: x0 is relative to the centre of its `comm-grps` group and frac that centre. From text files the centres follow grompp 2026 (all atoms of the restrained molecule blocks, box of `-c`).
- Dihedral restraints: no force while phi is within dphi of phi0, harmonic outside, by the shorter way around.
- CMAP: 24 x 24 cells of 15 degrees that start at -180. The loader makes the 16 coefficients of a cell in FP64 with the splines of grompp, or takes the table of the `.tpr`.
- Every form is an `AA_HD` function that the host can call: `template<bool CalcEV> void aaEvalX(term, positions, box, invBox, forces&, energy&, vir[6])`.

## 6. One step, one chain

| Launch | When | Owner |
|---|---|---|
| 1. skin check, then the rebuild and prune kernels, which return at once if nobody asked | every 5 or 10 steps, and at each `nstlist` | ATLAS |
| 2. bonded terms, with SOLIS's `locate` as guest | every step | KIRA |
| 3. pair forces; on steps without energies the mesh of 4 runs inside, in blocks of its own, if it fits (`AaPmePhases`) | every step | ATLAS |
| 4. PME: forward, lines, backward, unless 3 has done it | PME steps | SOLIS |
| 5. coupled constraints, if there are any outside of stars | every step | KIRA |
| 6. update: kick, drift, SETTLE, LINCS; clears `fNb`, counts the step | every step | KIRA |
| 7. one thread: kinetic energy, COM velocity, barostat, record, thermostat of the next step; clears energies and virials, counts the step | coupling and energy steps | SOLIS, step loop |
| 8. scale positions and velocities, remove COM velocity | barostat and COM steps | SOLIS |

A normal step with PME therefore has 3 launches, or 6 if the mesh doesn't fit into the pair forces. What a step has to do is in `AaStepV3`, a kernel argument. The exact calls are in `.work/aa_v3/shared/engine_hooks.md`.

1. All launches go to **one stream**. No events, no second stream, no host work inside a graph. After each capture the step loop checks `roots == 1 && edges + 1 == nodes`.
2. Grid sizes are fixed when memory is allocated. Lists that vary in length are walked inside the kernel.
3. Force kernels only **add** to `fNb`. Only the update clears it, right after reading. So force kernels may share a launch in any combination.
4. Two parts share a launch only if neither reads or adds to what the other writes, and neither reads what the other adds to. The only exception are the phases of the mesh inside the pair forces: a phase waits for the one before it, and a block only ever waits for blocks with smaller numbers, because a card starts the blocks of a launch in the order of their numbers. Each lane lists its launches in a `constexpr AaLaunchInfo` table outside `#ifdef __CUDACC__`. My test checks this rule on those tables.
5. The update takes the mesh force as a template argument with `water(w, f[3])` and `solute(s)`, which give the plain force. `AaNoMesh` serves the steps without PME.
6. r-RESPA works as in AA-V2: `nPme` 1 or 2, weight n in the kick (`AaStepV3::meshWeight`, applied by the update), constraint virial from the plain force. `fPme` always holds the plain mesh force.
7. The barostat scales positions, velocities and box in one launch, after the update and never between skin check and forces.

## 7. Groups, thermostat, barostat

- Up to 8 temperature groups and 4 COM groups. All waters are in one group of each kind.
- The update adds the kinetic energy per group to `CouplingState::ekinAccum`, and momentum and mass to `AaAccumulatorsV3::com`. SOLIS does the rest
  in `aaCoupleStep`. The state in front of the first step is `aaStartCoupling` in the engine. The group numbers of the waters are in `AaGroupsDev`.
- Thermostat and barostat use the sealed `gmx5x::CouplingParams` and `CouplingState`, which already have 8 groups and semi-isotropic C-rescale.
- Pressure on the diagonal gets `pInvV2 / V^2` before the barostat reads it.

## 8. Limits

| What | Limit | At 1,000,000 atoms |
|---|---|---|
| Atoms | 2^21, the loader refuses more | 48 % of it |
| Atom, water and term numbers | `int32_t` | below 2^27 |
| Every product of two sizes, every byte count, every offset into an array | `size_t` or `int64_t`, multiplied after the cast | |
| Numbers inside a brick | 16 bits, with a `static_assert` | |
| Pair counters over the whole box | `int64_t` | about 2 x 10^8 pairs |
| Energies, virials, sum of the charges squared | FP64 | |
| Mesh | 12 to 256 points per edge | 180 to 216 |
| Shared memory of one block | 97,000 bytes on sm_70, 60,000 on sm_75, 100,000 elsewhere (the hardware allows 96, 64 and at least 99 KB) | corrected 2026-12-24 (ATLAS) |
| Device memory of all lanes | 4 GB | ATLAS 0.7 GB, SOLIS 0.15 GB, KIRA 0.15 GB, state 0.1 GB |
| Host memory of the loader | 4 GB | |

- A full buffer sets a bit in `overflowFlags` and the run stops. No kernel drops a pair, term or atom silently, and indices stay valid after an overflow.
- Bits: 0 to 6 and 10 as in AA-V2, 7 to 9 and 11 are new.

## 9. Refused at start, with the reason in the message

Boxes that lean over by more than half an edge (ratios above 0.501, as stock). More than one water model, or water in different groups. LJ-PME, Buckingham, free energy perturbation. Virtual sites other than the M site of water. Bonded types not listed in section 5. Pull code, walls, electric fields, freeze groups, annealing, `[ intermolecular_interactions ]`. `rcoulomb` different from `rvdw`. ax, by or cz below twice the list radius: for a dodecahedron that is an image distance of 2.83 list radii, and the message names the edge.

## 10. What the reviewer needs from each lane

1. The physics as `AA_HD` functions, so that the host can test them against FP64 without a GPU.
2. The launch table of section 6 and a host function `size_t ...DeviceBytes(sizes)`.
3. ATLAS: a host export of all listed pairs in input numbers. KIRA: `AaSystem` as JSON.
4. The reference reads the topology itself and doesn't use KIRA's loader.

FP32 error limits per term come from measured rounding of the same formulas. ORION publishes them in `shared/limits.md` before the first GPU run.

## 11. Changes

Whoever needs a change writes two or three lines into `.work/aa_v3/shared/` and pings the lanes concerned. ORION edits header and text and raises `kContractVersion` if code has to change.
