# CG-V79 Charter — Universal Coarse-Grained Martini 3 Single-GPU Engine

> **Record of a plan, not a description of the release.** The team wrote this charter on 24 December 2026, before V79 existed. What was built is in
> [`CG_V79_USER_GUIDE.md`](CG_V79_USER_GUIDE.md) and [`CG_V79_INTERFACE_CONTRACT.md`](CG_V79_INTERFACE_CONTRACT.md). Paths on our own computers are replaced by names in `<...>`;
> the original text is at the tag [`v79.2-sealed`](https://github.com/aaltamimi2/faster-dynamics/blob/v79.2-sealed/docs/CG_V79_CHARTER.md).

- **Branch / Worktree:** `origin/cg-v79-dev` at `<worktree>` (branched off `cg-v78-dev` `8cb127b`)
- **Large Scratch (`> 50 MB`):** `<scratch>/` (`orion/`, `atlas/`, `solis/`, `kira/`, `lyra/`, `vera/`, `opus/`, `build/`)
- **Complementary Planning Specs (read-only inputs):** `<planning>/`
  - `CG_V79_MARTINI3_FEATURE_MATRIX.md`
  - `stress_suite/generate_martini3_stress_suite.py`
  - `V79_ALGORITHMIC_DESIGN_STUDY.md`
- **Base Patch Reference:** `patches/gromacs-05a553da8a-gmx5x-v78_rc4_55ac5f27.patch` (kept intact; `cg-v78-dev` and `V77` remain 100% untouched; `V78.1` is deferred)

## 1. Mission
Build **`CG-V79`** as a universal, peer-reviewed-grade Martini 3 (and standard Martini 2/3) single-GPU coarse-grained molecular dynamics engine covering every bead-spring topology constructible in standard coarse-grained force fields:
- Arbitrary multi-component mixtures, amphiphiles, micelles, lamellar slabs, vesicles, linear/branched polymers, large cross-linked / elastic-network bead graphs, native-contact `[ pairs ]` networks, rigid rings, solid/colloidal nanoparticles, ionic liquids, and polyelectrolytes.
- Full support for triclinic periodic boxes (rhombic dodecahedron, hexagonal prism, general lower-triangular `H`), multi-stage equilibration pipelines, and large boxes up to `1M–2M` beads.
- Hard engineering invariants: **zero register spills** across `sm_70, 75, 80, 86, 89, 90`, `FAST_MATH=OFF`, single-chain CUDA graphs (`roots==1 && edges+1==nodes`), independent FP64 oracle verification, fail-closed checks with zero silent fallbacks, and **zero speed regression** on `<= 32`-type V78 workloads.

## 2. Hard Operational & Resource Rules
1. **Sole Git Writer:** `NEON` (`:0.0`) owns all `git add/commit/push` operations on `origin/cg-v79-dev`. Specialists never run `git commit` or `git push`.
2. **Zero Interference with `CG-V78 RC4` & Local RTX 4080:** Zero GPU launches for `CG-V79` until `CG-V78 RC4` Plan B closes tonight and `NEON` issues an explicit GPU `GO`.
3. **Host RAM & Compiler Lock:** Serialize ALL `g++` and `nvcc` compilations under `flock /tmp/gmx5x_v75_nvcc.lock`, single job (`-j 1`), `nice -n 10`, `<= 2` CPU threads for tests, and gate heavy compiles on `MemAvailable >= 4.5 GiB` (`4.0 GiB` floor).
4. **Disk Hygiene:** Place all build directories, test fixtures, and scratch `> 50 MB` under `<scratch>/<lane>/` so local `/` stays strictly `> 10.5 GiB` free.
5. **Fixture Naming Convention:** All test topologies, scripts, comments, and reports use neutral computational soft-matter identifiers (`CHAIN_A`, `NET_1`, `SLAB_1`, `RING_1`, `POLY_1`, `NANO_1`, `ION_1`).

## 3. Lane Ownership & Deliverables

### `ORION` (`:0.11`) — Interface Contract, Single-Chain Step Loop, Auto-Replan, Triclinic Geometry, Native PLUMED Bridge & 64-Bit `1M–2M` Scaling
- **Step 0 (Lock First with `ATLAS`, `SOLIS`, `KIRA`):** Author and lock `docs/CG_V79_INTERFACE_CONTRACT.md` + shared types/headers, integrating the feature matrix and design study from `.work/cg_v79_planning/`.
- Port `AA-v3`'s **dynamic box-aware auto-replan** (eliminating manual `EXTRA_BRICKS` and equilibration box-shrink stops).
- Implement **triclinic periodic box geometry** (lower-triangular `H`, rhombic dodecahedron, hexagonal prism) across planner, PBC wrapping, and host/device state.
- **Native GPU + PLUMED `2.9+` Bridge (`gmx mdrun -plumed plumed.dat`, zero full-CPU fallback):**
  - Support ALL lab PLUMED scripts verbatim (`METAD`, `WT-METAD` `BIASFACTOR` + `WALKERS_DIR` multi-walker, `OPES_METAD`, `PYTORCH_MODEL .ptc` ML-CVs via CPU `libtorch`, `UPPER_WALLS`/`LOWER_WALLS`, `COORDINATION`, `GYRATION`, `ZDISTANCES`, `WHOLEMOLECULES`, `CUSTOM`/`MATHEVAL`).
  - Sparse active-atom GPU<->PLUMED bridge (`prepareCalc` / `getFullList` gather -> pinned D2H right before single sequential GPU force stream -> concurrent host CPU `plumed_cmd("calc")` with `PLUMED_NUM_THREADS` / CPU `libtorch` -> scatter bias forces H2D into `fNb` + add exact `3×3` bias virial `setVirial` into GPU virial before `stepKernel`).
  - Honor `isEnergyNeeded`, `setStopFlag`, `RESTART`/`-cpi`/`SIGTERM -> 99 -> auto-resume` (`HILLS`/`COLVAR`/`WALKERS_DIR` continuity), and stride-aware multi-step GPU graph replay between active PLUMED steps (`prepareDependencies`).
- Audit and upgrade all host/device offsets and pair counters to **64-bit** (`1M–2M` beads) with fail-closed bounds checks and single-chain CUDA graph validation (`roots==1 && edges+1==nodes`).

### `ATLAS` (`:0.9`) — Universal `512`-Type Nonbonded, Arbitrary Cutoffs, Triclinic SHD Bricks & Scalable Charge Pairs
- Lift the `nTypes <= 32` hard cap to **`<= 512` distinct LJ bead types** with **zero regression** on `<= 32`-type boxes (fast path / per-brick remapping or compact L1 table, `0` spills `sm_70–sm_90`).
- Support arbitrary `rvdw`/`rcoulomb` cutoffs (no hardcoded `1.1 nm`), `potential-shift` / `force-switch` / `none`, and `DispCorr` (`no` / `Ener` / `EnerPres`).
- Add **triclinic minimum-image** brick search and pair forces.
- Replace fixed `16,384`-charge and `4,095`/`2,880` dense-aggregate ceilings with **scalable charge pair lists** (eliminating `0x80000` permanently across high-charge polyelectrolytes, ionic liquids, and dense charged aggregates).

### `SOLIS` (`:0.8`) — Scalable Custom 3D PME (`12³–256³`), Triclinic Reciprocal Lattice, Net-Charge Correction & Universal Coupling
- Port `AA-v3`'s scalable custom multi-radix 3D PME (`12³–256³`, `0`-spill `sm_70–sm_90`, zero `cuFFT`, arbitrary `> 16,384` charges) to `CG-V79`.
- Add **triclinic reciprocal lattice (`H^{-T}`)**, **non-zero net-charge background energy & virial**, arbitrary reaction-field `epsilon_rf`, and unified direct-vs-mesh cost planner.
- Expand thermal/pressure/COM coupling to **`1..8` temperature groups** (`V-rescale`), **`1..4` COM groups** (`linear`/`none`), **isotropic + semi-isotropic** `C-rescale` (stock GROMACS `2026.4` `grompp` refuses anisotropic `C-rescale`), and **isotropic + semi-isotropic + anisotropic** `Parrinello-Rahman` and `Berendsen` (equilibration and parameter-fitting workflows), including exact incorporation of PLUMED's external `3×3` bias virial (`setVirial`) into NPT pressure/box updates.

### `KIRA` (`:0.7`) — Complete Martini 3 Bonded, `[ pairs ]`, Virtual Sites, Flexible LINCS, Restraints & Graph Partitioning
- Add **`[ pairs ]` (`LJ-14`, funcs 1 & 2)** for native-contact / cross-linked bead networks.
- Add **Restricted Bending (`ReB`, angle func 10)** alongside harmonic (1), G96 (2), and Urey-Bradley (5).
- Support **all dihedral functions concurrently** — proper (1, 9), harmonic improper (2), RB (3), periodic improper (4), Fourier (5), and Combined Bending-Torsion (`CBT`, 11) — with no mutual-exclusion restriction.
- Complete virtual-site suite: `vsites2` (1, 2), **`vsites3` (1 `3`, 2 `3fd`, 3 `3fad`, 4 `3out`)**, **`vsites4` (`4fdn`)**, and `vsitesn` (`COG`/`COM`/`weights`) with exact force redistribution and virials.
- Add equilibration & confinement restraints: `[ position_restraints ]` (`refcoord-scaling` `no`/`com`/`all`), flat-bottom position restraints (`fbposres`), and `[ dihedral_restraints ]`.
- Remove the `128`-bead / `512`-term molecule-block cliff by partitioning large bead networks/polymers into overlapping patches (preserving fast molecule blocks for small/medium molecules), and accept arbitrary user `lincs-order` (`4..12`), `lincs-iter` (`1..4`), `lincs-warnangle`, and `constraints = none`.
- Extend COM pulling beyond 1D umbrella (distance/direction/cylinder/flat-bottom, umbrella + constant-force) and scope `walls` / `freeze` groups cleanly.

### `LYRA` (`:0.4`) — Independent FP64 Oracle & Mutation Suite (`validation/cg_v79_oracles/`)
- Build an independent FP64 oracle judge covering every new `CG-V79` primitive: `512`-type LJ, arbitrary cutoffs/modifiers/`DispCorr`, triclinic boxes, `> 16k` scalable charges & net-charge background, `ReB` (angle 10), `[ pairs ]`, concurrent dihedrals (`1,2,3,4,5,9,11`), `vsites3`/`vsites4`/`vsitesn`, `fbposres`/position/dihedral restraints, flexible `lincs-order`/`lincs-iter`, graph-partitioned large bead networks, multi-group coupling, `1M`-bead scale, and **step-by-step PLUMED `2.9+` parity** (`2D METAD`, `1D WT-METAD` + `WALKERS_DIR` multi-walker restart, `PYTORCH_MODEL .ptc` ML-CV + `UPPER/LOWER_WALLS`, `OPES_METAD`, NPT bias-virial exactness, `SIGTERM -> 99 -> auto-resume`), with planted-error mutation tests (CPU-only while `RC4` closes).

### `VERA` (`:0.3`) — Universal Qualification Suite, Release Gate & Multi-Archetype Benchmark Harness
- After completing the `5-min` `SURF1123` trial-90 verification for `RC4`, build the `CG-V79` universal qualification harness, `cg_v79_release_qual_gate.py`, and sanitized multi-archetype benchmark suite (leveraging `.work/cg_v79_planning/stress_suite/generate_martini3_stress_suite.py` plus PLUMED `METAD` / `WT-METAD` / `PYTORCH_MODEL` regression harnesses; Stock equilibration & GPU runs strictly on cheap Vast.ai under `VAST_LEASE_CG_V79.json`).

### `NOVA` (`:0.5`) — Container Build (`PLUMED 2.9+` + `libtorch`) & Cheap Vast Lease Operator
- Bake **PLUMED `2.9+` (`--enable-modules=all` + CPU `libtorch` for `PYTORCH_MODEL`)** cleanly into the single-SHA `CG-V79` `.sif` container (reference host build: `<host PLUMED>`).
- Serve as single-operator Vast.ai lease executor under `<lease file>` (`$5.00` total cumulative cap, immediate `gone ×2` destroy).

### `OPUS` (`:0.2`) — Energy Drift & Stock Parity (Joins Post-`RC4`)
- Finishes `CG-V78 RC4` `#3b` (`8` kits + `270k` neutral) + `V77`/`RC4` `row 113` `direct` checks tonight first, then joins `CG-V79` to build the multi-archetype energy-drift and stock-parity suite (`validation/cg_v79_drift/`, including PLUMED NPT bias-virial drift/parity).
