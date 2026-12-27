# CG-V79 interface contract, version 1

Locked 2026-12-24 23:24 CST. ORION, from the notes of ATLAS (pair forces), SOLIS (mesh, coupling), KIRA (bonded terms, constraints) and LYRA (judge), and the PI's order on PLUMED (22:26).
The C++ half is `src/v79/orion_v79_system.hpp` (host) and `src/v79/orion_v79_state.cuh` (device). If text and header differ, the header counts.

## 1. Two loops, one program

- **classic** is the loop of V78 RC4. Its files aren't edited, and its object file has to stay the same machine code. It keeps every input that V78 takes and can also keep to the end.
- **universal** is new and takes everything else. It is one program unit with one way to run a step: brick lists, one chain of launches.
- V78's own admission is asked first. If it refuses, universal is asked. If both refuse, the run stops before it has written anything, with universal's reason
  and a nonzero exit code. `GMX5X_LOOP=auto|classic|universal` forces one of them.
- V78 takes four kinds of input that can stop it for good in the middle of a run. `auto` gives them to universal at the start (`orion_v79_choice.hpp`):
  - Boxes with a height below the floor of V78's bricks: 8.0 nm from 76 SMs on, 10.0 nm from 48 SMs on, 13.0 nm on smaller cards, 2.7 nm more per nm of inner radius beyond 1.29 nm. With pressure
    coupling 2 % more, for a box that shrinks. Few beads in such a box go to V78's lists without bricks instead (`GMX5X_NB=i16`, `fewBeads()`): up to 83 beads per SM with a reaction field and 250 per
    SM with PME they are faster than universal (3,984 and 12,000 beads on 48 SMs). Before V78 has made a plan the inner radius counts as 1.29 nm.
  - Boxes that are nearly empty over 96/256 (37.5 %) or more of an axis (ATLAS): V78's bricks reach across such a part. A slab with half of the box empty stopped after 1,049 and 1,599 steps.
  - Ewald with so many charges that one aggregate of them could fill V78's lists: more than 3,700 around a quarter of a brick, at the density that charged molecules reach. Up to 3,700 charges always
    stay with V78, and so do charged bilayers: their charges are spread over many neutral beads.
  - Ewald on the grid with an excluded pair of charges that constraints join (OPUS, NEON). 3 of 11 such runs of V77 stopped with flag 0x80000, none of 414 others did. The cause isn't known, and V78 has
    the same lists of charges. Take this rule out once the cause is known and V78 is shown to be free of it.
- A run that began on universal stays there, on every card: its checkpoints carry `gmx5x-v79-loop = universal` among the data of mdrun's modules, which stock and V78 pass over. `classic` is refused for
  them. A run of V78 may change to universal at a restart, by `GMX5X_LOOP=universal` or because its box has become too small or too empty.
- Every log has one line `GMX5X_ROUTE asked=auto loop=universal code=box-height 5.40 nm now ...`. Codes: `input`, `box-height`, `empty-part`, `charges`, `held-charges`, `checkpoint`, `program`, `tc-grps` (refused right after), `low-box` (classic with V78's i16 lists); no code if the loop is the usual one.
- Plain `gmx mdrun`, also with `-plumed plumed.dat`, has to lead into the engine inside our container. Universal needs no `-notunepme`, `-pme cpu` or `-update cpu`; it ignores what they choose.
- `src/v79/hooks.patch` is all that changes in GROMACS's own files on top of V78's patch. The run itself is in `orion_v79_mdrun.hpp` and two `.inc` files; stock's own functions write all files.

## 2. Files and rules

| Lane | Files in `src/v79/` | Gives |
|---|---|---|
| ORION | `orion_v79_system.hpp`, `orion_v79_state.cuh`: shared types; `orion_v79_raw.hpp`: the input as stock holds it; `orion_v79_import.hpp`: input to `System`; `orion_v79_loop.cuh`; `orion_v79_bias.cuh`: PLUMED; `orion_v79_{cv.hpp,contacts.cuh,cards.cuh}`: its sums on the card; `orion_v79_tpr.hpp`: `.tpr` files without GROMACS; `orion_v79_buffer.hpp`: reach of the lists; `orion_v79_engine.{hpp,cu}`: the loop as one object without CUDA in its header; `orion_v79_{hooks,mdrun}.hpp`, `orion_v79_{preflight,entry}.inc`, `hooks.patch`: mdrun | everything that goes in and out, step loop, graphs, going back and planning anew |
| ATLAS | `atlas_v79_lists.cuh`, `atlas_v79_nb.cuh`, `atlas_v79_pairs.cuh`, `atlas_v79_tail.hpp` | order of the beads, lists, all forces between pairs in a cutoff, `DispCorr` |
| SOLIS | `solis_v79_mesh_plan.hpp`, `solis_v79_mesh_fft.hpp`, `solis_v79_mesh.cuh`, `solis_v79_waves.cuh`, `solis_v79_coupling.cuh`; the CPU emulator `tests/cuda_on_cpu` | Ewald method, mesh and direct sum; thermostats, barostats, removal of COM motion |
| KIRA | `kira_v79_{common,terms,tie,sites,restraints,pull,update,centres}.cuh`, `kira_v79_{input,physics,pull,motion}.hpp` | bonded terms, `[ pairs ]`, virtual sites, restraints, pulling, update with constraints |

- Namespace `gmx5x::v79`, tests in `tests/v79/`. Nobody edits files of another lane or of V78.
- `Loop<Parts>` takes the classes of section 7 from a struct `Parts`. `tests/v79/orion_v79_md.cu` runs a `.tpr` on it without GROMACS, with slow stand-ins (`orion_v79_plain.cuh`) for every part that
  doesn't exist yet. `orion_v79_stock_parity.py` compares it with stock in double precision.
- Everything lands in one program unit. Kernels are therefore templates or `static`. V78's headers with templates only may be included (`v75_shd_nb`, `atlas_charge_bricks`,
  `kira_rbdihs`, `kira_cbtdihs`, `opus_nonbonded`, `opus_bonded_v72d_slim`, `opus_*prune`). Headers with plain kernels may not, or the linker finds them twice; copy what you need under a new name.
- nvcc 12.2, C++17, sm_70 to sm_90, without fast math, 0 warnings, 0 spills. Everything also runs in SOLIS's CPU emulator (`tests/cuda_on_cpu`).

## 3. Units, orders, images

1. nm, ps, kJ/mol, e, u, bar, K. Virial: -1/2 sum dr_a F_b. Forces between beads give six numbers, xx, yy, zz, xy, xz, yz. Pulling and PLUMED give nine, row by row, because a force along a fixed axis has no
   symmetric virial. For PLUMED the row is the axis of the position, for pulling that of the force, both as stock books them (`pulling/pull.cpp:1192`).
2. On the host everything is in **input order**. On the device `x`, `v`, `f`, `p` are in **slot order**. ATLAS makes a new order at every search step; between two of them no bead moves.
   The order is a function of the positions in input order and the box alone, never of the order before. Otherwise a restart would differ.
3. A bead may be in any periodic image, also within a molecule. Who needs a distance takes the nearest image. At a search step the loop puts every bead into the box.
4. `x.w` and `p.w` hold the bead word (`bead::`): type, T group, COM group, frozen axes, flags. Whoever writes `x` or `p` keeps it.

## 4. The box

- a = (ax, 0, 0), b = (bx, by, 0), c = (cx, cy, cz). On the device `State::box` has ax, by, cz in FP64. The ratios bx/ax, cx/ax, cy/by (`Tilt`) are constants of the run and
  come by value. Every barostat that we take keeps them, as stock does. Anisotropic Parrinello-Rahman doesn't, so it needs a rectangular box.
- `p` holds **fractions along a, b and c** in 32 bits, wrapped. The difference of two `p` is the nearest image, tilted or not, for distances below half of the smallest height.
  `pack()` is the only way to make a `p`. In rectangular boxes it has V78's bits.
- Tilted and rectangular boxes are separate instances of a kernel (`template<bool Tilted>`), so rectangular ones lose nothing.
- A sphere of radius r covers r / height(d) of fraction d, see `Box::heights()`. Bricks need 2 (inner radius) + their width below every height, the mesh needs a cutoff of at most 0.45 heights.

## 5. Who computes what

| Term | Owner | Energy |
|---|---|---|
| Lennard-Jones between pairs that aren't excluded: potential-shift, none, force-switch | ATLAS | `kEnLjSr` |
| Coulomb between pairs in the cutoff, reaction field or Ewald, with excluded pairs and self energy as stock books them (V78's split) | ATLAS | `kEnCoulSr` |
| Mesh or direct sum over wave vectors, with the correction for a net charge | SOLIS | `kEnCoulRecip` |
| `DispCorr = Ener, EnerPres`: a, b, c of E = a + b / V, p = c / V^2 | ATLAS, once on the host | `kEnDispCorr`, added in the record; the pressure in `couplingKernel` |
| `[ pairs ]`, all bonded terms, restraints, pulling | KIRA | by name, see `Energy` |
| Bias of PLUMED | ORION | none, as in stock; it is in PLUMED's own files |

- Exclusions are those of the `.tpr`, up to 1,023 per bead. ATLAS follows them and nothing else; `[ pairs ]` are KIRA's alone.
- Forms, signs and parameters are stock's. Energies carry stock's names, so an `.edr` file looks as if stock had written it.

## 6. One step, one chain

| | Launch | When | Owner |
|---|---|---|---|
| 1 | a check that every bead is near the box and has exactly one slot (`kNonFinite`, `kOrder`), because the next launch overwrites the state that the loop goes back to; beads into the box, `x`, `v`, `p` in input order; `Pairs::order`; `x`, `v`, `p` in slot order; `remap` of every part | every `PairPlan::search` steps, and behind every boundary | loop, ATLAS, all |
| 2 | `Pairs::rows`: new inner lists | every `PairPlan::renew` steps, and at each search; those of the charges with `Step::renewCharges`, every `PairPlan::renewCharges` steps after a search | ATLAS |
| 3 | `Pairs::forces`: Lennard-Jones, then charges, then excluded charges | every step | ATLAS |
| 4 | `Terms::forces`: bonded terms, `[ pairs ]`, restraints | every step | KIRA |
| 5 | `Mesh::forces` | every step with Ewald | SOLIS |
| 6 | `Terms::pull` | every step with pulling | KIRA |
| 7 | bias of PLUMED, section 9 | `Step::bias` | loop |
| 8 | `Terms::spread`: forces of virtual sites to their parents, with the virial that this changes; `f` of a site is 0 afterwards | every step with sites | KIRA |
| 9 | copy of `x`, `v`, `f` in input order | output steps | loop |
| 10 | `Update::step`: thermostat, kick, freezing, drift, constraints, new sites, new `p` | every step | KIRA |
| 11 | `couplingKernel`: kinetic energy, pressure, box, record, and all that the next step needs. Its random numbers are in a table | `Step::couple.any()` | SOLIS |
| 12 | `moveKernel`: scales `x` and `v`, removes COM motion, new `p` with the new box | `Step::couple.moves()` | SOLIS |
| 13 | `Update::sites`: sites of types 2FD, 3FD, 3FAD, 3Out, 4FDN once more, because scaling has moved them off their place | `couple.scaleBox`, if there are any | KIRA |

1. **The first launch of 3 writes `f` of every slot**, also of beads without a partner. Everybody after it adds. Nobody clears `f`.
2. A kernel adds to `f[i]` without atomics only if no other thread of its launch touches bead i.
3. Everything about coupling is decided at the end of a step, also lambda and friction for the next update: v' = lambda[group] v - friction v + dt f / m, with the old v in both terms.
   Random numbers depend only on the settings and the step. `CouplingNumbers::reach()` makes those of the next 256 coupling steps in a launch of its own: in front of a graph or a step, never inside of a graph,
   and always in `load()`. Every entry carries its step, and a wrong one sets `kOrder`. `GMX5X_NUMBERS=now` is a test: every coupling launch makes its own numbers, with the same bits.
   Before the first step the loop launches `couplingKernel` once with offset -1 and only `thermostat` and `boxSpeed` of `couplingStep(first step - 1)`. So a new run, a restart and a run that goes on
   take the same way. In a new run the last pressure is 0, so Parrinello-Rahman pushes the box in the first step, as our line of stock does (2021.7 waits). It shows only with `nstpcouple = 1`.
4. What a step has to do is in `Step`, an argument by value. The step number for random numbers is `*State::epochStart + Step::offset`.
   A method that launches counts and remembers nothing on the host: a graph that has been captured before runs without calling it.
   Steps outside of graphs don't launch anything for the step number: `epochStart` stays behind, `Step::offset` holds the difference, and `advanceKernel` brings it up to date at the next search step or epoch.
5. All launches go to one stream. After each capture the loop checks `roots == 1 && edges + 1 == nodes`, and that no launch comes before two others or after two others: a fork can have as many edges
   as a chain. Otherwise the run ends before the graph is used. Inside an epoch there are only kernel launches: no host work, copies or memsets.
   Grid sizes and addresses are fixed for the life of a plan. Lists that vary in length are walked inside the kernel.
6. Sums go to `Accumulators` with `addExactly()`, only if `Step` asks for them: energies on `energies`, virials on `couple.pressure`. `couplingKernel` clears them.
   `addExactly()` adds whole multiples of 2^-24, so a sum doesn't depend on the order of the threads. Forces have the same with `onGrid()`, multiples of 2^-11 kJ/(mol nm): once the pair forces and all
   bonded forces go through it, a run and its restart have the same bits on a card too. Without it they differ in the last bits, as in V78.
   Where two kernels compute the same numbers, write products that are added or subtracted with `fmaf()`: nvcc fuses `a * a + b * b` in one order here and in the other there, and ptxas `x - a * b` or
   not. In RC1 this made the bonded forces of tilted boxes differ in the last bit between steps with and without output. `tools/same_rounding.py ENGINE.ptx` finds such sums in a second.
   With `couple.planar` only xx + yy and zz of the sum over all lanes matter, so a kernel may write xx + yy to place 0 and zz to place 2.
7. Two lanes may put work into one launch if neither reads what the other writes or adds to. That gets a line here first.
   - Launch 10 takes terms and sites, see 8.
   - Since V79.1, on steps without virial and energies (`Mesh::inside`): the mesh, or the direct sum, works in blocks of the launch of the forces between the charges, and its lists and the excluded pairs
     in blocks of launch 4. With the direct sum the excluded pairs are in its launch, too, so launch 4 can fall away. The mesh only does so up to 45 charges per multiprocessor (400 before sm_86), because
     with more of them launches of its own are faster. All that add to `f` there use atomics. Bits: `GMX5X_MESH_ADDS=0` gives those of separate launches, otherwise the last bits differ, and every run and restart has the same ones.
     On steps with virial the direct sum has a launch of its own with blocks of the same kind (`unitsKernel`, `virial=` in `GMX5X_PATH`). It is divided in its own way, and each block rounds its part of a force
     to the grid once. `GMX5X_MESH_VIRIAL=0` is a test: the kernel of the second state, with one rounding for all.
     Since V79.2 that is so for the direct sum only with `GMX5X_WAVES_PIECES=0`, on plain steps of a small box on an H100 (`piecesPay()`; its steps with the virial are in pieces), and for `unitsKernel` on steps
     with energies. All other steps: see the pieces below.
   - Since V79.1, with a reaction field, on steps without virial and energies (`Pairs::inPieces`): launch 4 also takes the excluded pairs and, if the charges have no lists, the forces between them.
     Every sum is on the grid, so the bits are those of launches of their own. Without lists the force of a charge is the sum over 32 ranges of partners; here each range is rounded for itself, because blocks and launches share the ranges out (`directRange`), and with Lennard-Jones or Ewald only the total is. `GMX5X_FIELD_JOINT=0`, for
     measurements, takes the charges out of launch 4 again.
   - Since V79.1, few charges with Ewald and without lists: up to 8 blocks share the partners of 32 charges (`split=` in `GMX5X_PATH`), and each rounds its sum to the grid. The number is part of the plan and
     so of the checkpoint, and a restart has the same bits.
   - Since V79.2, a direct Ewald sum on all steps without energies (`sumsInPieces()`; exception: `canGather()` below): the waves in pieces of 128 threads (`WaveWork`, SOLIS), the pairs of charges, each calculated once
     (`HalfWork`), and the excluded pairs all ride in launch 4. A step with the virial has one launch there instead of up to four. Beside a direct sum `planPairs()` always takes all pairs of the charges; only
     `GMX5X_CHARGES=bricks` gives them lists, and then a launch of their own behind it. A piece of the waves rounds its part of a force to the grid once; how many pieces there are depends on the box and beta of the plan
     (`pieces=` in the path line). Of the pairs each warp rounds by itself: its own charges once, the partners once for each row that it meets. The most parts of the force on one charge are in the path line, too (`split=`),
     and depend only on the number of charges. `GMX5X_WAVES_PIECES=0`: the blocks of V79.1, but with the plans of V79.2. `GMX5X_PIECES=plain`: launches of their own on steps with the virial.
   - Beside these pieces the bonded terms stay in launch 4, up to 512 bundles of 32 (`besidePieces()`, KIRA), also on steps with the virial, unless launch 4 also does launch 6 (`pull forces ride`, see 8). Since V79.1 they
     also stay there beside a mesh on sm_70, 75, 86 and 90, up to 512 bundles (`besideMesh()`), and on every card up to 256 bundles if launch 4 is needed for other terms anyway. `GMX5X_TERMS=ride`: in launch 10, as far
     as they can; `GMX5X_VIRIAL_TERMS=apart`: a launch of their own on steps with the virial.
   - Waves and pairs add the forces on charges to a dense table, the excluded pairs add to `f`. Launch 10 takes the table along (`State::handed`, `handsOver()`, SOLIS, `handed` in the path) and **leaves zeros** there. On steps
     with output, bias or `scaled`, with pulling, and if a virtual site has a charge, somebody needs all of `f` before: then the last piece gives the sums to `f` and leaves the zeros; `GMX5X_HAND=0`: always. Whoever writes `p`
     calls `placeCharge()`, because the pieces read positions and charges from `State::pointOfCharge`. The loop only takes an update with `kPlacesCharges`; without `kTakesHanded` the last piece always gives the sums to `f`.
   - Since V79.2, launch 3 may begin with the sums for PLUMED (`SumsInFront`, `Pairs::forcesBehind()`): on steps with bias, without a new order, energies and pressure, not in a common launch (`gathers()`), not while steps
     are repeated, and not with a force switch or with lists and more than 32 types (`Pairs::canCarry()`). They read positions and write nothing that the pair forces read. `GMX5X_PLUMED_SUMS=apart`: always in front of
     launch 1, with the same bits.
   - All pair forces in one launch behind launch 4 (`canGather()`, `together` in the path): only up to `kFewBeads` beads, and not beside pieces, which are faster. The exception is a small box on an H100 (`piecesPay()`: less
     than 3,000 beads, rectangular, no force switch, at most 32 types). Launch 10 leaves zeros in `f` for it. `GMX5X_TOGETHER=0`: never, `1`: wherever possible.
   - Launches 12 and 13 are one (`solis_v79_move.cuh`): a warp owns nonlinear sites with all their parents, scales the parents and builds the sites from them. Two launches as before if a bundle would need more than 32 beads,
     a site has more than four parents or a chain more than 255 levels (`planMove()`); without nonlinear sites or a barostat only launch 12. `GMX5X_MOVE=apart`: always two. The same bits both ways.
   - Launch 10 puts at most 32 lanes of constraints and sites into a block on cards where that was measured to be faster (`fewHeld()`, KIRA), otherwise as many as fit. The limit is doubled, more than once if needed, where
     the card couldn't run all blocks at once. It depends on the type of the card and its number of multiprocessors, so **another card gives other last bits**. `GMX5X_BLOCK_HELD=N`; 0: no limit.
   - All these switches are for measurements and tests. Unless its line says that the bits are the same, a switch can change the last bits, so a run and its restart need the same ones.
   - A block may wait for blocks **with smaller numbers** of its own launch, never for others: cards start blocks in this order, so those run already or have finished. No wait may last forever: it ends after
     about a second with `kLaunchOrder`, and soon if any other flag of the first two rows is up, because hundreds of steps may be on their way.
8. What launch 10 may take over (KIRA). On steps without `output`: the part of 8 for the sites that it builds itself. On steps without `output` and `energies`, and if no bias acts on the potential energy (`scaled`, launch 7 then multiplies all forces): also the part of 4 for the terms of
   the molecules that it moves whole and, since V79.1, for restraints of the positions of beads that it moves. It adds their virial to `virialForces`, before 11 reads it. `f` in memory is then not complete after 8: without `output` nobody but launch 10 reads it, while adding to
   it is fine. If all forces are on the grid, a step has the same bits both ways. Mesh, pulling and PLUMED add forces off the grid, so there the last bits may differ, but which way a step takes depends
   on the step alone, and a restart repeats it.
   Since V79.1, on steps without `output`, `energies` and `scaled`, launch 4 also does launch 6 for simple plans (at most 8 coordinates and 16 groups, no cylinder, angle or dihedral, no bead in two groups):
   the last of its blocks for the pull sums works out coordinates and forces, writes the row of the step and leaves the force on each group on the card, and launch 10 adds these forces to the beads. `f` in
   memory is then without them. `pull forces ride` in the path says so, `GMX5X_PULL=apart` brings the launch back.

## 7. The parts

```cpp
// ATLAS
void       sortTypes(System&);                    // for the importer: most frequent type first; table, words and stockType follow
void       tailCorrection(System&);               // for the importer: LennardJones::tailE, tailEperV, tailPperV2
bool       chargesFit(const System&, const Frame&, double rc);  // for SOLIS; the same answer for every card (limits of sm_75)
PairPlan   planPairs(const System&, const Frame&, const ChargePlan&, const Card&, const Room&);  // has `renew`, `renewCharges` (0: as `search`) and `search`, the steps between new lists and new orders
class Pairs    { Pairs(const System&, const PairPlan&);
                 void order(cudaStream_t, const uint4* pInput, const State&);  // writes inputOfSlot and slotOfInput
                 void rows(cudaStream_t, const State&, const Step&);
                 void forces(cudaStream_t, const State&, const Step&); };
// SOLIS
ChargePlan planCharges(const System&, const Frame&, fits, const Card&);   // fits(rc): ATLAS's chargesFit for this frame. Card: with few multiprocessors a mesh is faster where a large card takes the direct sum
class Mesh     { Mesh(const System&, const ChargePlan&, const Card&, const Room&);   // its lists grow with room.charges
                 void remap(cudaStream_t, const State&);
                 void forces(cudaStream_t, const State&, const Step&); };
// solis_v79_coupling.cuh: checkCoupling, couplingStep, startCoupling, saveCoupling, couplingEnergy; the loop launches couplingKernel and moveKernel and gives the code that writes the record
// KIRA
void       markBeads(System&, const Card&);       // for the importer, last of all: kBonded, kConstrained, owner bits. Which beads are in blocks of the update depends on the card; Update refuses marks for another one
class Terms    { Terms(const System&, const Card&);
                 void remap(cudaStream_t, const State&);
                 void forces(cudaStream_t, const State&, const Step&);
                 void spread(cudaStream_t, const State&, const Step&);         // on output steps also the velocities of the sites
                 void pull(cudaStream_t, const State&, const Step&);           // writes a row at every step: all that pullx, pullf and a checkpoint may want
                 const double* pullRows() const;  int pullValues() const;      // on the card, row step % 1024; the loop reads them in time
                 void startPull(int64_t step, const std::vector<std::array<double, 3>>& centres);   // centres of the groups at step - 1, HostState::pullCentres
                 std::vector<std::array<double, 3>> pullCentres(int64_t step) const; };
class Update   { Update(const System&, const Card&);
                 void remap(cudaStream_t, const State&);
                 void step(cudaStream_t, const State&, const Step&, const float* lambda, const float* friction);
                 bool hasNonlinearSites() const;  void sites(cudaStream_t, const State&, const Step&); };
// every class
std::size_t bytes() const;  std::string path() const;   // device memory; its words in the GMX5X_PATH line: every choice that was made
std::vector<Limit> limits() const;                      // used / limit of every buffer, for the log
```

- A new run is prepared by mdrun's own code before the loop starts: first constraints, sites, COM motion, first kinetic energies.
- A constructor allocates and uploads and may be slow. After it no address changes. Plans are plain data with `operator==`; if a new plan equals the old one, the objects stay. A part keeps nothing about the box or the order
  of the beads outside of `State`: the loop may go back to an earlier step, and the first launch after that is `remap`.
- Host code throws `Refusal(code, why)` if an input can't run at all and `NoRoom(what)` if this plan can't. A code is the word of the run input where there is one (`tcoupl`, `pcoupl`, `dt`), one code
  per cause, and it never changes later: scripts read it. Section 10 of the feature matrix has the list.
- Each part has a function that the host can call for its physics, so it can be tested in FP64 without a GPU.

## 8. Buffers that are full, boxes that change

1. No kernel drops a pair, term or bead silently. It sets a bit of `Flag` and stays inside its arrays. The forces of that step are then worthless.
2. The loop keeps a copy of `x`, `v`, box and coupling of the last search step without a flag, on the device. Records and frames reach the host's files only after steps without flags.
   The tables that say where a bead or charge lies are compared with each other whenever they are used for new lists or a new order (`kOrder`): the loop does it for the beads, `followKernel` for the charges.
   The random numbers of the coupling carry their step for the same reason.
   A pair of excluded charges that constraints hold can't be beyond the cutoff; if it seems to be, that sets `kOrder`, too. Any other excluded pair there is a warning, as in stock.
3. After a room flag or a stop flag the loop goes back to the copy and runs the same steps once more **with the same plans**. That gives the same bits, so a flag with a reason comes again.
   Until the repeat is over, nobody plans anew because of the size of the box, and new orders come at the same steps as the first time. Otherwise a real flag could stay away and count as a fault of the card.
   The repeat runs launch by launch, with a look at the flags after each step. So the message names the step and the reason, and not what else has followed from it until somebody looked.
   If the flag comes again, all parts are made anew, so that every table is copied to the card once more, and the same steps run a third time with the same plans. Only a flag that is still there then is real.
   - It is real, a **room** flag: back to the copy, new plans from that frame, the same steps again. Beads or charges have crowded together since the old plans were made, so the usual plans for the positions
     of now come first (since V79.1). The part of `Room` that belongs to the flag is raised, times 1.5 (`lists`, `charges`, `box`; `kRoomOther` raises all three), if these plans are the same as before, if the
     same steps fail again, or if the last full list was less than 20,000 steps ago. Four times in a row without success: the run stops and says what is full. If the card has no memory for a plan with more
     room, the one with the room of before gets a chance, unless it was made for these positions. `Room::box` is for whatever keeps a distance to the smallest box that a plan
     can live with. Each full list gets a line `GMX5X_NEW_PLAN step=N full=charge_rows used=41 old=40 new=48 asks=64 room=1 rc_old=4.500 rc=3.600 radius_old=4.555 partners=347 partners_old=183`:
     what the card needed (`used`), what the plans had and have (`old`, `new`, `none`: no such lists any more), what the planner would want today for the bricks and the radius of the old plans (`asks`; left
     out if the card has no memory for that trial), and the most partners that one bead or charge has within the old radius, now and when the old plans were made. The host counts these from the positions, so
     a mistake of the card can't look like beads that have crowded together. Nothing is wrong if `room` is 1, `asks` is larger than `old`, and `partners` is larger than `partners_old`. `new` can also be
     smaller than `old`, because a shorter cutoff needs fewer rows, and for slots, groups and columns both are what one block of the card can hold. `full=charge_other` is the mesh's table of the charges in one
     plane, with room for 16 times the average. It doesn't follow the positions, so it has no `asks`, and the loop gives it `room` 1.5 at once.
   - If the lists of the charges don't fit with the cutoff that the planner likes best, it takes shorter ones, down to the smallest one it has (`NoRoomForCharges`, since V79.1).
     After `kRoomBox` the loop also looks at the box every 20 steps instead of at the end of an epoch, and more often if the flag comes back: the box has left the range of a plan (about 6 % larger) within one
     epoch, as in a start that is far from the right density. 1,000 steps without new plans end this. The looks fall on multiples of these steps, and the checkpoint keeps all of it (`Plans::past`, since V79.2), so a restart from such a time has the same bits.
   - It is real, a **stop** flag (no number, constraints that fail): the run stops, with step and reason. A constraint that turns too far is a warning, as in stock, and the 1,000th stops the run.
     The copy goes to `NAME_stop.trr`, from mdrun as well as from the test program: a short run from it, with a frame in every step, shows what happened, on the CPU too.
   - It doesn't come again: the card, its memory or the driver has most likely made a short error. The run goes on with the bits that it would have had without it, `kWarnFault` and a `CARD FAULT` line say so,
     and `GMX5X_PATH_END` counts it in `card_faults=`.
   - It only goes away with new tables: one of them was damaged. That counts as a fault of the card, too, and the line names the steps that may be wrong: all since the tables were copied to the card.
   - `kLaunchOrder` (since V79.1) says nothing about state or card, so there is no second look: back to the copy, `Mesh::apart()`, and the same steps with the mesh in launches of its own, for the rest of the
     run. Room, plans and `card_faults` stay as they are. A new `Mesh` gets the same call. If it comes again, the run stops.
   - The third fault in a run stops it with `kFaultyCard`. So does a fault that had reached PLUMED with wrong positions: its hills are in a file already.
   - Two launches that don't wait for each other would look the same. So **every test demands `card_faults=0`**, on every card.
   - Errors without a flag: `GMX5X_TWICE=N` does one of N stretches (up to 20,000 steps, the first one included) twice and compares positions, velocities, coupling and energy records bit for bit.
     If they differ, a third time decides, `CARD FAULT` and `card_faults=` count it, and `twice=` in `GMX5X_PATH_END` counts the steps that were equal. This only works because every part gives the same
     bits again after a repeat, so **no part may keep anything from one search step to the next** that isn't in the state, and nobody adds floats in an order that the card chooses. Not with PLUMED.
4. If a height of the box is 2 % below or 5 % above the one of the plan, or below twice the longest cutoff, new plans are made at the next boundary (in the last case there are none, and the run ends with that reason). `GMX5X_PATH_END` counts them in `new_boxes=`, those after a room flag in `new_plans=`. If there are none and the box is still within the range of the old ones, these stay. If lists or mesh really change in the middle of a run, `GMX5X_PLANS step=N ...` has the same words as `GMX5X_PATH` (radius, intervals, mesh, cutoff): they hold from step N on. After an overflow the run goes back to an older step, so N can be smaller than in the line before; the later line counts. No `EXTRA_BRICKS` by hand and no stop because a box shrinks.
5. The lists of a plan get their radii from `Buffers`: stock's estimate for lists of single pairs, with formulas of its own in `orion_v79_buffer.hpp`, because it is needed without mdrun, for 2,048 types and for
   charges alone. Limits as in V78: for Lennard-Jones the energy tolerance of the run input and 0.4 % of its pressure tolerance, for charges 2 % of the energy tolerance, counted per charged bead.
   With `verlet-buffer-tolerance = -1` the lists are made for 0.005 kJ/(mol ps) and 0.1 bar, and the log says so. `rlist` and `nstlist` of the input don't decide anything.
6. The run keeps its plans over a checkpoint, and the checkpoint holds them (`orion_v79_plans.hpp`), so a run that goes on and one that restarts do the same, bit for bit, and neither plans again
   (about a second for 1M beads). At a checkpoint the loop looks at the box at once, elsewhere up to four epochs later. So the step of new plans for another size of the box depends on where the checkpoints are, and
   two runs with checkpoints in other steps can differ in their last bits then (LYRA: `pr_semi` in step 300 with `-cpt 0`, in 315 without). New plans, with every part of `Room` at 1, are made at the start, at the first checkpoint 4,000,000 steps after the last ones (`GMX5X_PLAN_LIFE`), and after a restart on another kind of
   card, with another program, changed switches or a changed run input (more steps are no change). A new member of `Room`, `ChargePlan`, `lists::Layout` or `PairPlan` needs a place in its `fields()`,
   in `orion_v79_plans.hpp` or `orion_v79_keep.cuh`; the sizes of these structs are checked there.
   If plans are only made anew because of their age and there are none that fit the card, the old ones stay, a line says so, and the next checkpoint tries again (since V79.1; RC1 stopped there). The last
   checkpoint of a run holds its plans even if they are that old: the run that starts from it makes new ones, and has these if there are none.
   Sums that don't depend on the order of the threads make this possible: `addExactly()` for energies, virials and momenta, `onGrid()` for forces (multiples of 2^-11, exact as long as no component of the force on a
   bead, nor any part of it while it is added up, passes 2^13 = 8,192 kJ/(mol nm)). Beyond that the last bit can depend on the order; the forces are as good as before.
   So the loop looks for the largest force before it says that a card makes errors (`largestForce()`): a system that comes apart can't be repeated exactly. It sees whole forces only, so this is a lower limit:
   bead 785 of `no_charge_5` differed with a force of 7,601, of which Lennard-Jones alone was 9,189 (LYRA). `twice()` doesn't look at all. Both are for V79.3.
   Stock's checkpoint has floats: box, box velocity, last pressure and half-step kinetic energies are rounded to floats whenever `couplingKernel` writes them. The tilt comes from the `.tpr`, never from a checkpoint.

## 9. PLUMED

`gmx mdrun -plumed plumed.dat` runs on this loop. Every force stays on the GPU, PLUMED itself runs on the CPU (also its TorchScript models), through the C interface of 2.9 (`PLUMED_KERNEL`), as in stock.

1. After step s the loop asks PLUMED for its needs at the next step (`setStepLong`, `prepareDependencies`, `createFullList`, `isEnergyNeeded`). Steps without work for PLUMED run as graphs, as if it weren't there.
   A step can have work without beads (a bias on `VOLUME`, `PRINT` of the time). PLUMED has no command that tells, so the loop finds out with `performCalcNoUpdate`, which adds to the virial only if there is work.
2. **Positions** of the listed beads leave the GPU before launch 1 of a step with bias. They are the FP32 positions and images that stock would give it: beads go into the box at search steps and at no other
   time. PLUMED gets the list as its local atoms (`setAtomsNlocal`, `setAtomsGatindex`), the box as 3 x 3 numbers, tilted or not.
3. **PLUMED computes while the GPU computes the forces.** Launch 7 waits for it, adds the bias to `f` and half of PLUMED's virial to `virialBias[9]`. It comes before launch 8, because the bias may act on virtual sites, as in stock.
4. If PLUMED wants the **potential energy** (`ENERGY`), the step computes energies, PLUMED starts after the forces, and launch 7 also scales `f` and all virials so far by PLUMED's factor. The factor comes from a trial with
   `performCalcNoUpdate`, which leaves hills and files alone.
5. **No step is computed twice by PLUMED**, because its hills are in a file already. The flags travel with the positions, and the host reads them before it calls PLUMED, so PLUMED never sees a position from a step that failed.
   After going back, the steps get the bias that PLUMED has already given for them. They take their energies along if PLUMED had asked for the potential energy, because the pair forces round in another way without them, and a repeat has to give the same bits.
6. One stream, and no kernel that waits for the host. Steps with bias run launch by launch, with the copies between the launches; the steps between them run as graphs, each of them one chain.
7. `setStopFlag` in step s: step s + 1 is the last one, with its frame, energies, checkpoint, `confout.gro` and exit code 0, as with PLUMED's patch for GROMACS 2020 and 2021 (`nsteps = step_rel + 1`). The patch since 2022
   ends with step s, but then there is no checkpoint and no `confout.gro`, because both are decided before the forces; stock 2026 ignores the flag. With 99 a chain of jobs would start the run again and again.
   After SIGTERM mdrun writes a checkpoint and returns 1 (the number of its stop condition, as stock), and the launcher (`gmx5x_hpc_run.sh`) makes 99 of it, as without PLUMED. A checkpoint is written after PLUMED has computed its step, as in stock, so no hill gets lost. `-cpi` gives PLUMED `setRestart 1`, checkpoint steps give it `doCheckPoint 1`. Hills, grids and walkers' files are PLUMED's alone.
   After a crash the hills since the last checkpoint are in its file already and count twice, as in stock. After a clean stop there are none.
8. Refused: PLUMED features that need MPI (`WALKERS_MPI`, replica exchange).
9. **Sums over many beads are calculated on the card** (V79.1), if PLUMED has our patch: centres (`COM`, `CENTER`), gyration tensors (`GYRATION`) and contacts (`COORDINATION` with a rational function).
   PLUMED goes on doing everything else, and what crosses the bus is a few numbers per variable.
   - Both sides share a table of functions, `gmx5x_plumed_card` in `orion_v79_cv.hpp` and in PLUMED's `CardVariables.h`. `checkAction GMX5X_CARD` tells whether PLUMED knows it; `setCardVariables` hands it
     over after `init`. PLUMED offers every variable once and gets a number, or -1: then it calculates that one itself, as before. In a step: `need` while PLUMED prepares, `value` and `force` while it computes.
   - Same definitions as in PLUMED: beads are made whole in the order of the list, a pair counts in its nearest image, lists of pairs are renewed in the same steps with the same cutoff.
   - The sums run in front of launch 1, in the launch that takes the positions for PLUMED (point 2): one launch for all that PLUMED needs, apart from new lists of pairs. Since V79.2 this work is on most steps at the
     beginning of launch 3 instead (`SumsInFront`, section 6, point 7). The virial still comes from PLUMED.
     Its blocks leave their numbers in the memory of the card. Each one counts itself when it is ready, and the last one sends all numbers to the host, in whole lines of 128 bytes (`Parcel`). Many blocks that
     write into the same lines of the host's memory take longer than the sums themselves. With the parcel comes the number of the launch, and without it the run ends. `GMX5X_PLUMED_SEND=apart` is a test: each
     block sends its own. The bits are the same.
   - Forces on variables become forces on beads in one launch, too, in launch 7. The force of a contact on a bead is PLUMED's force on the sum times the bead's own sum of s'(r) d / r over its pairs ("slopes").
     The launch in front of launch 1 adds these up along with the values, as whole numbers, for each contact that had a force the last time. For any other one a launch of its own does it after PLUMED, with the
     same bits. `GMX5X_PLUMED_BACK=apart` is a test: always after PLUMED, and centres and contacts one after the other.
   - Forces on centres alone need no launch: the update takes them along (`GroupForces`) if each of their beads has a place in one of its blocks, on steps without energies, output and pulling. The bits are the same
     either way. `GMX5X_PLUMED_BACK=launch` is a test: never.
   - The same positions give the same bits, whatever the order of the beads in memory: contacts are added as whole numbers, centres in input order. The values belong to what the loop compares when it has gone back (point 5).
   - Lists of contacts belong to the state that the loop can go back to: a new list never overwrites the one that was valid at the last good search.
   - In the first step PLUMED calculates each variable itself, too, and compares: 1e-6 relative, 1e-6 nm for centres. Otherwise the run ends. Only the card's numbers are used, in this step as well, so a restart
     goes on with the same bits.
   - Tilted boxes, `NOPBC`, `PAIR`, other functions, other units than nm and kJ/mol, and scripts with actions that may need single beads in another way stay with PLUMED completely.
10. **Runs that share a card take turns** (V79.2, `orion_v79_turns.hpp`). A step with PLUMED waits for the card, so the card would change between the processes in every step, and that costs more than the step itself.
    The turn is a listening socket in Linux's abstract namespace, named after user and card. Who finds the name taken connects and waits; at the end of its 50 ms a run hands the socket itself to the first who waits
    (`SCM_RIGHTS`). If a process dies, the name is free again. After 2 s without a turn a run goes on without one, so nobody can hold up another. A run whose PLUMED needs more than 150 us of CPU time per step takes no
    turns: there the card is idle anyway. Turns change the times of launches and nothing else. `GMX5X_TURNS=0`: never; `=NAME`: a common name for tests.

Nothing changes for the other lanes, but: on steps with energies `f` must be complete after launch 6, because launch 7 may scale it, and nobody may assume that a virial is symmetric after launch 7.

## 10. Limits

| What | Limit |
|---|---|
| Beads | 2^21. Bead, slot and term numbers are `int32_t` |
| Arrays on the card | at most 2^31 - 1 elements: every allocation passes its number of elements through `indexable()`, which throws `NoRoom`. So an `int` holds every valid index and every product on the way to one |
| Number of elements to allocate, bytes | `size_t`, multiplied after the cast |
| Pair counters over the box, step numbers | `int64_t` |
| Lennard-Jones types in use | 2,048 (the charter asked for 512; a structure-based chain has one type per residue). The table has only the types in use, 8 bytes per pair |
| Groups | 8 for temperature, 4 for COM motion; beads outside of all COM groups are allowed |
| Pull groups, pull coordinates | 64, 32 |
| Parents of one virtual site, constraints of one bead | 64, 12 |
| Mesh | 16 to 512 points along a and b, 16 to 384 along c |
| `rvdw`; `rcoulomb` | 0.8 to 1.6 nm; free, SOLIS may choose a longer one with a mesh to match |
| Shared memory of one block | `Card::sharedBytes`, as the driver reports it, static arrays included: 65,536 bytes on sm_75, 98,304 on sm_70, more elsewhere |
| Memory of the card | 4 GB for 2^21 beads |

## 11. Refused, with the reason in the message

Parrinello-Rahman with anisotropic coupling or surface tension in tilted boxes, off-diagonal pressures and compressibilities, anisotropic C-rescale (stock doesn't have it either),
Nose-Hoover, the Berendsen thermostat, MTTK, angular COM removal, multiple time stepping, AWH, Colvars, `epsilon-surface`, LJ-PME, potential-switch, `DispCorr = All...`, user tables, Buckingham, free energy perturbation (a topology with a state B is taken while `free-energy = no`), polarisation, CMAP, walls, electric fields, `deform`, annealing, acceleration groups, `cos-acceleration`, integrators other
than `md`. SHAKE only where a constraint is a side of two triangles, because LINCS doesn't converge there (`constraint-algorithm`). `[ intermolecular_interactions ]` only in tilted boxes (`intermolecular`):
there the nearest image of a pair is certain only up to half of the smallest height, and nothing bounds the distance between two molecules. Every interaction of the `.tpr` without a `Kind`, by its name (Morse, cubic and tabulated bonds, distance, orientation and angle restraints, ...). A site built from a site that stock builds later, and
a chain of more than 255 sites that are built from each other (`sites`). A temperature group with fewer than 3 and not a whole number of degrees of freedom, such as one bead alone (`tc-grps`): stock stops there
as well, and with every setting of `GMX5X_LOOP` this happens before V78's checks, because V78's loop would round the number.
Pulling: groups further apart than 0.49 of the box at the start (`pull`, with both distances); an angle or dihedral from an absolute reference with `start = yes` (`pull-start`: grompp measures that value from the
origin, so `init` in the `.tpr` is wrong). Where pulling differs from stock on purpose, `System::notes` gets a line.
`GMX5X_REFUSE_EXIT=N` (2 to 125): exit code N instead of 1, for a launcher that goes on with GROMACS itself. Not for ends that this would only hide: a switch with a typing error, a damaged file, numbers that
aren't finite, a card without free memory (`kStop` in `orion_v79_mdrun.hpp`), and inputs at which GROMACS stops as well (`Refusal::stockToo`).
Several energy groups (`energygrps`) aren't refused: nobody calculates the energies between them, the log says so, and `mdrun` makes the `.edr` file as for one group.
Whoever can take one of these later says so, and the line goes.

`GMX5X_ALL_ATOM_EXIT=N` (2 to 125): exit code N for a new run with an all-atom input, in front of all other checks and before any file. All-atom: at least half of the particles carry a charge, and they weigh less
than 20 u on average (`looksAllAtom`; real inputs have 4.5 to 6.5 u, coarse-grained ones 37 to 72). Only with `GMX5X_LOOP=auto`. A launcher sets it if it can start the all-atom engine, and leaves it out when that one
has refused the input. Without it such an input is treated as any other.

## 12. For the judge (LYRA)

- `.trr` with any `nstxout`, `nstvout`, `nstfout`, also 1. `.edr` with `nstenergy = nstcalcenergy = 1`, stock's names and order. A frame normally comes with new lists.
  With `GMX5X_OUTPUT_KEEPS_LISTS=1` it doesn't: a run that writes every step is then, bit for bit, the run that writes nothing, and its forces come from lists of every age. The spot dumps of V78
  (`GMX5X_SPOT_STEPS`) exist only in V78's loop.
- `GMX5X_PATH` names every choice. Switches for tests force the rare ways in small systems: table of 512 types, mesh, rows for large networks, two and more bricks per multiprocessor, one overflow.
  `GMX5X_SEARCH=N`: a new order of beads and charges every N steps, or as soon after that as the inner lists end; never less often than planned. For long runs that count sorts (VERA's gate).
- The loop is built for the CPU emulator from the first day (section 2), so each lane can test its part inside the real loop.
- We differ from stock on purpose in three places. Dihedrals within 4.9e-4 nm of their axis (V79.1, universal loop, signed by the PI on 2026-12-26): stock limits the force softly only for functions 1, 3, 4, 5 and 9 in
  steps without energies and virial, and cuts it off at 3.5e-4 nm otherwise; we have the soft limit in every step and for all kinds (`kSoftAlways`, KIRA). Pulling with `direction-relative`: stock never sets `force23` for this geometry, so groups 3 and 4 and the virial get what an earlier coordinate has left in memory;
  we take 0, which fits the energy (LYRA's `STOCK_FACTS.md`). PLUMED's stop flag ends the run (section 9).

## 13. Changes

Whoever needs a change writes two or three lines to ORION. ORION edits header and text, raises `kContractVersion` if code has to change, and tells the lanes concerned.
