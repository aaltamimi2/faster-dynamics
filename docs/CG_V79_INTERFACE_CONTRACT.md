# CG-V79 interface contract, version 1

Locked 2026-12-24 23:24 CST. ORION, from the notes of ATLAS (pair forces), SOLIS (mesh, coupling), KIRA (bonded terms, constraints) and LYRA (judge), and the PI's order on PLUMED (22:26).
The C++ half is `src/v79/orion_v79_system.hpp` (host) and `src/v79/orion_v79_state.cuh` (device). If text and header differ, the header counts.

## 1. Two loops, one program

- **classic** is the loop of V78 RC4. Its files aren't edited, and its object file has to stay the same machine code. It keeps every input that V78 takes.
- **universal** is new and takes everything else. It is one program unit with one way to run a step: brick lists, one chain of launches.
- V78's own admission is asked first. If it refuses, universal is asked. If both refuse, the run stops before it has written anything, with universal's reason
  and a nonzero exit code. `GMX5X_LOOP=auto|classic|universal` forces one of them. The log names the loop and the reason.
- Plain `gmx mdrun`, also with `-plumed plumed.dat`, has to lead into the engine inside our container. Universal needs no `-notunepme`, `-pme cpu` or `-update cpu`; it ignores what they choose.
- If V78's loop stops because a buffer was full or the box has shrunk, the program goes back to the last boundary and goes on with universal.

## 2. Files and rules

| Lane | Files in `src/v79/` | Gives |
|---|---|---|
| ORION | `orion_v79_system.hpp`, `orion_v79_state.cuh`: shared types; `orion_v79_raw.hpp`: the input as stock holds it; `orion_v79_import.hpp`: input to `System`; `orion_v79_loop.cuh`; `orion_v79_bias.cuh`: PLUMED; `orion_v79_tpr.hpp`: `.tpr` files without GROMACS; entry and output in mdrun | everything that goes in and out, step loop, graphs, going back and planning anew |
| ATLAS | `atlas_v79_lists.cuh`, `atlas_v79_nb.cuh`, `atlas_v79_pairs.cuh`, `atlas_v79_tail.hpp` | order of the beads, lists, all forces between pairs in a cutoff, `DispCorr` |
| SOLIS | `solis_v79_mesh_plan.hpp`, `solis_v79_mesh_fft.hpp`, `solis_v79_mesh.cuh`, `solis_v79_waves.cuh`, `solis_v79_coupling.cuh`; the CPU emulator `tests/cuda_on_cpu` | Ewald method, mesh and direct sum; thermostats, barostats, removal of COM motion |
| KIRA | `kira_v79_{common,terms,sites,restraints,pull,update}.cuh`, `kira_v79_{input,physics,pull}.hpp` | bonded terms, `[ pairs ]`, virtual sites, restraints, pulling, update with constraints |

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
| 1 | beads into the box, `x`, `v`, `p` in input order; `Pairs::order`; `x`, `v`, `p` in slot order; `remap` of every part | every `PairPlan::search` steps, and behind every boundary | loop, ATLAS, all |
| 2 | `Pairs::rows`: new inner lists | every `PairPlan::renew` steps, and at each search | ATLAS |
| 3 | `Pairs::forces`: Lennard-Jones, then charges, then excluded charges | every step | ATLAS |
| 4 | `Terms::forces`: bonded terms, `[ pairs ]`, restraints | every step | KIRA |
| 5 | `Mesh::forces` | every step with Ewald | SOLIS |
| 6 | `Terms::pull` | every step with pulling | KIRA |
| 7 | bias of PLUMED, section 9 | `Step::bias` | loop |
| 8 | `Terms::spread`: forces of virtual sites to their parents, with the virial that this changes; `f` of a site is 0 afterwards | every step with sites | KIRA |
| 9 | copy of `x`, `v`, `f` in input order | output steps | loop |
| 10 | `Update::step`: thermostat, kick, freezing, drift, constraints, new sites, new `p` | every step | KIRA |
| 11 | `couplingKernel`: kinetic energy, pressure, box, record, and all that the next step needs | `Step::couple.any()` | SOLIS |
| 12 | `moveKernel`: scales `x` and `v`, removes COM motion, new `p` with the new box | `Step::couple.moves()` | SOLIS |
| 13 | `Update::sites`: sites of types 2FD, 3FD, 3FAD, 3Out, 4FDN once more, because scaling has moved them off their place | `couple.scaleBox`, if there are any | KIRA |

1. **The first launch of 3 writes `f` of every slot**, also of beads without a partner. Everybody after it adds. Nobody clears `f`.
2. A kernel adds to `f[i]` without atomics only if no other thread of its launch touches bead i.
3. Everything about coupling is decided at the end of a step, also lambda and friction for the next update: v' = lambda[group] v - friction v + dt f / m, with the old v in both terms.
   Before the first step the loop launches `couplingKernel` once with offset -1 and only `thermostat` and `boxSpeed` of `couplingStep(first step - 1)`. So a new run, a restart and a run that goes on
   take the same way. In a new run the last pressure is 0, so Parrinello-Rahman pushes the box in the first step, as our line of stock does (2021.7 waits). It shows only with `nstpcouple = 1`.
4. What a step has to do is in `Step`, an argument by value. The step number for random numbers is `*State::epochStart + Step::offset`.
5. All launches go to one stream. After each capture the loop checks `roots == 1 && edges + 1 == nodes`. Inside an epoch there are only kernel launches: no host work, copies or memsets.
   Grid sizes and addresses are fixed for the life of a plan. Lists that vary in length are walked inside the kernel.
6. Sums go to `Accumulators` with FP64 atomics, only if `Step` asks for them: energies on `energies`, virials on `couple.pressure`. `couplingKernel` clears them.
   With `couple.planar` only xx + yy and zz of the sum over all lanes matter, so a kernel may write xx + yy to place 0 and zz to place 2.
7. Two lanes may put work into one launch if neither reads what the other writes or adds to. That gets a line here first.

## 7. The parts

```cpp
// ATLAS
void       sortTypes(System&);                    // for the importer: most frequent type first; table, words and stockType follow
void       tailCorrection(System&);               // for the importer: LennardJones::tailE, tailEperV, tailPperV2
bool       chargesFit(const System&, const Frame&, double rc);  // for SOLIS; the same answer for every card (limits of sm_75)
PairPlan   planPairs(const System&, const Frame&, const ChargePlan&, const Card&, const Room&);  // has `renew` and `search`, the steps between new lists and new orders
class Pairs    { Pairs(const System&, const PairPlan&);
                 void order(cudaStream_t, const uint4* pInput, const State&);  // writes inputOfSlot and slotOfInput
                 void rows(cudaStream_t, const State&, const Step&);
                 void forces(cudaStream_t, const State&, const Step&); };
// SOLIS
ChargePlan planCharges(const System&, const Frame&, fits);   // fits(rc): ATLAS's chargesFit for this frame
class Mesh     { Mesh(const System&, const ChargePlan&, const Card&, const Room&);   // its lists grow with room.charges
                 void remap(cudaStream_t, const State&);
                 void forces(cudaStream_t, const State&, const Step&); };
// solis_v79_coupling.cuh: checkCoupling, couplingStep, startCoupling, saveCoupling, couplingEnergy; the loop launches couplingKernel and moveKernel and gives the code that writes the record
// KIRA
void       markBeads(System&);                    // for the importer, last of all: kBonded, kConstrained, owner bits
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
3. A **room** flag: back to the copy, the part of `Room` that belongs to it times 1.5 (`lists`, `charges`, `box`; `kRoomOther` raises all three), new plans from that frame, the epoch once more.
   Four times in a row without success: the run stops and says what is full. `Room::box` is for whatever keeps a distance to the smallest box that a plan can live with.
   A **stop** flag (no number, constraints that fail): the run stops at once, with step and reason. A constraint that turns too far is a warning, as in stock, and the 1,000th stops the run.
4. If a height of the box is 1 % below or 5 % above the one of the plan, new plans are made at the next boundary. No `EXTRA_BRICKS` by hand and no stop because a box shrinks.
5. The lists of a plan get their radii from `Buffers`: stock's own estimate with the two tolerances of the run input. With `verlet-buffer-tolerance = -1` there are none; the plans then use 0.005 kJ/(mol ps)
   and 0.1 bar, and the log says so. `rlist` and `nstlist` of the input don't decide anything.
6. Every part of `Room` is 1 at the start and after every checkpoint, and plans are made anew at a checkpoint. So a run that goes on and one that restarts do the same, bit for bit.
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
   After going back, the steps get the bias that PLUMED has already given for them.
6. One stream, no spinning kernels. Steps with bias run launch by launch, with the copies between the launches; the steps between them run as graphs, each of them one chain.
7. `setStopFlag` ends the run after this step as a finished one: last frame, checkpoint, exit code 0, as in a GROMACS with PLUMED's patch (`bLastStep = true`; stock 2026 ignores the flag). With 99 a chain of
   jobs would start it again and again. After SIGTERM mdrun writes a checkpoint and returns 0, and the launcher (`gmx5x_hpc_run.sh`) makes 99 of it, as without PLUMED. A checkpoint is written after PLUMED has
   computed its step, as in stock, so no hill gets lost. `-cpi` gives PLUMED `setRestart 1`, checkpoint steps give it `doCheckPoint 1`. Hills, grids and walkers' files are PLUMED's alone.
   After a crash the hills since the last checkpoint are in its file already and count twice, as in stock. After a clean stop there are none.
8. Refused: PLUMED features that need MPI (`WALKERS_MPI`, replica exchange).

Nothing changes for the other lanes, but: `f` must be complete after launch 6, and nobody may assume that a virial is symmetric after launch 7.

## 10. Limits

| What | Limit |
|---|---|
| Beads | 2^21. Bead, slot and term numbers are `int32_t` |
| Every product of two sizes, byte count, offset into an array of pairs or rows | `size_t` or `int64_t`, multiplied after the cast |
| Pair counters over the box, step numbers | `int64_t` |
| Lennard-Jones types in use | 2,048 (the charter asked for 512; a structure-based chain has one type per residue). The table has only the types in use, 8 bytes per pair |
| Groups | 8 for temperature, 4 for COM motion; beads outside of all COM groups are allowed |
| Pull groups, pull coordinates | 64, 32 |
| Parents of one virtual site, constraints of one bead | 64, 12 |
| Mesh | 16 to 256 points per edge |
| `rvdw`; `rcoulomb` | 0.8 to 1.6 nm; free, SOLIS may choose a longer one with a mesh to match |
| Shared memory of one block | `Card::sharedBytes`, as the driver reports it, static arrays included: 65,536 bytes on sm_75, 98,304 on sm_70, more elsewhere |
| Memory of the card | 4 GB for 2^21 beads |

## 11. Refused, with the reason in the message

Parrinello-Rahman with anisotropic coupling or surface tension in tilted boxes, off-diagonal pressures and compressibilities, anisotropic C-rescale (stock doesn't have it either),
Nose-Hoover, MTTK, angular COM removal, more than one energy group, LJ-PME, potential-switch, `DispCorr = All...`, user tables, Buckingham, free energy perturbation, polarisation, CMAP, walls, electric fields, `deform`, annealing, acceleration groups, `cos-acceleration`, SHAKE, `[ intermolecular_interactions ]`, integrators other
than `md`. Every interaction of the `.tpr` without a `Kind`, by its name (Morse, cubic and tabulated bonds, distance, orientation and angle restraints, ...). A site built from a site that stock builds later.
Whoever can take one of these later says so, and the line goes.

## 12. For the judge (LYRA)

- `.trr` with any `nstxout`, `nstvout`, `nstfout`, also 1. `.edr` with `nstenergy = nstcalcenergy = 1`, stock's names and order. `GMX5X_SPOT_STEPS` as in V78, with nine box elements and 64-bit counts.
- `GMX5X_PATH` names every choice. Switches for tests force the rare ways in small systems: table of 512 types, mesh, rows for large networks, two and more bricks per multiprocessor, one overflow.
- The loop is built for the CPU emulator from the first day (section 2), so each lane can test its part inside the real loop.
- We differ from stock on purpose in two places. Pulling with `direction-relative`: stock never sets `force23` for this geometry, so groups 3 and 4 and the virial get what an earlier coordinate has left in memory;
  we take 0, which fits the energy (LYRA's `STOCK_FACTS.md`). PLUMED's stop flag ends the run (section 9).

## 13. Changes

Whoever needs a change writes two or three lines to ORION. ORION edits header and text, raises `kContractVersion` if code has to change, and tells the lanes concerned.
