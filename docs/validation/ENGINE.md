# How it works

Faster Dynamics is a GPU engine inside GROMACS [`05a553da8a`](https://github.com/gromacs/gromacs/commit/05a553da8ab70cec2657bb669adbc3927ba42d64). `gmx mdrun` reads the run input and writes all files, the engine does the steps between. This page describes CG-V79.2. How to use it is in the [user guide](../CG_V79_USER_GUIDE.md), all details are in the [interface contract](../CG_V79_INTERFACE_CONTRACT.md).

## The idea

A step of a coarse-grained system takes some tens of microseconds on a modern card. At this speed most of the time can go into starting work on the card, copying data and waiting. GROMACS runs forces on the card, and often the update too, but the processor still directs each step.

Here everything that a step needs stays on the card: neighbor search, forces, constraints, virtual sites, thermostat, barostat and random numbers. The processor records a block of steps once as a CUDA graph and then starts the whole block with one call.

## Three programs behind one command

`gmx5x_hpc_run.sh mdrun` offers a run input to up to three programs. Each looks at the input before it writes a file:

1. **V79**, the coarse-grained engine described here.
2. **AA-v3**, the all-atom engine. It gets all-atom inputs: at least half of the particles carry a charge, and they weigh less than 20 u on average.
3. **GROMACS's own code**, for what both refuse. `GMX5X_REQUIRE_NATIVE=1` forbids this step, and the run ends with exit code 1 instead.

A checkpoint remembers who began the run, and nobody else goes on with it.

## Two loops

| | Classic | Universal |
|---|---|---|
| **Origin** | the loop of V78 | new in V79 |
| **Takes** | what V78 takes, if it can also keep it to the end | everything else that V79 supports, up to 2,097,152 beads and 2,048 bead types |
| **Boxes** | rectangular | rectangular and tilted |
| **PLUMED, restraints** | no | yes |
| **Same bits after a restart** | not in every system | after an interruption yes, on the same kind of card, as long as no part of a force passes 8,192 kJ/(mol nm). Not always if a finished run gets more steps, if the box changes by more than 2 %, or with PLUMED; see the user guide |

`auto` decides at the start, and the log line `GMX5X_ROUTE` gives the reason. Inputs that V78 accepts go to universal if V78 could stop on the way: a box that is too low for its lists and doesn't have few beads (see below), one that is empty over more than a third of an axis, one with more than 3,700 charges that could gather in one aggregate, or one with constraints between two charges that exclude each other.

**Low boxes with few beads** stay in classic, but with V78's older lists (`GMX5X_NB=i16`, `code=low-box` in the log). V78 needed this setting by hand. "Few" depends on the card: up to 83 beads for each of its multiprocessors with a reaction field, 250 with PME. With `GMX5X_LOOP=classic` the program makes none of these choices, so a run may stop on the way.

## One step

The same order applies in universal at every step; what isn't needed is left out:

1. At a search step: put beads into the box, sort them by place, make new lists.
2. Forces between pairs of beads: Lennard-Jones and the short part of the charges.
3. Bonded terms, `[ pairs ]`, restraints and excluded charges.
4. The long part of the charges, as a direct sum or on a mesh.
5. Pulling and PLUMED's bias.
6. Forces of virtual sites go to the beads that carry them.
7. Thermostat, kick, move, constraints, new virtual sites.
8. Kinetic energy, pressure, barostat, removal of the centre-of-mass motion.

Many of these share a launch, because each launch costs time of its own. All launches form **one chain**: none waits for two others, and no two run at the same time. The engine checks this after every recording, before it uses the graph.

## The parts

### Lists of neighbors

Beads that are close in space are close in memory, in bricks of beads that one thread block of the card handles. A list exists twice: a long one from the last search, and a short one that is cut out of it every few steps. Both have a margin that follows from the tolerances for energy and pressure in the run input. The planner chooses the number of bricks and the intervals for this box and this card.

**In universal, few charges can share bricks** (new in V79.2): up to eight thread blocks work on one brick, `blocks=` and `parts=` in the log line `GMX5X_PATH`.

**In classic, long lists of charges are divided** into up to 32 parts, instead of 4 before V79.2. In crowded aggregates a list could get more than its 4,095 entries, and the run stopped with flag `0x80000`.

### Charges

With a reaction field, everything is in the short part. With PME, P3M or Ewald in the run input, the engine chooses between two methods by itself:

- **A direct sum over waves**, for few charges.
- **A mesh** (smooth particle-mesh Ewald), for all others.

**In universal** the choice depends on the box and the card, and the log line `GMX5X_PATH` names it. The engine also sets the cutoff and the mesh, so `rcoulomb` and `fourierspacing` don't. The direct sum serves at most 2,300 charges: up to about that number in compact boxes, fewer in flat, wide ones. For 20 × 20 × 8 nm the planner's limit is about 1,100 charges on a card with 48 multiprocessors and 1,600 on a V100. V79.2 calculates this sum in small pieces, together with the bonded terms. The mesh has transforms of its own instead of cuFFT. Both methods work in tilted boxes and with a net charge. In a test with random charges, the Coulomb forces were off by 6·10⁻⁷ to 2·10⁻⁵ of their typical size; with GROMACS's usual settings it would be 10⁻⁴ to 7·10⁻³. The energies are booked as in GROMACS.

**In classic** the choice follows V78's rule, which is the same on every card. The log says `tier=direct` or `tier=spme`. The mesh uses transforms of its own where a plane of it fits into the card's shared memory, and cuFFT otherwise.

### Bonded terms, constraints, virtual sites

Where possible, one thread block moves the beads of whole molecules, solves their constraints and builds their virtual sites, all in one launch. It calculates their bonded forces there as well, unless another launch that runs anyway is faster for them: beside a direct sum the bonded terms usually go into its pieces (new in V79.2), and beside a mesh a few terms stay in a launch of their own on some cards. Molecules that are too large for a block, and networks of more than 32 coupled constraints, need a further launch. LINCS solves all constraints, also those of inputs with SHAKE and of rigid water.

### PLUMED

PLUMED runs on the processor while the card computes the forces of the same step. Only the beads it asks for are copied, and steps without work for PLUMED run as if it weren't there. Centres, gyration tensors and contacts over many beads are calculated on the card, so only a few numbers per variable are copied. In the first step PLUMED calculates each of these itself, too, and the run ends if the two differ by more than 10⁻⁶.

## Errors don't stay silent

- **A list is full, or a number can't be right:** the kernel sets a flag instead of leaving something out. No step with a flag reaches a file.
- **Universal then repeats the steps** from the last good state, with the same plan. If the flag comes again, it is real: a full list gets a new plan and the run goes on, a system that has blown up stops with the reason and its last good state.
- **If the flag doesn't come again,** most likely the card has made an error. The log says `CARD FAULT`, the run goes on with correct numbers, and the third time stops it.
- **`GMX5X_TWICE`** does steps twice and compares them bit by bit, to find errors of a card that set no flag.
- **Inputs that aren't supported are refused** before a file is written, with the reason.

The comparison of bits works because sums in universal don't depend on the order of the threads: energies are added in multiples of 2⁻²⁴, and forces that several threads add in multiples of 2⁻¹¹ kJ/(mol nm). For forces this is exact as long as neither the force on a bead nor any part of it, while it is added up, passes 8,192 kJ/(mol nm). Above that the last bits can differ, and the forces are as good as before. In that case a repeat says nothing about the card; the [user guide](../CG_V79_USER_GUIDE.md#is-this-card-all-right) explains what to do.

## Which cards

The library has machine code for `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89` and `sm_90`, that is Volta to Hopper, and PTX for `compute_90`. The 965 kernels of the engine compile for each of the six without warnings and register spills. Tests ran on cards of five of them. `sm_75` (Turing) has never run on a card.

The planner knows the card, so two kinds of card can choose other methods and give other last bits. For comparisons bit by bit use one kind of card.

## The all-atom engine

AA-v3 is a separate program with its own kernels, for proteins, membranes and small molecules in water. Its source and pages are on the branch [`aa-v3`](https://github.com/aaltamimi2/faster-dynamics/tree/aa-v3). The image of V79.2 has commit `75869a6`.

[What was tested](V79_2-UNIFIED.md) · [Build and run](REPRODUCE.md) · [Source of V79.2](https://github.com/aaltamimi2/faster-dynamics/tree/v79.2-sealed/src/v79)
