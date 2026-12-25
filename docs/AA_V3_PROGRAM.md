# `aa_v3_md`: all-atom molecular dynamics on one GPU

Runs GROMACS input for proteins, membranes, micelles and small molecules in water, up to 2,000,000 atoms. Everything of a step runs on the card, in CUDA graphs of one chain.
Built for sm_70 to sm_90 (V100 to H100, RTX 20 to RTX 40); RTX 20 cards have less shared memory and end at about 1,100,000 atoms. **Real cards so far: RTX 4080 only.**

```bash
aa_v3_md -s md.tpr -deffnm md                                   # a run input file of gmx grompp, GROMACS 2020 to 2026
aa_v3_md -f md.mdp -c conf.gro -p topol.top -deffnm md          # the files behind it, no grompp needed ([-n index.ndx] [-r restraint.gro])
aa_v3_md ... -cpi -maxh 24                                      # for a queue: goes on from md.aacpt if it is there, ends in time with a checkpoint
```
`aa_v3_md -h` lists all options. Exit code 0: complete. 99: stopped at a checkpoint (signal or `-maxh`), go on with `-cpi`. 1: error, the last line says which.

## What it runs
| | |
|---|---|
| Force fields | CHARMM (CMAP, Urey-Bradley, force switch, NBFIX), AMBER, GAFF, OPLS-AA; combination rules 1 to 3 |
| Bonded terms | bonds 1 and 5, angles 1 and 5, dihedrals 1, 2, 3, 4, 5 and 9, `cmap` 1, pairs 1 and 2, position restraints |
| Water | one model per system, rigid: TIP3P (also with Lennard-Jones on H, as in CHARMM), SPC, SPC/E, and four sites: TIP4P, TIP4P-Ew, TIP4P/2005, OPC. No water at all is fine, too |
| Constraints | `none`, `h-bonds`, `all-bonds` (LINCS); water with SETTLE |
| Electrostatics | PME, order 4, 12 to 256 points per edge, every step or every second one (`mts`, or `-npme 2`) |
| Cutoff | `rcoulomb = rvdw`; potential-shift, force-switch or none; `DispCorr` no, Ener, EnerPres |
| Coupling | V-rescale (up to 8 groups), C-rescale (isotropic, semi-isotropic), or none; `comm-mode` linear (up to 4 groups) or none |
| Box | rectangular, every edge at least twice the cutoff plus about 0.6 nm; vacuum above a slab or around a droplet is fine |
| Time step | 2 fs; 4 fs with heavy hydrogens (LINCS 4/1 becomes 6/2 above 3 fs, with a note in the log) |

**Refused, always with the reason** (nothing is dropped silently): boxes that aren't rectangular, free energy, pulling, AWH, freeze and acceleration groups, walls, other
thermostats and barostats, other integrators, virtual sites except the M site of a water, two water models in one system, unknown `.mdp` options.
Two more are usual in the equilibration files of CHARMM-GUI, so do those steps with stock GROMACS: dihedral restraints, and position restraints with `refcoord-scaling` com or all.

## Files
- `.edr`, `.trr`, `.xtc`, `.gro`: for all GROMACS tools. The `.trr` always ends with the last positions and velocities (`gmx grompp -t`). Velocities of step t are v(t - 1/2), as in stock.
- `.aacpt`: checkpoint, the first one after a minute, then every 15 (`-cpt`). It keeps the random seed (`ld-seed = -1`) and refuses a system or settings other than its own.
- `.log`: energies, notes, speed, and how often the pair lists were built and pruned.

## If a run stops
| message | what to do |
|---|---|
| a coordinate or energy is not finite; atoms moved further than the pair list allows; a constraint is more than 1 % off | the system blows up: minimise longer, start with a shorter time step |
| the box is too small for the cutoff and the lists | the box has shrunk too much for the cutoff: use a larger one |
| a list ... is full; too many atoms in one place | the program goes on from its last checkpoint by itself, with new lists. It only ends when that doesn't help |

A box that changes during equilibration needs no care: when an edge has become 1 % shorter (or 5 % longer), the program plans its lists anew, with a note in the log.

## How it was checked
- `tests/aa_v3_stock_parity.py`: 23 systems and settings against double precision GROMACS over two steps: forces, energies, pressure tensor, box, and the same from text files.
- `tests/aa_v3_engine_test.cu`: every kernel in the step loop, graphs against single launches, pair lists of every step against a search over all pairs, up to 2,007,040 atoms.
- `tests/aa_v3_program_test.py`: restarts, a shrinking box, lists that overflow. `tests/aa_v3_blowup_test.cu`: 14 ways to break a run; it stops within 10 steps and touches no foreign memory.

All of them run without a GPU: `tests/cuda_on_cpu/build.sh PROGRAM.cu OUT` builds the real kernels for the CPU.
