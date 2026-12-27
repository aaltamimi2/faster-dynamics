# `aa_v3_md`: all-atom molecular dynamics on one GPU

Runs GROMACS input for proteins, membranes, micelles and small molecules in water, up to 2,000,000 atoms. Everything of a step runs on the card, in CUDA graphs of one chain.
Built for sm_70 to sm_90 (V100 to H100, RTX 20 to RTX 40); RTX 20 cards have less shared memory and end at about 1,100,000 atoms. **Real cards so far: RTX 4080, V100 and H100.**

```bash
aa_v3_md -s md.tpr -deffnm md                                   # a run input file of gmx grompp, GROMACS 2020 to 2026
aa_v3_md -f md.mdp -c conf.gro -p topol.top -deffnm md          # the files behind it, no grompp needed ([-n index.ndx] [-r restraint.gro])
aa_v3_md ... -cpi -maxh 24                                      # for a queue: goes on from md.aacpt if it is there, ends in time with a checkpoint
aa_v3_md mdrun -s md.tpr -deffnm md -cpi -maxh 24               # the same with the options of gmx mdrun
```
`aa_v3_md -h` lists all options. Exit code 0: complete. 99: stopped at a checkpoint (signal or `-maxh`), go on with `-cpi`. 1: error, the last line says which.

**After the word `mdrun`** the program takes the command line of `gmx mdrun`, and its files get the names that they have there (`traj_comp.xtc`, `traj.trr`, `ener.edr`, `md.log`, `confout.gro`, or the name after `-deffnm`).
Its checkpoint then is `state.cpt` or `md.cpt`, but only this program can read it. Options that tell GROMACS where to run what (`-ntomp`, `-pin`, `-pme`, `-update` ...) mean nothing here; a note in the log names them.
What the program can't do (`-plumed`, `-rerun`, `-multidir`, `-noappend` ...) is refused. As in GROMACS `-nsteps` counts from the checkpoint, and the exit code after `-maxh` is 0.

The log ends with GROMACS's lines `Performance:` and `Finished mdrun`.

**For launchers:** `GMX5X_REFUSE_EXIT=N` (2 to 125) gives exit code N instead of 1 if the program can't run the input. Nothing has been written then, so GROMACS can start in the same folder.

## What it runs
| | |
|---|---|
| Force fields | CHARMM (CMAP, Urey-Bradley, force switch, NBFIX), AMBER, GAFF, OPLS-AA; combination rules 1 to 3 |
| Bonded terms | bonds 1 and 5, angles 1 and 5, dihedrals 1, 2, 3, 4, 5 and 9, `cmap` 1, pairs 1 and 2, position restraints (`refcoord-scaling` no, com, all), dihedral restraints |
| Water | one model per system, rigid: TIP3P (also with Lennard-Jones on H, as in CHARMM), SPC, SPC/E, and four sites: TIP4P, TIP4P-Ew, TIP4P/2005, OPC. No water at all is fine, too |
| Constraints | `none`, `h-bonds`, `all-bonds` (LINCS); water with SETTLE |
| Electrostatics | PME, order 4, 12 to 256 points per edge, an even number along z (grompp picks 25 for edges near 3 nm: set `fourier-nz = 28`), every step or every second one (`mts`, or `-npme 2`) |
| Cutoff | `rcoulomb = rvdw`; potential-shift, force-switch or none; `DispCorr` no, Ener, EnerPres |
| Coupling | V-rescale (up to 8 groups), C-rescale (isotropic, semi-isotropic), or none; `comm-mode` linear (up to 4 groups) or none |
| Box | rectangular, or tilted as `gmx editconf -bt` makes it: rhombic dodecahedron (71 % of the atoms of a cube), truncated octahedron, hexagonal prism and any other box of GROMACS. Every edge, in tilted boxes ax, by and cz, at least twice the cutoff plus about 0.7 nm, with 4 fs 0.8 nm (a smaller box gets a note in the log); vacuum above a slab or around a droplet is fine |
| Time step | 2 fs; 4 fs with heavy hydrogens (LINCS 4/1 becomes 6/2 above 3 fs, with a note in the log) |

**Refused, always with the reason** (nothing is dropped silently): boxes that lean over by more than half an edge, free energy, pulling, AWH, freeze and acceleration groups, walls, other
thermostats and barostats, other integrators, virtual sites except the M site of a water, two water models in one system, unknown `.mdp` options.

## A membrane from CHARMM-GUI
Only the minimisation needs stock GROMACS. The rest runs from the files as they are:
```bash
gmx grompp -f step6.0_minimization.mdp -o min.tpr -c step5_input.gro -r step5_input.gro -p topol.top -n index.ndx && gmx mdrun -s min.tpr -deffnm step6.0_minimization
last=step6.0_minimization.gro
for n in 6.1 6.2 6.3 6.4 6.5 6.6; do
  aa_v3_md -f step${n}_equilibration.mdp -c $last -r step5_input.gro -p topol.top -n index.ndx -deffnm step${n}_equilibration || break
  last=step${n}_equilibration.gro
done
aa_v3_md -f step7_production.mdp -c $last -p topol.top -n index.ndx -deffnm step7_1
```
The `.mdp` files need `tcoupl = v-rescale` and `pcoupl = C-rescale`. Where yours still say berendsen, Nose-Hoover or Parrinello-Rahman, replace these.

## Files
- `.edr`, `.trr`, `.xtc`, `.gro`: for all GROMACS tools. The `.trr` always ends with the last positions and velocities (`gmx grompp -t`). Velocities of step t are v(t - 1/2), as in stock.
- `.aacpt`: checkpoint, the first one after a minute, then every 15 (`-cpt`). It keeps the random seed (`ld-seed = -1`) and refuses a system or settings other than its own.
- `.log`: energies, notes, speed, and how often the pair lists were built and pruned.
- Files of an older run are kept as `#NAME.1#`. `GMX_MAXBACKUP` changes that as in stock; with -1 they are deleted.

## If a run stops
| message | what to do |
|---|---|
| a coordinate or energy is not finite; atoms moved further than the pair list allows; a constraint is more than 1 % off | the system blows up: minimise longer, start with a shorter time step. The files hold the frames before that |
| the box is too small for the cutoff and the lists | the box has shrunk faster than the lists allow. The program goes on by itself with lists for a smaller box. If the box has no room for them, the message says how large it should be, or how to start |
| a list ... is full; too many atoms in one place | the program goes on by itself, from the last checkpoint or from the start, with new lists and up to 3.4 times the room. It only ends when that doesn't help |

A box that changes during equilibration needs no care: when an edge has become 1 % shorter (in a small box less than that) or 5 % longer, the program plans its lists anew, with a note in the log.

## Speed
Whole steps with lists and coupling, measured on 2026-12-24, one run each; cutoffs and meshes as the inputs have them. Writing energies and trajectories costs DHFR another 2 %. Measured again on 2026-12-26 with an RTX 4080: at most 3 % faster or slower, STMV 44 ns/day.

| System | Atoms | Time step | RTX 4080 | V100 |
|---|---|---|---|---|
| Crambin in water | 19,605 | 2 fs | 2,920 ns/day | 940 ns/day |
| One surfactant (DDAO) in water | 21,089 | 2 fs | 3,250 | 1,180 |
| The same with heavy hydrogens | 21,089 | 4 fs | 5,670 | |
| OPC water, 4 sites | 23,496 | 2 fs | 3,590 | |
| DHFR in water | 23,716 | 2 fs | 2,900 | 900 |
| GBP in water | 69,866 | 2 fs | 980 | 335 |
| Maltoporin in a CHARMM-GUI membrane | 138,195 | 4 fs | 470 | |
| Aquaporin in a membrane, two copies | 219,984 | 2.5 fs | 210 | |
| Ion channel in a membrane, two copies | 283,354 | 2.5 fs | 300 | |
| EGFR in a membrane | 465,399 | 2 fs | 92 | |
| STMV, a virus with RNA (first 500 steps) | 1,066,628 | 2 fs | 42 | |
| 640 copies of a small peptide in water (first 100 steps) | 2,007,040 | 2 fs | 32 | |

`AA_JOINT=0` in the environment runs the PME mesh in kernels of its own instead of inside the pair forces. That is slower and only meant for comparisons.

## Build
One command in the container `nvidia/cuda:12.2.2-devel-ubuntu22.04`, 5 to 7 minutes on one core and 1.4 GB of memory:
```bash
nvcc -std=c++17 -O3 -arch=sm_89 -Isrc src/aa_v3_md_cli.cu -lcufft -o aa_v3_md
```
`-arch` has to fit the card: 70 V100, 75 RTX 20, 80 A100, 86 RTX 30 and A4500, 89 RTX 40 and RTX Ada, 90 H100. No `-use_fast_math`: the lists rely on exact rounding.
One program for all of them: replace `-arch=sm_89` by one `-gencode arch=compute_NN,code=sm_NN` per card type; the time adds up, the memory doesn't.

## How it was checked
- `tests/aa_v3_stock_parity.py`: 32 systems and settings against double precision GROMACS over two steps: forces, energies, pressure tensor, box, and the same from text files. The RTX 4080 passes all 32 (last on 2026-12-26), the V100 the 23 it has run so far.
- The same comparison with files that others have made: a CHARMM-GUI membrane with maltoporin (138,195 atoms, stages 6.1, 6.3 and 7), RNase (24,040) and villin (5,006) of the public GROMACS benchmark set.
- `tests/aa_v3_engine_test.cu`: every kernel in the step loop, graphs against single launches, pair lists of every step against a search over all pairs, up to 2,007,040 atoms.
- `tests/aa_v3_program_test.py`: restarts, a shrinking box, a start that blows up, lists that overflow or are too small from the start, the seven runs of a CHARMM-GUI membrane. `tests/aa_v3_blowup_test.cu`: 14 ways to break a run; it stops within 10 steps and touches no foreign memory.

All of them run without a GPU: `tests/cuda_on_cpu/build.sh PROGRAM.cu OUT` builds the real kernels for the CPU.
