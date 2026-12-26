# CG-V79: how to run it

For people who run simulations with the container. What the lanes agreed on is in `CG_V79_INTERFACE_CONTRACT.md`. (ORION)

## Start a run

The command is the same as with V78, with or without PLUMED:

```bash
gmx5x_hpc_run.sh mdrun -s run.tpr -deffnm md
gmx5x_hpc_run.sh mdrun -s run.tpr -deffnm md -plumed plumed.dat
```

The run input says everything else. There is nothing to choose for box size, charges or tilted boxes, and `GMX5X_SHD_EXTRA_BRICKS`, `GMX5X_NB=i16` and `GMX5X_PRUNE` have no meaning in the new loop.

## Two loops

V79 has V78's loop ("classic") and a new one ("universal"). Every log says which one did the run, and why: `GMX5X_ROUTE asked=auto loop=universal code=box-height ...`

- **classic** takes what V78 takes, with V78's speed and results.
- **universal** takes everything else: any number of bead types and charges, tilted boxes, small boxes, PLUMED, pulling, restraints, all barostats below. V78's inputs go there too if V78 could stop in the
  middle of the run: the box is too small for its lists, more than a third of it is empty along one axis, more than 3,700 charges sit in one aggregate, or constraints join two charges that are
  excluded from each other, as in a ring that carries its charge on two beads (three such runs stopped under V77, for a reason that isn't known yet).
- `GMX5X_LOOP=classic` or `GMX5X_LOOP=universal` forces one of them.
- A run that began on universal stays there, its checkpoints remember it. A V78 run can go on with universal: set `GMX5X_LOOP=universal` at a restart. The way back is refused.

## What universal takes

| | |
|---|---|
| Size | up to 2,097,152 beads, 2,048 bead types in use |
| Boxes | rectangular and tilted (dodecahedron, octahedron, hexagonal, any other) |
| Lennard-Jones | cutoff 0.8 to 1.6 nm, potential-shift, force-switch or plain; `DispCorr` = `Ener`, `EnerPres` |
| Charges | reaction field, plain cutoff, PME, Ewald; any `epsilon-r`, also with a net charge |
| Temperature | V-rescale or none, up to 8 groups |
| Pressure | C-rescale, Berendsen, Parrinello-Rahman; isotropic, semi-isotropic, surface tension; anisotropic with the last two. Parrinello-Rahman with anisotropic coupling or surface tension needs a rectangular box |
| Centre of mass | `comm-mode` `linear` or `none`, up to 4 groups |
| Molecules | all bonded terms of Martini 2 and 3 with elastic networks, `[ pairs ]`, virtual sites, LINCS, position, flat-bottomed and dihedral restraints, frozen groups |
| Pulling | umbrella, constant force, flat-bottomed; all geometries except `transformation`; no constraint pulling, no AWH, no cosine weighting |
| PLUMED | 2.9, everything that works without MPI |

Everything else is refused before a file is written, with the reason: `GMX5X_V79 REFUSE code=tcoupl ...`, exit code 1. There is no slow way through the CPU. The list is in section 11 of the contract.

Energy minimization (`steep`, `cg`, `l-bfgs`) and `-rerun` run with stock's code, as in V78. A rerun also gives the energies between groups that `energygrps` asks for.

## PLUMED

- PLUMED computes on the CPU while the GPU computes the forces, and only the beads that it asks for are copied. Steps without work for PLUMED cost nothing extra, so a `STRIDE` for biases helps where the method allows one.
- PLUMED takes as many threads as `-ntomp` says. The launcher's default is 1; `OMP_NUM_THREADS=4` in front of it gives four.
  `-ntomp 4` alone ends with an error, because the launcher has set `OMP_NUM_THREADS` to 1 by then. With one thread in a rectangular box, a restarted run has the same bits as one that never stopped, except with `METAD` or `OPES` because PLUMED reads its hills back from files with rounded digits; in tilted boxes (dodecahedron, octahedron, ...) a restarted run can also differ in the last bits (both are equally right; CG-V79.1 cures the tilted-box case).
  With more threads the last digits differ, which is harmless.
- `HILLS`, `COLVAR`, grids and `WALKERS_DIR` go on at a restart. The script stays the same, `RESTART` isn't needed.
- If a script wants to end the run (`COMMITTOR`), the next step is the last one: last frame, checkpoint, `confout.gro`, exit code 0. If PLUMED fails, for example because a variable leaves its grid,
  the run ends with exit code 1 and PLUMED's own message, and all files are good up to that step.
- `ENERGY` works as a variable, although stock's own interface to PLUMED doesn't offer it.
- Refused: `WALKERS_MPI` and replica exchange.

## Stop and restart

- After SIGTERM or at `-maxh` the run writes a checkpoint at the next possible step. The launcher then ends with 99; the same command goes on from there and appends to the files.
- With pulling and `-deffnm`, stock's own rule applies: name the files with `-px md_pullx.xvg -pf md_pullf.xvg`, otherwise a restart can't append to them.
- A checkpoint can be continued on another kind of card, with the launcher's option `--allow-arch-mismatch`. The run is then as good, but not the same bit for bit.
- Checkpoints hold the plan of the lists, so large boxes lose no time with them. `GMX5X_PLAN_LIFE=0` makes a new plan at every checkpoint, which only helps if the structure changes quickly.
- If a run stops at a checkpoint because no new plan for its lists fits, restart it from the last checkpoint with `GMX5X_PLAN_LIFE=1000000000`. If it stops at the start, restart it with `GMX5X_CHARGES=all`.

## Compared with stock GROMACS

- The physics, the files and the meaning of all energy terms are the same. Single numbers agree to 5 or 6 digits at the start; after some hundred steps every program follows a path of its own.
- The pressure can differ by some tenths of a bar, and then stock is the one that is off: without `verlet-buffer-pressure-tolerance` in the run input its short inner list misses pairs at the cutoff. Its own log
  says so ("The average pressure is off by at most 3.66 bar due to missing LJ interactions"). V79 makes its lists for 0.1 bar. Example with 117,495 beads after 2 steps: stock -78.02 bar, V79 -78.27 bar, stock
  without the inner list (`GMX_DISABLE_DYNAMICPRUNING=1`) -78.27 bar.
- With the geometry `dihedral` a moving reference must stay within 720 degrees of zero. Beyond that GROMACS folds it back one turn too few, and the force gets a wrong size and sign. V79 does the same.

## When a run stops

`GMX5X_V79 STOP step=N failure_flags=0x...` and the sentence after it say what has happened. The last checkpoint is good, and energies and pull rows are in the files up to step N.

`NAME_stop.trr` (NAME as the `.log` file) has the positions and velocities of step N, the last one that was still good. The problem comes at most 100 steps later. To see it, run these steps again with a frame in
every step, with `gen-vel = no`, `nsteps = 100` and `nstxout = 1` in `why.mdp`, a copy of your `.mdp` file:

```bash
gmx grompp -f why.mdp -c start.gro -t md_stop.trr -p topol.top -n index.ndx -o why.tpr   # then run why.tpr as usual
```

The last frames show which molecule goes wrong. If the short run doesn't stop, the problem needs exactly the state of the long run: then send us the log, the run input and `NAME_stop.trr`.

| Flag | What has happened | Usual reasons, and what helps |
|---|---|---|
| `0x1`, `0x2` | the system has blown up, or a constraint can't be held | See the list below |
| `0x4` | a pull distance is longer than 0.49 of the box, a virtual site has no defined place, or a FENE bond is longer than it can be | A pull group that spans the box, like a membrane, has no defined centre in its plane. Leave these directions out (`pull-coord1-dim = N N Y`) or use the geometry `cylinder`. Stock stops at the same distance |
| `0x8` | the pressure coupling would change the box by more than 10 % in one step | Equilibrate first, or use a longer `tau-p` |
| `0x10` | the card has made errors three times in this run, or PLUMED had already used a wrong position | Go on from the last checkpoint on another card, and report the node. If it happens there, too, please send us the log |
| `0x20` | the order of the beads or charges in the card's memory is wrong, also after the steps were repeated twice, or constraints have let go of a pair of charges | Alone: as for `0x10`. Together with `0x1` or `0x2` it only means that the system has blown up |
| only `0x100` to `0x800` | the lists don't fit, even with more room | Please send us the log and the run input. Together with one of the flags above it only means that the system has blown up: then the lists overflow, too |

What makes a system blow up although it ran fine at first:

- **Torsions over angles that can become straight.** The force of a proper dihedral has no limit when one of its two angles reaches 180 degrees, and at 20 fs one such moment can tear a chain apart. This hits stock
  and all versions of this engine. In the universal loop of V79.0 it can happen up to 10 times as often as in V78: a model near its longest time step needs a shorter one there, or `GMX5X_LOOP=classic` if V78 can take the box. `python3 src/screen_dihedrals.py molecule.itp` estimates how often it happens. Restricted bending (angle type 10) prevents it, and a time step of 10 fs makes it much rarer.
- **Improper dihedrals over a soft angle.** An improper turns a bead around the axis through two others. If the angle between this bead and the axis can become straight, the same happens as with torsions.
  Put the improper around another edge, one that the bead stands at right angles to.
- **Position restraints with fixed reference positions** (`refcoord-scaling = no`) together with pressure coupling and a short `tau-p`: they amplify each other. Use `refcoord-scaling = com` or a much longer `tau-p`.
- **A start structure with overlaps**, or a jump from minimization straight to the full time step.

## Messages

| In the log or on the screen | Meaning |
|---|---|
| `GMX5X_ROUTE ... loop=` | which loop does the run, and why |
| `GMX5X_PATH loop=universal pairs=... ewald=...` | what the planner chose. With PME or Ewald it picks the cutoff and the mesh itself, for example `ewald=mesh(48x48x48,planes) rcoulomb=3.500` or `ewald=direct(...)`, so `rcoulomb` here differs from the run input. The energies are booked as in stock, and the forces are more accurate than with the usual PME settings |
| `GMX5X_V79 step N: ... the same steps once more, to see whether it comes again` | something went wrong after step N: a full list, or numbers that can't be right. The run repeats up to 100 steps, one by one, and the next line says in which step it was and why. This line can name more reasons, because one error leads to others |
| `GMX5X_V79 CARD FAULT n of at most 2 in one run ...` | the error didn't come again, so most likely the card has made it. The run goes on with correct numbers. Once is harmless; if a node does it often, report it. If you see it on several cards, please send us the log |
| `GMX5X_V79 step N: it has come again in step M: ...; the same steps with all tables ...` | a second repeat, now with everything copied to the card anew. The next line says what comes of it |
| `GMX5X_V79 CARD FAULT ... one of them was damaged, at an unknown time after step N ...` | the error was gone with new tables, so the card's memory had been damaged. **The steps that the line names may be wrong**: don't use them without a check, better go on from a checkpoint before step N on another card |
| `GMX5X_V79 step N: ... back to this step with new plans` | a list was full; the run repeated a few steps with more room. No action needed |
| `... and from here on a look at the box every 20 steps` | the box changes by more than 5 % in 100 steps, as in a start far from the right density. The run is slower until the box has been quiet for 1,000 steps |
| `GMX5X_V79 step N: new plans for a box of ...` | the box has changed. No action needed |
| `GMX5X_V79 PLUMED wants to stop: step N is the last one` | a regular end |
| `GMX5X_PATH_END ... flags=0x0 ... new_plans=N new_boxes=M ... fallbacks=0 card_faults=0` | the end of a good run. N: how often a list was full, M: how often the box had changed so much that new plans were made; both are harmless. `card_faults=1` or `2`: see `CARD FAULT` above |
| `GMX5X_V79 REFUSE code=...`, exit code 1 | the input isn't supported; nothing was written |
| `GMX5X_V79 STOP step=... failure_flags=...`, exit code 1 | the run can't go on, for example because the system has blown up; the reason follows, and `NAME_stop.trr` has the last good state |
