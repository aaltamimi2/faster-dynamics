# CG-V79: how to run it

For people who run simulations with the container. What the lanes agreed on is in `CG_V79_INTERFACE_CONTRACT.md`. (ORION)

## Start a run

The command is the same as with V78, with or without PLUMED:

```bash
gmx5x_hpc_run.sh mdrun -s run.tpr -deffnm md
gmx5x_hpc_run.sh mdrun -s run.tpr -deffnm md -plumed plumed.dat
```

The run input says everything else. There is nothing to choose for box size, charges or tilted boxes, and `GMX5X_SHD_EXTRA_BRICKS`, `GMX5X_NB=i16` and `GMX5X_PRUNE` have no meaning in the new loop. If a box is too low for V78's brick lists and holds few beads, V79 sets `GMX5X_NB=i16` for V78's loop by itself.

## Two loops

V79 has V78's loop ("classic") and a new one ("universal"). Every log says which one did the run, and why: `GMX5X_ROUTE asked=auto loop=universal code=box-height ...`

- **classic** takes what V78 takes, with V78's speed and results.
- **universal** takes everything else: any number of bead types and charges, tilted boxes, small boxes, PLUMED, pulling, restraints, all barostats below. V78's inputs go there too if V78 could stop in the
  middle of the run: the box is too small for its lists and has more than a few thousand beads, more than a third of it is empty along one axis, more than 3,700 charges sit in one aggregate, or constraints join two charges that are
  excluded from each other, as in a ring that carries its charge on two beads (three such runs stopped under V77, for a reason that isn't known yet).
- `GMX5X_LOOP=classic` or `GMX5X_LOOP=universal` forces one of them.
- A run that began on universal stays there, its checkpoints remember it. A run that began on classic can go on with universal: set `GMX5X_LOOP=universal` at a restart. The way back is refused.
- A run that an older image began (V78, V77) also finishes with that image: the launcher refuses such checkpoints (exit 84).

## What universal takes

| | |
|---|---|
| Size | up to 2,097,152 beads, 2,048 bead types in use |
| Boxes | rectangular and tilted (dodecahedron, octahedron, hexagonal, any other) |
| Lennard-Jones | cutoff 0.8 to 1.6 nm, potential-shift, force-switch or plain; `DispCorr` = `Ener`, `EnerPres` |
| Charges | reaction field, plain cutoff, PME, P3M-AD, Ewald; any `epsilon-r`, also with a net charge |
| Temperature | V-rescale or none, up to 8 groups. A single bead with a thermostat of its own is refused, as in GROMACS |
| Pressure | C-rescale, Berendsen, Parrinello-Rahman; isotropic, semi-isotropic, surface tension; anisotropic with the last two. Parrinello-Rahman with anisotropic coupling or surface tension needs a rectangular box |
| Centre of mass | `comm-mode` `linear` or `none`, up to 4 groups |
| Molecules | all bonded terms of Martini 2 and 3 with elastic networks, `[ pairs ]`, virtual sites, LINCS, position, flat-bottomed and dihedral restraints, frozen groups; `[ intermolecular_interactions ]` in rectangular boxes; `periodic-molecules` |
| Solved with LINCS | `constraint-algorithm = shake` and rigid water from `[ settles ]`, at least with `lincs-order = 8` and `lincs-iter = 3`; the log says so, and the line `GMX5X_PATH` has what runs: `lincs=8/3` |
| Free energy | a topology with a state B runs with `free-energy = no`: state A counts, as in GROMACS |
| Pulling | umbrella, constant force, flat-bottomed; all geometries except `transformation`; no constraint pulling, no AWH, no cosine weighting |
| PLUMED | 2.9, everything that works without MPI |

Everything else is refused before a file is written, with the reason: `GMX5X_V79 REFUSE code=tcoupl ...`. `gmx mdrun` then ends with exit code 1, the launcher goes on as in the next section. The list is in section 11 of the contract.

Energy minimization (`steep`, `cg`, `l-bfgs`) and `-rerun` run with stock's code, as in V78. A rerun also gives the energies between groups that `energygrps` asks for: a run itself doesn't calculate them, says so in the log and leaves their columns out of the `.edr` file.

## Inputs that V79 can't run (new in V79.2)

`gmx5x_hpc_run.sh mdrun` tries up to three programs. Each one looks at the input before it writes a file:

1. **V79** runs what the table above says.
2. **AA-v3**, the all-atom engine, gets all-atom inputs from V79 if it is in the image. What AA-v3 refuses goes back to V79, which can run many all-atom inputs, too, only slower.
3. **GROMACS's own code** gets what both refuse, for example `integrator = md-vv` or a Nosé-Hoover thermostat. That is much slower. It takes all processors of the job, at most 64; `OMP_NUM_THREADS=N` or `-ntomp N` sets another number.

- Each step is a line with `NOTICE` in the output, and `state.cpt.meta` says which program has the run: `engine=v79`, `aa_v3` or `stock`. At a restart it stays with that one. If V79 or AA-v3 refuses its own checkpoint, that is an error, and nobody else goes on.
- **`GMX5X_REQUIRE_NATIVE=1` forbids step 3:** the run ends with exit code 1 instead. All templates for clusters set it, so that no job spends its days on a slow run by mistake. With `--cleanenv` it has to be in `--env`; an `export` outside
  doesn't reach the container.
- There is no next program for inputs that GROMACS can't run either, for wrong settings of ours (`GMX5X_EWALD=fast`), or for a run that ends with an error later.

## PLUMED

- PLUMED computes on the CPU while the GPU computes the forces, and only the beads that it asks for are copied. Steps without work for PLUMED cost nothing extra, so a `STRIDE` for biases helps where the method allows one.
- PLUMED takes as many threads as `-ntomp` says. The launcher's default is 1; `OMP_NUM_THREADS=4` in front of it gives four.
  `-ntomp 4` does the same. With one thread a restarted run has the same bits as one that never stopped, also in tilted boxes (new in V79.1). This is about runs that were interrupted. If a run has reached its last step and gets more steps, the last bits can differ from a run that was long from the start, unless that step is a multiple of `search=` in the log's line `GMX5X_PATH`. While the box changes by more than 2 %, as in an equilibration, the last bits also depend on the steps at which checkpoints are written: a resumed run then has the bits of a run with the same checkpoints. With hills (METAD, OPES) the last bits can differ, because PLUMED reads its hills back from files with rounded digits; both runs are equally right.
  With more threads the last digits differ, which is harmless.
- **Sums over many beads run on the GPU** (V79.1): `COM`, `CENTER`, `GYRATION`, and `COORDINATION` with a rational switching function. Nothing has to be changed in the script. PLUMED's log names them:
  `The engine calculates on its card: ...`. In the first step PLUMED calculates each of them itself, too, and compares; if they differ by more than 1e-6, the run ends with a message.
  `GMX5X_PLUMED_CARD=0` leaves everything to PLUMED.
  - These stay with PLUMED and cost time if their groups are large: `NOPBC`, `PAIR`, other switching functions, `COORDINATION` with neither `NLIST` nor `D_MAX`, groups with a `COM` or `CENTER` in them, tilted boxes.
    So does a `COM` or `CENTER` that a variable with `NOPBC` or a `POSITION` uses, because its periodic image counts there.
  - One action that moves beads, such as `FIT_TO_TEMPLATE`, or one that we don't know, for example from a plugin, leaves the whole script to PLUMED; its log says which action it was.
  - Variables that are only printed cost time in the steps with `PRINT` alone. `ZDISTANCES` over a large group needs the positions of all its beads there, so a larger `STRIDE` helps.
- **Networks** (`PYTORCH_MODEL`, V79.1): a model of simple operations, such as layers with the usual activation functions, is calculated without LibTorch in every step. PLUMED's log says
  `N operations, calculated without LibTorch`, and `the same as LibTorch at N points` after a comparison before the first use. LibTorch goes on calculating all other models, and the log says why.
  `GMX5X_PLUMED_MODEL=0` leaves all of them to LibTorch.
- **What it costs:** a metadynamics script of our lab with 117,495 beads (three centres and gyration tensors, one sum over contacts) takes 80 µs per step on an RTX 4000 Ada, against 69 without PLUMED. PLUMED with
  nothing but the position of one bead already costs 7 of these 11 µs, because it works on the CPU in every step. GROMACS 2021.7 with PLUMED 2.9.2 and 8 threads needed 8,447 µs per step for the same script on an
  RTX 4000 SFF Ada, the smaller card of this name. More than one thread for PLUMED made no difference.
- **Several walkers:** one card for each is best. Runs with PLUMED that share a card take turns of 50 ms (V79.2), and together they are as fast as one alone. Measured with a development version and this
  script on an RTX 4000 SFF Ada: one run 16,700 ns/day; two runs 16,873 together, four 16,580. Without turns two made 7,847 and four 7,657, because the card had to change between them in every step.
  `turns=` and `turns_waited_s=` at the end of the log tell how it went. `GMX5X_TURNS=0` switches the turns off. There are none on a part of a card (MIG), between the runs of different users, and
  between containers with separate networks. The results are the same in all cases.
- `HILLS`, `COLVAR`, grids and `WALKERS_DIR` go on at a restart. The script stays the same, `RESTART` isn't needed.
- If a script wants to end the run (`COMMITTOR`), the next step is the last one: last frame, checkpoint, `confout.gro`, exit code 0. If PLUMED fails, for example because a variable leaves its grid,
  the run ends with exit code 1 and PLUMED's own message, and all files are good up to that step.
- `ENERGY` works as a variable, although stock's own interface to PLUMED doesn't offer it.
- Refused: `WALKERS_MPI` and replica exchange.

## Stop and restart

- After SIGTERM or at `-maxh` the run writes a checkpoint at the next possible step. The launcher then ends with 99; the same command goes on from there and appends to the files.
- With pulling and `-deffnm`, a restart by hand has to name the files, `-px md_pullx.xvg -pf md_pullf.xvg`; otherwise GROMACS can't append to them and stops. The launcher does this by itself.
- **After a crash with PLUMED, cut its files back first.** If a run ends without a last checkpoint (loss of power, `kill -9`, a stop with an error, a full disk), `HILLS` (METAD), `KERNELS` (OPES) and `COLVAR` hold lines
  beyond the checkpoint. PLUMED reads all hills, and the run adds those once more; GROMACS with PLUMED does the same. These lines cut the files back to the time of the checkpoint (LYRA's tests with METAD and OPES: 250 hills
  as in the undisturbed run, 301 without):

  ```
  t=$(gmx dump -cp md.cpt 2> /dev/null | awk '$1 == "t" && $2 == "=" {print $3; exit}')
  [ -n "$t" ] && for f in HILLS KERNELS COLVAR; do [ -e $f ] && cp $f $f.before && awk -v t="$t" '/^#/ || $1 <= t + 1e-6' $f.before > $f; done
  ```

  With several walkers this concerns the file of the walker that crashed (not tested). If `HILLS` begins with hills of an older simulation whose times are later, take off only the lines at its end. The old files stay as
  `*.before`. After SIGTERM or `-maxh` nothing has to be done, because the checkpoint then is from the last step.
- A checkpoint can be continued on another kind of card, with the launcher's option `--allow-arch-mismatch`. The run is then as good, but not the same bit for bit.
- **With PME or Ewald the plan depends on the kind of card (new in V79.1).** The program takes the fastest way for this card: the cutoff of the charges, a mesh or the direct sum, with or without lists. The direct sum
  serves up to 2,300 charges in most boxes, on a card with 48 multiprocessors (RTX 4000 Ada) only up to about 1,700 if the box is flat. In V79.1 it was 900 there and 1,500 on a V100: V79.2 calculates this sum in
  small pieces, together with the bonded terms. So a box with 900 to 2,300 charges can take another way than in V79.1. All ways have the same accuracy, about a millionth of the force, so two kinds of cards differ by
  that much from the first step on. On one kind of card a run and its restarts stay the same bit for bit. For comparisons that need the same digits, use one kind of card; the line `GMX5X_PATH` says what was chosen.
- If the force on a bead, or any part of it while it is added up (for example Lennard-Jones alone), passes 8,192 kJ/(mol nm), two equal runs may differ in the last bits. In V79.2 this is also true for
  charges with a reaction field whose bricks are shared (`blocks=` in the line `GMX5X_PATH`), where V79.1 could still repeat; `GMX5X_DIVIDE=no` avoids it there. The forces are as good as before.
- Checkpoints hold the plan of the lists, so large boxes lose no time with them. `GMX5X_PLAN_LIFE=0` makes a new plan at every checkpoint, which only helps if the structure changes quickly.

## Compared with stock GROMACS

- The physics, the files and the meaning of all energy terms are the same. Single numbers agree to 5 or 6 digits at the start; after some hundred steps every program follows a path of its own.
- The pressure can differ by some tenths of a bar, and then stock is the one that is off: without `verlet-buffer-pressure-tolerance` in the run input its short inner list misses pairs at the cutoff. Its own log
  says so ("The average pressure is off by at most 3.66 bar due to missing LJ interactions"). V79 makes its lists for 0.1 bar. Example with 117,495 beads after 2 steps: stock -78.02 bar, V79 -78.27 bar, stock
  without the inner list (`GMX_DISABLE_DYNAMICPRUNING=1`) -78.27 bar.
- With the geometry `dihedral` a moving reference may turn as often as you like. GROMACS itself takes back only one turn, so beyond 720 degrees its force has a wrong size and sign; the first release of V79 has the same error.

## Known limits of V79.2

- While the box changes by more than 2 %, as in an equilibration, the last bits also depend on where checkpoints are written.
- A run that stops before its first output leaves no log: start it again with the output on the screen saved to a file.
- For low boxes with few beads the classic loop takes `GMX5X_NB=i16` by itself, so the box cannot hit brick-list stops. On smaller cards (RTX 4000 SFF Ada, RTX A4500) those safe lists run at about 0.77–0.79× V78's
  default brick lists; on RTX 4080, V100, A100 and H100 there is no loss (0.998–1.003×). Measured with V79.1.
- All-atom boxes belong to AA-v3.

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
| `0x1`, `0x2` | the system has blown up, or a constraint can't be held | See the list below. If the message says `The system comes apart, with forces of up to ...` and the run uses PLUMED, look at the bias first: a wall or restraint that is too stiff, or one on an angle that jumps from 180 to -180 degrees |
| `0x4` | a pull distance is longer than 0.49 of the box, a virtual site has no defined place, or a FENE bond is longer than it can be | A pull group that spans the box, like a membrane, has no defined centre in its plane. Leave these directions out (`pull-coord1-dim = N N Y`) or use the geometry `cylinder`. Stock stops at the same distance |
| `0x8` | the pressure coupling would change the box by more than 10 % in one step | Equilibrate first, or use a longer `tau-p` |
| `0x10` | the card has made errors three times in this run, or PLUMED had already used a wrong position. With `GMX5X_TWICE` it can also be a good card, see "Is this card all right?" | Go on from the last checkpoint on another card, and report the node. If it happens there, too, please send us the log |
| `0x20` | the order of the beads or charges in the card's memory is wrong, also after the steps were repeated twice, constraints have let go of a pair of charges, or the random numbers of the coupling belong to another step | Alone: as for `0x10`. Together with `0x1` or `0x2` it only means that the system has blown up |
| only `0x100` to `0x800` | the lists don't fit, even with more room | Together with one of the flags above it only means that the system has blown up: then the lists overflow, too. Alone: look for a spot where beads have collapsed onto each other. A bead has about 50 others within 1.1 nm in a normal liquid; tests with up to 500 passed, and a denser spot can stop the run. A normal system shouldn't get there, so please send us the log and the run input |
| `0x80000` (classic loop) | a list of charges is longer than its 4,095 entries | V79.1 could stop like this with about 1,400 charges or more in one aggregate that reaches over the sides of the box. V79.2 divides such lists further, up to 32 parts instead of 4. If it still happens, no wrong forces are in any file: go on from the checkpoint with `GMX5X_LOOP=universal`, and please send us the log |

What makes a system blow up although it ran fine at first:

- **Torsions over angles that can become straight.** The force of a dihedral has no limit when one of its two angles reaches 180 degrees, and at 20 fs one such moment can tear a chain apart.
  `python3 src/screen_dihedrals.py molecule.itp` estimates how often it happens. Restricted bending (angle type 10) prevents it, and a time step of 10 fs makes it much rarer.
  Since V79.1 the universal loop weakens these kicks: it limits the force within 0.0005 nm of the axis, in every step and for all kinds of dihedrals. GROMACS and the classic loop do that only for torsions in steps
  without energies and pressure; otherwise they leave the force out within 0.00035 nm. So here the universal loop differs from GROMACS on purpose. By calculation, the four stiff ring models we looked at stop half as
  often or less with it at 10 fs. `auto` leaves many runs in the classic loop, for example ring models with the direct sum: `GMX5X_LOOP=universal` gives them the new limit. In the universal loop of V79.0 such stops can
  come up to 10 times as often as in V78 (calculated, too).
- **Improper dihedrals over a soft angle.** An improper turns a bead around the axis through two others. If the angle between this bead and the axis can become straight, the same happens as with torsions.
  Put the improper around another edge, one that the bead stands at right angles to.
- **Position restraints with fixed reference positions** (`refcoord-scaling = no`) together with pressure coupling and a short `tau-p`: they amplify each other. Use `refcoord-scaling = com` or a much longer `tau-p`.
- **A start structure with overlaps**, or a jump from minimization straight to the full time step.

## Is this card all right?

A card without error correction can calculate something wrong without any sign of it. The new loop can find that, because it gives the same bits whenever it does the same steps again, as long as no force on a bead, and no part of it while it is added up, passes 8,192 kJ/(mol nm):

```bash
GMX5X_TWICE=1   gmx5x_hpc_run.sh mdrun -s run.tpr -deffnm md     # every step twice, at half the speed: a test for a card that you don't trust
GMX5X_TWICE=100 gmx5x_hpc_run.sh mdrun -s run.tpr -deffnm md     # one of 100 stretches of up to 20,000 steps, the first one included: costs 1 %, but also sees only one of 100 errors
```

If the two times end differently, a third time decides which one was right, the run goes on with that, and the log says `CARD FAULT`. After the third fault in one run it stops with `0x10`. If all three times end differently, it stops at once.
`twice=N` in the last line of the log counts the steps that gave the same bits both times. It works for all inputs of the new loop except those with PLUMED. The `classic` loop
doesn't have it: `GMX5X_LOOP=universal` tests a card with any input.

**Test a card with an equilibrated system.** If a force, or any part of it while it is added up (for example Lennard-Jones alone), passes 8,192 kJ/(mol nm), the last bits depend on the order in which the card adds the forces. The two times may then differ although the card is fine, and the log says
`CARD FAULT`, or the run stops with "this card makes errors". Such forces occur at the start from a rough structure, for example. With a reaction field and `blocks=` in the line `GMX5X_PATH`, set
`GMX5X_DIVIDE=no` as well. V79.3 will tell the two cases apart.

## Messages

| In the log or on the screen | Meaning |
|---|---|
| `GMX5X_ROUTE ... loop=` | which loop does the run, and why |
| `GMX5X_PATH loop=universal pairs=... ewald=...` | what the planner chose. With PME or Ewald it picks the cutoff and the mesh itself, for example `ewald=mesh(48x48x48,planes) rcoulomb=3.500` or `ewald=direct(...)`, so `rcoulomb` here differs from the run input. The energies are booked as in stock, and the forces are more accurate than with the usual PME settings |
| `GMX5X_PLANS step=N pairs=... ewald=...` | new lists or another mesh from step N on, in the same words as `GMX5X_PATH`; normal if the box changes a lot |
| `GMX5X_V79 step N: ... the same steps once more, to see whether it comes again` | something went wrong after step N: a full list, or numbers that can't be right. The run repeats up to 100 steps, one by one, and the next line says in which step it was and why. This line can name more reasons, because one error leads to others |
| `GMX5X_V79 step N: ... didn't come again when the same steps were repeated, but there are forces of up to ...` | forces above 8,192 kJ/(mol nm) can't be added up in the same way twice, so this time the repeat says nothing about the card. The run goes on, but such forces mean that something in the system is close to blowing up |
| `GMX5X_V79 CARD FAULT n of at most 2 in one run ...` | the error didn't come again, so most likely the card has made it. The run goes on with correct numbers. Once is harmless; if a node does it often, report it. If you see it on several cards, please send us the log. V79.0 and V79.1 could report `CARD FAULT` on a healthy card when a box changed very fast or two lists were full shortly after each other. The results were right, but the third message ended the run. V79.2 has fixed this |
| `GMX5X_V79 CARD FAULT ... steps N to M have run twice, with different numbers at the end ...` | only with `GMX5X_TWICE`: most likely the card has made an error that nothing else has noticed, and the run goes on with the correct numbers. But forces above 8,192 kJ/(mol nm), also as a part of the sum, cause the same message on a good card, see "Is this card all right?". So before you blame the card, test it again with an equilibrated system. If the message comes again there, don't trust other runs of this card |
| `GMX5X_V79 step N: it has come again in step M: ...; the same steps with all tables ...` | a second repeat, now with everything copied to the card anew. The next line says what comes of it |
| `GMX5X_V79 CARD FAULT ... one of them was damaged, at an unknown time after step N ...` | the error was gone with new tables, so the card's memory had been damaged. **The steps that the line names may be wrong**: don't use them without a check, better go on from a checkpoint before step N on another card |
| `GMX5X_V79 step N: ... back to this step with new plans` | a list was full; the run repeated a few steps with new ones. No action needed |
| `GMX5X_NEW_PLAN step=N full=charge_rows used=41 old=40 new=48 asks=64 ... partners=347 partners_old=183` | what was full, and how much beads (`lj_...`) or charges (`charge_...`) have crowded together since the lists were laid out: here one charge has 347 others within the radius of the lists instead of 183, and lists like the old ones would now need 64 rows instead of 40. Normal in systems whose aggregates grow |
| `GMX5X_V79 step N: the plans of step M stay, because there are no new ones: ...` | the lists should have been laid out anew because of their age, but the card has no room for others. No action needed, the old ones are as good as before |
| `... and from here on a look at the box every 20 steps` | the box changes by more than 5 % in 100 steps, as in a start far from the right density. The run is slower until the box has been quiet for 1,000 steps |
| `GMX5X_V79 step N: new plans for a box of ...` | the box has changed. No action needed |
| `GMX5X_V79 PLUMED wants to stop: step N is the last one` | a regular end |
| `GMX5X_PATH_END ... flags=0x0 ... new_plans=N new_boxes=M ... fallbacks=0 card_faults=0` | the end of a good run. N: how often a list was full, M: how often the box had changed so much that new plans were made; both are harmless. `card_faults=1` or `2`: see `CARD FAULT` above |
| `GMX5X_V79 REFUSE code=...`, exit code 1 | the input isn't supported; nothing was written. With `GMX5X_REFUSE_EXIT=N` the exit code is N if GROMACS itself could run the input; the launcher uses that to go on with it |
| `GMX5X_V79 REFUSE code=all-atom ...` | an all-atom input: light particles, and most of them carry a charge. Only if `GMX5X_ALL_ATOM_EXIT=N` asks for it, with exit code N: a launcher then starts the all-atom engine of the image |
| `GMX5X_V79 STOP step=... failure_flags=...`, exit code 1 | the run can't go on, for example because the system has blown up; the reason follows, and `NAME_stop.trr` has the last good state |
