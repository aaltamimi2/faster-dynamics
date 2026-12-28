# CG-V79 judge

FP64 physics for everything the universal loop takes, written from the formulas and from stock GROMACS, without code from the engine. It reads a run input and the frames an engine wrote, computes each step again and says which part is wrong.

| File | What it does |
|---|---|
| `beadjudge/` | the judge: run inputs (`tpr`), pair forces and mesh (`forces`, `kernels.cpp`), bonded terms, sites, pulling, PLUMED, the step (`step`), checks and limits (`judge`), stretches without output (`follow`), an emulated engine (`fake`) |
| `systems.py`, `catalog.py` | small systems of synthetic beads, one for each group of features; no file from anywhere is needed |
| `mixtures.py` | random mixtures of molecules, settings, boxes and ensembles |
| `scripts.py` | random PLUMED scripts for run inputs that exist: centres, gyration tensors and contacts of many beads, printed and biased at all kinds of steps |
| `against_stock.py` | is the judge right? Against GROMACS 2021.7 in double and the 2026 line in single precision, at most two steps on the CPU, with and without energies |
| `selftest.py`, `plants.py` | does it pass a perfect engine, and does it find planted errors? Also in a run that has to stop |
| `suite.py` | runs V79 on all systems and judges it |
| `refused.py` | inputs that V79 has to refuse. As a command: does the judge itself stop at each of them, and at each one in `options.py` that has to be refused, unless GROMACS's own run has shown that it knows the physics? |
| `handover.py` | V79 goes on from a checkpoint of GROMACS, and GROMACS from one of V79: is what the thermostat, the barostat and the pulling remember read rightly in both directions? |
| `diagnose.py` | a run that stopped: which step was the first wrong one, which bead, which force? For a trajectory with x, v and f of every step up to the stop |
| `options.py` | 109 inputs, each with one setting or one line of the topology changed: V79 has to refuse it with the reason or to be right at every step. Nothing may be left out silently. Five of them need a file besides the run input (a table or a density map); it is written, too, otherwise mdrun itself stops before it asks V79 |
| `STOCK_FACTS.md` | what GROMACS really does where its manual is silent or its code has a bug |

## Use

```
export GMX_D=.../2021.7-double/bin/gmx_d GMX=.../2026/bin/gmx BEAD_PLUMED=.../libplumed.so BEAD_BUILD=folder/for/the/library
python3 -B systems.py SYSTEMS                       # about 1 minute each
python3 -B against_stock.py SYSTEMS
python3 -B refused.py SYSTEMS                       # 3 s
python3 -B selftest.py SYSTEMS                      # SYSTEMS plants --json FILE: the planted errors, for the gate; SYSTEMS perfect --seed 2: other roundings
python3 -B options.py SYSTEMS OPTIONS               # OPTIONS is a folder of systems, too
python3 -B scripts.py SYSTEMS SCRIPTS 1-40          # and so is SCRIPTS
python3 -B suite.py prepare KIT SYSTEMS
O=OUT bash KIT/run.sh PROGRAM                       # on the machine with the card, needs no Python; PACK=1 packs the results
python3 -B suite.py judge OUT KIT                   # V79.1: --dihedrals soft, V79.0: --dihedrals cut
python3 -B handover.py OUT KIT PROGRAM              # needs GMX and PROGRAM on the same computer; EMULATOR=1 for a V79 on the CPU emulator
```

NumPy, SciPy and g++ are needed. One thread and about 200 MB are enough for 3,500 beads. `BEAD_ROOM=4400` lets each run of `selftest.py` and `suite.py judge` wait until 4,400 MB of memory are free, and for boxes above about 700,000 beads accordingly more (the judge needs 1.4 kB for each bead).

`IMAGE=SHA256` in front of `run.sh` names the container in the receipts, `LAUNCHER=.../gmx5x_hpc_run.sh` starts the runs that get a SIGTERM with that script (it has to return 99 and go on by itself).
From V79.2 on that script hands an input that V79 refuses to GROMACS's own code, and that run ends with 99, too. So `run.sh` sets `GMX5X_REQUIRE_NATIVE=1`. Kits packed before 27 December 2026 (a to h) don't: set it outside for them.
One of them is `umbrella`, an ordinary window of umbrella sampling: with `-deffnm` alone GROMACS refuses to append to the files of the pulling, so the launcher has to name them (it does since 26 December 2026).
`suite.py receipt OUT CARD FOLDER` writes the receipts for `cg_v79_release_qual_gate.py`: every check with its value and its limit. If a card has more than one kit, each gets a name of its own (`a4500.a`, `a4500.b_2`): the gate reads the card before the first dot, and an existing file is never replaced. `suite.py judge OUT KIT --like OTHER` takes over the verdict of
another card for every run whose files have the same bits.

PROGRAM is a `gmx` with V79, or ORION's `orion_v79_md`, which has no log and no signal, and which starts from the input as it is (in mdrun GROMACS puts the start onto the constraints).
`J=4` runs four systems at a time on one card, `LOOP=universal` sets `GMX5X_LOOP` (default `auto`), `RUNS="energies steps"` makes only these runs; `suite.py judge` takes the same variable.
SYSTEMS may also be a folder of plain `.tpr` files, such as those of `validation/cg_v79_qual`: each becomes a system under its file name, with output at every step written into it.

`suite.py` runs each system with energies at every step, with forces only, twice, with a stop in between, with frames far apart, launch by launch instead of in graphs (`GMX5X_NATIVE=direct`),
with a SIGTERM, and with the engine's rarer ways (`GMX5X_EWALD=mesh`, `GMX5X_EWALD=direct`, `GMX5X_CONSTRAINT_PATCH=8`, and lists of charges, which small systems don't need by themselves:
`GMX5X_EWALD=mesh GMX5X_CHARGES=bricks`); the line `GMX5X_PATH` of the log must show that way. With 32 charges or fewer there is no list to make.

`suite.py prepare KIT SYSTEMS --switches SEED` gives each system random switches for all of its runs (file `env` in the kit; the same seed and name always give the same ones): mesh or direct sum, lists of the
charges or all pairs, another cutoff of the Ewald sum, other intervals of the search, constraints in patches, launches joined or apart, each stretch twice (`GMX5X_TWICE=1`). Small systems take few of the
engine's ways by themselves: of 100 random mixtures none used the mesh or lists of the charges. On the CPU emulator the switches also choose the card that it plays and the order of its threads; a card ignores
these. A way that a system can't go may be refused, but only with a reason and before any output. Switches of the engine that somebody sets before `run.sh` don't reach its runs, and it says so: they would change
all cases without a trace in the kit. They belong into a file `env`. A run that passes says nothing about a way that it hasn't gone, so look at the line `GMX5X_PATH` in its log.

One more run (`takeover`, only for five inputs from the tests of V78) does 50 steps with V78's loop and goes on from its checkpoint with the universal loop, which V79 does by itself at a restart when a
box has become too small for V78. The state has to be as close to FP64 as after any other 50 steps, the conserved energy has to go on where it was, and every step after the change is judged.
`FIRST=universal` rehearses that with a program that has no V78 loop; the check "V78's loop did the first part" fails then, and only that one.

Many equilibrate a system with GROMACS and go on with V79 and `-cpi`. `handover.py` does that with checkpoints that lie where the couplings need their past at once: two steps by GROMACS on the CPU that end at step 11 or
12, then V79. In step 11 the thermostat asks for the kinetic energy and Parrinello-Rahman for the pressure of the step before, from step 12 on the box has a velocity. The other way round GROMACS goes on for two steps from
a checkpoint of V79. Where one program takes over from another, beads may be in another image of the box, and virtual sites are put in place anew; nothing else of the state may change, not even in the last bit.

A step that writes a frame normally gets new pair lists, so its forces say nothing about lists that have aged. Where every step is written, `GMX5X_OUTPUT_KEEPS_LISTS=1` leaves the lists alone, and the
judge asks the log whether that has worked (`searches=`). Which pairs such a list may lack depends on its radius, and that comes from the log of the same part of the run: a second part with another
run input makes a plan of its own (`no_nested_site` on 25 December: first 1.281 nm for ten steps, then 1.213 nm for seven). If the engine plans anew in the middle of a part, V79.1 writes a line
`GMX5X_PLANS step=N ...` in the form of `GMX5X_PATH`, and from step N on the judge takes the radius and the intervals from there. RC1 says in its log only in which step it made new plans and for which
box. But its checkpoint keeps the last ones, and the judge reads them from there if step and height of the box are the same (`files.read_plan`). Plans in between that nothing names count like the ones
before them. Until version 10 all of them did, and two runs of `no_M_17156` on an RTX A4500 failed for that reason: in step 14 the box had become 1 % smaller, the new lists reached 1.229 nm for seven
steps instead of 1.308 nm for ten, and all of the pairs that were missing in step 20 had been farther apart than that in step 14, all of the others nearer (to 0.001 nm). One more run (`silent`) writes
nothing at all in its first part and works in graphs, as production does. Where it stops, it has to have the same x, v and box as the run that was judged step by step, to the last bit; only beads that
the end of a part puts back into the box are rounded once more. So what the judge says about each step holds for a run without output, too. The contract (section 6) promises these bits if all forces
are on the engine's grid. If the bits differ, it is an error, except in the following cases, where the state has to be as close to FP64 as after any other stretch (with PLUMED: as close to the run
that wrote every step). The first three were seen on a card on 25 December 2026, the last one a day later:

- a mesh, pulling or PLUMED: forces off the grid, which a step without output may add in another order;
- a tilted box: in a sum of two products the compiler may fuse either one, and in the two kernels for bonded terms it chose differently (KIRA). The suite prints a NOTE;
- a barostat: the virial is added up in single precision, block by block, and by another kernel on steps without output. In VERA's `VES_1` the box was scaled by 1 + 8.5e-9 more, and every bead with it;
- pairs that an old list may lack: the frame of step 0 gets lists of its own, so the lists of the two runs are one step apart at first;
- another loop. `GMX5X_LOOP=auto` gives a run without frames to V78's loop if that can do it, and goes on with the universal loop as soon as the input asks for frames. The judge sees that from the line `GMX5X_PATH`,
  which V78's loop writes on the screen and without the word `loop=` (`suite.by_v78`), and then takes the lists and the rules of that loop. It has two lists: an outer one, made at each search, and an inner one that is
  cut out of it every few steps (`outer=`, `search=`, `inner=`, `renew=`), and it may lack a pair that was outside of either when that was made. In `melt_2` on a V100 (1.382 nm for 25 steps, 1.25 nm for nine) these
  were 189 pairs in 50 steps. Up to version 15 the judge took the lists of the universal loop instead and called the state wrong, 12 times farther from FP64 than rounding; with the right ones it is 0.9 times. If the input
  asks for energies in that step, the conserved energy has to go on, too.

An engine may take other ways in steps that write nothing. In V79.1 the launch that moves the beads also applies the forces of simple pulling and those that PLUMED puts on centres, but only in such steps, so no force in
any file shows whether it does that rightly. Three systems are made for that: `tug` (pulling at eight coordinates, files with means over three and four steps), `tug_bias` (PLUMED as well, some beads get both forces) and
`tug_sites` (the groups contain virtual sites of all kinds, whose share has to go on to their parents). Besides the state, the lines that the pulling and PLUMED have written in the silent part are compared with those of the
run that wrote every step (`judge.without_frames`): the same times, and a number of PLUMED may be off by 1 % of its largest change from line to line. That includes the mean which begins in the silent part and ends after
the stop; whether the checkpoint has kept its first steps shows nowhere else. The file `STATE` of OPES is left out: it holds whole states, one for each checkpoint, too. The self-test puts up to eleven errors into such parts that no
frame shows, among them forces that are one step late.

Equal bits are only asked for because `steps` leaves the lists alone. In production a step with output sorts the beads anew, and with a thermostat or a barostat another output interval always gives other
last bits (KIRA). A restart repeats the bits, because the kernel depends on the step alone.

`orion_v79_md` also gets a list that is said to be full in step 13: it has to go back, make new plans and be right at every step again. The bits may differ from there on, because a new search adds up the forces in another order.
Repeats (`repeat`, `single`) and the steps after a restart are compared bit by bit on the machine with the card, equal files are deleted there.
A repeat with other bits is an error, too, unless in every component that differs first a sum can have passed 8,192 kJ/(mol nm): the engine's sums are exact only below that (contract, section 8.6). For that the
judge calculates in FP64 how large a partial sum can get: the Lennard-Jones force as one number (one thread adds it up), plus all positive or all negative Coulomb pairs and bonded terms, each by itself
(if the path line says `together`, also without the Lennard-Jones force, which can come last then; else it is there first). The whole force may be smaller, because V79.2 adds the shares of Coulomb in any order to the Lennard-Jones force that is there already (27 December 2026; until then the judge looked at the whole force only). And the difference
must be no larger than rounding can make it: (8 blocks + bonded terms on the bead) times the last place of the largest partial sum. Then all of its steps are judged, a NOTE names step and beads, and `other_bits` in
the receipt has the numbers. Some additions aren't counted: excluded pairs, the pieces of the waves with Ewald, and more
than 8 pieces with `chargebricks=none` (up to 32). So the judge can be too strict there, never too loose: such a FAIL has to be looked at by hand.
`single` is compared with `quiet`, and frames of these two hold no forces. Other bits pass only if a frame after the start is the same in both, if the run `steps`, which has the same start, shows a
component above 8,192 between that frame and the first one that differs, and if `single` then passes the same comparison with FP64 as `quiet`. A NOTE names the steps, and the row in the receipt says under `other_bits` how
many beads differ and by how much. A file that lacks frames is an error. V79.2 shows this in `no_charge_5`: up to eight blocks add the forces on a charge there, for speed, and `GMX5X_DIVIDE=no` stops that.
**What `single` is.** It sets `GMX5X_NATIVE=direct`. V78's loop then launches every kernel by itself, and so does `orion_v79_md` with `-nograph`. **V79's loop in mdrun doesn't read that word:** there `single` is a second run of
`quiet` in the same graph, in all receipts since V79.0 (found on 27 December 2026; until then this file said otherwise). What compares graph and single launches there is `silent`, whose first part runs in a graph, against
`steps`, which never does: 450 pairs with the same bits on the cards from V79.0 to V79.2 RC1.
**Other bits after a restart** get a NOTE that says why, if there is a reason: the stop lies between two searches, PLUMED reads its hills from files with rounded digits, or it makes its lists of contacts anew. "NOT EXPLAINED"
means that somebody has to look, although every step was right.
A minimization (`refused/steep.tpr`) isn't counted if `gmx` made the run: GROMACS' own code does it, as V79's user guide says. Only `orion_v79_md` has to refuse it.

One run (`files`) gives each kind of output an interval of its own, as in production: positions every 10 steps, velocities 15, forces 8, compressed positions 7, energies 12 with sums over every fourth step, the
log 9, and a last step that belongs to none of them. The runs that write everything in every step can't show whether a frame comes from the right step, or whether the averages that `gmx energy` prints hold the
right steps. The judge compares with the run `energies`; the two round differently, and a number may be off by 5 % of what one step changes in it. The self-test puts 24 errors into such files. Scripts with a `NOPBC` variable don't
get this run: a step with output puts the beads back into the box, and such a variable sees that. In one random script a centre of 61 beads moved by 0.1 nm that way, and the angle at it by 0.03 rad.

One run (`cut`, twelve systems) is killed with SIGKILL shortly after it has written a checkpoint on the way, as if its machine had lost its power, and goes on with `-append`. mdrun cuts its files back to the
checkpoint, and the sums of the energies since the last record come out of it. In the end all files have to be those of a run that went through, byte for byte. A stop by SIGTERM (`signal`) shows none of that,
since it ends with a checkpoint of the last step. Five inputs of V78's tests do the same with V78's loop. Its bits may part after a stop, so there the files have to hold the same frames, records and sums, each of
them once, and the conserved energy must not jump. V79's own runs are then started a third time, although they are complete, as a queue may do: that has to end with exit code 0 and leave every file as it is.
FP64 then does the last step once more (`last_step`). The last checkpoint holds its positions, velocities and box, and the last record holds the energies and the pressure that the program has found for them, after thousands
of steps, a kill and all the new plans on the way. The self-test finds a single pair that is missing in that step.
On a slow machine `AFTER` (seconds from the first checkpoint to the kill, 0.15) can be larger. The self-test puts more than twenty errors into such runs.

In three cases these files may lawfully be others. All three were seen on a V100 first, and each has its own rule in `suite.py`:
- **The number of steps after an early checkpoint** (`counted_anew`): GROMACS keeps the history of the energies in a checkpoint only if there is a sum already. If the checkpoint comes before the first step whose energies
  count, the run forgets how many steps it had made. That may change one number in the first record after it and one in the line above the averages of the log, by exactly these steps, and nothing else.
- **New plans for a box that changes** (`other_plans`): the engine also looks at the box at the first end of a block after a checkpoint. So the step in which it plans anew depends on the steps with checkpoints, and mdrun
  writes these by the clock. Until the first step in which only one of the two runs has new plans, all files have to be the same; after it the same frames, records and sums, and the conserved energy must not jump. On the
  CPU emulator a run that was killed has the bits of one that has written the same checkpoints.
- **A system that can't make 5,000 steps** (`both_stopped`): in `tug` a constant force pulls two groups too far apart. Both runs have to stop in the same step with the same last state, and FP64 has to end from there, too.

One run (`later`) is 5,000 steps long and writes eleven frames (fewer above 20,000 beads). Each of them is judged by itself: forces, sites, constraints, all energies and the pressure. Some errors need
thousands of steps with the same plans to show: V79 once lost pairs in half-empty boxes only after 5,400 steps. Not with PLUMED, whose bias no single frame tells (there the run with a SIGTERM does it),
and not for the systems in `RUNS_AWAY`, whose boxes or pulled molecules run away. That list comes from GROMACS itself: its CPU code ran 52 of the systems for 5,000 steps (those that get a SIGTERM for 100,000).
`pull_prints` can't come to its end, either (`suite.STOPS`): a constant force pulls two molecules apart until they are farther apart than GROMACS allows. There the engine has to stop with a reason that
covers this one, with exit code 1 and its last good state on the disk. FP64 goes on from that state and has to end within 10 steps of the engine, for the same reason. If the groups pass the
limit just where a block of steps ends, this state is the one of the very step that can't be made; so one step earlier (x - dt v) the distance still has to be allowed. The step itself isn't fixed, because
after some hundred steps each card has a path of its own: `no_atom_reference`, one of the inputs that V78 refused, ended in step 571 on one card and in step 2,599 on another, and FP64 ended in the same two
steps. What the engine has written until then has to be right.

The same can happen to a pulled system that isn't in that list, and on one card only: `pull_turns` ended in step 4,341 with V79.2 RC1 on a V100, FP64 ended in the same step, and the run of V79.1 had got
as far as 96 % of that distance. So a long run that stops for this reason is judged in the same way (`suite.ends_early`), and no frame and no energy may be missing until then. A stop that FP64 doesn't confirm fails.

**Systems that come apart.** A script of `scripts.py` may tear its system apart: in `cv_72` a stiff `ABMD` pulls at a variable that jumps when a bead changes its image. Then the engine stops because a number isn't finite.
That is no error if every step until then was right and FP64, from the last good state on and with the same hills, comes apart within 10 steps as well (`suite.came_apart`); without frames (`silent`) the run has to stop
within 10 steps of the one that writes them. Such a verdict is called `stops ...`. If it is right, it stands in the receipt's list `stopped` beside `cases`, with its input, verdict and checks; if not, it stays among the cases as a FAIL. A wrong force of the engine that tears a system apart is found by the steps before.

The engine works in stretches of 100 steps and makes new plans in between if the box has changed. Twelve systems therefore run 130 steps. In `stretch` each edge grows by
about 2 % at every coupling, in `leap_card` by about 4 %, in `squeeze`, `bias_squeeze`, `squeeze_energy` and `squeeze_tens` it shrinks by 2.6 % at the first one and by less later.
The last three have PLUMED: there V79.2 RC1 began a step again after its launch and kept what the first try had added up (27 December 2026). With `bias_squeeze` the pair forces counted twice, with `squeeze_energy` (PLUMED reads
the energy in every step) the energies, with `squeeze_tens` (a bias in the barostat's steps only) the virial. Only runs without output on the way show it, and only if the log says "the plans are right for it, too".
`leap_card` is the opposite case: the box jumps by more than any plan allows, while PLUMED's centres come from the card in front of the pair forces. The step is given up, but its forces have already raised the flag of the box.
V79.2 then writes that the flag "came up when step N had begun in a box that the plans weren't made for". The judge accepts that for the flag of the box alone. Before the loop goes back it also looks whether all beads are in
the box and in order, and that covers older steps, too: any other flag with this message is a FAIL until somebody has looked at it.

**Lists that fill up on the way.** In `gather_beads`, `gather_waves` and `gather_bias` a thin gas flies together in the middle of the box, slower than its beads move anyway, so that each bead or ion soon has two to three
times as many partners. The lists that were planned for the start overflow after some 150 steps. The engine then has to go back to the last search, plan anew and do the same steps again. No step may be missing,
doubled or wrong, and the run without output has to do the same. In `gather_tug` the files of the pulling hold means over seven and nine steps, in which a repeated step mustn't count twice. With metadynamics (`gather_bias`) PLUMED has seen these steps already: no hill and no line may come twice. The log names the most partners within the
old radius, now and when the old plans were made (`GMX5X_NEW_PLAN ... partners= partners_old=`); the judge counts them in the frames of these two steps. These systems run 330 steps. A file `env` in a system's folder
holds switches for all of its runs, here `GMX5X_SEARCH=10`: nothing may crowd together faster than its lists allow for, and those of the charges would live for 50 steps.
In production every step that is written is a search, so the engine never goes back behind a frame. With `GMX5X_OUTPUT_KEEPS_LISTS=1`, which only these tests set, it does. In `gather_beads` the list of step 95 is full in step
152: frames 95 to 151 stay in the file as the first pass has written them, frame 152 is from the second pass, and nothing in the file shows that they don't follow from each other. The judge learns it from the
log (`GMX5X_V79 step 95: in step 152 ... back to this step with new plans`, `judge.Plans`). It judges the frames of the first pass with the old lists, and the second pass from step 95 to frame 152 as a stretch
without frames (`suite.done_again`), with the bias of the first pass, because PLUMED sees every step only once. The energies of these steps are from the second pass, so they aren't compared with the frames, and the lines
of the pulling are compared with those of that stretch.

**Neither few charges nor many.** Below some hundred charges the engine always takes the direct Ewald sum, with some thousands always a mesh. In between it chooses by speed, from the third state of V79.1 on by the
kind of card (SOLIS): the direct sum up to about 900 charges on a card with 48 SMs, up to 1,900 with 108. None of my systems lay there, so `waves_640`, `waves_1300` (tilted box) and `waves_2100` were added: ions, charges
in pairs on a constraint, on rigid rings and on virtual sites, 20 to 40 charges too many of one sign, and a barostat that asks for a virial in every tenth step.

V79.1 draws the random numbers of 256 couplings at a time. `every_bath` (two thermostats) and `every_step` (C-rescale as well) couple in every step and run 330 steps, so every step on both sides of that border is
judged. Their run without output (`silent`) makes its first 300 steps in graphs; without a barostat it has to end with the same bits as the run that writes every step.

In `pull_turns` the references of two dihedrals turn by 94 and 62 degrees in each step. The force must depend on the angle between the two directions alone. GROMACS takes back one full turn at most and is wrong beyond
720 degrees (`STOCK_FACTS.md`, 27), V79.0 as well. V79.1 takes back all of them.

`pr_moving` starts with a box that is moving already, as after `grompp -t npt.cpt -e npt.edr`: with Parrinello-Rahman the run input then holds how fast the edges change. The first push comes on top of that.

`far_ahead` passes step 2^31 (43 microseconds at 20 fs). V79 counts with 64 bits. Files of the kinds `.trr` and `.xtc` hold only 32 bits of a step, in GROMACS as well, so the judge adds the rest; `.edr`, `.cpt` and the log hold the whole number.

**Other shapes, and hardly any beads.** Nearly all systems of this suite are roughly cubic and hold some thousand beads. `column` (4 x 4 x 30 nm, a mesh, C-rescale), `beam` (30 x 4 x 4 nm, reaction field,
Parrinello-Rahman) and `sheet` (12 x 12 x 3.6 nm) aren't, so bricks, mesh and waves have to be divided in other ways. `lone_chain` (16 beads), `lone_ions` (2) and `lone_bead` (one charge) are alone in an empty box.

Below three degrees of freedom the thermostat adds up single squared random numbers instead of drawing their sum at once, and GROMACS takes only whole numbers of them (`STOCK_FACTS.md`, 37). `few_ways` has groups of one
bead with two and with three. In `one_way` a bead has only one: GROMACS stops there by accident, but the physics is clear, so the engine may stop with a reason or be right. In `not_whole` (2.999) and `ten_beads` (2.7) one
bead has a thermostat of its own while the common motion is taken away. There GROMACS stops on purpose and no right answer exists, so the engine has to refuse them. The second state of V79.1 took the nearest whole number and
said nothing; the bead of `ten_beads` then had 339 +- 7 K instead of 300 K.

**What V79 runs since version 79.2.** Interactions between molecules (`between`; they exclude nothing, so the beads keep all their other forces), molecules without an end (`endless`, `periodic-molecules = yes`),
SHAKE (`shaken`), energy groups (`teams`), P3M-AD and a second state with `free-energy = no` (both in `options.py`). The engine has no SHAKE: it takes LINCS, of order 8 and with three corrections at least, and so does
the judge. Against GROMACS in double precision the judge solves the constraints exactly, as SHAKE does with a tolerance of 1e-12: they agree within 3e-13 nm. In the self-test exactly solved constraints pass, too, and LINCS
that is no finer than the input's own settings (order 4, one correction) is found. The engine writes no energies between groups; the sums are compared. Still refused: interactions between molecules in tilted boxes, and
SHAKE where a constraint is a side of two triangles (`refused.py`).
The program's line `GMX5X_PATH` says how fine its LINCS really is (`lincs=8/3`: order 8, three corrections). The judge calculates with these numbers, and a run fails if they are below what the input needs: its own settings,
with SHAKE or `[ settles ]` also 8 and 3. In the self-test (`rods`, `shaken`, `triangles`) other numbers than those that ran are found, and so is a program that leaves the input's settings without a word.
Only the start of such a run is SHAKE's work, because GROMACS's own code makes it, and that is only as exact as `shake-tol` (STOCK_FACTS.md, 41). So the judge asks two things of the first frame: every length is within
`shake-tol`, and the frame, put onto the constraints of the input to the end, is what the input itself becomes in the same way. `shaken` begins like a file with three decimals and new velocities. The judge's copy of SHAKE
agrees with GROMACS in double precision to 1e-15 nm (`against_stock.py ... begin`). In a long run (`later`) its first frame is held to `shake-tol` as well, and every other one to what LINCS makes. Four planted errors at the start are found: five times the tolerance, a wrong mass, positions or velocities left as they were.

Four systems are far denser than any real one, because V79 once lost pairs there without a flag (25 December 2026: the number of partners that two beads share was kept in 8 bits). Beads of normal size have
75 partners, in `dense` 200, in the grain of `grain_2` 430, where every bead has a site at its own place. `grain_3` (645) and `grain_4` (860) are more than the lists can hold. They may stop, but only with a
word about it, and everything they have written until then has to be right.

`bias_contacts` counts contacts with PLUMED in all the ways that `COORDINATION` can keep a list of neighbours, for large groups in a tilted box that changes its size. The container has a faster way to make
these lists; the judge asks PLUMED 2.9.0 as it was.

`bias_card` has only what V79.1 may calculate on the card for PLUMED. The beads of two groups are spread over the whole box and stand in the script in any order, because PLUMED makes a group whole in the order of
the script, and so this order decides where its centre lies. Two groups of contacts share beads: such a pair counts twice. `bias_units` calculates in Angstrom, kcal/mol and fs. PLUMED turns the positions and the
box that a program in single precision gives it into its own unit in single precision, too, so with other units than nm all its numbers change in the eighth digit; the judge rounds in the same way
(`plumed.length_unit`). In the self-test the engine's PLUMED gets real single precision through PLUMED's own interface, so that this rule is tested, too.

`scripts.py` keeps every bias weak enough for the time step: no spring makes a bead swing faster than a tenth of 1/dt^2 allows. What jumps when a bead crosses the border of the box (`NOPBC`, `POSITION`,
`DIPOLE`) or at 180 degrees gets soft springs and no `ABMD`. Not every script is sensible; if a run stops, look at its last frames first.

At the end of a part V79 puts all beads back into the box, after PLUMED has seen the last step; in the step of a search it does so before. A variable without periodic images (`NOPBC`) notices that, so the
judge shows its own PLUMED the last frame where the beads were (`as_seen`, with `search=` from the log). In both cases the images are allowed ones.

That last frame is also rounded once more (on a V100 22 of 3,506 beads, by 1e-6 nm at most), so the last lines of PLUMED's files may be off by a thousandth of what a number changes from line to line; at
most 2e-7 of it was seen. If that step has left a hill, the hill lies as much beside the judge's, and every bias after it differs in the last digits. The judge's next part therefore starts from the last
lines of the program's files (`plumed.take_over`). They are compared like all the others. The price: a last hill that is less than a thousandth beside its place isn't found any more.

`PYTORCH_MODEL` calculates in single precision, and LibTorch adds up in an order that depends on the vector instructions of the CPU. Two machines differed by up to 6.4e-8 in outputs of about 0.2, both as
far from FP64 as the other (rms 2e-8). So the judge lets a second PLUMED run with a network that is off by 1.2e-7, one unit in the last place of 1, now up, now down (`data/model_rounded.ptc`), and allows
each number the distance between the two. In the self-test outputs that are off by a millionth are found. A network without such a twin in `data` gets no allowance.

Other sums of PLUMED in double precision also have other last digits on another CPU: 7e-14 of a bias in `cv_56`, printed with 15 digits. A number may therefore be off by 1e-12 of the largest one in its column.

**Numbers that hardly change.** In `silent` and `files` a number of PLUMED may be off by a share of what it changes from line to line. That is no measure for the shape of a rigid ring (`GYRATION TYPE=GTPC_2` in `cv_9`), which changes
by nothing but rounding. If a number misses that limit, PLUMED calculates all frames again, as they are and with every coordinate off by up to one unit in the last place plus what this bead is really apart in the two
runs (`plumed.loose`, `suite.shaken`), and the number may be off by three times what that does to its column. In a file with a few lines one such try shows hardly anything (`bias_card` comes apart in step 4, after one line of
hills), so there it is the farthest of as many tries as it takes to see 20 lines. In the self-test (`bias_stiff`) a number that is off by 2e-6 nm is found.

**Sums from the card (V79.1).** RC1 gives PLUMED all positions, and PLUMED's files agree with those of the judge to the last printed digit (2 units are allowed). V79.1 adds up centres, gyration tensors
and contacts itself and gives PLUMED the sums, in double precision but in another order, so the last digits differ. If the program's log says so ("PLUMED leaves to the card: ..."), a number may be off by
1e-10 of the largest one in its column, and at least by 1e-10, also in the head of a file (`#! SET`, the weights of OPES). On the CPU emulator at most 9e-12 was seen. The rounding of the positions alone
leaves a variable hundreds of times more uncertain. Without that line in the log the strict rule holds.

**Dihedrals over straight angles.** A dihedral with an outer bead less than 4.9e-4 nm beside the axis through its two inner ones has a force that no program follows without a limit, and stock has two of them
(`STOCK_FACTS.md`, 32): a soft limit, and a hard one that cuts the term off. A whole run has to go one of these ways, and the log says which loop has made it:

| Run | Soft limit | Cut off |
|---|---|---|
| V78's loop, as stock with the bonded forces on a CPU | functions 1, 3, 4, 5 and 9 in steps without energies and virial | the same ones in all other steps; function 2 and dihedral restraints always |
| universal loop of V79.0, as stock on a GPU | never | always |
| universal loop from V79.1 on | always, all kinds | never |

The third one differs from stock on purpose, because it stops fewer runs (signed by the PI on 26 December 2026). No log tells V79.0 from V79.1, so `suite.py judge ... --dihedrals soft` demands the way of V79.1, and
`--dihedrals cut` that of V79.0; without it the universal loop may go either, but only one of them in the whole run. The judge reads from the forces which rule each kind of dihedral has followed in each step, wherever
rounding can't hide it. In real molecules a bead comes that close once in millions of steps. So there is a system for it: in `straight` 224 terms are that close all the time, because their beads are a million times
heavier than others, and it has steps with energies, steps with nothing but a virial, and plain ones. A limit at 4.5e-4 instead of 4.9e-4 nm is found there. Its beads stay where they are for some hundred steps only,
so it has no run `later`. The forces of such dihedrals are huge, and if one of the four positions is rounded, the forces on all four beads change together. So the standard error of a kind's factor counts a whole
molecule as one sample there. Beads counted one by one gave a standard error that was too small, and 1 of 40 right runs failed.
Where a dihedral is cut off, the force jumps at 3.5e-4 nm. If the bead is so close to that limit that the rounding of the positions decides (about 1e-6 nm), the judge accepts both (seen with other seeds: 2 of 12).

If both ends of a dihedral are on the axis at once, single precision can't know the sign of its angle, because that comes from the triple product of the three bonds. Where this product is less than 2^-23 of the product of
their lengths, a program may take the angle with the other sign; the judge allows what that changes (`bonded.LOST`). In 60 steps of `straight` on the CPU emulator it changed a force by more than 5 kJ/(mol nm) nine
times, and the product was never above 0.13 of that limit. A wrong sign just outside of it is found.

**Forces in rounded shares (V79.1).** Each kernel rounds the force on a bead once to the grid of 2^-11 kJ/(mol nm). In V79.1 the waves of a direct Ewald sum are shared among up to 55 blocks of threads in steps with
neither energies nor a virial, those of a mesh that works inside the launch of the bonded terms among 6, and a reaction field without lists among 32 in every step, each of them with a rounding of its own. Without lists the
direct part of an Ewald sum may also be shared among up to 8 blocks. The error stays harmless, at most 1e-3 kJ/(mol nm) (rms of a component). The log names these numbers
(`ewald=direct(columns=169,inside=55x4x2)`, `virial=74x6x2` for the steps with energies or a virial, in V79.2 `pieces=237`
for plain steps and, with `virial=pieces`, for those with a virial but without energies, `chargebricks=none,with-terms`, `chargebricks=none split=4`), and the judge counts them into the rounding that it expects
(`judge.shares`). The limits are still 3 and 10 times what it expects. A single share that is missing on one charge in one step is found.

## What the judge looks at

- **Forces**, from the velocities and from the file, against the error that single precision and the engine's grid of 2^-11 kJ/(mol nm) have to make: rms, worst bead, the strength of every kind of force, pairs near the cutoff by age of the list, single lost pairs.
  The engine shares out the force on a virtual site in multiples of that grid, and the first bead gets the rest, so that nothing is lost. With 64 beads that is up to 0.015 kJ/(mol nm) in each direction, and it's allowed.
- **Constraints, sites, frozen beads, positions, velocities, thermostat of each group, box**, against roundings in the last place. A virtual site has no motion of its own, but its velocity stands in the files, and
  whoever reads them may use it: it has to be the derivative of the site's place along the velocities of its beads, to 1e-5 nm/ps. The box has to follow from the pressure
  that the run itself has written, to the last places; in runs without energies it may be off by what the limit of the pressure explains. Positions and velocities are compared in the box that the run really has.
- **Energies, virial (nine components), pressure, temperatures, conserved energy**, on every step that has them.
- **Pulling and PLUMED**: their files number by number; the judge runs PLUMED itself. The pull files with all they can hold: references, the parts of each vector, the centres of the groups, and means over
  the steps since the last line (`pull-xout-average`, `pull-fout-average`), also across a restart. Checked against GROMACS' own files in `pull_prints`.
- **The first step of a part whose past no frame tells** (`silent`, and after a SIGTERM): if the step before has scaled the velocities or taken away a common motion, nobody can know what kinetic energy the
  thermostat has seen. The judge takes the factor of each group that fits the velocities best, asks that it isn't farther from the one of the frame than that step can explain, and judges all the rest of the
  step as usual, except for its energies.
- **Pair lists** that are used for several steps: a pair within the cutoff may be missing only if it was farther apart than the radius in the log (`r=`) when the list was made. The energy and the pressure
  of all missing pairs have to stay below the tolerances of the input (`verlet-buffer-tolerance`, `verlet-buffer-pressure-tolerance`).
  Above 384 charges the engine has lists of its own for them (`chargebricks=`), which it uses for up to 50 steps. The same rule holds there, with their radius and the engine's own Ewald splitting, and the
  engine plans them so that the missing pairs cost 2 % of the tolerance per charge (contract, section 8.5). It goes to that limit: on a card 1.02 of it was lost in an ionic liquid of 47,000 beads. So the
  judge allows 1.25 of it and 4 standard errors, because in a small box only a dozen pairs are missing at a time. In `melt_2` it finds a radius that is 0.04 nm too small.
  Which of the pairs that were outside of a list are missing? 98 of 100 are, so the judge takes each of them as missing unless the forces show by three standard errors that it is there (`judge.left_out`).
  Asking the forces alone went wrong where a bead at the edge of a dense spot had three such partners in nearly the same direction (`gather_beads`): then many combinations fit.
  How old a list is follows from `every=` and `search=` in the log. With the switch `GMX5X_SEARCH` it is what the end of the line GMX5X_PATH says; lines with later plans don't repeat that. The number of searches
  that the program counts has to fit to it.
- **Pairs on the cutoff**: the engine calculates each pair from both sides. Where rounding decides whether it is inside, it may count for one of its beads only, and both beads get room for that. If the common motion is
  taken away in the same step, the whole group answers to the push. That shows only where a few heavy bodies share it (seen on a V100 in a random script), and the judge allows as much as these pairs explain.
- **Single lost pairs**: do the errors of two beads look like the force of their pair, missing or there twice, or there although the pair is beyond the cutoff? Close to the end of a force switch these forces are smaller
  than what the interpolation on the engine's mesh does to a charge (about 1e-3 kJ/(mol nm)), and by chance that error can look like such a pair (one false finding in 1,500 runs on a V100, in a random mixture).
  So a pair that stands out is looked at once more without that error, which FP64 calculates with the numbers of the mesh in the log. Only what still stands out counts, and the verdict says how many didn't. No other
  check makes room for that error, so a mesh that is too coarse shows as before.
- **Restarts**: the step across the gap, and the same state as without a stop. The structure that mdrun writes at the end has to be the last frame.
- **Centres of pull groups after a restart** (`pull-pbc-ref-prev-step-com`): each centre comes from the images next to the centre of the step before, so after a drift only the checkpoint knows it. The judge reads it there
  (`suite.remembered`) and asks whether the positions one step earlier (x - dt v) have that centre, to 5e-4 nm; a bead half a box away may be on either side.
- **Frames that are far apart**: at most 3 times as far from FP64 as the farthest of up to ten runs in single precision, each with other roundings. These runs also round the positions inside of LINCS, before the first and
  after every pass, as GROMACS and V79 do: the velocities of constrained beads get what the multipliers make of that, on two cards a third of the last place of a position in each step, along the constraint and never
  across it. Without it the runs were too close to FP64: in `every_step`, 203 beads, a right run missed the limit by a tenth. The price: from frames 20 steps apart, lists that end 0.03 nm too early after new
  plans aren't seen any more in `plain` (3.0 times the farthest run), 0.04 nm are (7.7 times); if every step is written, 0.03 nm still is. Beads of a pair that passes the cutoff
  within 4e-6 nm get one step of that pair's force as extra room, because rounding decides there whether the force acts. If that isn't enough, two more FP64 paths, with the cutoff 4e-6 nm farther out and
  farther in, show what these beads hand on to their neighbours. If old lists may lack a pair, every bead gets half more than what that changes in FP64.
- **The box of such a frame** has to be next to one of these paths, FP64 or a run in single precision: within three units in the last place, and as far more as two such runs are from each other. Each coupling rounds
  the box, and GROMACS rounds the factors by which it is scaled, too, while V79 keeps them in double precision. Every second of the ten runs does it in V79's way. All programs that round alike make the
  same errors as long as their pressures agree, so their boxes lie next to each other, but not next to FP64: with a coupling in every step they are up to ten units away from it after 100 steps. Up to version 16 the
  box had to be next to FP64, within three times the distance of a run that didn't round the factors; 3 of 23 right runs that do would have failed there (`every_step` with other `tau-p`). Three times the
  distance of a run that does round them would be a limit that hides errors. Now a pressure that is 0.1 bar too high is found after 100 couplings. The boxes of two runs of the same input are compared
  in the same way.

The engine may split an Ewald sum at a cutoff of its own. The judge finds the split from "Coul. recip." of the first record and then holds all others to it.

## Where it differs from stock on purpose

- Pulling: the judge always takes the slope of the energy. Stock doesn't with `direction-relative` (it adds a force that was never set, `force23` in `calculateVectorForces`), with a cylinder
  along anything but +x, +y or +z (`cyl_dev` in pullutil.cpp is summed over the axes), and with a fixed point in `angle` or `dihedral` (`low_get_pull_coord_dr`: the second and third distance
  begin at the origin, too). The 2026 line also stops if a cylinder isn't the first coordinate (`make_cyl_refgrps`).
- `vdw-modifier = Force-switch`: excluded beads farther apart than `rvdw-switch` don't pull at each other. In stock's kernels they do, though the energy leaves them out.
- PLUMED's `ENERGY`: stock never passes it on. The judge does.
- `[ virtual_sites1 ]`: GROMACS 2021.7 loses the forces on these sites, the 2026 line hands them to the parent. The judge copies the loss only for comparisons with 2021.7.

Where stock is wrong but V79 copies it, the judge does, too: the tail correction with a shifted potential is that of a cutoff rounded up to a multiple of 0.002 nm (`P["rc_tail"]`), excluded charges see each other on the mesh once they are farther apart than `rcoulomb` (`P["ex_reach"]`), Parrinello-Rahman divides a surface tension by the edge in the plane instead of the height (coupling.cpp), and the virial of the smooth charge behind a net charge is an energy per volume (ewald.cpp). `BEAD_NET=physics` asks for the derivative of the energy there instead.
