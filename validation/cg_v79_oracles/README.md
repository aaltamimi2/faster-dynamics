# CG-V79 judge

FP64 physics for everything the universal loop takes, written from the formulas and from stock GROMACS, without code from the engine. It reads a run input and the frames an engine wrote, computes each step again and says which part is wrong.

| File | What it does |
|---|---|
| `beadjudge/` | the judge: run inputs (`tpr`), pair forces and mesh (`forces`, `kernels.cpp`), bonded terms, sites, pulling, PLUMED, the step (`step`), checks and limits (`judge`), stretches without output (`follow`), an emulated engine (`fake`) |
| `systems.py`, `catalog.py` | small systems of synthetic beads, one for each group of features; no file from anywhere is needed |
| `mixtures.py` | random mixtures of molecules, settings, boxes and ensembles |
| `against_stock.py` | is the judge right? Against GROMACS 2021.7 in double and the 2026 line in single precision, at most two steps on the CPU |
| `selftest.py`, `plants.py` | does it pass a perfect engine, and does it find planted errors? Also in a run that has to stop |
| `suite.py`, `refused.py` | runs V79 on all systems and judges it; also inputs that V79 has to refuse |
| `diagnose.py` | a run that stopped: which step was the first wrong one, which bead, which force? For a trajectory with x, v and f of every step up to the stop |
| `options.py` | 109 inputs, each with one setting or one line of the topology changed: V79 has to refuse it with the reason or to be right at every step. Nothing may be left out silently. Five of them need a file besides the run input (a table or a density map); it is written, too, otherwise mdrun itself stops before it asks V79 |
| `STOCK_FACTS.md` | what GROMACS really does where its manual is silent or its code has a bug |

## Use

```
export GMX_D=.../2021.7-double/bin/gmx_d GMX=.../2026/bin/gmx BEAD_PLUMED=.../libplumed.so BEAD_BUILD=folder/for/the/library
python3 -B systems.py SYSTEMS                       # about 1 minute each
python3 -B against_stock.py SYSTEMS
python3 -B selftest.py SYSTEMS                      # SYSTEMS plants --json FILE: the planted errors, for the gate
python3 -B options.py SYSTEMS OPTIONS               # OPTIONS is a folder of systems, too
python3 -B suite.py prepare KIT SYSTEMS
O=OUT bash KIT/run.sh PROGRAM                       # on the machine with the card, needs no Python; PACK=1 packs the results
python3 -B suite.py judge OUT KIT
```

NumPy, SciPy and g++ are needed. One thread and about 200 MB are enough for 3,500 beads. `BEAD_ROOM=4400` lets each run of `selftest.py` and `suite.py judge` wait until 4,400 MB of memory are free, and for boxes above about 700,000 beads accordingly more (the judge needs 1.4 kB for each bead).

`IMAGE=SHA256` in front of `run.sh` names the container in the receipts, `LAUNCHER=.../gmx5x_hpc_run.sh` starts the runs that get a SIGTERM with that script (it has to return 99 and go on by itself).
`suite.py receipt OUT CARD FOLDER` writes the receipts for `cg_v79_release_qual_gate.py`: every check with its value and its limit. If a card has more than one kit, each gets a name of its own (`a4500.a`, `a4500.b_2`): the gate reads the card before the first dot, and an existing file is never replaced. `suite.py judge OUT KIT --like OTHER` takes over the verdict of
another card for every run whose files have the same bits.

PROGRAM is a `gmx` with V79, or ORION's `orion_v79_md`, which has no log and no signal, and which starts from the input as it is (in mdrun GROMACS puts the start onto the constraints).
`J=4` runs four systems at a time on one card, `LOOP=universal` sets `GMX5X_LOOP` (default `auto`), `RUNS="energies steps"` makes only these runs; `suite.py judge` takes the same variable.
SYSTEMS may also be a folder of plain `.tpr` files, such as those of `validation/cg_v79_qual`: each becomes a system under its file name, with output at every step written into it.

`suite.py` runs each system with energies at every step, with forces only, twice, with a stop in between, with frames far apart, launch by launch instead of in graphs (`GMX5X_NATIVE=direct`),
with a SIGTERM, and with the engine's rarer ways (`GMX5X_EWALD=mesh`, `GMX5X_EWALD=direct`, `GMX5X_CONSTRAINT_PATCH=8`, and lists of charges, which small systems don't need by themselves:
`GMX5X_EWALD=mesh GMX5X_CHARGES=bricks`); the line `GMX5X_PATH` of the log must show that way.

One more run (`takeover`, only for five inputs from the tests of V78) does 50 steps with V78's loop and goes on from its checkpoint with the universal loop, which V79 does by itself at a restart when a
box has become too small for V78. The state has to be as close to FP64 as after any other 50 steps, the conserved energy has to go on where it was, and every step after the change is judged.
`FIRST=universal` rehearses that with a program that has no V78 loop; the check "V78's loop did the first part" fails then, and only that one.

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
that wrote every step). The first three were seen on a card on 25 December 2026:

- a mesh, pulling or PLUMED: forces off the grid, which a step without output may add in another order;
- a tilted box: in a sum of two products the compiler may fuse either one, and in the two kernels for bonded terms it chose differently (KIRA). The suite prints a NOTE;
- a barostat: the virial is added up in single precision, block by block, and by another kernel on steps without output. In VERA's `VES_1` the box was scaled by 1 + 8.5e-9 more, and every bead with it;
- pairs that an old list may lack: the frame of step 0 gets lists of its own, so the lists of the two runs are one step apart at first.

Equal bits are only asked for because `steps` leaves the lists alone. In production a step with output sorts the beads anew, and with a thermostat or a barostat another output interval always gives other
last bits (KIRA). A restart repeats the bits, because the kernel depends on the step alone.

`orion_v79_md` also gets a list that is said to be full in step 13: it has to go back, make new plans and be right at every step again. The bits may differ from there on, because a new search adds up the forces in another order.
Repeats, single launches and the steps after a restart are compared bit by bit on the machine with the card, equal files are deleted there.
A repeat with other bits is an error, too, unless every bead that differs first carries a force component above 8,192 kJ/(mol nm): the engine's sums are exact only below that (contract, section 8.6). Then
all of its steps are judged, and a NOTE names the step and the bead.
A minimization (`refused/steep.tpr`) isn't counted if `gmx` made the run: GROMACS' own code does it, as V79's user guide says. Only `orion_v79_md` has to refuse it.

One run (`later`) is 5,000 steps long and writes eleven frames (fewer above 20,000 beads). Each of them is judged by itself: forces, sites, constraints, all energies and the pressure. Some errors need
thousands of steps with the same plans to show: V79 once lost pairs in half-empty boxes only after 5,400 steps. Not with PLUMED, whose bias no single frame tells (there the run with a SIGTERM does it),
and not for the systems in `RUNS_AWAY`, whose boxes or pulled molecules run away. That list comes from GROMACS itself: its CPU code ran 52 of the systems for 5,000 steps (those that get a SIGTERM for 100,000).
`pull_prints` can't come to its end, either (`suite.STOPS`): a constant force pulls two molecules apart until they are farther apart than GROMACS allows. There the engine has to stop with a reason that
covers this one, with exit code 1 and its last good state on the disk. FP64 goes on from that state and has to end within 10 steps of the engine, for the same reason. If the groups pass the
limit just where a block of steps ends, this state is the one of the very step that can't be made; so one step earlier (x - dt v) the distance still has to be allowed. The step itself isn't fixed, because
after some hundred steps each card has a path of its own: `no_atom_reference`, one of the inputs that V78 refused, ended in step 571 on one card and in step 2,599 on another, and FP64 ended in the same two
steps. What the engine has written until then has to be right.

The engine works in stretches of 100 steps and makes new plans in between if the box has changed. Nine systems therefore run 130 steps. In `stretch` each edge grows by
about 2 % at every coupling, in `squeeze` and `bias_squeeze` it shrinks by 2.6 % at the first one and by less later.

Four systems are far denser than any real one, because V79 once lost pairs there without a flag (25 December 2026: the number of partners that two beads share was kept in 8 bits). Beads of normal size have
75 partners, in `dense` 200, in the grain of `grain_2` 430, where every bead has a site at its own place. `grain_3` (645) and `grain_4` (860) are more than the lists can hold. They may stop, but only with a
word about it, and everything they have written until then has to be right.

`bias_contacts` counts contacts with PLUMED in all the ways that `COORDINATION` can keep a list of neighbours, for large groups in a tilted box that changes its size. The container has a faster way to make
these lists; the judge asks PLUMED 2.9.0 as it was.

At the end of a part V79 puts all beads back into the box, after PLUMED has seen the last step; in the step of a search it does so before. A variable without periodic images (`NOPBC`) notices that, so the
judge shows its own PLUMED the last frame where the beads were (`as_seen`, with `search=` from the log). In both cases the images are allowed ones.

That last frame is also rounded once more (on a V100 22 of 3,506 beads, by 1e-6 nm at most), so the last lines of PLUMED's files may be off by a thousandth of what a number changes from line to line; at
most 2e-7 of it was seen. If that step has left a hill, the hill lies as much beside the judge's, and every bias after it differs in the last digits. The judge's next part therefore starts from the last
lines of the program's files (`plumed.take_over`). They are compared like all the others. The price: a last hill that is less than a thousandth beside its place isn't found any more.

`PYTORCH_MODEL` calculates in single precision, and LibTorch adds up in an order that depends on the vector instructions of the CPU. Two machines differed by up to 6.4e-8 in outputs of about 0.2, both as
far from FP64 as the other (rms 2e-8). So the judge lets a second PLUMED run with a network that is off by 1.2e-7, one unit in the last place of 1, now up, now down (`data/model_rounded.ptc`), and allows
each number the distance between the two. In the self-test outputs that are off by a millionth are found. A network without such a twin in `data` gets no allowance.

## What the judge looks at

- **Forces**, from the velocities and from the file, against the error that single precision and the engine's grid of 2^-11 kJ/(mol nm) have to make: rms, worst bead, the strength of every kind of force, pairs near the cutoff by age of the list, single lost pairs.
  The engine shares out the force on a virtual site in multiples of that grid, and the first bead gets the rest, so that nothing is lost. With 64 beads that is up to 0.015 kJ/(mol nm) in each direction, and it's allowed.
- **Constraints, sites, frozen beads, positions, velocities, thermostat of each group, box**, against roundings in the last place. The box has to follow from the pressure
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
  judge allows 1.25 of it and 4 standard errors, because in a small box only a dozen pairs are missing at a time. In `melt_2` it finds a radius that is 0.04 nm too small. A charge pair whose force is lost in
  the rounding counts as missing.
- **Restarts**: the step across the gap, and the same state as without a stop. The structure that mdrun writes at the end has to be the last frame.
- **Frames that are far apart**: at most 3 times as far from FP64 as the farthest of up to ten runs in single precision, each with other roundings. Beads of a pair that passes the cutoff
  within 4e-6 nm get one step of that pair's force as extra room, because rounding decides there whether the force acts. If that isn't enough, two more FP64 paths, with the cutoff 4e-6 nm farther out and
  farther in, show what these beads hand on to their neighbours. If old lists may lack a pair, every bead gets half more than what that changes in FP64.

The engine may split an Ewald sum at a cutoff of its own. The judge finds the split from "Coul. recip." of the first record and then holds all others to it.

## Where it differs from stock on purpose

- Pulling: the judge always takes the slope of the energy. Stock doesn't with `direction-relative` (it adds a force that was never set, `force23` in `calculateVectorForces`), with a cylinder
  along anything but +x, +y or +z (`cyl_dev` in pullutil.cpp is summed over the axes), and with a fixed point in `angle` or `dihedral` (`low_get_pull_coord_dr`: the second and third distance
  begin at the origin, too). The 2026 line also stops if a cylinder isn't the first coordinate (`make_cyl_refgrps`).
- `vdw-modifier = Force-switch`: excluded beads farther apart than `rvdw-switch` don't pull at each other. In stock's kernels they do, though the energy leaves them out.
- PLUMED's `ENERGY`: stock never passes it on. The judge does.
- `[ virtual_sites1 ]`: GROMACS 2021.7 loses the forces on these sites, the 2026 line hands them to the parent. The judge copies the loss only for comparisons with 2021.7.

Where stock is wrong but V79 copies it, the judge does, too: the tail correction with a shifted potential is that of a cutoff rounded up to a multiple of 0.002 nm (`P["rc_tail"]`), excluded charges see each other on the mesh once they are farther apart than `rcoulomb` (`P["ex_reach"]`), Parrinello-Rahman divides a surface tension by the edge in the plane instead of the height (coupling.cpp), and the virial of the smooth charge behind a net charge is an energy per volume (ewald.cpp). `BEAD_NET=physics` asks for the derivative of the energy there instead.
