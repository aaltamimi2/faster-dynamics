# CG-V79 judge

FP64 physics for everything the universal loop takes, written from the formulas and from stock GROMACS, without code from the engine. It reads a run input and the frames an engine wrote, computes each step again and says which part is wrong.

| File | What it does |
|---|---|
| `beadjudge/` | the judge: run inputs (`tpr`), pair forces and mesh (`forces`, `kernels.cpp`), bonded terms, sites, pulling, PLUMED, the step (`step`), checks and limits (`judge`), stretches without output (`follow`), an emulated engine (`fake`) |
| `systems.py`, `catalog.py` | small systems of synthetic beads, one for each group of features; no file from anywhere is needed |
| `mixtures.py` | random mixtures of molecules, settings, boxes and ensembles |
| `against_stock.py` | is the judge right? Against GROMACS 2021.7 in double and the 2026 line in single precision, at most two steps on the CPU |
| `selftest.py`, `plants.py` | does it pass a perfect engine, and does it find planted errors? |
| `suite.py`, `refused.py` | runs V79 on all systems and judges it; also inputs that V79 has to refuse |
| `options.py` | 109 inputs, each with one setting or one line of the topology changed: V79 has to refuse it with the reason or to be right at every step. Nothing may be left out silently |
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

NumPy, SciPy and g++ are needed. One thread and about 200 MB are enough for 3,500 beads. `BEAD_ROOM=4400` lets each run of `selftest.py` and `suite.py judge` wait until 4,400 MB of memory are free.

`IMAGE=SHA256` in front of `run.sh` names the container in the receipts, `LAUNCHER=.../gmx5x_hpc_run.sh` starts the runs that get a SIGTERM with that script (it has to return 99 and go on by itself).
`suite.py receipt OUT CARD FOLDER` writes the receipts for `cg_v79_release_qual_gate.py`: every check with its value and its limit. `suite.py judge OUT KIT --like OTHER` takes over the verdict of
another card for every run whose files have the same bits.

PROGRAM is a `gmx` with V79, or ORION's `orion_v79_md`, which has no log, no spot dumps and no signal, and which starts from the input as it is (in mdrun GROMACS puts the start onto the constraints).
`J=4` runs four systems at a time on one card, `LOOP=universal` sets `GMX5X_LOOP` (default `auto`), `RUNS="energies steps"` makes only these runs; `suite.py judge` takes the same variable.
SYSTEMS may also be a folder of plain `.tpr` files, such as those of `validation/cg_v79_qual`: each becomes a system under its file name, with output at every step written into it.

`suite.py` runs each system with energies at every step, with forces only, twice, launch by launch instead of in graphs (`GMX5X_NATIVE=direct`), with a stop in between, without output, with V78's
spot dumps, with a SIGTERM, and with the engine's rarer ways (`GMX5X_EWALD=mesh`, `GMX5X_EWALD=direct`, `GMX5X_CONSTRAINT_PATCH=8`); the line `GMX5X_PATH` of the log must show that way.
`orion_v79_md` also gets a list that is said to be full in step 13: it has to go back, make new plans and be right at every step again. The bits may differ from there on, because a new search adds up the forces in another order.
Repeats, single launches and restarts are compared bit by bit on the machine with the card, equal files are deleted there.

The engine works in stretches of 100 steps and makes new plans in between if the box has changed. Nine systems therefore run 130 steps. In `stretch` each edge grows by
about 2 % at every coupling, in `squeeze` and `bias_squeeze` it shrinks by 2.6 % at the first one and by less later.

## What the judge looks at

- **Forces**, from the velocities and from the file, against the error that single precision and the engine's grid of 2^-11 kJ/(mol nm) have to make: rms, worst bead, the strength of every kind of force, pairs near the cutoff by age of the list, single lost pairs.
- **Constraints, sites, frozen beads, positions, velocities, thermostat of each group, box**, against roundings in the last place. The box has to follow from the pressure
  that the run itself has written, to the last places; in runs without energies it may be off by what the limit of the pressure explains. Positions and velocities are compared in the box that the run really has.
- **Energies, virial (nine components), pressure, temperatures, conserved energy**, on every step that has them.
- **Pulling and PLUMED**: their files number by number; the judge runs PLUMED itself.
- **Restarts**: the step across the gap, and the same bits as without a stop. The structure that mdrun writes at the end has to be the last frame.
- **Frames that are far apart**: at most 3 times as far from FP64 as the farthest of up to ten runs in single precision, each with other roundings. Beads of a pair that passes the cutoff
  within 4e-6 nm get one step of that pair's force as extra room, because rounding decides there whether the force acts.

The engine may split an Ewald sum at a cutoff of its own. The judge finds the split from "Coul. recip." of the first record and then holds all others to it.

## Where it differs from stock on purpose

- Pulling: the judge always takes the slope of the energy. Stock doesn't with `direction-relative` (it adds a force that was never set, `force23` in `calculateVectorForces`), with a cylinder
  along anything but +x, +y or +z (`cyl_dev` in pullutil.cpp is summed over the axes), and with a fixed point in `angle` or `dihedral` (`low_get_pull_coord_dr`: the second and third distance
  begin at the origin, too). The 2026 line also stops if a cylinder isn't the first coordinate (`make_cyl_refgrps`).
- PLUMED's `ENERGY`: stock never passes it on. The judge does.
- `[ virtual_sites1 ]`: GROMACS 2021.7 loses the forces on these sites, the 2026 line hands them to the parent. The judge copies the loss only for comparisons with 2021.7.

Where stock is wrong but V79 copies it, the judge does, too: excluded charges see each other on the mesh once they are farther apart than `rcoulomb` (`P["ex_reach"]`), Parrinello-Rahman divides a surface tension by the edge in the plane instead of the height (coupling.cpp), and the virial of the smooth charge behind a net charge is an energy per volume (ewald.cpp). `BEAD_NET=physics` asks for the derivative of the energy there instead.
