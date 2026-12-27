# Independent judge for AA-v3

Runs `aa_v3_md` on real systems and checks every step it writes against double precision physics. The judge has its own reader for `.tpr` files, its own forces
(pairs, exact mesh, all bonded terms), constraints, thermostat and barostat, and shares no code with the program, with its loader or with `src/aa_v3_fp64_ref.hpp`.

```bash
GMX=.../bin/gmx GMX_TOP=.../share/top bash make_inputs.sh INPUTS      # once: the systems (GROMACS 2025 or later; only convert-tpr, pdb2gmx and grompp)
export AA3_INPUTS=INPUTS
python3 -B suite.py prepare KIT                                       # 30 cases, 62 MB, 1.4 GB of results. --short: 26 cases, 1.0 GB, for other cards
O=OUT PACK= bash KIT/run.sh PROGRAM                                   # on the machine with the card: bash and coreutils only, a time limit for every run
python3 -B suite.py judge OUT KIT                                     # CPU only, two threads; exit code 0 if every case passes
python3 -B suite.py table OUT                                         # how close every quantity came to its limit, one line per case
```

## What a case tests
| Run | Question |
|---|---|
| start | Is a new simulation prepared as in GROMACS (constraints, velocities, centre of mass)? |
| steps | Is every single step right, with the kernels of production, also when the pair lists are old? |
| energies | Forces, energies, virial, pressure and conserved energy in the files |
| restart | Is the step across a checkpoint as good as any other? |
| graph1, graph2, single | Production over 50 steps against double precision dynamics; repeats, and graphs against single launches |

Systems: soluble proteins (AMBER, CHARMM with torsion maps, OPLS-AA, AMBER19SB in OPC water), membranes (53,472, 138,195 and 465,399 atoms; the second one is a channel protein
from CHARMM-GUI, in production and during its equilibration), peptides, pure water, a water film in vacuum, boxes that shrink and grow, atoms 0.12 nm apart. 2 fs and 4 fs with
heavy hydrogens, mesh every step or every second one, isotropic and semi-isotropic pressure, constant volume and constant energy, constraints on all bonds, coupling every
1 to 20 steps, restraints on positions (`refcoord-scaling` no, all, com) and torsions.

**Boxes that aren't rectangular**: the cases `dodecahedron`, `octahedron`, `prism` (hexagonal, semi-isotropic, atoms held) and `aquaporin` (109,992 atoms, hexagonal). `make_inputs.sh` makes the three
small ones if `GMX_D` is set (double precision, 2021 or later), and `aquaporin` if `AA3_AQUAPORIN` is the folder `aqp_ensemble` of the files in Zenodo 3893789. Without these inputs `prepare` names the
cases that it leaves out.
The octahedron is 4.2 nm wide. With 3.9 nm, as on the first cards (an H100 and a V100, 26 December 2026), the program stopped in its warm-up, loudly and without a wrong force: the box was
3.18 nm high and had to shrink by 1.9 %, but only 0.5 % fitted beside pair lists for ten steps of 4 fs with a cutoff of 1.2 nm (the program asks for 3.25 nm there). The small box stays in the program's own card
kit, as a run that has to stop.

## What passes
All limits follow from single precision (`aa3judge/judge.py`, `aa3judge/follow.py`):
- **Forces**: error at most 3 times the expected rounding error (rms), no atom or rigid group above 10 times. No force term off by more than 2e-5.
- **Pair lists**: pairs just inside the cutoff act fully, pairs just outside not at all, both to 0.2 %, separately for every age of the list; no single pair lost.
- **Ewald function**: with `ewald-rtol` below 1e-5 so little of the Coulomb force is left near the cutoff that the error of a single-precision Ewald function shows in these 0.2 %. It may be off by 5e-6 of the
  bare force there: that is the tolerance of GROMACS's own unit test for this function. At 1e-6 GROMACS (2026 line, CPU) is off by 0.6 % of what is left in the last 50 pm. Pairs that an old list has lost still have to
  stay below 0.2 %: the ages of the list are compared with each other. From 1e-5 on nothing is allowed for.
- **Constraints, coupling**: positions to the rounding of the passes over each atom, thermostat factor 1e-6 (plus 6 standard errors of the measured factor, which counts for
  groups of a hundred atoms only), box 2 units in the last place, energies 0.002 kT per root of a degree of freedom.
- **Rounding that the constraints restore**: it enters net force, virial and pressure with 1/dt^2. Allowed are six standard deviations of its random part, and one unit in the
  last place of the distances inside the waters: they all have the same shape, so that part doesn't average out (1 bar at 0.5 fs, 0.06 bar at 2 fs). The Coulomb energy inside
  the waters may be off by one unit for the same reason.
- These terms and the standard errors of the thermostat were added after the first runs of the program had shown such differences. They follow from single precision
  alone, and GROMACS in single precision has errors of the same size.
- **Production**: at most 3 times as far from double precision dynamics as the farthest of up to ten double precision runs whose positions, velocities, forces and barostat factors are rounded in every step. The box has to be within three units in the last place of one of these paths, and as far more as two of the rounded ones are from each other; the same for the boxes of two runs of one input.
  Until 2026-12-25 the measure was one such run. On the RTX 4080 a peptide with held atoms then missed the limit by one hydrogen (4.2 times this one, which happened to be the most accurate
  of ten; 1.8 times the farthest).
  Until 2026-12-26 the barostat's factors kept double precision in these runs, and the box was held against FP64 alone. GROMACS and AA-v3 round them (steps of 6e-8 below one and 1.2e-7 above),
  so on the V100 a right run in a hexagonal prism missed the limit: 5.1 units in the last place from FP64 after ten couplings, 1.0 from a run with rounded factors.

## Is the judge right?
- `against_stock.py`: GROMACS in double precision, 18 systems up to 465,399 atoms: energies, virial and pressure agree to 6e-9, every force to 3e-7. Among them a dodecahedron, an
  octahedron, a hexagonal prism with held atoms, and the published hexagonal membrane with aquaporin. The same for 7 sets of whole steps, three of them with coupling, all in rectangular boxes. AMBER19SB in OPC water, all restraints, and constraints on all bonds against GROMACS 2026 in single precision, to its rounding.
- `selftest.py`: a perfect single precision engine must pass, and 53 planted errors must be found, such as one lost pair in one step or a mesh force 0.01 % too large. In a tilted box a mesh
  whose tilt is 0.03 % off is found, 0.01 % isn't.

## Is anything dropped silently?
`GMX=... GMX_TOP=... python3 -B options.py WORK PROGRAM [--text]` changes one small system in 147 ways, one option, interaction or shape of the box at a time. The program has to refuse with the
reason, or to agree with GROMACS at step 0 (energies, pressure tensor, forces) and with the judge over two steps. With `--text` it reads `.mdp`, `.gro` and `.top` itself. 7 minutes.
`--random 1-200` draws 200 mixtures of settings and interactions instead, all of them supported, over four force fields (AMBER99SB-ILDN with TIP4P-Ew, CHARMM27 with two
water models, OPLS-AA with TIP4P): every one has to run for six steps and to be right. 4 seconds each. A stop because a constraint is more than 1 % off counts as right only
if the same steps in double precision tear it, too. Where GROMACS picks 25 mesh points along z, which the program refuses, the mixture runs with `fourier-nz = 28`.
`--random 1001-1200` draws mixtures in boxes that aren't rectangular: b and c lean over by any share of an edge up to one half, to either side.

## Do GROMACS's own tools read the files?
`GMX=... GMX_TOP=... python3 -B tools.py WORK PROGRAM`: a run with a stop and a continuation, in a cube and in a tilted box, then `gmx check`, `energy`, `trjconv` and `editconf` on its
files, and `grompp -t` with the `.trr`, which has to give the last state to the last bit. A minute.

**Water held by three ordinary constraints** (EGFR): program and judge solve it exactly, GROMACS with LINCS, which at order 4 with one correction ends 1e-4 away from the shape.
The pressure of one frame can therefore differ from GROMACS by some 75 bar. With LINCS converged both agree to 6e-10. An angle or Urey-Bradley term that is at rest inside such
a water is left out by program and judge. In a force file of GROMACS it is present and shows the rounding of the positions; the motion is the same.

**Not tested here**: averages and energy drift over long runs (`validation/aa_v3_drift`), boxes above 465,399 atoms, speed.
