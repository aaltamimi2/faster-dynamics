# Independent judge for AA-v3

Runs `aa_v3_md` on real systems and checks every step it writes against double precision physics. The judge has its own reader for `.tpr` files, its own forces
(pairs, exact mesh, all bonded terms), constraints, thermostat and barostat, and shares no code with the program, with its loader or with `src/aa_v3_fp64_ref.hpp`.

```bash
GMX=.../bin/gmx GMX_TOP=.../share/top bash make_inputs.sh INPUTS      # once: the systems (GROMACS 2025 or later; only convert-tpr, pdb2gmx and grompp)
export AA3_INPUTS=INPUTS
python3 -B suite.py prepare KIT                                       # 21 cases, 36 MB, 1 GB of results. --short: 17 cases, 0.7 GB, for other cards
O=OUT PACK= bash KIT/run.sh PROGRAM                                   # on the machine with the card: bash and coreutils only, a time limit for every run
python3 -B suite.py judge OUT KIT                                     # CPU only, two threads; exit code 0 if every case passes
```

## What a case tests
| Run | Question |
|---|---|
| start | Is a new simulation prepared as in GROMACS (constraints, velocities, centre of mass)? |
| steps | Is every single step right, with the kernels of production, also when the pair lists are old? |
| energies | Forces, energies, virial, pressure and conserved energy in the files |
| restart | Is the step across a checkpoint as good as any other? |
| graph1, graph2, single | Production over 50 steps against double precision dynamics; repeats, and graphs against single launches |

Systems: soluble proteins (AMBER, CHARMM with torsion maps, OPLS-AA, AMBER19SB in OPC water), membranes (53,472 and 465,399 atoms), peptides, pure water, a water film in
vacuum, boxes that shrink and grow, atoms 0.12 nm apart. 2 fs and 4 fs with heavy hydrogens, mesh every step or every second one, isotropic and semi-isotropic pressure,
constant volume and constant energy, position restraints, constraints on all bonds, coupling every 1 to 20 steps.

## What passes
All limits follow from single precision, none was fitted to results of the program (`aa3judge/judge.py`, `aa3judge/follow.py`):
- **Forces**: error at most 3 times the expected rounding error (rms), no atom or rigid group above 10 times. No force term off by more than 2e-5.
- **Pair lists**: pairs just inside the cutoff act fully, pairs just outside not at all, both to 0.2 %, separately for every age of the list; no single pair lost.
- **Constraints, coupling**: positions to the rounding of the passes over each atom, thermostat factor 1e-6, box 2 units in the last place, energies 0.002 kT per root of a degree of freedom.
- **Production**: at most 3 times as far from double precision dynamics as a double precision run whose positions and velocities are rounded in every step.

## Is the judge right?
- `against_stock.py`: GROMACS in double precision, 10 systems up to 465,399 atoms: energies, virial and pressure agree to 6e-9, every force to 3e-7. The same for 6 sets of
  whole steps with coupling. AMBER19SB in OPC water, position restraints and constraints on all bonds against GROMACS 2026 in single precision, to its rounding.
- `selftest.py`: a perfect single precision engine must pass, and 37 planted errors must be found, such as one lost pair in one step or a mesh force 0.01 % too large.

**Water held by three ordinary constraints** (EGFR): program and judge solve it exactly, GROMACS with LINCS, which at order 4 with one correction ends 1e-4 away from the shape.
The pressure of one frame can therefore differ from GROMACS by some 75 bar. With LINCS converged both agree to 6e-10.

**Not tested here**: averages and energy drift over long runs (`validation/aa_v3_drift`), boxes above 465,399 atoms, speed.
