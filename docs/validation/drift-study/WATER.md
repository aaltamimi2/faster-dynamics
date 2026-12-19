[Drift study](README.md) / Water and native support

# Which water comparisons are possible?

**Stock GROMACS can run a comparable 10,000-molecule rigid-water experiment today. The current Faster Dynamics native loop cannot.** The available coarse-grained water run measures how well the neutral GPU schedule reproduces stock NPT water. That answers a different question from isolated total-energy conservation in a rigid, densely charged liquid.

| Test | Molecules or sites | dt | Observable | Status |
|---|---:|---:|---|---|
| Martini W32768 | 32,768 neutral single-site beads | 20 fs | NPT density, structure and coupling work | Stock S/L and V71.3 P10 after eligibility checks |
| TIP3P density | 10,000 molecules, 30,000 atoms | 2 fs | NPT density after 1 ns | Stock only |
| TIP3P conservation | Same rigid water | 2 fs | NVE total-energy slope over 20 ps–10 ns | Stock only |
| TIP3P timestep sensitivity | Same synchronized start | 1 fs | NVE over the common first ns | Stock only |
| Native replication | Same qualified TIP3P inputs and settings | 1 and 2 fs | Paired errors against contemporary stock | Future study after native capability tests |

The existing [WAT builder](../../../validation/inputs/build_wat_tip3p.py) is a source of coordinates, topology and simulation settings. Its presence does not establish native support. The specialized [sparse charged patch](../../../patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch) targets a different interaction pattern. Every TIP3P site carries charge, even though each molecule is neutral.

## 1. Prepare the inputs offline

Run in the checkout using a new scratch directory. These calls build files only.

~~~bash
work=$(mktemp -d)
python3 -B validation/inputs/build_wat_tip3p.py \
  --out "$work" --seeds 317101 317203 317309
python3 -B validation/inputs/build_cg_fixtures.py \
  --fixtures W32768 --seeds 317101 317203 317309 --out "$work"
~~~

For WAT the offline check at the audited revision produced the following **starting geometries**. Confirm these from `fixture_meta.json` and the actual coordinate file. The expanded initial density is about 837.1 kg/m³. Treat it as a packing choice. Report equilibrium density only after the NPT check.

| Seed | Atoms | Cubic edge, nm | Builder minimum O–O, nm |
|---:|---:|---:|---:|
| 317101 | 30,000 | 7.09649 | 0.284114 |
| 317203 | 30,000 | 7.09649 | 0.285018 |
| 317309 | 30,000 | 7.09649 | 0.284255 |

Retain per-file digests, provenance and derived seeds. Before any production measurement use the [release and GPU qualification procedure](PROTOCOL.md#1-freeze-the-inputs-and-comparators). A stock run never inherits `GMX5X_*` environment settings. Use the latest stable unmodified GPU build including GPU PME, FFT and update where eligible. Check actual task placement. Store fixed-method diagnostics separately from automatic tuning. A speed comparison requires a separate timing design.

## 2. Martini control that can exercise Faster Dynamics

**Purpose.** Remove the bilayer, cholesterol constraints, two temperature groups and semi-isotropic coupling. A different drift in W may motivate a controlled ablation on A. Several factors change together, so W alone cannot identify the cause.

1. For each independently packed W32768 input use the [stock preparation sequence](../GROMACS-validation.md) in `6. Minimize below 500 kJ mol⁻¹ nm⁻¹, then run 0.5 ns NVT at 5 fs, 2 ns NPT at 10 fs and 20 ns NPT at 20 fs. Randomize velocities once and keep full precision thereafter. Require stable density, no warnings and final two 5 ns density means agreeing within 1%. Allow one prespecified 20 ns stock extension. Otherwise block. Budget 67.5 ns across three starts **outside** the 180 ns production module, plus minimization and any extension.
2. Branch S, L and P10 from one verified state for each W start. Use [production profile B](../../../validation/inputs/mdp/cg_prod_B.mdp) with `compressed-x-grps=System`, 1,000,000 steps, 300 K V-rescale τT = 1 ps, isotropic C-rescale at 1 bar, τp = 4 ps, κ = 3 × 10⁻⁴ bar⁻¹. Use 1.1 nm shifted LJ, RF, zero charges and no constraints. Require `nstlist=50` on P10, `nsttcouple=10`, `nstpcouple=5`, `nstcomm=100`, `nstcalcenergy=1000`, `nstenergy=25000`, `nstlog=50000`, full XTC every 10,000 steps.
3. Use the V71.3 graph settings with `GMX5X_CELLS=2 GMX5X_CI=4 GMX5X_FULL=1 GMX5X_PRUNE=10`. Require `n=32768`, `q_all_zero=1`, expected scheduler, actual pruning and completed graph work. Record tuned stock list changes. Run the same numerical and restart checks as for A.
4. Fit [2,20] ns. Expect 41 EDR and 101 XTC records including zero, leaving 37 energy values and 91 coordinates. Report seed-level NPT conserved and total trends, thermostat and barostat terms, temperature, density, volume, hydrostatic pressure, LJ and U per bead. Compute W–W RDFs under PBC with 0.02 nm bins to 3 nm. Lock the first minimum on stock and integrate coordination to that same cutoff for every arm. Check ±one bin sensitivity.
5. Report screening results only. The existing primary W–W peak margin is ±0.02 nm and the coordination ratio band is 0.97–1.03. A short three-parent series cannot establish formal six-parent equivalence. Compare W against its own stock model. Its initial target density is not an observed liquid property.

## 3. Rigid-water control in stock

**Preparation.** Use `amber99sb-ildn.ff/forcefield.itp` and `tip3p.itp`. Verify 10,000 SOL, 30,000 atoms, no ions, actual masses and LJ parameters, O charge −0.834 e, H charge +0.417 e, rigid geometry and correct intramolecular exclusions. Confirm 10,000 SETTLE groups in the expanded topology. `constraints=none` leaves explicitly listed water constraints intact. Check the TPR, effective degrees of freedom and GPU log. Reject flexible-water or hydrogen-mass-repartitioned inputs.

**Numerics.** Use standard mixed-precision leapfrog, 0.9 nm direct electrostatic and potential-shifted LJ cutoffs, EnerPres dispersion correction, PME interpolation order 4, grid spacing request 0.12 nm and Ewald tolerance 10⁻⁵. Record the actual PME mesh, splitting, interpolation order, cutoffs, dispersion convention, outer and inner list periods, radii, precision, FFT and offload. The templates request `nstlist=20` and Verlet tolerance 0.005. For the isolated accuracy comparison preserve the same physical settings and mesh on both dt branches. Disable ongoing PME retuning for the scored fixed-method runs. Record any changes required by the stable release.

| Stage per independent start | MD settings | Steps | Energy cadence | Analysis |
|---|---|---:|---:|---|
| [Minimize](../../../validation/inputs/mdp/wat_em.mdp) | Steepest descent to Fmax <100 kJ mol⁻¹ nm⁻¹, limit 20,000 steps | Variable | Check final force | Block unconverged or overlapping inputs |
| [Heat](../../../validation/inputs/mdp/wat_nvt_heat_200ps.mdp) | Fresh velocities, NVT 300 K, 1 fs, 0.2 ns | 200,000 | 2 ps | Check stability and constraints |
| [Density](../../../validation/inputs/mdp/wat_npt_5ns.mdp) | 2 fs, 5 ns, V-rescale 300 K, τT 1 ps, isotropic C-rescale 1 bar, τp 5 ps, κ 4.5 × 10⁻⁵ bar⁻¹ | 2,500,000 | 1 ps | [1,5] ns |
| [Conservation](../../../validation/inputs/mdp/wat_nve_10ns_2fs.mdp) | Fixed-volume NVE, 2 fs, 10 ns | 5,000,000 | 0.2 ps | [0.020,10] ns |
| [Sensitivity](../../../validation/inputs/mdp/wat_nve_1ns_1fs.mdp) | Same synchronized start, 1 fs, 1 ns | 1,000,000 | 0.2 ps | [0.020,1] ns on **both** branches |

The generated `run_wat_prep.sh` executes minimization and heating and prepares the NPT TPR. It requires an approved run environment. The NPT simulation and both isolated branches are additional work. The [matrix](matrix.csv) counts 3 × (0.2 + 5 + 10 + 1) = **48.6 ns** excluding minimization. The 1 fs arm is a fresh branch from the same NPT parent. Never continue it from the end of the 2 fs NVE trajectory.

**NPT checks.** Compare instantaneous mass/volume density to the EDR, compute the time mean with block errors, and show each start and its tail trend. Record final box lengths. Report the model deviation from the [IAPWS reference](https://iapws.org/relguide/IAPWS95-2018.pdf) around 997 kg/m³ at 300 K and 1 bar separately from implementation error. An unstable density window blocks the NVE start pending additional documented stock equilibration.

**NVE start.** Freeze the instantaneous equilibrated box. Recover synchronized positions and velocities, remove global translational momentum exactly once, then apply the [phase-correct branching procedure](PROTOCOL.md#fixed-list-isolation-in-stock) with rigid-water constraints. No thermostat, no barostat, no periodic COM removal, no new velocities and no inherited active coupling state. Verify zero residual momentum to numerical precision, invariant box, correct SETTLE geometry, matched initial kinetic energy and actual 20 ps energy record. Verify that the buffer does not collapse to the physical cutoff when temperature coupling is absent. If the stock builder changes the list treatment, record it and lock a safe verified list before scoring. A 20-step list lives 40 fs at dt 2 fs and 20 fs at dt 1 fs. If that affects the result, add a matched physical-lifetime or every-step list diagnostic before isolating dt.

## 4. Analysis of the rigid-water trace

Use `Total Energy`. Expect 50,001 instantaneous energies at 2 fs and 5,001 at 1 fs, counting the initial and terminal values. Check monotone 0.2 ps sampling. Derive the time grid from integer steps. Locate the exact 20 ps frame at index 100 rather than silently using the next available sample. Verify time zero for each new branch.

- For the source-style ordinate compute `y(t) = [Etotal(t) − Etotal(20 ps)] / (60,000 × R × 300 K)` using molar energies and `R = 0.008314462618 kJ mol⁻¹ K⁻¹`. The denominator is about **149,660.3 kJ/mol**. Retain the uncentered series including the zero at 20 ps.
- Use a freely fitted intercept and signed OLS slope in ns⁻¹ over [0.020,10] ns. Repeat over the common [0.020,1] ns sensitivity interval for both timesteps. Also report box and per-atom rates, change between endpoints, detrended RMS, maximum absolute excursion, temperature trend and rigid-geometry residuals.
- A rigid nonlinear water has six mechanical degrees of freedom. Preserve 60,000 for the public comparison. Separately record the actual constraints and COM convention, including the physical count 59,997 for exact removal of three total linear momentum degrees. Report the code’s own counted degrees of freedom even when its temperature denominator differs.
- Run [`score_wat_npt_nve`](../../../analysis/score_g4.py) on each declared window after checking the grid. Show all three slopes and their mean, SD and descriptive 95% t interval across independent starts. Never use the frame count as independent n. A 1 fs sensitivity result over 1 ns cannot stand in for the 10 ns estimate.
- If the drift remains large, isolate one factor at a time in separately priced short controls. Check strict lists, tighter real/reciprocal accuracy, energy precision, SETTLE and CPU double. Report a mesh or cutoff change as a changed numerical method.

## Figure 5 companion

The [NVIDIA article, Figure 5](https://developer.nvidia.com/blog/accelerate-molecular-dynamics-simulations-with-accurate-flexible-primitives-using-nvidia-cupotential/#accuracy-and-energy-drift-analysis) specifies the system size, temperature, step, duration and reference. The figure labels the ordinate as mean-centered and prints the following **external** slopes. Keep them as published. No NVIDIA or OpenMM reruns are requested.

| External reference | Direct cutoff | Mesh as labeled | Signed drift, ns⁻¹ |
|---|---:|---:|---:|
| cuPotential | 0.9 nm | 45³ | +1.399 × 10⁻⁶ |
| Standard OpenMM | 0.9 nm | 60³ | +6.685 × 10⁻⁴ |
| Converged PME | 2.0 nm | 128³ | −4.536 × 10⁻⁷ |

Produce an original companion panel on a 0–10 ns x-axis with the same normalized y units. Show the three measured GROMACS trajectories thinly, a heavier mean and a signed slope annotation. For the display layer subtract each retained series’ temporal mean after computing y. This changes the intercept only. Keep a second panel or downloadable series at the 20 ps origin. Use a small inset for the low-drift range when justified. Preserve clipping limits and mark truncated points.

Use the external slopes as labeled reference lines or a side table. A straight line derived from a published slope must be identified as a fit. Never invent fluctuations. Add a native curve only after qualification. Keep pure-W NPT and membrane work in their own figures. The published text does not establish identical input states, water parameters, LJ treatment, integrator details, ensemble, precision or calibration for every Figure 5 line. Caption the GROMACS run as an **independent rigid TIP3P NVE control**. Do not compute a matched-engine accuracy ratio from these external lines. The [public water_10k sample](https://github.com/NVIDIA/cuPotential/blob/fbfc4cb6282cd52d33f7adbbcbaeaa5c19b47d74/data/water_10k/README.md) is a distinct input.

## Native development requirements

The [current V71.3 dispatch](../../../patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch) checks `scheduleFor` and `optionsFor`. A 0.020 ps step, linear COM removal, V-rescale, C-rescale, particular group counts, fixed output cadence, positive list tolerances and 1.1 nm cutoffs are enforced. The constrained membrane selection also depends on the pressure-coupling type. An opt-in rejection is the correct result for the isolated or atomistic TPRs.

### Milestone 1 · Isolated coarse-grained membrane

1. Make topology, constraint handling, time integration, ensemble, list policy and output schedule independently selectable with explicit supported combinations. Decouple membrane identification from the semi-isotropic barostat. Support fixed-volume boxes without any hidden pressure update or pressure RNG draw.
2. Implement true thermostat-off and barostat-off paths, variable dt at 5/10/20 fs, COM removal disabled after initialization, fixed-radius every-step search, dense energy sampling and correct leapfrog phase through checkpoints. Check dt-dependent coefficients, inverse dt, constraint virial, graph capture and restart boundaries. Setting huge coupling times or altering the TPR label is insufficient.
3. Revalidate historical NPT, then run one-step, event-phase, precision, list and restart checks against stock in all five isolated configurations. Verify no stochastic or periodic COM events in NVE. Only then replace the `future` hold in a **new** study revision with qualified native counterparts to the stock isolation rows. Compare paired signed rates and fluctuations on the same states.

### Milestone 2 · Rigid water

1. Add a narrowly scoped three-site water topology path with charged and LJ interactions, masses, exclusions, SETTLE or a validated equivalent, constrained velocity updates, correct force and virial treatment and dense periodic electrostatics. Match direct, reciprocal, self, exclusion, shift and dispersion contributions against stock. Show force and energy convergence separately if using a different solver.
2. Support 1 and 2 fs MD, the actual 0.9 nm settings, fixed box, disabled control algorithms and required output. Qualify water NPT separately if claiming density. For an initial NVE-only implementation, branch from stock-prepared states and restrict the claim accordingly.
3. Pass eligibility, pair enumeration, same-state force, kinetic, pressure, rigid geometry, energy and restart tests. Include boundaries across the periodic box, a changed PME grid and a negative unsupported-input check. Validate every logged native stage. A stock fallback cannot supply a native measurement.
4. Freeze six independent paired starts in an extension. Use [`27](../GROMACS-validation.md) and the prospective ±10⁻⁵ ns⁻¹ margin on the **native minus stock normalized slope**. Require the complete 90% paired interval inside the band, plus absolute signed results, temperature and constraint checks. This margin is a project criterion. It is independent of the NVIDIA values.

A dedicated water implementation would enable this experiment before general protein, biomolecular or arbitrary all-atom support. Passing rigid water alone establishes only the tested water workload.
