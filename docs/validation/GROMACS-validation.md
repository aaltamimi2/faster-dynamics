# Faster Dynamics for GROMACS

Validation protocol and publication plan, 18 December 2026. Version 1.0. Prospective study.

The companion benchmark-matrix.json enumerates the scheduled comparisons. Pages below refer to the matching PDF.


## 01  Faster Dynamics for GROMACS

A three-to-five-day validation and publication plan for CUDA acceleration of Martini 3 dynamics. Prospective protocol v1.0, pinned to repository commit 677158270d. [R1]

> **Primary question**  When does V71.3 reduce the cost of a scientifically usable trajectory relative to the fastest valid GPU configuration in the latest stable GROMACS? Start with neutral micelles, test transfer to water and two new topologies, and keep the constrained membrane as a separate stress test.

The strongest paper would report the domain in which the speedup survives a fully tuned current release, independent error checks and multi-seed sampling. The present code cannot substantiate general all-atom or single-trajectory multi-GPU acceleration. Those workloads establish the performance target and test safe handling of unsupported inputs.

Archived medians of the three per-pair speed ratios are 6.130× for A/V70, 5.245× for B/V70, 6.581× for C/C03 and 11.005× for A/V72D. Individual pairs and sources are on page 22.

Each open circle is one archived matched pair. The first three rows used an RTX 4070 Ti SUPER and the fourth used an RTX 4080 SUPER. All use archived 2026.4 comparators [R9–R12]. None measures V71.3 or proves the new tuning standard.

### What the campaign can establish

| Study | Deliverable | Claim boundary |
| --- | --- | --- |
| Days 1–3 | A reproducible RF study, two RTX 4090 hosts, H100 checks and stock GROMACS controls. | System-specific equivalence and speed. Hardware transfer is a separate screen. |
| Days 4–5 | Four GPU generations, multi-GPU throughput and strong scaling, external context and traceable figures. | Separate native, stock and external panels. Include all exclusions and regressions. |
| After new code | Repeat the same tests on larger indices, additional force paths and domain decomposition. | Extend the support table only when each new path passes. |

Read pp. 2–4 for decisions and cost, pp. 5–9 for inputs and builds, pp. 10–16 for correctness, pp. 17–21 for execution and pp. 22–24 for publication. See pp. 25–28 for the commit audit, stock lock, AA extension and figure kit. No new simulations were run.


## 02  What the public patch can run

Each claim covers one binary, topology, integration schedule and GPU. A run through ordinary GROMACS in the patched executable counts as a compatibility control. [R1, R2]

| Build | Use in this study | Limits that affect interpretation |
| --- | --- | --- |
| V71.3 RF | Primary candidate P. One serial PP rank, one CUDA device, explicit opt-in. | Every charge must be zero in both states. At most 16 LJ types and 131,072 particles in the compiled packed list. Box must be orthorhombic. |
| V70 RF | Frozen reproduction evidence only. | Known boundary and restart limitations. Keep its summaries separate from V71.3. |
| V72D p9 | Historical timing example. Require a released patch and new full run to add a candidate. | A passed 59/72 thermal comparisons against dynamic stock. A reused static reference gave 71/72. Neither comparison establishes equivalence. |
| C03 | Experimental replay on the original C fixture and SM89 only. | Direct sparse Ewald replaces PME. Known seam, append and thermostat-output defects preclude qualification. Never stack the patches. |
| All-atom, large CG, DD | Stock benchmarks, opt-in refusal and opt-out tests. | Native NVE, general PME, arbitrary output cadence, domain decomposition (DD) and multi-simulation mode require code changes. |

### Freeze the actual artifacts

Baseline S is the fastest valid built-in CUDA configuration of the latest stable GROMACS for each host and workload. The verified release is 2026.4. Recheck on launch day [M6]. Use 05a553da8ab70cec2657bb669adbc3927ba42d64 for P and its unmodified diagnostic control T. Pin faster-dynamics at 677158270da2af086d4610a510a4942f2acf17a7. Use patch files as authority for the compiled paths. Standalone headers in src/ may represent other iterations.

Inspect the native preflight, scheduleFor, optionsFor, kMaxListAtoms and makeSystemA/B schedules in the RF patch. Entry requires the legacy MD path, CPU update at initialization, GPU nonbonded work, XTC and final coordinate output. Confirm the active marker and graph replays after launch. [R2]

> **First blocker to clear**  The benchmark tree includes selected topologies, MDPs and checksum lists. Original coordinates, indices, the central Martini interaction file and run TPRs are incomplete or absent. Recover by digest, or issue new fixture IDs. The separate 511-run effort reports 39 completed, including 11 V71.3 runs, with scoring pending. Reconcile receipts before counting any of it. [R1, R3]


## 03  Five days of work

One researcher can run this campaign with scripted launches, parallel rentals and prepared inputs. The three-day version ends with a narrower report. A repaired production engine is a separate engineering project.

| When | Researcher and compute work | Exit condition |
| --- | --- | --- |
| Day 1 AM | Inventory missing files and prior receipts. Build stock, patch and CPU references. Freeze protocol, exclusions, hashes and analysis code before new candidate results. | A manifest records original, rebuilt or blocked status. All fixtures have a named owner and source. |
| Day 1 PM | On R1/R2, execute negative controls, step-zero probes, list tests, restart checks and short stock pilots. Prepare six independent starts in parallel. | Log path, compare numerical errors, test refusal before I/O, project wall time and lock settings. |
| Day 2 | Queue A, B, W32768, M and Y ensembles and paired timing. Start the H100 only after smoke tests pass. Run stock AA water, RNase, membrane and STMV. | Automated checks after each run. Save checkpoints, records and hashes off host before release. |
| Day 3 | Finish planned replicates, quantify uncertainty and review discrepancies. Rebuild one result from a clean directory. Freeze the three-day report. | Evidence table per system and device, coverage map, uncensored errors and priced runtime. |
| Day 4 | Run one four-H100 node, RTX 3090 and RTX 5090 jobs concurrently. Run SM89 diagnostics and graph ablations on R3. | Matched scaling and replica batches, hardware telemetry, exact solver labels and failed rows. |
| Day 5 | Reproduce analysis in a fresh environment. Render system views and figure panels. Review the release bundle against the paper tables. | Publishable evidence for passing cells, limits for the rest, and a versioned archive candidate. |

### If the inputs or time budget fall short

At hour 4, start public W, M, Y and stock inputs regardless of A/B recovery. Mark the original A/B rows BLOCKED when source files cannot be verified. Keep the blocked rows. A reconstructed A or B is an additional dataset. Remove claims of historical reproduction from its captions.

> **Preserve the most informative comparisons**  Cut large PEP, secondary GPUs, diagnostic sizes and secondary timing pairs first. Keep all six planned starts for B and the holdouts whenever possible. Report insufficient data if the design cannot finish. Never shorten one arm or replace a failed run with a favorable seed.


## 04  GPU selection and rental cost

Use two independent Ada hosts to measure host sensitivity. Add Hopper for datacenter transfer, then Blackwell and Ampere to test whether the same code remains competitive across architectures. [H1–H3]

| ID | Vast.ai target | SM | Cards × h | GPU-h | $/GPU-h | Cost, $ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R1 | RTX 4090, 24 GB | 89 | 1 × 42 | 42 | 0.47 | 19.74 |
| R2 | RTX 4090, distinct host | 89 | 1 × 42 | 42 | 0.47 | 19.74 |
| H1 | H100 SXM, 80 GB | 90 | 1 × 9 | 9 | 3.40 | 30.60 |
| Core | Three-day allocation |  |  | 93 |  | 70.08 |
| H4 | H100 SXM, one node | 90 | 4 × 8 | 32 | 3.40 | 108.80 |
| K1 | RTX 5090, 32 GB | 120 | 1 × 12 | 12 | 0.60 | 7.20 |
| G1 | RTX 3090, 24 GB | 86 | 1 × 8 | 8 | 0.21 | 1.68 |
| R3 | RTX 4090, diagnostics | 89 | 1 × 18 | 18 | 0.47 | 8.46 |
| Full | Five-day total |  |  | 163 |  | 196.22 |

Illustrative hourly medians shown by Vast.ai at planning time, 18 December 2026 [H2]. Totals assume linear per-card pricing. The actual node offer governs. With 25% contingency, allow $87.60 core or $245.28 full, plus any storage, transfer and tax beyond that allowance. No reservation or live offer is implied.

### Acquisition checklist

Choose verified on-demand hosts. Target at least 8 dedicated physical CPU cores per GPU, 16 for tuning, 64 GB host RAM for single cards and 256 GB for H4, plus fast local disk. For H4 require one homogeneous node with visible peer access. Save the offered RAM, disk, PCIe generation, CPU quota, topology, GPU power limit, host ID hash, reliability and itemized price.

Check nvidia-smi -L, nvidia-smi topo -m, nvidia-smi -q, lscpu, CPU affinity and cgroup limits. Reject MIG slices, competing GPU processes and mismatched devices. Run a peer bandwidth/latency probe before DD. Place containers and inputs on local storage before timing.

> **Substitutions change the row**  An A100 80 GB (SM80) is a useful datacenter Ampere alternative to G1. Label H100 PCIe separately. If no verified 4× SXM host is available, test 1/2 on one suitable node and mark 4 unavailable. Keep the original 4070 Ti SUPER or 4080 SUPER as a bridge if already accessible.


## 05  Five neutral systems and one ionic case

Use the existing systems to reproduce known behavior. Freeze M and Y as new tests of chemical transfer. The structure diagrams below encode topology only. They do not depict equilibrated conformations. [R3, R4]

Bond graphs are derived from the B and C ITPs. B is linear. C has a three-bead ring at sites 7, 8 and 15. Y branches at site 3. The topology of Y is defined on page 6.

Purple marks tail beads, teal marks neutral polar sites, orange marks charged sites and gray marks C’s central segment. Counterions and water are omitted. See p. 23 for the coordinate-based figure protocol.

| ID | Beads | Composition and role | Predeclared comparison |
| --- | ---: | --- | --- |
| A | 5,259 | 96 XCER, 96 CHOL, 96 LGA and 2,475 W. Constrained membrane with virtual sites. | P4 primary, P8 sensitivity. Probe group temperature, improper energy and lateral pressure. |
| B | 67,566 | 217 SURF1268 molecules plus 65,179 W. Neutral micelles. | P10 primary, P4 sensitivity. Separate local structure from discrete fusion events. |
| W32768 | 32,768 | Pure Martini W. Water density and the transition into the large-list path. | P10. Keep an independent bulk-water box and the historical seam fixture distinct. |
| M | 32,768 | 1,024 two-bead DMSO plus 30,720 W. Small bonded solute. | P10. Fixed N against W. Test solute hydration, bond lengths and energy. |
| Y | 49,152 | 256 synthetic branched neutral amphiphiles plus 47,104 W. | P10. Test branched connectivity with a new topology and independently packed starts. |
| C | 90,483 | 289 SURF762, 578 chloride ions and 85,570 W. 1,156 charged sites, 1.278%. | C03 historical replay only. Report tuned PME, fixed mesh and converged electrostatics separately. |

P4, P8 and P10 are the V71.3 graph path with inner-list pruning every 4, 8 and 10 steps. A uses one cell per list radius, B-like cases use two. A failed primary setting stays failed even if the sensitivity run passes.

B is the principal application. W is a known numerical stress case. M and Y support a claim about unseen inputs only if neither was used to tune the frozen candidate. Log any prior exposure before unblinding.


## 06  Construct and lock the inputs

Use one input preprocessed with the latest stable stock release for every matched pair. Archive a complete input recipe. In every case, read back parameters from the TPR and compare the settings actually resolved by mdrun. [R2–R4, D1]

### Recover the original systems

Verify each benchmark’s SHA256SUMS.txt including the original GRO velocities, index, SURF coordinates and force-field includes. Preserve production continuation and compressed groups. Save grompp -pp, -po and gmx dump -s output. Reject hidden warnings. If only the TPR is available, allow timing replay and mark preprocessing unreproduced.

### Create the public water and solute controls

Pin Martini 3.0.0 particle definitions and the v1 solvent ITP. W represents four waters. For pure W, start at 997 kg/m³ with L = [1.660539 × Σm(Da) / 997]^(1/3) nm. Generate exact counts on a jittered cubic lattice, then randomize by stock equilibration. For M and Y insert whole molecules in random orientations, add W to the stated count and repack if overlaps remain. Start at 1.10 times this length for mixed boxes.

Y8 is a synthetic integration test. Number sites 1–8, use P1, P1, C2, C1, C1, C1, C1, C1, neutral, 72 Da each, nrexcl = 1. Connect 1–2, 2–3, 3–4, 4–5, 3–6, 6–7, 7–8. Use type-1 bonds at 0.47 nm and 2,500 kJ mol⁻¹ nm⁻². Add one harmonic angle per distinct two-edge path at 120° around 3 and 160° elsewhere with k = 25 kJ mol⁻¹ rad⁻². No dihedrals or constraints. Do not infer real surfactant properties. M uses the solvent file’s SC6–TP6 bond, 0.300 nm with k = 8,000 kJ mol⁻¹ nm⁻².

| Stock preparation | Fixed recipe for new CG inputs |
| --- | --- |
| Pack and minimize | Six independent packing seeds from p. 13. Steepest descent to Fmax < 500 kJ mol⁻¹ nm⁻¹. Save convergence and minimum nonbonded distance. |
| Equilibrate | At 300 K run 0.5 ns NVT at 5 fs, 2 ns NPT at 10 fs, then 20 ns at 20 fs and 1 bar. Use the B profile for the last stage. Randomize velocities once per seed. |
| Freeze | Require stable density, no warnings and intact bonds. Compare last two 5 ns density means within 1%. Extend once by 20 ns on stock alone if needed. Otherwise block. Include all water in W/M XTC and all Y8 beads in Y XTC. |

Use full-precision state when branching. For existing equilibrated A/B use independent stock-prepared starts as on p. 13. Mark a new seed cohort separately from identical-input historical replay.


## 07  From 5,259 beads to 12 million atoms

Each mark denotes a different workload. The RF ceiling limits particle indices. Interaction support is a separate check. External counts are approximate. [D2, D3]

Size ladder on a log axis. RF candidates end at 131,072 beads. Use stock GROMACS and unsupported-path checks above this limit and for all all-atom inputs.

| ID | Approx. N | Download or construct | Test and report |
| --- | ---: | --- | --- |
| RN / GLU | 24k / 142k | JCP package [D2]. RNase and membrane channel GluCl. | Small AA latency versus membrane workload. Preserve provided AMBER settings. |
| WAT | 30,000 | 10,000 rigid TIP3P in an independent box, p. 15. | Temperature, NPT density and NVE drift. Stock control. |
| MEM | 82k | benchMEM [D3]. 2 fs, all bonds constrained. | Record actual update placement and constraint cost. |
| ST | 1.06M | JCP STMV, CHARMM [D2]. | Mandatory million-atom single-GPU reference. Repeat 1/2/4 on H4. |
| RIB | 2M | benchRIB [D3]. 4 fs, all bonds constrained. | H4. Start with CPU update. Report the effect of constraints and CPU throughput. |
| PEP | 12M | benchPEP-h [D3]. 2 fs with H-bond constraints. | H4 if memory permits. Probe GPU update. Keep OOM rows even if 4 GPUs succeed. |
| W ladder | 8k–2.10M | Exact W counts in the JSON. Use a cubic W262144 parent for a 2×2×2 large box. | Stock above the cap. Build W1048576 separately. Randomize velocities and re-equilibrate after replication. |

For JCP verify archive MD5 3b142fe31972077474967636ab4c69e0, then record SHA-256 for all inputs. Inspect supplied TPRs with gmx dump. Resolve precise N, water, constraints, thermostat, PME, timestep and I/O. Keep vendor presets intact. Assign a new ID if rebuilding is necessary.

> **Scale interpretation**  Record ms/step, atom-steps/s or bead-steps/s and ns/day. Compare times across sizes within a fixed model first. Keep 4 fs and 2 fs inputs distinct. A 20 fs Martini step has no universal mapping to atomistic physical time.


## 08  Anton and cuPotential reference panels

Use published values as read-only context. No Anton, OpenMM or cuPotential runs enter the schedule. The matched stock GROMACS runs establish the baseline for this engine’s own measurements.

### Anton 3 • published measurements on 64 nodes [D4]

| Published system | Atoms | µs per machine-day | GROMACS context |
| --- | ---: | ---: | --- |
| ApoA1 | 92,196 | 152.4 | MEM brackets this size only. |
| F1 ATPase | 327,506 | 90.6 | No matched row planned. |
| STMV | 1,066,628 | 42.3 | Compare the scale with ST. |
| Ribosome | 2,180,503 | 25.4 | Compare the scale with RIB. |
| STMV 2 × 2 × 1 | 4,266,512 | 10.0 | Optional future size point. |
| STMV 2 × 2 × 2 | 8,533,024 | 3.0 | PEP extends the size range. |

PSC’s Anton 3 table uses a 2.5 fs timestep, long-range work every third step and a thermostat interval of 48 steps. Retain machine-day units and footnotes. A point on an adjacent log-size panel does not imply the same force field, integrator or resources. Do not compute an Anton speedup.

For an exact-input extension, retrieve the published DESRES benchmark release under its terms [D5]. Verify atom order, cell, water, masses, exclusions, 1–4 scaling, pair overrides, constraints and long-range policy against the topology before conversion. Check energies and forces on shared states. A reused system name alone does not establish identity.

### NVIDIA • published figures 1–5 [N1–N3]

The blog reports NPT speedups relative to stock OpenMM on DHFR, TYK2, BACE, ApoA1, water and cellulose. Its solvated sample uses AMBER14/TIP3P, 4 fs with 1.5 amu HMR, rigid water, constrained H bonds, 0.9 nm cutoff, mixed precision, 5 × 10⁻⁴ tolerance and 500 + 3,000 steps. Do not assume those sample settings identify every plotted run.

> **Add our series without rerunning theirs**  Use NVIDIA-figure-companion.pdf for each figure’s source, visual treatment and rules for adding a native result. Keep the exact published denominators and separate markers for experimental work. A shared GPU label does not make two different speedup ratios directly comparable.

Do not conflate the public 10,125-atom water_10k asset, the roughly 100k-atom convergence test, and the 10,000-molecule drift test. The public asset alone cannot supply the other two experiments.


## 09  Build, pin and verify the execution path

Build latest stable S, original parent T and patched binary P separately. Use the same GPU architecture, compiler, CUDA, FFT, precision and SIMD choices. Use a CPU double build for numerical checks only. See p. 26. [R2, M1–M3]

~~~bash
# Set FD to the absolute checkout and GMX to a clean GROMACS git clone.
set -eu
base=05a553da8ab70cec2657bb669adbc3927ba42d64
root="$PWD"
git -C "$GMX" worktree add --detach "$root/S" "$STABLE_SHA"
git -C "$GMX" worktree add --detach "$root/T" "$base"
git -C "$GMX" worktree add --detach "$root/P" "$base"
patch="$FD/patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch"
sha256sum "$patch"   # require the page 25 digest
git -C P apply --check "$patch" && git -C P apply "$patch"
for arm in S T P; do
  cmake -S "$arm" -B "b$arm" -DGMX_GPU=CUDA -DGMX_MPI=OFF \
    -DGMX_THREAD_MPI=ON -DGMX_BUILD_OWN_FFTW=ON -DGMX_SIMD="$SIMD" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$SM-real"
  cmake --build "b$arm" --parallel "$JOBS"
  "b$arm/bin/gmx" --version
done
~~~

Set SM from p. 4, SIMD to a common supported value on the host and JOBS below its memory limit. Inspect CMake warnings, target flags and embedded GPU code. Match FFTW if using a system install. No new fast-math flags. Run project unit and version-matched regression tests on S and opt-out P. Build the CPU reference with GMX_DOUBLE=ON and GMX_GPU=OFF.

### Production profiles • use a verified TPR

| Field, in steps unless stated | A membrane | B, W, M, Y |
| --- | --- | --- |
| T / pressure / τp | 303.15 K, semi-isotropic, 8 ps | 300 K, isotropic, 4 ps |
| nstlist / TC / PC / COM | 25 / 10 / 10 / 100 | 50 / 10 / 5 / 100 |
| calc / EDR / log / XTC | 100 / 5000 / 25000 / 25000 | 1000 / 25000 / 50000 / 10000 |
| Groups and constraints | SC_LIPID + W, LINCS 8/2 | One group, no constraints |

Use leapfrog, 20 fs, Verlet, zero charges, RF with εr = 15 and εRF = ∞, 1.1 nm shifted Coulomb and LJ cutoffs, no dispersion correction, V-rescale τ = 1 ps, C-rescale at 1 bar. Use κ = 3 × 10⁻⁴ bar⁻¹, Verlet tolerance 0.005 and verify pressure tolerance 0.5 bar. Record any runtime list tuning.

~~~bash
# In a fresh directory, with an absolute executable and TPR. B-like P10.
GMX5X_NATIVE=graph GMX5X_FULL=1 GMX5X_CI=4 GMX5X_CELLS=2 GMX5X_PRUNE=10 \
 "$P" mdrun -s "$TPR" -deffnm md -ntmpi 1 -ntomp 8 -pin on -nb gpu \
 -bonded gpu -update cpu -nsteps "$N" -resetstep 5000
~~~

A uses CELLS=1, PRUNE=4, LINCS warning angle 90° and topology-defined constraints. Omit the reset for ensembles. Clear GMX5X_* variables for stock. Use a fresh process per run. Verify the literal native path and replay counts in the log before scoring.


## 10  G0–G1  Eligibility and neighbor lists

An opt-in path that accepts unsupported physics can silently change a simulation. Run these tests before long trajectories and retain a failure even if an external wrapper catches it. [R2, R5, S3]

### G0 • verify both sides of the switch

| Test family | Procedure | Pass condition |
| --- | --- | --- |
| Matched control | Unset GMX5X_NATIVE on P. Run A/B, W, a PME protein and a restart against T for patch isolation and S for current parity. | No native marker. Match energies and file schema under G2/G3. Full regression suite passes. |
| Opt in | Require GMX5X_NATIVE active, correct mode, N, Ci, cells, radii, stride, device and complete step count. | Graph run logs nonzero replays after capture. Direct run logs the intended mode. No hidden CPU fallback. |
| One invalid field | Change dt, cutoff, box tilt, pressure coupling, group count, XTC stride or output. Add nonzero ± charges, type 17, pull, free energy, unsupported constraints or PME. | Valid stock input first. Forced native must reject clearly. An upstream input error proves only that configuration is invalid. |
| Execution layout | Probe NVE, rank count >1, -multidir, GPU update and W131073. Hash all sentinel outputs before launch. | Reject safely with an actionable reason. No false success or mutation of existing data. Separate wrapper and binary results. |

### G1 • reproduce the boundary case, then generalize it

In the archived W32768 case at step 4,100 the recorded bead 23,523 had y = 15.8341703414917 nm with Ly = 15.834171295166016 nm. The earlier defect dropped 438 directed entries. Replay the exact state if recoverable. Test the predecessor, boundary and successor N at 32,768 and 131,072. Cover W8192, W16384 and W65536 as controls.

In a debug build use nextafter on both sides of 0, L, cell edges, rc and each list radius. Translate by ±1 box in x/y/z and corners. Include exclusions, anisotropic rescaling, empty cells and high occupancy. Compare GPU keys, image shifts, masks and directed pairs with independent FP64 periodic cell enumeration and brute force on small tiles. Match the declared FP32 tie convention at exact boundaries.

> **Hard stop**  Zero missing, spurious active, duplicated or wrongly shifted directed interactions at rebuild after exclusions and the exact radius filter. Count padding separately. Dump the first discrepancy. For aged lists sample every phase over two cycles and around coupling. Report missed in-cutoff pairs and their force, virial and energy effects against a rebuild-every-step reference. Require G2 bounds on the audit states or restrict the claim.

Run all G0 checks once per binary and device. Execute the full seam battery on R1, then the recorded regression and threshold sizes on every additional architecture. Charge debugging to prep time.


## 11  G2  Forces, energies and virials

Test identical states before chaos separates trajectories. Keep the repository’s original parity decision, its independent double-precision checks and the new ensemble evidence in different columns. [R6–R8]

### Reference states and force extraction

For each primary input test step zero plus three held-out full-precision stock states at 5, 20 and 50 ns. Build a shared zero-step TPR per state preserving velocities, box, group order and leapfrog phase. Capture the same post-redistribution force definition. Use -nsteps 0 -pforce 0 with stderr and verify atom IDs, count and print precision. If incomplete, instrument a separate untimed build for binary force dumps. Do not compare rounded XTC states to original forces.

| Quantity | Acceptance against matching stock on the same state |
| --- | --- |
| Entire force vector | ‖ΔF‖₂ / ‖Fref‖₂ ≤ 5 × 10⁻⁵. RMS of atom-vector errors ≤ 5 × 10⁻⁴. Max atom norm ≤ max(0.005, 0.001 × largest reference atom norm). |
| Every component | \|ΔFij\| ≤ 0.01 + 0.0002 \|Fref,ij\|. Record worst atom, Cartesian axis and neighbors. All force units are kJ mol⁻¹ nm⁻¹. |
| Energy terms | For each term \|Δ\| ≤ 0.005 + 2 × 10⁻⁵ \|reference\| in kJ/mol. Include bonded terms, LJ, dihedrals, potential, total and conserved. Zero-charge Coulomb SR ≤ 10⁻⁵. |
| Kinetic and controls | Kinetic, total and per-group temperatures ≤ 10⁻⁵ relative. Box sides ≤ 10⁻⁶ nm, Lamb terms ≤ 10⁻⁶ and constraint RMSD difference ≤ 10⁻⁵. |
| Virial V | Relative Frobenius ≤ 10⁻⁴. Max asymmetry ≤ 2 × 10⁻⁵ ‖Vref‖F. Per component ≤ 0.1 + 5 × 10⁻⁵ \|ref\|, with the asymmetry allowance as a floor off diagonal. |
| Pressure | Each component and scalar ≤ 0.05 + 5 × 10⁻⁵ \|ref\| bar. Surface tension term ≤ 1 + 10⁻⁴ \|ref\| in reported units. |

### Independent A diagnostic • original and tail states

At step 0 compare P to CPU double. Per scalar allow 3× the worse absolute stock SIMD or no-SIMD error with a 0.05 floor for virial/pressure and 0.002 for energies. Six-component virial RMS must be ≤ 2.5× the worse stock RMS. At steps 1, 2, 5, 10 and 25 require virial RMS and minimum-image position RMS each ≤ 3× the worst of SIMD, no-SIMD and static stock versus double. Step 100 is descriptive.

Report raw strict failures even if these controls pass. No post hoc tolerance increases. A double-reference result can support a separate accuracy statement. Any unresolved mismatch blocks strict parity and requires a trace of the first deviating substep.


## 12  G3  Restart and output integrity

Use real file reads, an intentional interruption and negative tests. Timing in a clean directory does not establish safe production use. [R2, M4, M5]

### Reference output for 100 ns from step zero

| Profile | Steps | EDR | XTC | Log blocks | XTC group | Samples per EDR interval |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| A | 5,000,000 | 1,001 | 201 | 201 | All 5,259 | 50 |
| B | 5,000,000 | 201 | 501 | 101 | 2,387 nonwater | 25 |
| W / M / Y | 5,000,000 | 201 | 501 | 101 | All / all / 2,048 | 25 |

Counts include the initial record and an aligned terminal step. Count thermodynamic log blocks only. For partial or interrupted runs derive absolute scheduled steps plus the engine’s documented final-output rule. Verify the actual step lists. For historical C expect 4,913 nonwater particles and verify group identity.

### Test sequences • run on A, B and W before production

| Sequence | What to do and what must hold |
| --- | --- |
| Continuous | Use 100,000 steps with production output. Read every compressed frame and energy interval. Check names, units, precision, box, atom order, subset, finite values, times, final coordinates and final CPT step. |
| Split | Use a 200,000-step TPR, terminate at 100,000 and separately at 51,253. Resume to 200,000 with -cpi and explicit -append. Compare with an uninterrupted control. Inspect the join, including off-stride end records. |
| Separate parts | Repeat off stride with -noappend. Verify intact part files, explicit overlap policy, monotone joined times, complete scheduled records and no double-counted block sums. |
| Signal and backup | Send SIGTERM once during graph replay. Require a readable checkpoint at a valid stop. Simulate loss after a completed checkpoint on a copy. Verify recovery from latest intact or previous CPT and document rollback. |
| Hostile inputs | Try a truncated EDR, wrong TPR, mixed parts, altered checkpoint and missing output. Hash originals. Require safe failure or documented recoverable truncation only. A silent fresh start is a failure. |

Use gmx check on trajectories and energy files, gmx dump on CPT/EDR and gmx energy for independent means. Validate step, box, velocities, thermostat and barostat history, conserved-energy bookkeeping, sample count, sum and second moment. Reconstruct merged statistics, including the between-block correction. Match stored precision against an instrumented trace.

> **Assess the first resumed step**  If bitwise reproduction is promised, compare hashes on a deterministic configuration. Otherwise compare the first force and updates at the same state under G2, then use ensemble criteria. Require correct continuation semantics even when chaotic paths diverge. A restart failure blocks the production label.


## 13  G4  Evidence across independent starts

The scientific unit is an independently prepared start. Repeated runs with the same TPR estimate runtime variation. They cannot estimate seed-to-seed variability. [S1, S2, S4]

| Cohort | Arms within each start | Starts × length | Interpretation |
| --- | --- | --- | --- |
| A / R1 | S, L, P4, P8 | 6 × 100 ns | P4 confirmatory. P8 sensitivity. |
| B / R1 | S, L, P10, P4 | 6 × 100 ns | P10 confirmatory. P4 sensitivity. |
| W32768, M / R2 | S, L, P10 each | 6 × 100 ns | Independent solvent and solute cases. |
| Y / R1 | S, L, P10 | 6 × 100 ns | Branching and micelle transfer. |
| B, W32768 / H1 | S, P10 each | 3 × 50 ns | Hardware screen only. |

The main cohort is 102 trajectories, 10.2 µs total. Use seeds 317101, 317203, 317309, 317419, 317509, 317621. Record derived velocity and coupling seeds separately. For A/B independently randomize velocities on prepared structures and relax each in stock for at least 20 ns. Separate independent packings from common-basin starts. Report the latter as local sampling. Match complete initial states within each block.

S is the tuned latest stable GPU winner. L uses the same release and opposite pruning setting, with effective outer list held fixed. If S already uses static lists, L is dynamic. Never use L to replace a failed S comparison.

### Lock before unblinding

Discard 20 ns per core leg and 10 ns on H1. Use fixed analysis windows and stationary observables. Plot running means and compare half-windows. Estimate integrated autocorrelation by positive paired sums. Require at least 20 effective observations per retained trace for each primary mean and no sustained trend exceeding its practical margin. Double block length until the SE plateaus. Slow or nonstationary endpoints remain inconclusive.

For each seed compute d = P − S on time means, or log(P/S) for positive ratio metrics. Estimate d̄ ± 2.015 × SD(d)/√6, the two-sided 90% paired t interval with five degrees of freedom. Back-transform ratios. Equivalence at α = 0.05 requires the entire interval inside the prespecified band. Show a 95% interval for estimation as well. Check leave-one-seed-out direction and a seed-level bootstrap as sensitivity.

> **Three outcomes**  PASS if all primary intervals lie strictly inside their bands and prerequisites hold. FAIL for a hard defect or an interval wholly beyond a boundary. Otherwise INCONCLUSIVE, including missing pairs, degenerate uncertainty or poor mixing. Require every primary endpoint per system. No selection of favorable systems after inspection.

Before booking, estimate paired SD with independent historical controls. At six pairs the 90% half-width is 0.823 SD. If a 0.10 K margin has anticipated SD 0.20 K, the expected half-width is 0.165 K. Plan a separate larger study. Do not loosen the band. Test a global transfer claim by intersection. Use Holm control on individual claims selected from a family.


## 14  Practical equivalence margins

These are proposed study tolerances for new runs. Freeze their scientific justification and the endpoint list before exposing candidate results. Keep the repository’s historical verdicts and thresholds unchanged.

| Primary endpoint | Acceptance band for P versus S | Reason or computation |
| --- | --- | --- |
| All • temperature | ±0.10 K for total and each coupled group | Check water and solute separately where available. The mean can hide energy transfer. |
| All • density and volume | Each ratio 0.995–1.005 | Compute per frame with instantaneous cell volume and topology mass. |
| All • U, K, LJ-SR | ±0.02 kJ mol⁻¹ per bead for each mean | Compare intensive terms separately. Report Etotal, bonded terms and U SD as diagnostics. |
| All • pressure | ±2 bar for mean hydrostatic pressure | Use the trace divided by three. For A also require Pzz − (Pxx + Pyy)/2 within ±5 bar. |
| All • conserved drift | ±0.10 kJ mol⁻¹ bead⁻¹ ns⁻¹ | Mean adjacent interval increments / elapsed time / N. Also fit signed slope versus time, with block uncertainty. |
| A • ordering and area | APL ratio 0.99–1.01, dHH ±0.05 nm, SCG ±0.02 | APL = LxLy/144. Unwrap around the periodic midplane. Use fixed head selections and ½(3 cos²θ − 1) for tail bonds. |
| A • residuals | Improper mean ±1 kJ/mol per box, APL SD ratio 0.85–1.15, Lz ratio 0.995–1.005 | Inspect CHOL improper distribution, constraint RMSD, virtual site reconstruction and leaflet counts. |
| B, Y • local structure | Tail RDF peak position ±0.04 nm, first-shell coordination ratio 0.95–1.05 | Only intermolecular tail pairs. Use 0.02 nm bins to 3 nm. Lock integration limit from the first stock minimum. |
| W, M • local structure | W–W peak ±0.02 nm, coordination ratio 0.97–1.03. M bond mean ±0.005 nm | Include the M solute–W RDF and bond distribution. Report sensitivity to a one-bin shift. |

### Micelle assembly needs its own claim

Form PBC-aware connected components on tail contacts ≤0.60 nm, using B sites C01–C04 and Y sites 3–8. Repeat at 0.70 nm and with all beads. Track monomer fraction, largest cluster, cluster count, Σn²/Σn, cluster size distribution and fusion/split events. Quantify per-seed time series. For a separate assembly claim require stable mixing plus mean size ratio 0.90–1.10 and monomer fraction within ±0.03. [R13]

If macroscopic events do not recur across starts, report local structure only. Show S–L and P–L alongside P–S for the same endpoints. A better agreement with L raises a list-handling question. It does not erase the primary S comparison.


## 15  Water density and energy conservation

Keep the three questions separate. Does the patch reproduce a given model, does that model reproduce physical water, and does the integrator conserve energy without external coupling? [D1, D6, N1, S1]

### Neutral Martini W and mixed-solvent M

Use ρ(t) = 1.6605390666 Σmᵢ / det H(t) in kg/m³ for masses in Da and cell vectors in nm. Cross-check the EDR density per available instantaneous frame. Use EDR interval statistics for thermodynamic means. Report density, volume, pressure, expansion of the box, U/N, LJ/N, T, volume fluctuations and W–W coordination with seed-level intervals. Show an experimental water line only for a pure fluid.

Integrate g(r) with exact shell volumes and instantaneous number density. Count distinct pairs once. Normalize by allowable pair count after exclusions. Freeze the stock first minimum on training frames. A W bead represents four waters. Use actual topology mass once. Never multiply the bead mass by four.

### Independent GROMACS TIP3P control • three starts

| Stage | Parameters and checks |
| --- | --- |
| Prepare WAT | Build exactly 10,000 rigid three-site TIP3P in amber99sb-ildn.ff. Verify 30,000 atoms, charges, SETTLE, LJ parameters and no ions. Pack, minimize and heat at 300 K for 0.2 ns NVT at 1 fs. Use independent velocities. |
| NPT • 5 ns | 2 fs, 300 K, 1 bar, V-rescale τT = 1 ps, C-rescale τp = 5 ps, κ = 4.5 × 10⁻⁵ bar⁻¹. PME order 4, spacing 0.12 nm, tolerance 10⁻⁵, rc = 0.9 nm, potential-shift LJ, EnerPres. Discard 1 ns. Report the model’s deviation from IAPWS, near 997 kg/m³ at 300 K. |
| NVE • 10 ns | Branch from NPT at fixed box, 2 fs leapfrog, same forces, no thermostat, barostat or periodic COM removal. Remove COM momentum once. Write total energy every 0.2 ps. Record PME grid and list behavior. |
| Sensitivity • 1 ns | Repeat NVE at 1 fs from the same synchronized state. Compare both over 1 ns. A large residual warrants tighter lists, double precision and constraint checks before attribution. |

Plot [E(t) − E(20 ps)] / [60,000 RT] for molar energies, T = 300 K, R = 0.008314462618 kJ mol⁻¹ K⁻¹. Fit signed slope from 20 ps to 10 ns, then summarize independent seeds. Also report actual DOF and kJ mol⁻¹ atom⁻¹ ns⁻¹. Keep conserved NPT energy on a different axis.

This independent stock control uses its own water preparation. The RF engine cannot enter this NVE row. For diffusion, require a separate high-cadence unwrapped trajectory and a linear MSD regime. The production XTC cadence alone cannot establish transport fidelity.


## 16  C03  Sparse Ewald changes the solver

Keep this experiment separate. On C only 1,156 of 90,483 sites carry charge. Replacing the PME mesh with direct Ewald changes the approximation and its error. A timing gain alone cannot establish solver interchangeability. [R11, R14–R16]

### Historical method on a new paired baseline

C03 is a different patch on the same parent. Use a dedicated build and disposable directories on R3 only. Confirm the C parameterization, SM89 and a shared stable TPR. Keep 20 fs, εr = 15, rc = 1.1 nm, mesh target 0.12 nm, order 4, Ewald tolerance 10⁻⁵ and B-like cadence. Check the resolved grid. Log Q², zero net charge, periodic cell and charged exclusions.

Pair the latest release GPU winner S, including PME tuning, with C03 graph, Ci 4, full, cells 2, prune 10, GMX5X_EWALD_SPLITJ=16, -pme cpu -notunepme -update cpu. Verify the native Ewald plan ran. Never attempt an in-place append. Isolate all existing data. Use ≥1M steps, resetting at 20k or after tuning ends. Extend both legs equally to meet the timing minimum when needed.

| Reference | Report side by side |
| --- | --- |
| Fast S • performance | Three matched blocks. Record actual grid, rc, PME ranks, FFT placement and tuning. Count altered solver settings. Use a separate locked 192³ mesh for error diagnosis only. |
| Fixed mesh • parity | Apply G2 unchanged. Archived C03 had 2,207 components outside the strict mesh limit in the 2026.4 stock probe and 2,210 in its locked default. Do not convert this into a parity pass using another reference. |
| FP64 • accuracy | Converge direct Ewald real and reciprocal cutoffs independently. Include exclusions, self and shift terms. Require changes below 10% of the error budget when tightening. Check neutral forces against stock and subtract shared LJ/listed contributions before scoring charged sites. |
| Charged limits | Relative L2 ≤ 10⁻⁴, RMS ≤ 0.002, peak component ≤ 0.01 and RMS ≤ 5% of mesh RMS. For each energy term apply 0.005 + 2 × 10⁻⁵ \|reference\|. Also require reciprocal and total errors ≤ 5% of corresponding mesh error. Use G2 virial tests. |

Archive the neutrality mask, F and E decomposition and convergence sequence. For the repaired version add independent starts, Q–Cl RDF, bound-ion fraction at 0.58 nm, aggregation and G3. At fixed N vary balanced charged-site fractions 0.1, 0.5, 1.278, 2, 5, 10 and 20%. Keep total density and charge neutrality fixed. Plot cost fraction versus M and mark the first loss of advantage against S.

> **Scope**  The C03 build is permanently historical in this plan. Even a lower error against the converged reference does not resolve its boundary, output and restart defects.


## 17  Tune stock GROMACS for each workload

Every new comparison uses the latest stable unmodified GROMACS with GPU acceleration. Freeze the release once per campaign, then tune independently per system, host, GPU count and concurrency. [M1–M3, M6]

### Select S before examining scored candidate data

| Stage | Required stock candidates and evidence |
| --- | --- |
| Build | Use an optimized mixed-precision CUDA release with native SM code, host-tuned SIMD, compatible FFT libraries and thread pinning. Verify with gmx --version and the log. Scan additional supported SIMD choices on a close CPU bottleneck. |
| Maximum offload | Pilot automatic assignment and explicit GPU nonbonded, bonded and update where allowed. For PME add GPU PME and GPU FFT. Try CUDA graphs on and unset on eligible paths. Prove actual task placement and graph use. |
| Hybrid alternatives | Test CPU update when virtual sites or constraints limit offload. Test CPU bonded, CPU PME or CPU FFT when applicable. Keep GPU nonbonded. For PME compare default tuning with a fixed-grid control. Keep list accuracy, cutoff policy, ensemble and output intact. |
| Threads and ranks | Screen at 4 and 8 physical cores, then 1, 2 and 16 where available on finalists. Test one rank per GPU first, then two ranks sharing one GPU when legal and promising. Check affinity, SMT, memory pressure and offload conflicts. |
| Lock | Run all admissible screens, then three independent confirmations of the two fastest legal settings. Select the highest median valid throughput. Save both the maximum-offload result and S if different. Include every fallback, warning and loser. |

Start with 5 s measured per screening point after initialization and at least 15 s per confirmation. If two medians are within 2%, use three further confirmations for both, select by all six medians and retain the runner-up. Use stock-only pilot data for selection. Apply the same CPU budget and tuning opportunity to P, holding primary prune stride fixed.

### Fairness conditions

Use the same TPR, start, GPU UUID, host CPU allocation, mixed precision, duration, trajectory cadence, terminal checkpoint and output filesystem within a block. Preserve stock automatic list tuning within the TPR error budget. Record actual stride and radii. A second matched-list control may isolate implementation costs. Never penalize S by forcing P’s CPU update policy.

> **Publish both stock results**  S is the fastest correct built-in GPU path. Smax is the most complete legal offload. If a hybrid wins, give P/S and P/Smax with achieved task assignments. A slower full-offload value cannot become the only denominator. See p. 26 for commands and release checks.


## 18  Timing, ablations and cost per result

Report both steady propagation and the user’s full elapsed time. Faster step throughput can coexist with higher startup, weaker sampling or incomplete output.

### Six paired timing blocks per primary cell

Use three S→P and three P→S orders shuffled by the manifest. Choose steps once from discarded pilots. After at least 5,000 warm-up steps and completion of any tuning, target 45 s on the fastest arm. Round up to an output-aligned multiple, 25k for A and 50k for B-like cases. Pass the identical -resetstep and -nsteps to both. Measure ≥30 s each. If too short, retain as pilot and restart the full cell with a longer locked duration.

Parse reset step, advanced steps, wall time and printed rate. Cross-check ns/day = Δsteps × dt(fs) × 0.0864 / seconds. Require agreement within 0.5% after accounting for log rounding and step convention. Time the process with a monotonic clock from spawn through final flush. Include context creation, graph capture, checks and output in the full-process number.

| Measure | Estimator and display |
| --- | --- |
| Paired speed gain | ri = (steps/s)P / (steps/s)S. Show all six. Estimate exp(mean ln ri) with exp(mean ± 2.571 SD(ln ri)/√6) as a 95% CI. A qualified gain needs lower CI >1.05 and all applicable gates. A 5× claim needs the lower limit ≥5. |
| Throughput | Report µs/step = 10⁶ s/steps, ns/day, particle-steps/s, median time and range. Keep each dt, system and unit distinct. Report whole-process ratios separately. Three-block rows are exploratory. |
| Energy and cost | Read supported NVML cumulative mJ counters or integrate power × time at 5–10 Hz with timestamps [H4]. Sum all rented boards. Report gross GPU J/ns, peak MiB and $/µs = 24,000 × node $/h ÷ ns/day. Capture actual transfer and startup separately. |
| Useful sampling | For stable, equivalent observables only, ESS/day = effective samples × 86,400 / process seconds. Also show cost per 100 effective samples. Include equilibration, retries and failed spend. Withhold ESS claims for trapped aggregates. |

### Ablations on R3

For A and B rotate S, T, P-graph and P-direct through three blocks. Compare each to S, then P against T for parent isolation and direct against graph for launch overhead. Profile untimed replicas with Nsight Systems and selected kernels with Nsight Compute. Attribute critical-path time to list rebuild, prune, force, coupling, transfers, idle gaps and I/O. Do not sum overlapping GPU kernels as elapsed time.

Collect utilization, power cap, clocks, temperature, throttling, CPU time, RSS and I/O bytes. Keep missing counters null. A profiler trace or CUDA event sum cannot replace elapsed time.


## 19  One trajectory versus many trajectories

Test 1, 2 and 4 GPUs on the same physical H100 SXM node. Reuse identical clocks, software, local filesystems and placement policy. Maintain separate figures for latency and aggregate productivity. [M2, M3]

### H4a • strong scaling with stock GROMACS

Run ST, RIB, PEP and W2097152 at fixed N and steps. Use three blocks with GPU orders 1/2/4, 2/4/1, 4/1/2. Use the same one-GPU subset when possible and rotate the subset as a sensitivity check. Tune S independently at each size. Report per-count throughput Qg, acceleration Qg/Q1 and efficiency Qg/(gQ1). If one card is OOM report absolute rates and an explicitly labeled alternative reference.

Map visible GPU UUIDs to ranks. Start with one PP task per GPU or a permissible dedicated PME rank layout. For PME compare -npme 0, auto and 1 where legal. Test CPU and GPU PME, direct GPU communication with default and disabled settings and GPU update where eligible. Multi-rank GPU PME decomposition requires a supported build, distributed FFTs and validation. Keep unsupported configurations explicit.

### H4b • independent trajectory throughput

Launch g isolated, simultaneous processes on B or Y with distinct seeds and nonoverlapping CPU sets. Pair each seed vector with S and P. Synchronize on a start barrier. Preserve logs, trajectories and CPT per process. Use identical steps across g. No -multidir on P. Label the row replicas even if all processes share a node.

| Measure | Definition and decision |
| --- | --- |
| Throughput | Qg = 86,400 × sum of completed ns / (latest finish − earliest start in seconds). Report per-job spread, median latency, slowest job, failures and efficiency Qg/(gQ1). |
| Fair comparison | At fixed g report Qg,P / Qg,S. Use whole-node cost for rented hours, including idle cards at g < 4. Also show the counterfactual per-active-card price as a sensitivity only. |
| Validity | On each card require preflight, a short G2/G3 probe and valid trajectories. Withhold qualified transfer claims absent G4 on that configuration. If one job fails, label the batch incomplete and record its spend. |
| Scale limits | For a future native DD build require matched rank-local ownership, halo forces, reductions, pressure tensor, checkpoint redistribution and restart from g to a different g before timing. |

> **No hidden substitution**  A stock fallback inside P is a compatibility result. Leave the native multi-GPU trajectory field unsupported. A node processing four independent simulations does not shorten a single trajectory.


## 20  Schedule and capacity checks

The matrix contains planned scheduling units. One unit is one engine launch or one concurrent batch. Preparation, tuning and validation probes are separate. A blocked unit remains in the ledger.

| Host | Work through the deadline | Units | Time budget |
| --- | --- | ---: | ---: |
| R1 | 60 speed legs and 66 × 100 ns ensemble legs for A, B, Y | 126 | 42 h |
| R2 | 24 speed, 24 size, 36 × 100 ns for W/M and 9 TIP3P legs | 93 | 42 h |
| H1 | 60 speed, 12 × 50 ns transfer and 21 stock runs | 93 | 9 h |
| By day 3 | Two independent Ada rentals plus Hopper | 312 | 93 GPU-h |
| H4 | 36 strong-scaling runs and 36 batches containing 84 replica jobs total | 72 | 8 h × 4 |
| K1 / G1 | 48 speed legs on each card | 96 | 12 h / 8 h |
| R3 | 24 ablation legs and 6 conditional C03 method legs | 30 | 18 h |
| By day 5 | Cumulative. Includes H4’s reserved idle devices. | 510 | 163 GPU-h |

### Compute the go/no-go time after the pilot

For each serial host sum process startup, reset and max(remaining ns × 24 / pilot ns/day, prescribed wall window) for every job, using hours throughout. Count concurrent batches at the slowest process time. Add setup, data copy and test budgets, then reserve 25% for repeats and interruptions. Compare to the contracted wall time. Different hosts run concurrently.

Example planning scenario only. At a common 10,000 ns/day the 6,600 ns of R1 ensembles cost 15.84 h. If P is 5× faster and the fast leg lasts 45 s, 30 timing pairs cost about 2.25 h before startup. R1 then has 23.91 h for preparation, extended tests and contingency. Recompute with actual per-system pilot rates. Never use these assumptions as measured results.

### Resolve the remaining timing lengths

Single S and diagnostic size rows use the same 45 s target and ≥30 s minimum. For H4 choose a common step count across the 1/2/4 series using the fastest pilot, including every concurrent process. For S-only timing use three repeats with the same reset and output. For large systems reserve enough scratch for the entire block before starting it.

> **Queue order**  Finish G0–G3, S tuning, primary B and W precision, then M, Y and A. Start the stock ST row on H1 early and overlap rentals. Keep early shutdown expenses in actual cost. If H4 cannot fit all rows, keep ST and at least one million-bead W size before PEP.


## 21  What would establish generality?

A passed row applies to its declared interaction model, precision, schedules and hardware. Keep a versioned support table with explicit reasons for every unsupported class. These milestones extend beyond the five-day campaign.

| Capability | Acceptance experiment before advertising support |
| --- | --- |
| Additional neutral CG | Allow new schedules only after testing each event overlap class. Vary 10/15/20 fs, 0.9/1.1/1.2 nm, isotropic and semi-isotropic, constraints, virtual sites, nonuniform occupancy and more LJ types. Use physically stable models. Repeat G0–G4 on two independent fixtures. |
| Large particle indices | Replace or widen all packed atom and shift fields. Test 131,071, 131,072, 131,073, 262,144, 1,048,576 and 2,097,152. Compare list coverage and force decomposition under high occupancy. Record bytes per particle, overflow checks and peak allocation. |
| Charged and dense CG | Repair C03 restart, seam and energy record defects. Test net-neutral opposite charges, charged exclusions, mixed salts and inhomogeneous slabs. Repeat p. 16 with a held-out chemistry, then implement a competitive dense PME path if needed. |
| All-atom support | Validate SETTLE, LINCS, scaled 1–4 terms, LJ mixing, NBFix, switched LJ, PME self, reciprocal virial and triclinic boundaries. Start WAT → RN → GLU → ST. Require identical TPRs, force components, water drift and replicated structural checks. |
| Domain decomposition | Validate halo and ghost exchange, virtual sites across ranks, exclusions, migrating atoms, dynamic load balance and restart at different rank counts. Test 1/2/4 on the same node before expanding to two nodes with documented fabric. |
| Broader workflows | Separate contracts for NVT, NVE, pressure coupling variants, full-precision trajectories, rerun, pulling, restraints, enhanced sampling and free energy. Each requires feature-specific invariants and refusal if those cannot be checked. |

### A minimum claim for each new architecture

Verify build and regression checks, both sides of the switch, step-zero errors, boundary and restart probes, and independent S tuning. A timing-only screen supports a hardware performance observation. To promote a device to science-qualified, repeat the six-start comparisons for each claimed system on that device.

> **Out-of-sample rule**  If the implementation changes after M or Y is viewed, freeze the corrected commit and create another unexposed system. A subsequent run on M or Y is a regression test. Publish failures, dates and repair history alongside the new results.

Extension reporting should include unsupported combinations and the scope of any success. Never extrapolate sparse performance to highly charged all-atom systems or the index limit to the full software envelope.


## 22  The tables a reviewer should see

Worked retrospective example. These are archived measurements against GROMACS 2026.4 on the same GPU within each row. No row demonstrates the prospective maximum-offload tuning protocol. [R9–R12]

Log-scale time per step in microseconds calculated as 1,728,000 divided by the median ns/day at 20 fs. The adjacent archival table provides the underlying median rates.

| Archive | S ns/day | P ns/day | Rate ratio | Median ri | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| A / V70 | 16,563.8 | 101,329.7 | 6.118× | 6.130× | Residual |
| B / V70 | 11,098.3 | 58,190.7 | 5.243× | 5.245× | Limited |
| C / C03 | 4,005.9 | 26,363.6 | 6.581× | 6.581× | Solver change |
| A / V72D | 14,641.8 | 161,054.6 | 11.000× | 11.005× | Thermal fail |

Each median uses three runs. Rate ratio divides median rates. Median ri takes the median after pairing. A/B/C use RTX 4070 Ti SUPER and A/V72D uses RTX 4080 SUPER. The README’s earlier locked-best comparisons use other denominators. These four retrospective rows cannot replace any new paired block.

### Main text and supporting data

| Table | Row key and ordered columns |
| --- | --- |
| 1 • scope | Fixture ID, image ID, model, atoms or beads, charge %, constraints, electrostatics, dt, output, native eligibility and reason. Sort by model then N. |
| 2 • performance | System, GPU form, GPU count, S version, Smax, S, P ns/day, paired gain [95% CI], full-process gain, J/ns, $/µs, attempts / valid, gate status. Separate timing-only rows. |
| 3 • correctness | System × endpoint, units, n, S mean, P mean, paired effect [90% CI], margin, worst seed, effective samples, verdict. Add signed drift and failed-step lookup. |
| 4 • scale | System, one trajectory or replicas, GPUs, absolute rate, speedup, efficiency, cost and peak memory. Keep external machine-day data in a separate reference panel. |
| SI • all runs | Publish raw precision, TPR and build hashes, all pilot settings, ratios, warnings, rejected rows and receipt links. Use one row per attempt. Never overwrite earlier trials. |

Align decimals and put units in headers. Round the interval and estimate together, keeping at least two significant digits in uncertainty. Sort by predefined IDs. Render UNSUPPORTED, MISSING and FAILED as distinct text.


## 23  Visual design and system atlas

Build the atlas from the actual archived coordinates and topology. Label schematic views explicitly. The bond graphs on p. 5 and the repository’s generated illustrations [R20] are schematics. Use verified inputs for physical snapshots.

| Figure | Panels and visual rules |
| --- | --- |
| 1 • systems | A side and top views, B neutral aggregate, C ionic aggregate, W / M solvent slice, Y branched amphiphile, GLU membrane, ST capsid and RIB. Use a 3 × 3 grid with A as a split tile. Each tile carries ID, N, model, scale bar and frame time. |
| 2 • accuracy | Left, log force-error distribution with thresholds and worst atom IDs. Right, signed density, energy, pressure and order effects scaled by practical margin. Center zero and shade ±1. Show 90% intervals and inconclusive results. |
| 3 • mechanism | Top, archived versus new release timing facets. Bottom, horizontal time per step or a nonoverlapping critical-path breakdown. Include maximum-offload Smax, winning S, clean parent T, P-direct and P-graph. |
| 4 • tradeoffs | At fixed model, plot paired gain with 95% intervals versus N and cost/µs versus J/ns. Encode a failed gate with a cross and label it. Show a Pareto frontier only among equivalent rows with the same endpoints. |
| 5 • scaling | Use discrete 1/2/4 ticks. Separate stock strong scaling from replica throughput. Include ideal scaling and an efficiency panel, observed spread and cost. Do not connect missing points. |
| 6 • external context | Use the NVIDIA companion and p. 8 Anton table. Keep printed values, new measurements and estimates in separate layers. Do not imply a common speedup denominator. |

### Reproducible rendering protocol

Use VMD, OVITO or a scripted equivalent. Pin the version and store selections, camera matrices, projection, light, colors and crop. Choose the stock frame nearest 50 ns for CG or the initial released frame for a short AA run. Reassemble molecules across PBC, center the bilayer or largest tail-contact cluster and wrap remaining solvent. Do not hide fragments that change the result.

Use orthographic views, 1/2/5 × 10ⁿ nm scale bars from the projection matrix, and a thin cell outline. Purple tails, aqua heads, orange positive and blue negative charges, neutral gray solvent. For W/M use a labeled 2 nm slab. Use protein cartoons or surface meshes for AA. Declare thinning and water removal in the caption. Pair a representative microscopic crop with the full large-system outline.

> **Production files**  Use 178 mm double-column and 86 mm single-column layouts, final type ≥8 pt, 0.5 pt lines, consistent panel letters and marker shapes. Export vector PDF/SVG charts with embedded fonts and 600 dpi rendered snapshots. Review at final size and in grayscale. Archive the frame checksum and plotting table for every panel.


## 24  Reproducibility and release checklist

A reviewer should be able to trace any plotted point to the exact input, launch, raw output and scoring decision. Use the JSON as the immutable plan and write receipts separately.

### A small auditable repository layout

| Path to create | Contract |
| --- | --- |
| validation/plan/ | This protocol, benchmark-matrix.json, resolved release, freeze date, amendments and hashed system registry. Preserve the original unexpanded design. |
| validation/inputs/ | Acquisition scripts and permissions, archive hashes, MDP, processed TOP, NDX, initial state, TPR, grompp output, expected groups and counts. Supply a fetch recipe for restricted assets. |
| validation/builds/ | Container digest, compiler flags and CPU target, source and patch SHA, regression logs, gmx and libgromacs hashes, GPU code targets, driver, CUDA and FFT implementation. |
| runs/<id>/<attempt>/ | Exact argv and environment delta, input symlinks by hash, wall timestamps, stdout, stderr, log, EDR, XTC, CPT, final structure, NVML trace and receipt. Store secrets nowhere. |
| analysis/ | Locked selectors, thresholds, seed mapping and scripts to ingest, score, aggregate, plot and regenerate tables in one command. Unit tests use a passing case and an intentional failure. |
| release/ | One flat attempt ledger, paired and endpoint tables, SI diagnostics, figure data, source notes, code and a SHA-256 manifest. Publish no cloud host credentials or private keys. |

### Enforce three independent checks

1. Validate that every scheduled ID has a terminal outcome. Keep every invalid attempt and its reason. Retry only an infrastructure fault once under the same settings. If a host disappears, repeat the complete paired block under a new host ID. Preserve partial blocks as unpaired evidence.

2. Recompute speed from step and elapsed-time counters, and frame counts from absolute steps. Cross-check at least one energy, one RDF and one paired effect with an independent parser. Rebuild the paper from an empty results directory. Compare plotted numbers with the ledger before rounding.

3. Test against stale labels. Reject fallback-as-native, mismatched release, unlogged GPU placement, comparison to a slower denominator, unverified TPR, unsupported as zero, projected as measured and failed rows promoted to the qualified summary. Retain a provenance column for every external number.

> **Submission rule**  Report every denominator, primary failure and material limitation in the main text. Release the benchmark code and permitted artifacts under clear licenses with a permanent archive identifier. If only timing passes, describe a performance prototype and publish the discrepancy as a finding.


## 25  Latest commit and reproducibility check

Main 677158270da2, December 18 at 9:44:30 pm US Central, follows the V71.3 release e5cd9d044f. This audit used the 17 changed files and the relevant frozen header. It did not execute a CUDA simulation. [R1, R12, R17–R19]

### V72D System A • timing and physics have different outcomes

The archived RTX 4080 SUPER p9 tri-early run used one shared v2026.4 TPR, 3.2M steps or 64 ns, reset at 5,000. Replaying both receipt readers reproduced the 11.00466337× median paired gain, range 10.743–11.068×. These are timing repeats. All 30 structural and six checkpoint checks passed, but only 59 of 72 thermal checks passed.

| Pair | Stock T, K | V72D T, K | Stock drift | V72D drift | Thermal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 302.852 | 303.127 | −1.711113 | +1.187560 | 20 / 24 |
| 2 | 302.870 | 303.146 | −1.708811 | +1.190599 | 19 / 24 |
| 3 | 302.863 | 303.131 | −1.707516 | +1.183338 | 20 / 24 |

Drift is fitted conserved energy per bead in kJ mol⁻¹ ns⁻¹. The formal drift check uses mean increments. Both group temperatures, total temperature and drift failed in each pair. Pair 2 also failed APL SD. One reused static-list stock trajectory yielded 71/72 against V72D and 58/72 against dynamic stock. V72D run 3 missed Box-Z at 0.048234 nm versus 0.047035 allowed. That one shared control cannot identify causality.

### Host tests • one reproducible version mismatch

The three new test modules passed 16/17 checks in isolation. test_frozen_headers_intact expects the V71.3 header at src/neon_coupling_kernels.cuh. The checked-in header matches the C03 patch instead. Replacing only that file with the V71.3 patch artifact in a second scratch copy gave 17/17. Fix the test to select versioned artifacts and verify both digests independently. Do not relax the check.

~~~bash
SHA-256    V71.3 RF patch / C03 patch / V72D off-repo patch (reported)
bcbe3416bb76c370110caa9ee150eb266e9bd6abe0895e97ba2f5d4517e0ea7e
3010ae2f02ffeb8d776232279cb86fcfb1e588b1e2b6c68ab748ade84cdbb763
b592c9ffb7ab3a66aaa460c4ba1f7e4a6e40d6f5ebe732642ee0abba6650b0ce
Header     expected V71.3 / checked-in C03
a9ffd728497f42e1a69cbb9cd4277918185b44c534cc4b1885c9469799779b5e
25718aa81ef332db4763e523ed2cc35111b593ff0306e2edb483e73ca67f99dd
~~~

> **Re-entry condition**  V72D’s unified patch is held off-repo. On release, lock the new digest, disable tri-defer and test P9 beside A P4/P8, S, L and the double reference on six starts. Repeat the 4080 SUPER timing with fresh S tuning. Keep the L-B3 projection and the partially reported V71.3 campaign outside the measured table.


## 26  Baseline lock and launch examples

Set STABLE_SHA before executing p. 9. On December 18, the official download and source archive list 2026.4 as stable and 2027-beta separately. An unreleased patch note is not a release. [M6–M10]

~~~bash
# Launch-day lock. Verify the official stable tag and archive first.
export STABLE_SHA=6c69f720aa7378fddfee67f99d51aff21ccfb0a2
git -C "$GMX" rev-parse 'v2026.4^{commit}'   # must match STABLE_SHA
# Use S/bin or bS/bin as appropriate. Each command gets a clean directory.
# base is a bash array. TPR is absolute. N and RESET are locked integer steps.
base=("$S" mdrun -s "$TPR" -deffnm md -ntmpi 1 -ntomp "$OMP" -pin on
      -nsteps "$N" -resetstep "$RESET")
"${base[@]}" -nb gpu -bonded auto -update auto
"${base[@]}" -nb gpu -bonded gpu -update gpu
GMX_CUDA_GRAPH=1 "${base[@]}" -nb gpu -bonded gpu -update gpu
# PME cases only, also test graph mode if eligible
"${base[@]}" -nb gpu -bonded gpu -update gpu -pme gpu -pmefft gpu -tunepme
# CPU update branch for systems that require it
"${base[@]}" -nb gpu -bonded gpu -update cpu
# H4 single-node, thread MPI, an initial PME pilot for g=4
"$S" mdrun -s "$TPR" -deffnm md -ntmpi 4 -ntomp "$OMP" -pin on \
 -nb gpu -pme gpu -npme 1 -update auto -nsteps "$N" -resetstep "$RESET"
~~~

Run the pure default -ntmpi 1 pilot as well. Each line is an alternative, with the same controlled environment. Never pass PME flags to neutral RF. Unset variables instead of assigning 0 to presence-based switches. Use CUDA_VISIBLE_DEVICES to fix GPU placement and verify actual GPU task mapping. A requested flag is insufficient evidence.

### Record the best achievable release configuration

Log release, compiler, CPU SIMD, GPU SM, PME grid and actual rc, PP/PME ranks, cores, GPU task IDs, graph activation, CPU fallback reasons, update groups, tuning stop, list stride, pinning and effective transfer route. Record the full rejected pilot table. If Smax differs from S, run Smax through the same six timing blocks as a supplementary arm charged to the pilot reserve. If missing, mark Smax as pilot-only.

Before selecting graph or multi-rank settings, inspect matching release notes and open fixes for stale coordinate output, shift vectors and decomposed PME grid halos. Check saved coordinates against synchronized checkpoints and forces against an independent reference at boundaries. Exclude any demonstrated unsafe configuration and preserve evidence. Never silently backport a fix into S.

> **If a new stable version ships**  Recheck the official archive at freeze, record the exact tag, source hash and regression pack, and regenerate inputs with that grompp. If P cannot read a common stable TPR, block the comparison pending a compatible port. A mid-campaign update forms a new cohort with fresh tuning and pairs.


## 27  How an all-atom result earns a claim

In the three-to-five-day campaign, use these systems to define the latest stock GPU baseline and check safe refusal. The following additional measurements become applicable when the native path supports the required physics.

| System and objective | New native acceptance study after implementation |
| --- | --- |
| WAT • rigid water | Use p. 15, then expand to six paired seeds. Density ratio 0.995–1.005. Require water oxygen RDF first-peak position within 0.01 nm and coordination within 3%. Verify SETTLE geometry every sampled step. |
| RN • soluble protein | Six paired 20 ns runs, discard 5 ns, on the same released system. Test temperature, density, bonded terms, LJ, PME real/reciprocal and virial. Require mean backbone RMSD difference within 0.10 nm and radius of gyration ratio 0.98–1.02. |
| MEM / GLU • membrane | Six pairs × 50 ns, discard 10 ns. Apply topology-specific constraints and semi-isotropic pressure checks. Preselect headgroup sites for each lipid. Require mean area per lipid within 2% and thickness within 0.10 nm. Report chain-order profiles and protein contacts. |
| ST / RIB • scale | Start with five shared force states and a 1 ns checkpoint test on each device count. Compare a fixed decomposition against load balancing. For a physical claim require six × 10 ns per arm, discard 2 ns, and extend in a new study if slow metrics are unresolved. |
| PEP • memory | First support complete initialization, resident memory accounting, file output and restart. Test one rank-local hot spot and migration across partitions. Restrict claims to throughput and robustness without an ensemble study. |

### Separate numerical and modeling errors

Check bonded, direct-space and reciprocal force components on identical full-precision frames, including 1–4 interactions, tabulated pair overrides, constraints and virtual-site redistribution. Use a same-Hamiltonian double reference and a second calculation with tightened lattice settings. Require the same-model tests on p. 11 where applicable. Record the PME discretization error separately.

For NVE, remove coupling and compare the normalized slope against S with six-start intervals. Proposed margin for the difference is ±10⁻⁵ ns⁻¹. Report signed and absolute drift, temperature and constraint residuals at dt and dt/2. A large bias common to S and P still requires investigation. Test timestep convergence in a separate higher-precision configuration. [S1]

> **Limits of short runs**  These proposed bands and windows screen for implementation effects. A short RMSD or energy match does not validate folding, kinetics or rare events. Freeze named atom selections, time windows and domain-specific thresholds before collecting any native all-atom results.


## 28  Adding measurements to the figures

The file figure-kit.zip supplies original vector panels, their source tables and a script to add the scheduled GROMACS speedups below NVIDIA’s published maxima. It needs no NVIDIA simulation software or raw trajectories.

### From the run ledger to a new performance panel

| Step | Required action |
| --- | --- |
| 1   Verify | Audit new receipts first. Confirm the GPU task assignment, device identity, release lock and maximum-offload screen. Select one accepted attempt per planned ID in the plotting view. Retain all attempts in the study ledger. |
| 2   Fill | Populate speed-input.csv. It contains 240 rows, one for each S or P timing leg in the 20 scheduled cells. A cell is one system on one host. Each cell has six matched blocks. Unavailable or rejected rows stay visible. |
| 3   Score | Review science independently before setting PASS, FAIL, INCONCLUSIVE or SCREEN. Submit actual measured steps after reset. The script uses equal-step pairs, computes geometric means and two-sided 95% intervals and writes a summary CSV. |
| 4   Export | Use the command below from the kit directory. The new chart appears only when a cell has all 12 valid timing legs. Open markers flag timing-only results. Inspect the status table before captioning the plot. |

~~~bash
python add_results.py --input speed-input.csv --output measured
~~~

For an additional hardware match, prioritize an H100 PCIe, then an A100 PCIe or L40S. Clone the H1 single-GPU timing design under a new host ID, price it separately and keep all six pairs per input. Do not relabel an SXM device. Preserve original results without re-running any external reference.

### Adding the other panels

Give new energy and force points the exact observable, denominator, units, state count and uncertainty. Keep a common FP64 reference. For any genuine grid series, record the exact Gx, Gy and Gz and evaluate per-frame relative errors before aggregation. Treat the same frames across solvers as matched. Draw error bars only for independently sampled uncertainty with the statistic specified.

Match absolute time, centering, temperature, thermostat state and normalization before overlaying a drift trace. Store E(t), t in ps, and model DOF so both the mean-centered and E(20 ps) definitions can be reconstructed. A trend line inferred from a slope is insufficient.

> **Source policy**  The companion pairs the five published graphics with independent panels and contains a sixth combined chart using printed NPT maxima. For a manuscript, favor the original panels and cite the published data. Keep permissions separate for any reused NVIDIA artwork.


## 29  Repository evidence

Open any entry to inspect the file at the pinned revision. Codes in the text refer to this register. The retrospective simulation measurements come from archived records.

[R1] [README and dated errata](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/README.md)  
Release boundaries, partial validation report, timing denominators and missing unified patch.

[R2] [V71.3 RF patch](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch)  
Native admission, graph options, list packing, pressure budgets and restart implementation.

[R3] [Benchmark input tree](https://github.com/aaltamimi2/faster-dynamics/tree/677158270da2af086d4610a510a4942f2acf17a7/benchmarks)  
System manifests, production MDPs, force-field subsets and checksum lists.

[R4] [Martini solvent definitions](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/benchmarks/sp2_surf1268_rf/ff/martini_v3.0.0_solvents_v1.itp)  
Use the pinned solvent bead types, masses, bonds and DMSO model.

[R5] [Boundary regression audit](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/notes/astra_v713_seam.md)  
The one-ULP periodic seam, affected code paths and V71.3 repair.

[R6] [Initial-state verifier](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/src/verify_equiv.py)  
Force, energy, pressure and virial criteria. Reuse limits with a documented adapter for new systems.

[R7] [Independent membrane scorer, step zero](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/src/opus_p2_optiona_score.py)  
Option A scalar and tensor comparison against double precision.

[R8] [Independent membrane scorer, short trajectories](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/src/opus_p2_oa23_score.py)  
Option A position and virial checks on short trajectory prefixes.

[R9] [A / V70 against 2026.4](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/results/public_v70/timing_A_v2026.4.json)  
RTX 4070 Ti SUPER, paired rate arrays and initial-state checks.

[R10] [B / V70 against 2026.4](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/results/public_v70/timing_B_v2026.4.json)  
RTX 4070 Ti SUPER, the release-specific timing file. The README uses main in its primary B row.

[R11] [C / C03 against 2026.4](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/results/astra_sysC/public/c03p10j16-v2026.4-paired.json)  
RTX 4070 Ti SUPER, 600k steps in this archived release comparison.

[R12] [A / V72D against 2026.4](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/results/astra_s2/public/v72d_a_20261218/v72d-p9-paired.json)  
RTX 4080 SUPER, paired rates, initial state and diagnostics. Shared starting TPR.

[R13] [A and B structural metrics](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/src/neon_struct_metrics.py)  
Leaflet and chain selectors, PBC processing, RDF and cluster definitions.

[R14] [C03 experimental patch](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch)  
Separate from V71.3. Review the sparse Ewald implementation and release limitations.


## 30  Systems and external references

Preserve benchmark names, release identifiers, publication dates, and attribution. Verify redistribution rights before depositing coordinates or reproducing third-party art. Links are clickable.

[R15] [C03 paired force and mesh checks](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/results/astra_sysC/public/c03p10j16-gates.json)  
Fixed-mesh failure counts and independent charge reference.

[R16] [C03 independent scorer](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/src/astra_c_oracle.py)  
Subtraction, convergence and original acceptance bounds for charged and neutral sites.

[R17] [V72D kernel study and timing notes](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/notes/astra_s3_a_kernels.md)  
Settings, checkpoint, structural and thermal diagnostics for all three pairs.

[R18] [Static-list supplement](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/results/astra_s2/public/v72d_a_20261218/supplement.json)  
One reused stock trajectory and associated comparisons, with limitations.

[R19] [New frozen-header test](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/src/tests/test_neon_v72d.py)  
test_frozen_headers_intact, lines 120–130. Compare with the two distinct patch artifacts.

[R20] [Existing README illustrations](https://github.com/aaltamimi2/faster-dynamics/blob/677158270da2af086d4610a510a4942f2acf17a7/src/astra_readme_figures.py)  
The generator explicitly describes the images as deterministic schematics independent of trajectories.

[D1] [Martini 3 particle definitions](https://cgmartini.nl/docs/downloads/force-field-parameters/martini3/particle-definitions.html)  
Martini Force Field Initiative. Pin the exact interaction release for reproducible preprocessing.

[D2] [Páll et al. • JCP supporting benchmark systems](https://doi.org/10.5281/zenodo.3893789)  
Heterogeneous parallelization in GROMACS. Zenodo 3893789, RNase, GluCl and STMV.

[D3] [Max Planck GROMACS benchmark set](https://www.mpinat.mpg.de/grubmueller/bench)  
Kutzner and colleagues. MEM, PEP-h and RIB, supplied TPRs and constraint choices.

[D4] [Pittsburgh Supercomputing Center • Anton 3](https://www.psc.edu/wp-content/uploads/2025/07/Final-Anton-RFP-July-28-2025.pdf#page=4)  
2025 Anton request for proposals, p. 4. Source of all six performance numbers on p. 8.

[D5] [D. E. Shaw Research • resources](https://www.deshawresearch.com/resources.html)  
Benchmark distributions, system identities and terms of use.

[D6] [IAPWS • liquid water at 0.1 MPa](https://iapws.org/technical-guidance/release/LiquidWater)  
Supplementary release SR6-08(2011). Use the stated temperature and pressure.

[N1] [NVIDIA Technical Blog • cuPotential](https://developer.nvidia.com/blog/accelerate-molecular-dynamics-simulations-with-accurate-flexible-primitives-using-nvidia-cupotential/)  
Source figures 1–5, integrated OpenMM performance, grid convergence and rigid-water drift.

[N2] [NVIDIA cuPotential • solvated sample](https://github.com/NVIDIA/cuPotential/blob/fbfc4cb6282cd52d33f7adbbcbaeaa5c19b47d74/plugins/openmm/samples/solvated_systems/sample.py)  
Pinned source inspected for inputs and settings only. No external simulation scheduled.

[N3] [NVIDIA cuPotential • water_10k asset](https://github.com/NVIDIA/cuPotential/blob/fbfc4cb6282cd52d33f7adbbcbaeaa5c19b47d74/data/water_10k/README.md)  
3,375 molecules in the published repository asset. Verify system identity before any overlay.


## 31  GROMACS software and configuration

Planning margins, budgets, hardware choices and scheduling rules are proposals. The sources below inform the procedures and software constraints. They do not endorse these specific thresholds.

[M1] [GROMACS • installation guide](https://manual.gromacs.org/documentation/2026.4/install-guide/index.html)  
CUDA, FFTs, compilers and regression tests.

[M2] [GROMACS • mdrun performance](https://manual.gromacs.org/documentation/2026.4/user-guide/mdrun-performance.html)  
Task offload, decomposition, rank selection and tuning.

[M3] [GROMACS • environment variables](https://manual.gromacs.org/documentation/2026.4/user-guide/environment-variables.html)  
CUDA graphs, pruning, direct communication and GPU PME decomposition.

[M4] [GROMACS • managing simulations](https://manual.gromacs.org/documentation/2026.4/user-guide/managing-simulations.html)  
Checkpoint continuation, output integrity, append and non-append behavior.

[M5] [GROMACS • gmx energy](https://manual.gromacs.org/documentation/2026.4/onlinehelp/gmx-energy.html)  
Energy extraction and the distinction between averages and sampled records.

[M6] [GROMACS • official stable download](https://manual.gromacs.org/current/download.html)  
At lock, verify the version against the official source directory and record its SHA-256.

[M7] [GROMACS • source releases](https://ftp.gromacs.org/gromacs/)  
The 2026.4 archive and 2027-beta are separate. Recheck when the campaign starts.

[M8] [GROMACS • mdrun options](https://manual.gromacs.org/documentation/2026.4/onlinehelp/gmx-mdrun.html)  
Valid flags, task choices and timing parameters.

[M9] [GROMACS • later fixes to check](https://manual.gromacs.org/documentation/2027-beta/release-notes/2026/2026.5.html)  
Review GPU halo and decomposition caveats. This draft is evidence about issues only.

[M10] [GROMACS • 2025.6 patch notes](https://manual.gromacs.org/documentation/2025-current/release-notes/2025/2025.6.html)  
Cross-branch watch list for graph output and stale shifts. Verify applicability to the tested build.

### Exact release and test inputs

[M11] [GROMACS 2026.4 • tag commit](https://github.com/gromacs/gromacs/commit/6c69f720aa7378fddfee67f99d51aff21ccfb0a2)  
6c69f720aa7378fddfee67f99d51aff21ccfb0a2. Verified for the current release lock.

[M12] [Official GROMACS 2026.4 source archive](https://ftp.gromacs.org/gromacs/gromacs-2026.4.tar.gz)  
Archive MD5 as listed by the project is fbe7d5071dee17e3f448502b1fd30d55. Record SHA-256 too.

[M13] [Official GROMACS 2026.4 regression tests](https://ftp.gromacs.org/regressiontests/regressiontests-2026.4.tar.gz)  
Use the pack matching the tested release and a separate matching pack for the patched source tree.


## 32  Hardware, statistics and verification

These references cover GPU selection, energy measurement, uncertainty and physical validation. The commands at the bottom reproduce the two host-side receipt checks on the pinned tree.

[H1] [NVIDIA • GPU compute capabilities](https://developer.nvidia.com/cuda/gpus)  
Verify device architecture and toolkit compatibility.

[H2] [Vast.ai • GPU selection](https://vast.ai/launch-your-gpu)  
Indicative rates used in the budget. Prices and host configurations change.

[H3] [Vast.ai • pricing](https://docs.vast.ai/guides/pricing)  
Account for compute, storage and bandwidth independently.

[H4] [NVIDIA • NVML API](https://docs.nvidia.com/deploy/pdf/NVML_API_Reference_Guide.pdf#page=239)  
Cumulative energy in millijoules where supported. Capture missing-counter states.

[S1] [Merz and Shirts • physical validation](https://doi.org/10.1371/journal.pone.0202764)  
Tests of trajectories and thermodynamic sampling. PLOS ONE, 2018.

[S2] [Grossfield et al. • uncertainty and sampling](https://doi.org/10.33011/livecoms.1.1.5067)  
Practical guidance on correlation and sampling quality in molecular simulations.

[S3] [Kim, Fábián and Hummer • neighbor lists](https://doi.org/10.1021/acs.jctc.3c00777)  
Pressure artifacts in molecular simulations and their diagnosis. JCTC, 2023.

[S4] [Lakens • equivalence tests](https://doi.org/10.1177/1948550617697177)  
Two one-sided tests, prespecified bounds and interpretation of inconclusive results.

### Verify the latest published receipts

~~~bash
d=results/astra_s2/public/v72d_a_20261218
pair="$d/v72d-p9-paired.json"
python3 -B -I -S src/astra_s3_a_receipt.py "$pair"
python3 -B -I -S src/astra_s3_a_static_receipt.py "$pair" "$d/supplement.json"
python3 -B -I -S -m unittest discover -s src/tests -p 'test_astra_s3_a*.py'
python3 -B -I -S -m unittest discover -s src/tests -p 'test_neon_v72d.py'
~~~

Run from the repository root at 677158270da2. The last command exposes the header issue on p. 25. The tests cover only the three relevant modules. Reproducing receipt calculations does not confirm that a new GPU run would reach those speeds.

