[Drift study](README.md) / Production input

# Production 2×1 membrane handoff

## Message for the Neon orchestrator

> Please export a read-only validation copy of the **actual 2×1 stratum corneum membrane used for production**. Include the original source topology and every included parameter file, processed topology, production MDP and effective settings, index, full-system coordinates, the production TPR and a matching equilibrated checkpoint with velocities and box. Include the stock version and command, run log, exact step and time, tiling axis, source 1×1 identity and the equilibration history after tiling.
>
> If available, include three decorrelated equilibrated parent states, one short matching EDR/XTC segment, and initial and final checkpoint dumps from a completed interval. Please preserve periodic boundaries, all water, virtual sites and original atom order. Include any changes to lipid counts, protonation, restraints, coupling groups, pull or bias terms and production flags. Supply a SHA-256 manifest. Keep the working simulations untouched. No new MD runs are needed for this handoff.
>
> Please also provide the matching **1×1 source** or its recovery instructions if it is available. The public A endpoint can illustrate the system, but the original benchmark start and some force-field inputs are absent from the public checkout.

## What the receiving team needs

Use a versioned private folder for original files and a different working folder for validation. Share force-field components only where redistribution is permitted. A fetch recipe with a precise version and checksum is acceptable for restricted files. Omit credentials, rental identifiers and raw hostnames from any public export.

| File or information | Why it matters | If missing |
|---|---|---|
| Actual production TPR, MDP, `mdout.mdp`, `gmx dump -s`, stock log and command | Verify what actually ran, including flags that override the request | Record as incomplete production provenance. |
| `system.top`, all includes, processed `-pp` topology, index and restraint reference | Rebuild the same interactions and group membership with the selected GROMACS release | Allow visual inspection only until the input is reproducible. |
| Full GRO, CPT or full-precision TRR with positions, velocities, box and time | Recover the starting state, half-step convention and bead ordering | A GRO alone supports geometry and a separately identified new preparation. It cannot prove exact continuation. |
| Exact tiling command, parent file digests, molecule permutation, any lipid exchanges, added solvent, time since copying | Check whether the system is an exact size perturbation or a different biological model | Label as a production transfer case. Do not attribute differences to size alone. |
| Parent history, independent seeds, interval boundaries, XTC/EDR and matching checkpoint dumps | Inspect stability, correlations and energy-bookkeeping closure | Short-screen status only until independent data and a component record exist. |
| SHA-256 per original, relative filename and byte size | Prevent similarly named snapshots from being silently substituted | Hash at intake and retain the distinction between received and source-verified identity. |

## Expected composition if only x was doubled

| Quantity | A1, reference 1×1 | A2, exact 2×1 expectation |
|---|---:|---:|
| XCER · 13 sites | 96 | 192 |
| CHOL · 9 sites | 96 | 192 |
| Neutral LGA · 7 sites | 96 | 192 |
| W | 2,475 | 4,950 |
| Total sites including virtual sites | 5,259 | 10,518 |
| Lipids, total / leaflet if symmetric | 288 / 144 | 576 / 288 |
| Cholesterol virtual sites / distance constraints | 480 / 288 | 960 / 576 |
| Nominal kinetic degrees of freedom¹ | 14,046 | 28,095 |
| Illustrative box lengths², nm | 6.967 × 6.967 × 11.149 | 13.934 × 6.967 × 11.149 |

¹ For the reference topology, `3 × (N − virtual sites) − independent constraints − 3` with one removed COM translation. Read the actual group degrees of freedom from the TPR/log and cross-check against `2K/(RT)`. Count this term separately in the isolated branches.

² Lengths use the public A frame at 100 ns solely to show the geometry. Use actual fluctuating box vectors at analysis time. A lateral y tile is the corresponding 1×2 orientation. Confirm which axis is the membrane normal.

**Do not replace the requested system by tiling the public endpoint.** A reconstruction may be useful as an engineering fixture. Give it its own ID and exclude it from production claims. If production uses different composition, coupling, protonation, a surface, an applied bias or other changed settings, preserve that full production version as `A2-prod`. Define an additional `A2-size` input derived from the verified A1 parent only if a clean size experiment is still needed. Version the matrix before introducing this extra arm.

## Read-only intake checks

Run these commands in the validation checkout. Use a directory distinct from the production run. The checker requires NumPy and SciPy and accepts a single standard fixed-column GRO.

~~~bash
v=docs/validation/drift-study
python3 -B "$v/check_box.py" --role A1 \
  results/public_samples_abc/system_A_sc_membrane_cg/system_A_100ns.gro
python3 -B "$v/check_box.py" --role A2 "$A2_GRO"
"$GMX" dump -s "$A2_TPR" > "$AUDIT_DIR/production-tpr.txt"
"$GMX" dump -cp "$A2_CPT" > "$AUDIT_DIR/production-checkpoint.txt"
~~~

The checker prints counts, orthorhombic geometry, velocities present, file digest and the fraction of lipid sites with the same chemical identity within 0.005 nm of a half-box translation. On an exact twin the fraction should approach one. A value above 90% produces `REVIEW` and exit code 2. These are **copy-detection settings**. A small value cannot establish statistical independence. A mismatch may simply identify a different production composition. Determine the reason before applying any exact-tile comparison.

1. **Compare chemical definitions.** Check every included file against the A1 counterpart. Match atom names, masses, charges in both states, topology charge totals, exclusions, bonded parameters, virtual-site constructors, cholesterol triangles, force-field table, cutoffs, thermostat membership and count of every energy term. Confirm off-diagonal cell entries are zero. Compare water-to-lipid ratio and per-leaflet counts.
2. **Verify ordering at the tile seam.** Independent copies can be ordered by tile while a naïvely doubled topology groups them by species. Verify expanded molecule order against coordinates. Check that all constraints and virtual sites point into the correct copy. Test the original boundary and the internal join with a minimum-image pair oracle. A seam must have ordinary inter-tile nonbonded interactions.
3. **Preserve shared starting information.** Log parent run, saved step, box, tiling orientation, randomized-velocity history and date of last copy. Fresh velocities break exact velocity symmetry. They cannot establish independence of a slowly relaxing membrane. Where available give D01–D03 and C01–C06 independent parents. Never count the two halves of a single box as two replicates.
4. **Check memory of the original tile.** Use the supplied parent permutation. Track the minimum-image separation of corresponding head sites after subtracting the original half-box translation in fractional coordinates. Track mapped tail orientations and leaflet-resolved density fields on a fixed fractional grid. Compare their cross-half correlations with circular shifts or random within-leaflet permutations preserving species. Inspect lateral area, thickness, tilt, order and same-species contacts over the final two relaxation blocks. Persistent excess correlations or stationarity failure trigger extra *common* relaxation, recorded separately, or an inconclusive size comparison. Do not select a later window by examining candidate differences.
5. **Protect production.** No `mdrun -cpi` against a live checkpoint, no append to production, no rewriting source files and no change to the ongoing production configuration. Generate a new study TPR in an isolated directory. Keep the original input, source time and validation time origin linked.

## Native dispatch is a specific question

For the reference composition A2 lies below the usual V71.3 site limit. It still requires its own topology, list, box, constraint, output and restart tests. Verify the native log for the full 10,518-site box. One valid A1 run is insufficient.

The [V72D-slim optimized schedule](../../../patches/gromacs-05a553da8a-gmx5x-v72d-slim-rf.patch) makes two narrower assumptions.

- `v72b::prepare` rejects the selected optimization above 8,192 sites. The `cell8` kernel has the same limit. The early triangle path also requires the 8-bit counting sort and compatible packed exclusions.
- `planGrid` reserves 5% linear headroom. With one cell per radius, its 8-bit key requires the product of `floor(1.05 × Lᵢ / r_outer)` to be at most 256. Using the reference lengths and an illustrative 1.411 nm outer radius gives 5 × 5 × 8 = 200 cells on A1 and 10 × 5 × 8 = 400 on A2. Pass `--outer-nm` to the checker with a **measured** radius for a planning estimate. Confirm the actual engine selection separately.

For A2, the expected outcome of an explicit slim early-triangle probe is refusal. Record that as a successful *negative eligibility test* only. Removing the guard, disabling the optimized path, shrinking the box or altering the search radius to get a timing would change the experiment. An eventual larger-box specialization needs new sort bounds, exclusion and permutation tests, boundary cases around 8,192 sites and 256 cells, then the full same-state and restart suite.

[Continue to the run design](PROTOCOL.md)
