[Drift study](README.md) / Analysis and figures

# How to decide whether the larger membrane is more accurate

**Start with agreement on the production system.** Compare P4 and S on exactly the same A2 starts. Then ask whether their disagreement shrank relative to A1. A smaller absolute drift, better agreement with stock and better physical sampling are three separate findings. Stock itself can have an appreciable drift.

## 1. Preserve the measured quantity

Work in kJ/mol of simulation boxes, ps in the source files and ns for fitted time. Keep signs throughout. Use real simulated time after checking steps, time origins, sampling phase, duplicate frames and restart records. Use unrounded EDR data and original CPTs. Export full precision with units and the original term names. Cross-check with `gmx energy`, `gmx dump -e`, `gmx dump -cp` and an independent reader.

| Ensemble | What to fit | Companion traces | Interpretation |
|---|---|---|---|
| NPT | `Conserved En.` | `Total Energy`, U, K, lipid and water thermostat integrals, barostat integral, volume, pressure tensor | Balance including exchange with both controls |
| NVT | `Conserved En.` when available, or independently verified total plus thermostat contribution | Total, U, K, both thermostat integrals at fixed box | Removes pressure work and changes the sampled ensemble |
| NVE | `Total Energy`, U + K | U, K, temperature, COM momentum, constraints and box invariance | Energy conservation in the isolated numerical system |
| Hardware | Device power integrated over wall time | GPU joules per simulated ns, node hours and cost | A separate efficiency measure with different physical units |

For thermodynamic means, use EDR interval sums and actual counts. Exclude the block ending at the exclusion boundary if it contains discarded samples. Take differences of **instantaneous** conserved energies at the two boundaries and adjacent regular samples. Never regress block sums, reset counters, cumulative averages or a rounded screen display. Check that alternate readers agree on the time represented by the final record.

### Two signed rates

For samples `(tᵢ,Eᵢ)` on the retained grid and N total interaction sites including virtual sites and solvent, calculate both of the following.

- **Formal mean increment** `r = mean[(Eᵢ − Eᵢ₋₁)/(tᵢ − tᵢ₋₁)] / N`. On a complete uniform grid this equals `(Eend − Estart) / [N × (tend − tstart)]`. Reject gaps from the primary analysis until reconciled. Store all signed increments for stationarity and correlation checks.
- **Descriptive fit** `b = Σ[(tᵢ − t̄)(Eᵢ − Ē)] / [N × Σ(tᵢ − t̄)²]`. Fit a free intercept for each trajectory. Report the full-window estimate and preregistered retained-window estimate. Plot residuals and matched halves. A discrepancy between r and b can reveal an endpoint excursion, curvature or a restart jump.

Report whole-box rates first, then per-site rates, then per-kinetic-degree-of-freedom values using the audited constraint and COM convention. For a dimensionless ordinate use `ΔE / (Ndf × R × Tref)` with `R = 0.008314462618 kJ mol⁻¹ K⁻¹`. Its slope has units ns⁻¹. Use 303.15 K for A and 300 K for pure water. Use the nominal 60,000 normalization only for [rigid water](WATER.md). Preserve the actual Ndf too. Never change the site count to include only visible lipid beads.

The [archived A example](../DRIFT.md) has an NPT OLS slope of +1.187500 per site, about +6,245 kJ mol⁻¹ ns⁻¹ for the box. If an exact 10,518-site tile showed **the same box slope**, it would give +0.593750 per site. If the box slope doubled, it would give +1.187500 per site. These are arithmetic reference cases. Neither is a prediction.

## 2. Close the work balance first

For matching sample phases in A, define `C = Etotal + I_lipid + I_water + I_pressure`. The I terms are signed GROMACS accumulators in the conserved-energy convention. Retain the original signs. Check the actual mapping of `therm_integral` to the coupling groups and `baros_integral` to the pressure term for each build. Drop only genuinely inactive terms in other ensembles.

1. **Identify the phase.** Capture the exact step, box, coordinates, velocity phase, kinetic convention and integral values used for a reported energy. Inspect the current and previous thermostat states. V71.3 can precompute the next V-rescale increment. A CPT’s last completed update may differ from the EDR sample by one event. Test this at a coupling boundary, a noncoupling step, a box rescaling, a COM step and a restart. Check both engines against their source and a short instrumented trace.
2. **Obtain matched boundaries.** Preserve start, analysis cutoff and final state with unrounded values at the same phase. Dump actual CPTs where available. If regular wall-time CPTs miss the cutoff, record the integrals in a validated, untimed event trace at the requested step. Validate tracing against an uninstrumented control. If reconstruction is possible only for [0, end], label it as such. Never borrow a cutoff value from a different trajectory or assume the initial integral was zero.
3. **Reconcile each interval.** Compute `ε = ΔC − ΔEtotal − ΔI_lipid − ΔI_water − ΔI_pressure`. Include the two interval endpoints and each restart join. For uniform grids the component rates add using the same denominator. Fit component OLS slopes only when all component traces share the fitted timestamps. A pair of endpoint checkpoints gives an endpoint rate only.
4. **Fix a precision budget before scoring.** On held-out stock traces, round each field through the actual storage path. For each interval sum one unit in the last place per recorded operand at both ends, plus a conservative FP64 sum bound of `16 × εmachine × Σ|operand|`. Record the maximum excess absolute residual above this bound on a separate stock calibration set after phase validation. Freeze the allowed residual as the interval bound plus that calibration excess. Investigate systematic stock residuals before freezing. Publish the bound and residual in box units for both engines. Report any excess as unresolved until localized. Do not fit an empirical offset to the candidate.
5. **Separate bookkeeping from dynamics.** For failed closure inspect offsets, output rounding, final-step phase, duplicated intervals, missed energy sums, kinetic history and continuation. For closed balances, compare the three I rates, ΔEtotal and residual side by side. Check separately for direct COM removal and constraint effects in the update trace. A positive pressure term can dominate one curve while thermostat terms explain the difference between curves.

If the energy series is valid but the integrals are missing, publish the total and conserved slopes with **component evidence missing**. Thermostat work per group and pressure work cannot be inferred uniquely from their sum or from the sparse volume and pressure series. A demonstrated error in the recorded conserved quantity invalidates the drift comparison.

## 3. Determine the mechanism

| Observation | Next comparison | Evidence needed to support the explanation |
|---|---|---|
| Dynamic and static stock give opposite signs | S versus L with verified outer-list match | Reproduce the difference across starts. Relate sign to measured group work, pair omissions by age, temperature, virial and pressure. Check whether fresh lists attenuate it. |
| Both stock policies show large positive pressure work | NPT20 versus NVT20 in F, plus τp 8 versus 16 ps in S and P4 | Work balance closes. Report the removed component and changes in the remaining terms. Inspect lateral and normal pressure work separately if direct event traces permit it. |
| P4 differs from S while L agrees with P4 | Same-state GPU versus stock lists, then independent CPU double | Identify the earliest changed pair, force, constraint impulse, virial or update. Agreement with L explains sensitivity but cannot replace S. |
| Large NVE slope persists at 20 fs | F at 10 and 5 fs over exactly the same time | Quantify drift plus residual RMS and peak-to-peak excursions. Repeat a short suspect state with stricter constraints and double precision if needed. Do not assume a fixed power law for secular drift. |
| Improper energies shift despite matching same-state forces | P1/P4/P8/P9 at fixed build and matched starts | Check tail geometry, fluidity, order and mixing. Compare list-age errors on relevant pairs. A difference in sampled conformations alone cannot localize a force bug. |
| A2 per-site drift falls | Whole-box, per-site, per-DOF and paired P4−S differences | Test for simple division by N. Check for persistent correlations of the copied halves and the effect of the x/y rotation. |
| Native agreement improves while both arms drift | Compare physical structure and work, retain absolute rates | Report relative engine agreement and residual numerical concerns separately. Both methods can share an error. |

F uses a different list and COM convention than core. If list age needs a direct causal test, repeat a small stock-only S/L/F sub-block with the **same COM treatment, sampling and parent**, varying only the list policy. Budget it as an amendment. For isolated energy, report the change over the retained window, the signed fitted slope and fluctuations about the fit. Compare equal elapsed windows and equal output cadence. An apparently flat slope with large oscillations still deserves examination.

## 4. Quantify membrane structure under periodic boundaries

Use full system trajectories, verified molecule maps and cell vectors at every frame. Make each molecule whole by following the topology. Align around the bilayer midplane using periodic z coordinates. Fix the normal to the original z axis after any proper rotation. Freeze all atom selections and weights on stock before unblinding.

| Quantity | Definition for the new study |
|---|---|
| Density and volume | `V = det H` in nm³, `ρ = 1.6605390666 × Σmᵢ / V` in kg/m³ for masses in Da. Compare to matching EDR frames. A combines water and lipid mass. |
| Hydrostatic and anisotropic pressure | `(Pxx + Pyy + Pzz)/3` and `Pzz − (Pxx + Pyy)/2`. Also retain Pxx−Pyy and the full tensor. Report any mechanical tension convention and units separately. |
| Projected area per lipid | `norm(a × b) / Nleaflet`. Verify symmetric leaflets first. Divide by 144 on A1 and 288 on an exact symmetric A2. Report the sample SD across frames per trajectory. For asymmetric production inputs define separate denominators in a preregistered amendment. |
| Thickness | One head marker per molecule, XCER COH, CHOL ROH and LGA COOH. Assign leaflets from the two periodic head layers using a stock-defined midplane. Track identities and flag crossings. Compute the separation of mean head heights across the lipid core after unwrapping. Report species-specific values too. |
| Tail order | For each adjacent tail bond use `(3 cos²θ − 1)/2` relative to z. Select XCER T1A→C4A and C1B→C6B and LGA C1A→C6A in verified bond order. Average bonds within chain, chains within molecule, then molecules equally within frame. Archive the expanded pair list. |
| Cholesterol | Track ROH→R5 tilt relative to the leaflet normal using the acute angle. Measure R6–R4–R3–C2 with minimum-image bonds and circular residual from −70°. Report the EDR improper mean per box, per CHOL, fraction beyond ±20°, and the full angle distribution. Verify the topology before attributing the entire energy term to CHOL. |
| Tile and local structure | Report cross-half correlations, species-resolved lateral contacts within 0.60 nm with 0.70 nm sensitivity, water penetration and leaflet counts. Compare density profiles and undulation modes only at wavelengths supported by the box. |

A2 admits new long wavelengths along its long axis, yet its short dimension remains that of A1. The x/y rotation checks implementation anisotropy. An independent near-square cell or a 2×2 series is required to argue convergence with lateral size. Production utility can be established on A2 without claiming that convergence.

## 5. Make the statistical decision

### Independent units

One complete parent yields one paired estimate for each comparison. A tile half, saved frame, block, lipid, GPU, rotation or resumed segment is never another independent parent. For D01–D03 show each point, mean and range. Mark them **screen**. Include the one-parent D01 result as a feasibility check only. Reserve C01–C06 for formal inference. If preparation shares one starting basin, state the sampling limitation alongside any local result.

For size s and start j compute `dₛⱼ = r(P4,s,j) − r(S,s,j)`. Also compute L−S and P4−L. For ratios use log ratios. Plot signed effects and their distance from zero. Define the size interaction `I = mean(d₂) − mean(d₁)` and the reduction in disagreement `G = |mean(d₁)| − |mean(d₂)|`. A positive G favors A2. Report individual levels because the sign of I alone cannot establish improvement. Also report the change in mean absolute paired disagreement to expose cancellation.

- When A1 and A2 share matched independent ancestors by design, use parent-level differences of differences. Otherwise use independent-size uncertainty, a Welch interval for I, and resample intact within-size pairs separately. A matching seed suffix is insufficient to pair sizes.
- Show 95% intervals for I and G. For G use 10,000 parent-level resamples with a recorded seed, preserving any genuine ancestry pairing. Treat absolute-value inference near zero and small-sample bootstrap bounds as exploratory. A stronger conservative check uses simultaneous 97.5% two-sided intervals for the two signed means. Claim a clear reduction only if the largest absolute A2 endpoint is below the smallest absolute value allowed by the A1 interval, counting zero when it spans zero.
- A2 passing its own primary test establishes a result for that input. It does not require A1 to fail. If comparisons lack matched chemistry or independence, report two per-system outcomes and withhold the size claim.

### Primary thresholds

Carry forward [`14](../GROMACS-validation.md) and [the locked constants](../../../analysis/thresholds.py). The bands below apply to **P4 versus S within each size**. The drift band is on the *difference in mean signed increment rates*. There is no universal acceptable absolute NPT drift implied by it.

| Primary endpoint | Effect | Open interval required |
|---|---|---|
| Total T, lipid T, water T | Difference for each | ±0.10 K |
| Density, volume, Lz | Ratio for each | 0.995–1.005 |
| Potential, kinetic, LJ-SR per bead | Difference for each | ±0.02 kJ mol⁻¹ bead⁻¹ |
| Hydrostatic and anisotropic pressure | Difference | ±2 and ±5 bar, respectively |
| Conserved increment rate | Difference | ±0.10 kJ mol⁻¹ bead⁻¹ ns⁻¹ |
| Area per lipid and its SD | Ratio | 0.99–1.01 and 0.85–1.15, respectively |
| Head separation and tail order | Difference | ±0.05 nm and ±0.02, respectively |
| Improper energy | Difference per box | ±1.0 kJ/mol on **both** sizes |

The unchanged whole-box improper tolerance is stricter per molecule on A2. Include a secondary per-CHOL comparison. A revised margin would require prospective justification and a separate study.

**Implementation warning.** [The existing selector](../../../analysis/thresholds.py) registers membrane-specific endpoints under `A`. Passing `A2` directly can silently omit them. In a versioned study adapter keep the true system ID, request the full `A` endpoint set, use measured leaflet counts and explicitly assert **17** membrane endpoints for each size with the exact keys and units. Test that an A2 fixture with twice the area and twice the lipids has unchanged APL, and that an omitted group, Lz or improper term prevents a pass. Write dedicated tests for PBC translations, rotations and the known half-box duplicate.

### Inference and disposition

1. On retained series estimate autocorrelation by the initial positive paired sums method. Require effective sample size ≥20 per primary trace, compare halves and total fitted shift to the practical margin, and inspect block SE as block size doubles. Use increments for drift, the underlying APL and its squared centered deviations for the SD. Express ratio trends on the appropriate relative scale. Document any unresolved plateau or slow mode. No retrospective window changes.
2. Use six complete paired parent effects for each endpoint. With five degrees of freedom calculate `mean(d) ± 2.01505 × SD(d)/√6`, the 90% paired t interval for two one-sided tests at 5%. Also show 95% intervals with multiplier 2.57058. Exponentiate log-ratio intervals. Report leave-one-parent-out sensitivity and a seed bootstrap. Inspect power before booking. At six pairs the 90% half-width is about 0.823 paired SD.
3. **Pass** requires all primary 90% intervals strictly inside the registered bands, complete numerical prerequisites, valid sampling and nondegenerate uncertainty. **Fail** for a hard defect or a qualifying interval wholly beyond a bound. **Inconclusive** for boundary overlap, insufficient pairs, nonstationarity, poor effective sample size, missing required data or unexplained degeneracy. Report each component. A missing mechanism trace prevents causal attribution even when the measured comparison is valid.
4. Follow [the paired scorer](../../../analysis/score_g4.py) for individual tests. Use the intersection across endpoints for a system claim, and across both sizes for a two-size transfer claim. Apply Holm correction when making selected individual claims from a family. A diagnostic contrast cannot rescue an unsuccessful primary comparison. Do not transfer the A drift band to NVE water.

## 6. Deliver the evidence

| Output | Minimum contents |
|---|---|
| `runs.csv` | Matrix ID, actual attempt, ancestry, system, step/time origin, hash references, binary, GPU/task layout, seeds, radii, list/prune cadence, dt, coupling, billed time, status and exclusion reason |
| `energy.csv` | Run, step, time, phase, counts, U, K, Etotal, C, lipid/water T, P tensor, density, box and raw units |
| `work.csv` | Run, time bounds, matched phase, each signed accumulator delta, ΔEtotal, ΔC, residual, allowed error, source and alignment status |
| `slopes.csv` | Run, term, ensemble, window, N, Ndf, signed increment and OLS rates in all units, residual RMS, endpoint excursion and retained count |
| `structure.csv` | Per-frame box, leaflets, APL, thickness, order, tilt, improper tail population and tile diagnostics |
| `comparisons.csv` | System, contrast, estimator, endpoint, number and identity of parents, effect, 90% and 95% limits, margin, ESS, stationarity, verdict and reason |
| `size-effects.csv` | Per-size rates, signed paired errors, I, G, intervals, dependence model, area and composition checks |
| `evidence/` | Manifests, environment, raw digests, short numerical traces, effective MDP, log excerpts, analysis commit, plotting command, data dictionary and licensing notes |

### Publication plates

1. **A1 and A2 in context.** Use actual full periodic cells, a matched camera angle, the same nm scale and a common scale bar. Outline all 12 edges, keep solvent visible and retain both leaflets. Add a top view to show the lateral tile. Use the [existing system palette](../SYSTEMS.md). Label source time, dimensions, sites and independent parent. An unavailable production frame gets an explicit pending label. No fabricated doubling and no molecular closeups as the main image.
2. **Where the drift goes.** Use matched facets for A1 and A2. Plot signed conserved and total energy separately. Show a diverging bar chart of ΔEtotal, lipid work, water work, pressure work and closure residual with a dot for ΔC. Keep S, L and P4 in a consistent order. Use whole-box and per-site panels with common scales within each unit.
3. **Does scaling help?** Show raw parent dots and paired effects on zero-centered axes. Mark the drift equivalence band only on the P4−S panel. Display G and its interval, diluted-denominator reference and rotation results. Show a compact forest plot for every physical endpoint with actual units and bounds.
4. **Mechanism tests.** Plot aged-list misses, temperature partition and pressure versus list age. Use separate rows for pressure coupling, pruning and fixed-volume branches. For NVE show all dt traces, signed slope, detrended RMS and the box/COM checks.
5. **Water comparison.** Follow [the dedicated water plate](WATER.md#figure-5-companion). Keep the source legend, stock results and unsupported native status distinguishable.

Use accessible colors plus line styles, direct labels and a visible zero. Supply SVG/PDF, 2× PNGs for GitHub, figure data and accessible captions. State ensemble, time window, independent n, error definition, units and dispatch status in every caption. Check both mobile and desktop layouts. An empty cell must distinguish pending, unsupported, invalid and inconclusive.
