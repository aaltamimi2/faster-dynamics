[Faster Dynamics](../README.md) / Experimental protocol

# Energy drift in a skin lipid bilayer

**Proposed addendum · 19 December 2026 · No MD runs commissioned.** The immediate question is whether the GPU engine reproduces the observables of the production **2×1 membrane**. The companion question is why the smaller membrane shows large, opposite signed drifts under two stock neighbor-list policies.

[Production input request](A2-HANDOFF.md) · [Run design](PROTOCOL.md) · [Analysis and figures](ANALYSIS.md) · [Water and native support](WATER.md) · [Planning matrix](matrix.csv)

## What we know before running anything

The [public A trajectory](../DRIFT.md) is a 5,259-site Martini 3 bilayer. Its 100 ns fitted NPT conserved-energy slope is **+1.187500 kJ mol⁻¹ bead⁻¹ ns⁻¹**. Its ordinary total-energy slope is +0.000837 in the same units. Both values describe one V71.3 P4 trajectory. NPT includes energy exchange with the pressure and temperature controls.

The strongest clue comes from a **different** [50 ns checkpoint study](../../../notes/neon_a_improper_audit_20261217.md). For the same 1×1 system, the archived means give the following contributions in kJ/mol per box over 50 ns.

| Historical arm | Lipid thermostat | Water thermostat | Barostat | Conserved change |
|---|---:|---:|---:|---:|
| Stock, single outer list | +95,441 | −84,000 | +297,245 | +308,940 |
| V70 P4 | +76,523 | −63,940 | +297,691 | +310,300 |
| Stock, tuned dynamic list | −177,462 | −523,338 | +296,479 | −403,967 |

The difference between the last column and the three work contributions includes the change in total energy and rounding. The barostat term accounts for about 96% of the positive change in the first two rows. The large sign reversal tracks the sum of the thermostat terms. This decomposition locates the signal. It cannot identify the underlying error by itself.

**Why study the larger box?** Doubling the number of sites while holding whole-box drift fixed would halve the reported per-bead value. A 2×1 tile also changes aspect ratio, accessible membrane modes and the spectrum of pressure fluctuations. Better agreement needs a *within-size* comparison against stock plus physical observables. The larger system has immediate practical value even if its normalized drift is unchanged.

## Decisions this study should support

| Question | Decisive comparison | Evidence that would change the conclusion |
|---|---|---|
| Can we use the native engine for the production system? | Verified 2×1 production input, V71.3 P4 versus tuned stock on paired starts | Hard numerical checks, restart integrity and the prespecified equivalence intervals all pass on 2×1. |
| Is the high drift mainly pressure work? | Checkpoint work by component, 1×1 and 2×1, then a fixed-list stock NPT/NVT contrast | Removing pressure coupling changes the trend and the measured pressure-work term accounts for the difference within uncertainty. |
| Is a stock list policy driving the sign reversal? | Dynamic versus static stock on identical states and hardware, with matched outer radius | Thermostat work, temperature or pressure diverge by list age. A stringent fresh-list reference helps locate the discrepancy. |
| Is pruning changing membrane order? | P1, P4, P8 and P9 **within V71.3** | Systematic changes in order, improper-energy tails or force errors with refresh policy. |
| Is the integrator losing energy in isolation? | Matched NVE branches at 5, 10 and 20 fs | The stock series establishes timestep sensitivity. Native attribution awaits an eligible fixed-volume implementation. |
| Can we compare to NVIDIA’s water plot? | Stock-only rigid water now, matched native rigid water after capability tests | A Martini water box cannot provide a point on the 10,000-molecule all-atom plot. |

## What is supported at this revision

| Experiment | Unmodified GROMACS | Faster Dynamics |
|---|---|---|
| A1, 1×1 NPT, 20 fs | Supported if original inputs are available | V71.3 P4 has public evidence. P1, P8 and P9 require individual dispatch checks. |
| A2, production 2×1 NPT, 20 fs | Awaiting actual files | V71.3 P4 is the candidate. Check the exact input and specialization before running. |
| A2 with V72D-slim `tri-early` | Separate stock control | Exact tile exceeds the optimized path’s 8,192-site limit. Exclude from timings. |
| Bilayer NVT or NVE, including 5 and 10 fs | Stock diagnostic | Current native builds enforce a 20 fs NPT schedule. |
| W32768, 32,768 Martini water beads | Supported | Neutral P10 NPT control after checks. |
| WAT, 10,000 rigid three-site waters | Stock density and isolated drift control | Unsupported. Requires rigid-water constraints, dense electrostatics and a different integration schedule. |

The [engine audit](../ENGINE.md) and [implementation requirements](WATER.md#native-development-requirements) explain these boundaries. A patched executable can still run the standard GROMACS loop. An unverified fallback never counts as native evidence.

## Cost-controlled order of operations

The matrix is a menu of separable experiments. Every row is `HOLD` or `UNSUPPORTED`. The pending stock-budget plan determines which supported blocks get a reservation. No GPU is needed to inspect the intake package, regenerate this matrix or test its arithmetic.

1. **Available offline.** Recover older checkpoint components, missing benchmark starts and the actual 2×1 input. Confirm the controls, choose the version, run the box checker and freeze metadata. Do this before renting hardware.
2. **First reservation.** Use one familiar Ada GPU, preferably a single RTX 4090 or the same 4080 SUPER class used in the earlier experiment. Keep host and GPU fixed within a block. Start with D01 on each available size. From one 20 ns preparation per size, run three 2 ns smoke legs, then three 20 ns diagnostic legs per size. This is **172 ns across both sizes** including preparation. Check signs, component accounting and numerical integrity before expanding. It is one paired start per size.
3. **Minimum meaningful screen.** Complete D02 and D03 only for the same locked arms. Across both sizes, `prep-screen + smoke + core` totals **30 legs and 492 ns** including the first reservation. If the production input is delayed, finish A1 separately and reserve the A2 decision. A1 alone requires 15 legs and 246 ns.
4. **Follow the evidence.** A sign reversal prioritizes `isolate` and pressure-work accounting. An order shift prioritizes `stride`. A 2×1 directional anomaly prioritizes `rotate`. An independent water-method check uses `tip3p`. The faster slim build has its own `slim` diagnostic on A1.
5. **Separate scientific confirmation.** C01–C06 are reserved for the prespecified P4 comparison. If cost limits confirmation to one system, prioritize A2 and narrow the claim to that system. A 2×1-only confirmation is 1,920 ns including the listed preparations. No formal comparison is promised before those runs exist.

### Exact planning totals

| Module | Scope | Legs | Simulated ns | Use |
|---|---|---:|---:|---|
| `prep-screen` | 2 sizes × 3 starts | 6 | 120 | Matched preparation after a verified equilibrated source |
| `smoke` | D01 × 2 sizes × S/L/P4 | 6 | 12 | Verify dispatch and files |
| `core` | D01–D03 × 2 sizes × S/L/P4 | 18 | 360 | Main work and list screen |
| `stride` | Same starts × P1/P8/P9 | 18 | 360 | Reuse P4 from core |
| `slim` | A1 only, D01–D03, V72D-slim P9 | 3 | 60 | Match V71.3 P9 separately |
| `isolate` | Stock, 2 sizes × 3 starts × 5 branches | 30 | 150 | NPT20, NVT20 and NVE20/10/5 |
| `pressure` | τp = 16 ps, S and P4 | 12 | 240 | Compare with core τp = 8 ps |
| `rotate` | A2 rotated into 1×2, S/L/P4 | 9 | 180 | Directional diagnostic |
| `cgwater` | W32768, S/L/P10 | 9 | 180 | Native NPT water control |
| `tip3p` | 3 builds × heat, NPT, NVE2, NVE1 | 12 | 48.6 | Independent stock water experiment |
| `prep-confirm` | 2 sizes × 6 new starts | 12 | 240 | Reserved preparation |
| `confirm` | 2 sizes × 6 new starts × S/L/P4 | 36 | 3,600 | Independent confirmatory comparisons |
| `future` | Native counterparts to `isolate` | 30 | 150 | Blocked until fixed-volume and variable-step support is verified |

These totals count the named legs only. The short force, list, eligibility, tuning and restart checks, any additional equilibration, W32768 preparation, water minimization, data transfer, timing campaign and optional investigations need their own allowance. The 171 held rows span distinct studies. Buying the entire matrix by default would defeat the staged design.

### Estimate before booking

Use measured process rates for the exact GPU, box, method and output schedule. At a historical stock rate of 14,700 ns/day a single 20 ns A1 leg would take about 118 seconds of simulation. That figure cannot price A2, every-step list rebuilding or rigid water. The [planner](plan.py) prices only selected rows from supplied measurements.

~~~bash
v=docs/validation/drift-study
python3 -B "$v/plan.py"
python3 -B "$v/plan.py" --modules prep-screen smoke core --rate-template /tmp/drift-rates.csv
~~~

For the first two-size pilot, add `--start D01` to both the template and pricing commands. Add `--system A1` for the smaller box alone. These switches select individual rows, so include required preparation modules explicitly.

Fill one private CSV row per `cost_key` with `ns_day`, extra per-leg seconds outside the measured rate and the **whole-node** hourly rate. Use separate quotes per configuration when devices differ. Add an explicit dollar allowance for all work outside the rows. Keep any cost CSV private. For example, after setting `EXTRA_USD` from the approved estimate, calculate the projected total with a 25% reserve.

~~~bash
python3 -B "$v/plan.py" --modules prep-screen smoke core \
  --rates /tmp/drift-rates.csv --extra-usd "$EXTRA_USD" --reserve 0.25
~~~

Projected node-hours per leg equal `24 × simulated_ns / ns_day + extra_s / 3600`. Reprice with slower observed rates after the first short block. Omit optional blocks before dropping a comparator or cutting the registered window. Preserve a partially observed block as incomplete.

## Using the files

- [Production handoff](A2-HANDOFF.md) gives the requested files, identity checks, copy detection and how to handle a real production input that differs from the original.
- [Run protocol](PROTOCOL.md) specifies controls, schedules, branch preparation, numerical gates and failure handling.
- [Analysis](ANALYSIS.md) defines signed work, size effects, uncertainty, decision rules and figure layouts.
- [Water and engine development](WATER.md) explains the current stock-only comparison and the exact evidence needed before a native curve can be added.
- [Matrix](matrix.csv) contains one prospective row per leg. [Generator](plan.py) verifies counts, seeds, durations and allowed arms. [Box checker](check_box.py) reads a local GRO without changing it. [Offline tests](test_study.py) exercise these tools.

Run the offline tests with Python, NumPy and SciPy from the repository root.

~~~bash
python3 -B -m unittest discover -s docs/validation/drift-study -p 'test_study.py' -v
~~~

This addendum is separate from the [frozen 510-unit plan](../benchmark-matrix.json), [release ledger](../../../release/ledger.csv) and [historical decision thresholds](../../../analysis/thresholds.py). Store new work in a separate study directory. Never rewrite a prior verdict to incorporate a new control.

**Evidence base.** Repository [bc0375b](https://github.com/aaltamimi2/faster-dynamics/commit/bc0375bbc017d1da715b6dce4caf418c2f4ae387), GROMACS [stable downloads](https://manual.gromacs.org/current/download.html), [simulation algorithms](https://manual.gromacs.org/2026.4/reference-manual/algorithms/molecular-dynamics.html), [GPU performance guidance](https://manual.gromacs.org/2026.4/user-guide/mdrun-performance.html) and [NVIDIA’s original cuPotential article](https://developer.nvidia.com/blog/accelerate-molecular-dynamics-simulations-with-accurate-flexible-primitives-using-nvidia-cupotential/).
