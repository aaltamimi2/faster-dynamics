[Faster Dynamics](README.md) / Design specification

# Redesign the Faster Dynamics landing page

**Published layout.** The [root README](../../README.md) and [validation copy](README.md) share one six-figure narrative. The root also carries the technical index. This revision adds paired stock throughput, the micelle tests and a step-by-step engine guide. Retain the original article order and keep the timing cohorts and scientific verdicts distinct when adding new evidence.

## Editorial brief

Write for a molecular simulation researcher who understands GROMACS but has never seen the project. Within the first screen a reader should recognize the method, see the actual periodic systems and understand why a fast trajectory can still fail a scientific comparison. A developer should be able to trace each design claim to code. A reviewer should be able to reach the numeric source of any plotted value in two links.

Use the pacing of the [NVIDIA cuPotential technical article](https://developer.nvidia.com/blog/accelerate-molecular-dynamics-simulations-with-accurate-flexible-primitives-using-nvidia-cupotential/). Introduce the problem, show how the computation changes, quantify performance, examine numerical behavior and offer a reproducible next step. Use the repository’s own language, color system, images and data. The distinguishing story here is the connection between computer time and physical reliability in coarse-grained simulations.

### Decisions that replace the current structure

| Current obstacle | Published-page treatment |
|---|---|
| Release updates precede the explanation and accumulate over time. | Keep the opening about the scientific problem. Put the version history in [the audit](AUDIT.md#changes-since-the-original-plan). Add a single evidence date. |
| A graphic, the table below it and the newest headline use different controls. | Show one population per panel. Print the build, reference, hardware, estimator and scientific status alongside every ratio. |
| A, B, C and P numbers assume inside knowledge. | Lead with “skin lipid bilayer,” “neutral surfactant” and “ionic surfactant.” Introduce P as the number of steps between pruning events. |
| Aggregate close-ups can give the impression of a single isolated particle. | Open with the full periodic boxes, including solvent and counterions. Keep molecular detail in a collapsed subsection of the systems guide. |
| Energy checks and speed are far apart. | Pair a timing result and its failed comparison in the same paragraph. A reader who stops at the first graph must see that limitation. |
| Setup steps mix old and experimental binaries. | Start with the CPU analysis. Put build instructions behind version-specific links. Keep the restart warning above any run command. |

## Page architecture and figure placement

| Position | Reader question | Content and implementation | Exit link |
|---|---|---|---|
| Opening, about 100 words | What does this accelerate? | Single-GPU Martini 3, three historical comparisons, then a provisional pass and the failed checks. No unqualified speedup badge. | [Historical comparison](AUDIT.md#historical-comparisons-with-stock) |
| Figure 1 | What actually ran? | [Three full cells](figures/systems.png), [portrait](figures/systems-narrow.png). Include water, ions, box lengths, time and counts. | [System atlas](SYSTEMS.md) |
| Figure 2 | Why did it help? | [Device work](figures/engine.png), [portrait](figures/engine-narrow.png). Follow with the three-row bottleneck table and the failed shortcut experiment. | [Engine guide](ENGINE.md) |
| Figure 3 | What does unmodified GROMACS deliver? | [Stock and patch](figures/paired.png), [portrait](figures/paired-narrow.png). Pair rates on a common zero baseline. Separate repeated trials from full-process 1 µs observations. Keep the [four-host survey](AUDIT.md#single-gpu-throughput) independent. | [Matched data](data/paired-timing.csv) |
| Stress paragraph | Can it finish a long run? | 20 systems, four prior failures, capacity change and residual risk. Use the [sorted plot](figures/screen.png) and its [phone layout](figures/screen-narrow.png) in the audit. | [Stress audit](AUDIT.md#twenty-surfactant-systems) |
| Figure 4 | What is drifting? | [Raw EDR traces](figures/drift.png), [portrait](figures/drift-narrow.png). Show conserved and total energy separately, full windows and signed slopes. | [Drift and density](DRIFT.md) |
| Figure 5 | Does the speed survive a controlled comparison? | [Bilayer comparison](figures/controls.png), [portrait](figures/controls-narrow.png). Three pairs and the one shared diagnostic. Name both failed endpoints. | [Per-pair results](DRIFT.md#the-64-ns-bilayer-comparison) |
| Figure 6 | What does a passing comparison mean? | [Micelles](figures/micelles.png), [portrait](figures/micelles-narrow.png). Show the signed difference, original tolerance and status for each estimator. Retain the negative control result. | [Micelle criteria](DRIFT.md#micelle-comparisons) |
| Close | How can I verify or extend it? | Three links for eligibility, CPU reproduction and the evidence review. Put cautions above execution guidance. | [Reproduction](REPRODUCE.md) |

### Secondary documents

- **Engine guide.** Lead with the [neutral](figures/stepcost.png) and [charged](figures/charged.png) profiles. Separate CPU clocks from kernel sums and elapsed times. Use [geometry and replay](figures/layout.png) and [sparse Ewald](figures/sparse.png) as explanatory drawings. Retain the neutral and charged branches as separate narratives. Give each optimization a bottleneck, a mechanism, a measured example and a failure mode. Keep patch links and source identifiers close to the relevant paragraph. Preserve the negative ablation result.
- **System atlas.** Keep a composition table and three full-time views per system. Include the starting fixtures in a separate section. New systems need an ID, exact bead count, topology, ensemble, solver, run identifier, actual frame time, source coordinate file, visible selection and camera record.
- **Energy guide.** Preserve the distinction between full-run fit, interval increments, reference differences and the absolute two-endpoint stress check. Keep density and pressure means with sampling details. Do not turn a synthetic fixture into a claim about a full micelle.
- **Audit and reproduction.** Retain every failed or excluded comparison. Distinguish direct recalculation from an archived summary, a commit statement and an unexecuted plan. Link the raw data or the strongest public record available. Keep private identifiers out of all examples.

## Visual specifications

### Molecular imagery

1. Use actual coordinates. Each lead panel contains one full unit cell. Draw edges at the measured box lengths, using solid near edges and dashed hidden edges. Include every molecule and ion. Render every water position as a faint blue contribution. Never place molecular art over a fictitious cube.
2. Use orthographic projection, a consistent upper-left light direction and white cell interiors. The surrounding canvas follows the export mode. Make the bilayer normal visible. Use modest oblique views for the cubic cells. Apply one documented periodic translation to the whole cell if a boundary obscures an aggregate. Never translate aggregates independently in an overview.
3. Print dimensions and time directly with each image. A panel can fill the available space if its physical scale is explicit. Keep scale and box length separate from display radius. Displayed sphere size has no force-field interpretation.
4. For time series, choose first, midpoint and last saved frames before inspecting them. Hold the fractional origin and camera fixed in each row. If solvent is hidden, say so above the panel. Do not infer aggregate fusion from projection overlap. Include a source link and explain how a selection was made.
5. A detailed molecular image is supplementary. If shown, print the subset size, frame time and scale bar. Share the precise index list and periodic contact definition. Use the full cell when introducing each newly benchmarked system.

### Page and chart styling

| Element | Specification |
|---|---|
| GitHub surface | One H1, descriptive H2s, short paragraphs and plain Markdown navigation. Keep diagrams as repository assets. Avoid external scripts, embedded dashboards and remote image dependencies. |
| Responsive behavior | Use `<picture>` with a narrow source through 660 px. Each desktop fallback has useful alt text. The phone version stacks the three boxes and retains numerical labels. Ensure the page remains understandable when pictures are disabled. |
| Typography | Inherit GitHub’s text. The figure renderer uses Liberation Sans with Arial and sans-serif fallbacks. Only lowercase panel letters are bold (21 px). Set claim headings at 19 px, prominent labels at 17 px and supporting text at 16, 15 or 14 px. Keep titles and units outside the plot region. |
| Palette | Use the 19 solid colors below. Terracotta emphasizes a result. Slate distinguishes stock or total energy. Ochre marks the shared diagnostic. Match molecular colors to the [local key](SYSTEMS.md). |
| Exact values | Show sensible precision in running text, fuller precision in CSV. Report ns/day or µs/day consistently within each comparison. Label elapsed, host and GPU µs/step separately. Use µs without “per day” for simulated duration. |
| Benchmark plots | Throughput bars begin at zero on one common scale. Plot missing cells as labeled absences. Use points and ranges for repeated trials. Show each system where the mean might conceal a failure. Never use a cropped bar axis for a small performance change. |
| Energy plots | Keep signed values and time units visible. Use one trace per named run and no interpolation between systems. If scales differ, label the difference and provide a table with absolute values. Keep physical energy separate from board electricity. |
| Captions | State the observation first. Identify the patch, system, device, sample size, unit and consequential caveat. End with the supporting record or calculation. |
| Access | Identify categories with words and mark shapes. Use a check or cross beside test outcomes. Include meaningful alt text. Keep an opaque canvas in either mode, and review the rendered page at 390, 660, 768 and 1,200 px in color and grayscale. |

#### Editorial and print exports

All 15 figures use an 800-unit desktop artboard and a separately composed 360-unit phone artboard. The breakpoint is inclusive at 660 px. The [shared renderer](tools/editorial.py) defaults to editorial paper. Use `--mode print` for a pure white canvas with the same marks, typography and scales.

| Role | Solid colors |
|---|---|
| White, paper and neutral surface | `#FFFFFF` · `#FAF9F5` · `#F0EEE6` |
| Stone, rules and neutral tones | `#DEDCD1` · `#D1CFC5` · `#B0AEA5` · `#87867F` |
| Supporting text, outlines and main text | `#5E5D59` · `#4D4C48` · `#1F1E1D` |
| Terracotta, peach and rust | `#E08057` · `#FADFCE` · `#7B3C20` |
| Slate, mist and navy | `#557795` · `#CBD9E5` · `#37556E` |
| Gold, straw and sage | `#F0D174` · `#F8F0C9` · `#D5E3C2` |

Draw outlines with a 1 px charcoal stroke. Use 0.75 px for supporting rules and 1.5 px for emphasized lines. Dashes are 4 px on, 3 px off. All fills are solid. Avoid gradients, shadows, blur and transparency. Flat bead tones encode orientation under fixed lighting. Antialiasing blends pixels at mark boundaries.

[Rebuild the images and optional SVG and PDF masters](REPRODUCE.md#generate-the-tables-and-figures). The molecular masters embed CPU projections of the deposited coordinates. Curves, bars and schematic symbols remain vector marks.

## Table contracts

These are display requirements for the documentation. Preserve the underlying versioned analysis and release formats.

| Table | One row represents | Required fields |
|---|---|---|
| System | One specific input | Name, versioned topology, sites, species, charge count, water, box, timestep, coupling, solver, active time, trajectory selection and provenance. |
| Patched performance | Host × system × build × settings | Observed GPU model and count, P interval, TPR hash, valid count, measured steps and time, median and range, process metric, reported energy, memory and exclusions. |
| Matched performance | One locked pair group | All of the above for both arms, stock version, actual GPU assignments, fastest valid stock, maximal offload stock, paired statistic and uncertainty, science status and links to individual attempts. |
| Physics | One observable per system and comparison | Units, window, estimator, replicate count, reference, candidate, signed difference, interval, prespecified margin, worst replicate, effective samples, decision and failure reason. |
| Reliability | One attempted run or restart | Build, input digest, seed, event, first failing step, list age, telemetry, checkpoint boundary, diagnostic result and recovery attempt. Keep the original entry. |
| Scaling | Size × GPU count × concurrency mode | Wall time, per-trajectory latency, aggregate completed work, efficiency, energy and memory. Separate a single distributed trajectory from independent replicas. |
| External reference | One published observation | Exact source, original figure, workload identity, system size, solver, device, reference denominator, units, uncertainty and extraction method. |

## What to do when the stock plan arrives

This design places no new GPU orders. Let the forthcoming plan set the affordable run count, pairing and scope. The following rules describe how to display its results.

1. Identify the latest stable unmodified GROMACS at the campaign freeze. Record the literal version, precision, CUDA stack, compiler, execution path and achieved offload. The old plan specified 2026.4. A patch’s parent revision supplies a diagnostic comparison only.
2. Preserve **S**, the fastest valid built-in GPU configuration for the workload, and **Smax**, the most complete supported GPU offload. Show both when they differ. A requested GPU flag is insufficient proof of placement. A CPU operation forced by the topology is part of the measured baseline.
3. Add a speedup row only for a matched device, input, timestep, physical settings, output cadence, measured work and approved pairing design. An old trial on another rental cannot be turned into an interleaved pair by sharing a GPU name. If the revised design permits independent groups, label and analyze them separately.
4. Use the estimator and interval from the adopted protocol. The original six-block design used the geometric mean of paired ratios with a 95% interval. The historical three-pair slim test used a median. Print the actual estimator in the caption. Do not pool the two designs.
5. Keep performance and science separate. An excluded timing stays excluded. With missing controls retain the absolute rate. With signal but inadequate equivalence evidence use “inconclusive” or “screen.” A timing result beside a failed scientific check must stay explicitly qualified.
6. Replace the waiting paragraph with one sentence giving the system, actual GPU, ratio, interval and scientific verdict. If the result is slower or the interval includes one, publish it. Add one paired figure below the absolute-rate panel and keep the earlier evidence available.

## How to use the NVIDIA layout honestly

The [original companion](NVIDIA-figure-companion.pdf) and [figure kit](figure-kit.zip) give the earlier figure-by-figure plan. Keep NVIDIA’s reported data as cited context. Do not run NVIDIA, OpenMM or Anton experiments to populate this page.

| NVIDIA figure | Comparable presentation here | Condition for adding a Faster Dynamics observation |
|---|---|---|
| 1 · Library integration | Original host/GPU diagram with a clear native path | Show the components the patch actually calls. Never suggest cuPotential is linked. |
| 2 · Application speedups | Match workload order and visual grouping in adjacent panels. Label each denominator in its panel. | NVIDIA measured relative to OpenMM. Our paired ratios use stock GROMACS. Mixing both on one common-denominator axis would misrepresent them. The four-host data currently support absolute rates only. |
| 3 · Electrostatic convergence | Error versus resolution at fixed input and precision | Require common force and energy definitions and a converged reference. Direct reciprocal-vector count is a different axis from PME grid size. |
| 4 · Dispersion convergence | Separate the dispersion method and reference | The cutoff LJ path cannot supply a mesh-dispersion convergence curve. Leave it absent. |
| 5 · Water drift | Use a separate panel with the published normalization and elapsed-time definition only for matched water | NVIDIA used 10,000 rigid waters, 2 fs, 300 K, a 20 ps origin and 60,000 degrees of freedom over 10 ns. Our NPT Martini trajectories are shown on their own per-bead basis. |

Anton machine-day figures likewise require separate source labels and device counts. A similarly sized system is insufficient for a matched comparison. Use only traceable published points, indicate any digitization uncertainty, and preserve the original articles’ attribution.

## Review checklist for future revisions

- [ ] Copy the validation page’s prose and figure markup into the root README. Rewrite `figures/`, `data/` and local companion links with the `docs/validation/` prefix. Strip the leading `../../` from repository-root links. Remove the staging note and the link to this specification from the root.
- [ ] Preserve the existing build guides, archived RF and C03 reports, warnings and receipt commands via a short technical index. Move dated history to the audit. Keep old assets until downstream links have been checked.
- [ ] Recheck the current main branch, actual GPU identity, C filenames, sample hashes, density units, drift windows and failed tests. Record the exact evidence revision and current comparator availability.
- [ ] Rebuild from [the analysis instructions](REPRODUCE.md). Match all displayed values to data files. Check narrow and wide images, live links, gray-scale readability, no clipping, copy/paste of commands and a clean CPU-only readback.
- [ ] Read only the lead and captions. A reviewer must be able to identify what the patch changes, why the two neutral systems behave differently, which drift numbers are absolute, which test failed, and which comparison is still missing.
- [ ] Keep the validation copy aligned with the root through the final caution. Check the technical index separately.

[Open the validation README](README.md) · [Audit](AUDIT.md) · [Original benchmark plan](GROMACS-validation.md)
