# Faster Dynamics · Public release design, second review

[Current evidence · 95a7755](https://github.com/aaltamimi2/faster-dynamics/commit/95a7755d571c1d9b3cf5ad76b61c76e55db80027) · [Pages reviewed · fdb140d](https://github.com/aaltamimi2/faster-dynamics/commit/fdb140dd870a2729b039cdcf3420989dfb8b569c) · [First brief](PUBLIC-RELEASE-STYLE.md) · 19 December 2026

**Lead with the new 2×2 bilayers. Keep the full periodic boxes and identify them as earlier examples.** The reviewed update adds the [SC13 patch](../../patches/gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch) and [VAL-S6 results](../../results/public_val_s6_20261219/README.md). The [front page](../../README.md) introduces V71.4. The benchmark page and audit still describe 2×2 as a future target.

I recommend **V71.4-SC13** as the one experimental build to present. The timing survey, surfactant pilot and earlier failures retain their original build names.

## Release priorities

| Reader’s question | Design decision |
|---|---|
| What can I run? | Show one current patch after the [input limits](ENGINE.md#which-build-applies). Keep older patch downloads with the history. |
| Did the larger membrane pass? | Show the two full-window drift comparisons first. Put the selected-window result directly underneath with its denominator. Keep pending structural checks visible. |
| How fast is it? | Separate the new descriptive rates from the [earlier chart](README.md). Give absolute throughput a prominent link. The current “Exact rates” file covers eight of 14 plotted results. |
| Where do I start? | Fill the empty About panel. Share [GitHub’s README shortcut](https://github.com/aaltamimi2/faster-dynamics/tree/main#readme-ov-file). Put guide navigation before tall figures. |

**Implementation scope.** Change presentation in the two READMEs and six guides only. Preserve artwork, code, results, manifests and the original study plans. About and sharing are owner suggestions.

## Three previews

The examples reuse existing illustrations. Links point to the current files. The third preview supplies the new opening for Energy drift. Promote each page title to H1 when transferring the copy.

<details>
<summary>Front page · One experimental patch</summary>

---

## Faster Dynamics for GROMACS

V71.4-SC13 keeps neighbor searches, forces and integration on one NVIDIA GPU for selected neutral Martini 3 systems. Both 2×2 bilayers reached 1 µs.

[Benchmarks](README.md) · [How it works](ENGINE.md) · [Supported inputs](ENGINE.md#which-build-applies)

**Experimental.** Use a fresh working directory. General production use remains unverified.

<picture>
  <source media="(max-width: 660px)" srcset="figures/systems-narrow.png">
  <img src="figures/systems.png" alt="Three earlier periodic cells, each scaled separately. The original 5,259-bead bilayer and 67,566-bead neutral micelles are shown at 100 ns. The separate 90,483-bead ionic system is shown at 20 ns.">
</picture>

[Earlier trajectories](SYSTEMS.md#what-changes-over-a-trajectory) · The bilayer shown here is the original 1×1 cell. A separate solver ran the ionic micelles.

### What the tests show

In the [2×2 study](../../results/public_val_s6_20261219/README.md), mean area per lipid differed by at most 0.020% from stock GROMACS 2025.4. For the surfactant bilayer, the drift difference depended on the analysis method and reference intervals. Structural checks remain open.

An earlier build failed both 1 µs tests of the smaller bilayer. Neutral micelles passed provisionally. The charged solver failed synthetic drift and restart tests.

[Surfactant pilot](SOLUBILIZATION.md) · [Reproduce the figures](REPRODUCE.md)

---

</details>

<details>
<summary>Benchmarks · Separate the two generations</summary>

---

[Faster Dynamics](../../README.md) / Benchmarks

## Single-GPU benchmarks

On an RTX 4090, [2×2 bilayer tests](../../results/public_val_s6_20261219/legs_all_55.tsv) recorded 51.2–52.5 µs/day with V71.4-SC13 P4 and 11.8–12.0 with GROMACS 2026.4. These descriptive ranges come from 20 ns patch runs and 5 ns stock runs.

### Earlier comparisons against stock

V71.3 ran 8.2–11.4× as fast as tuned GROMACS 2026.4 across eight complete same-board comparisons on the RTX 4090 and 5090. These tests measured **throughput only**.

[Stock and patch in µs/day](AUDIT.md#single-gpu-throughput) · [Paired estimates](AUDIT.md#same-board-and-input)

<picture>
  <source media="(max-width: 660px)" srcset="figures/paired-narrow.png">
  <img src="figures/paired.png" alt="Eight complete V71.3 comparisons span 8.2 to 11.4 times stock throughput. The RTX 4090 branched result has five pairs. Mixture pilots used shorter controls. At one microsecond both bilayer settings failed and neutral micelles passed provisionally.">
</picture>

Dots show geometric mean speedups with 95% confidence intervals. Each uses six pairs except the provisional RTX 4090 branched result with five. Squares show single runs. Both [mixture pilots](SOLUBILIZATION.md#timing-and-retries) used shorter stock controls that did not stabilize. DTAB / SDS compared C04-C sparse Ewald with tuned PME. C04-D failed synthetic drift and restart checks.

### Checks at 1 µs

[Both original bilayer settings](DRIFT.md#the-1-µs-bilayer-comparison) failed against a shared tuned control. [Neutral micelles](DRIFT.md#neutral-micelles) passed 15 required checks provisionally. Six more were inconclusive. Each system had one start. P counts steps between inner-list refreshes.

[Earlier 1 µs rates](AUDIT.md#long-run-throughput) · [Charged solver limits](AUDIT.md#charged-systems-and-exploratory-mixtures)

---

</details>

<details>
<summary>Energy drift · The 2×2 bilayers</summary>

---

[Faster Dynamics](../../README.md) / [Benchmarks](README.md) / Energy drift

## How much energy drift is in the deposited runs?

Each larger bilayer ran for 1 µs with V71.4-SC13. Area per lipid differed from stock by +0.002% for Water_v4 and +0.020% for SURF1319. For SURF1319, the full-window drift slopes have opposite signs.

### 2×2 bilayers

The table gives fitted slopes of the conserved quantity in kJ mol⁻¹ bead⁻¹ ns⁻¹. The [full comparison](../../results/public_val_s6_20261219/m1r_vs_ref.tsv) uses 2–1,000 ns on a 1 ns grid. Δ is patch minus stock, calculated before rounding.

| Bilayer | Stock 2025.4 | SC13 | Δ |
|---|---:|---:|---:|
| Water_v4 | +0.5988 | +0.6224 | +0.0236 |
| SURF1319 | −0.4446 | +0.5206 | +0.9653 |

**Why does the study also report +0.0184?** That figure compares medians of 50 ns slopes. It uses all 20 patched intervals (+0.5211) and 13 positive-slope stock intervals (+0.5027). The [seven excluded stock intervals](../../results/public_val_s6_20261219/segments/ref_parts.tsv) had a 0.001 nm inner buffer. Both the estimator and the selection changed.

These are single trajectories. Checks of penetration, chain order and other membrane properties remain open. [Study records and limitations](../../results/public_val_s6_20261219/README.md)

---

</details>

## Implementation notes

The front page keeps one picture and seven links. On the benchmark page, reduce the 17 visible links to the nine in the preview. Put the remaining resources in two short disclosures. Lead with the scientific comparison and end with supporting material.

<details>
<summary>How to present the new 2×2 study</summary>

Use the third preview as the start of [Energy drift](DRIFT.md). Keep its table and explanation together, above the original three-system traces. Add a visible heading “Earlier 1×1 and micelle runs” over the existing overview, picture and explanation. The old 1 µs failures and the new study concern different systems and builds.

**Keep three comparisons distinct**

| Experiment | Display | Attribution |
|---|---|---|
| M1R · Two 1 µs runs | Water_v4 (A2W, 20,540 sites) and SURF1319 (A2S, 23,210 sites). One run per system. | SC13 P10 versus archived 2025.4 references for physical observables. The logged patch rates of 50.16 and 46.46 µs/day stand alone. |
| M2 · Short timings | In the audit, label the opening benchmark ranges “A2 on RTX 4090”. Three run IDs per arm, 20 ns patch and 5 ns stock. | SC13 P4 versus 2026.4 dynamic S and single-list L. Use the range of the logged segment rates across those legs. These are descriptive, with no paired interval. |
| Earlier four-GPU survey | Keep the current chart, including its actual model names and the failed outcomes. | V71.3 against 2026.4 for the repeated trials. Keep the earlier mixture pilots and 1 µs checks separately identified. |

In [the audit](AUDIT.md) place a short “2×2 bilayer timings” section directly above the existing single-GPU section. Make the benchmark preview’s “2×2 bilayer tests” link land there once it exists. Link onward to [all 55 legs](../../results/public_val_s6_20261219/legs_all_55.tsv). Filter `module=M2`, `system=A2` and split `ns_day_log` at each semicolon. Convert ns/day to µs/day by dividing by 1,000. Do not count segments as repeats or derive an M1R speedup from M2.

**Reading the drift panel**

- Pull full-window slopes from [the comparison table](../../results/public_val_s6_20261219/m1r_vs_ref.tsv), window `drift_2ns_1us_1ns_grid`, quantity `Conserved En. b m1r_log vs ref_log`. Area per lipid uses `APL` in `2ns_1us`. Keep the sign and printed units. Use the deposited difference before rounding. The total-energy slope is a separate observable.
- For the second SURF1319 estimate, the archive uses the median of **all 20** patched chunks and the median of **13 positive** reference chunks. The seven omitted reference chunks are 5, 9, 10, 12, 13, 17 and 20. Their IDs coincide with the [0.001 nm records](../../results/public_val_s6_20261219/segments/ref_parts.tsv). Label this as a sensitivity analysis. A matched 13-versus-13 analysis would be a new statistic.
- In the short-run audit, keep the original small-box [whole-window counts](../../results/public_val_s6_20261219/matched_pairs.tsv) ahead of the [selected-window supplement](../../results/public_val_s6_20261219/segments/regime_matched_pairs.tsv). For A1 conserved drift, 1/17 comparisons with dynamic stock S and 15/15 with single-list stock L fell inside the band. Those totals pool builds. SC13 alone contributed 1/14 and 12/12. The selected 20/20 includes 14 SC13, three V72D-slim and three stock L comparisons. Label the ±0.10 band as descriptive, in kJ mol⁻¹ bead⁻¹ ns⁻¹.
- Replace the blanket “future test” wording in [the drift outlook](DRIFT.md#what-the-next-evidence-needs-to-clarify). Stock controls now exist. In the 20 fs M5R controls, switching from NPT to NVT reduced the small-box fitted slope from +1.2029 to +0.0117 and the larger-box slope from +0.3208 to +0.0062 in the same units. Link the [C-rescale analysis](../../results/public_val_s6_20261219/opus_drift_decomp.json) as the study’s interpretation. Keep stock-only NVE and TIP3P tests separate from patch capabilities.
- Retain the original failures, replacement runs and pending membrane observables. [PASS_WITH_NITS](../../results/public_val_s6_20261219/summary.json) describes the archive audit. The release page should make no blanket claim of physical equivalence.

**Table design.** Keep the two full-window rows in plain GitHub Markdown. Right-align all three numeric columns. Put the build names in the header, units once above, and the selection rule immediately below. Give the selected estimate no separate badge, green fill or larger type. If the table scrolls at phone width, use the short labels A2W and A2S with their definitions above it. No new graphic or substitute 2×2 rendering is needed.

</details>

<details>
<summary>Live audit and share link</summary>

The desktop review covered the public repository and seven linked pages while signed out at 1,363 × 936 CSS pixels. The SC13 commit left those pages and images unchanged. Positions are rounded observations after the figures loaded. GitHub’s file sidebar changes the available width. Use the order of elements as the acceptance test.

| Observed on GitHub | Consequence |
|---|---|
| The README title started 1,157 px from the document top. The direct link positioned it 81 px from the viewport top. | The full three-cell plate and its caption fit on screen through the direct link. The first result barely appeared below them. State the new completion result before the picture. |
| The benchmark article was about 1,550 px tall. Its first row of links appeared about 1,245 px into that article. | Give absolute throughput and the paired estimator equal prominence above the chart. |
| The engine guide was about 10,700 px tall. Its jump links began around 3,100 px, and build guidance around 9,400 px. | Keep the working [Supported inputs shortcut](ENGINE.md#which-build-applies). Move the guide’s own navigation up. |
| In the audit, the section links began about 1,630 px into the article. The first system description in Systems began around 2,290 px. | Let readers choose a topic before the first tall image. |

**Owner copy for About**

> Experimental GROMACS patch for selected neutral Martini 3 simulations on one NVIDIA GPU. Includes stock comparisons, energy drift and reproducible figures.

Suggested topics are `gromacs`, `martini`, `molecular-dynamics`, `cuda` and `coarse-grained`. Leave the file tree and GitHub settings alone in the documentation change. Use the verified [README entry](https://github.com/aaltamimi2/faster-dynamics/tree/main#readme-ov-file) when sharing the project and the [benchmark article](README.md) when sharing performance.

</details>

<details>
<summary>Cover, caption and supported inputs</summary>

1. Transfer each preview without its disclosure or horizontal rules. Promote its title to H1 and the next heading to H2. At the root, use `[2×2 study](docs/validation/DRIFT.md)` once the third preview is in place. Prefix all other guide and image paths with `docs/validation/`. The benchmark preview uses the right directory depth. Preserve the former title’s `performance-against-gromacs-20264` anchor when changing it and retain all existing named bookmarks.
2. Keep the warm paper background, solvent, periodic edges, scales and legends. Use a normal-weight caption with one link. The plate already explains separate scales. Use the caption to distinguish the pictured 1×1 system from the new 2×2 runs. A and B are V71.3 and C is C04-D in the [deposited measurements](data/drift.csv). Keep those names in Systems. No close-up, leaderboard, badge or second banner on the front page.
3. Keep the earlier surfactant totals off the SC13 cover. The [run records](data/screen.csv) contain 16 V71.4 completions and four V71.3 completions. Of the four previous overflows, three have matched production inputs and one was a smoke test. Carry that distinction in [the pilot](SOLUBILIZATION.md#timing-and-retries). Completion alone establishes neither speed nor equivalence.
4. Under [Which build applies](ENGINE.md#which-build-applies) keep the experimental warning, clean directory, pinned base, one-patch rule, restart hazards and topology limits **before** the patch link. Break the long eligibility paragraph into three short bullets for hardware and box, force model and integration, and exclusions. Keep all bounds and exceptions. In the SC13 patch, `scheduleFor` admits three temperature groups on the semi-isotropic path only with `nstlist=50`. Other schedule and topology checks still apply.
5. Today V71.4 and V71.3 sit side by side as downloads. Give the [V71.4-SC13 neutral patch](../../patches/gromacs-05a553da8a-gmx5x-v71.4-sc13-rf.patch) its own line after the warnings. Put both earlier neutral builds and the other historical patch links under “Archived patches for reproducing results”. Retain the [O1 capacity evidence](AUDIT.md#what-v714-changed), bitwise force mismatch and failed checks beside their original rows. Add an SC13 row with the two 1 µs systems and the unresolved structural tests. Do not infer a new build procedure from the V70 instructions.

</details>

<details>
<summary>Sources for every mark on the chart</summary>

[The plot](figures/paired.png) and [its rendering code](tools/paired.py) already distinguish the designs. Preserve all marks and the narrow version. The [release CSV](../../release/tables/table2_performance.csv) has 20 planned cells, eight complete and 12 incomplete. Its `ns/day` columns cannot explain every plotted value. Replace “Exact rates” with the two specific destinations above the chart.

| Plotted group | Reader destination | Source for a number |
|---|---|---|
| 8 dots, six pairs each | [Same board and input](AUDIT.md#same-board-and-input) | [Paired estimates and 95% intervals](../../release/figures/measured.csv) and [release rates in ns/day](../../release/tables/table2_performance.csv) |
| 1 provisional dot, branched RTX 4090 | Keep the five-pair sentence below that table. | [Ledger](../../release/ledger.csv) and [paired calculation](tools/comparisons.py). The formal export keeps this cell incomplete. |
| 2 squares, mixtures | [Timing and retries](SOLUBILIZATION.md#timing-and-retries) | [Mixture rates](../../results/public_binary2_stock_20261219/rates.tsv). Use the primary stock segment. Keep the unequal windows and charged solver change explicit. |
| 3 squares, 1 µs | [Long-run throughput](AUDIT.md#long-run-throughput) | [Whole-process rates](../../results/public_val_s2_a_20261219/throughput.json) using `ns_day_wall`. Both bilayer settings share the tuned control. |

Keep the two failures and the provisional pass in the text directly below the figure. The existing links to the bilayer and neutral micelles opened the correct headings in the live review. Keep them. State that both mixture controls ended without stabilizing and retain the C04-D restart and synthetic drift warnings alongside the C04-C result.

**Two disclosures below the last link row**

- **Data and methods** groups the four source sets above by panel, then links to [GPU electricity](AUDIT.md#time-and-electricity-can-favor-different-hosts), [drift comparisons](DRIFT.md#micelle-comparisons), [input scope](ENGINE.md#which-build-applies) and [figure reproduction](REPRODUCE.md#files-behind-each-figure). Use short lines, one group per line. Keep this mapping table in the brief.
- **Plans and design history** houses all seven current planning links, the [2×1 proposal](drift-study/README.md) and this iteration. Replace the future-tense 2×2 line here and in [the audit](AUDIT.md#changes-since-the-original-plan) with a link to the completed study. Keep the original 2×1 plan dated and intact.

For example, the RTX 4090 neutral micelle medians are 9.42 and 79.05 µs/day. The corresponding paired estimate is **8.255×**, shown as 8.3×. It is the geometric mean of within-block ratios. Dividing the two medians gives a different number. Keep this example next to the estimator in the audit.

</details>

<details>
<summary>Six guides · Layout and navigation</summary>

Use the existing breadcrumb, one title, a one- or two-sentence finding and a short navigation line. Put that line before the first large visual. Use visible heading targets outside closed disclosures. Keep links to files at the end of the relevant explanation. Body copy should make sense with every disclosure closed.

**[Engine](ENGINE.md)**

Move the five links now below the CPU ledger to the opening. Keep both stock-versus-patch profiles first. Replace the repeated introduction with a physical explanation.

> In the bilayer, stock GROMACS waited for the CPU to update constrained cholesterol. In the neutral micelles, the GPU already updated positions and spent much of each step computing pair forces. These profiles show how the earlier V70 and C03 builds worked.
>
> [One step](ENGINE.md#what-runs-where) · [Bilayer](ENGINE.md#optimizing-the-bilayer) · [Neutral](ENGINE.md#building-the-neutral-neighbor-list) · [Ionic](ENGINE.md#how-c03-computes-electrostatics) · [Inputs](ENGINE.md#which-build-applies)

Remove the guide filename from these links when used locally. In each profile caption keep the measured stock revision, units and patch. State once that elapsed, kernel and CPU times overlap. Keep the C03 sparse Ewald explanation and its fixed-mesh failure together. Retain the full sequence of trials. Put the table and trace links on a line of their own below each result.

**[Systems](SYSTEMS.md)**

Keep the full cells at the top for people who open this page directly. The cover’s “Earlier trajectories” link skips the repeated plate. Immediately under [What changes over a trajectory](SYSTEMS.md#what-changes-over-a-trajectory), before the sequence, put “A and B show V71.3 through 100 ns. C shows C04-D through 20 ns. Water is hidden. C04-D failed synthetic drift and restart checks.” Move the repeated timing text here. Offer links to the three system headings both from the opening and this entry point. Use the existing GitHub heading fragments. No 2×2 coordinates are included in the new public deposit. Never tile the old 1×1 image to illustrate the new result. Keep cameras, fixtures and molecular close-ups secondary.

**[Energy drift](DRIFT.md)**

Place these four shortcuts immediately after the new 2×2 result and before the earlier traces. Keep the combined micelle figure visible and link its two analyses individually.

[Bilayer 1 µs](DRIFT.md#the-1-µs-bilayer-comparison) · [Bilayer 64 ns](DRIFT.md#the-64-ns-bilayer-comparison) · [Neutral](DRIFT.md#neutral-micelles) · [Ionic](DRIFT.md#ionic-micelles)

Promote the 1 µs bilayer heading out of “Temperature, pressure and density” to H2. Preserve its text and anchor. In each comparison lead with verdict, reference and duration. Follow with signed difference, limit, units and estimator. Keep the deposited NPT slopes separate from paired differences. In the ionic section, retain the tuned pass and dynamic fixed-grid failure on adjacent lines.

**[Audit](AUDIT.md)**

Move the topic links ahead of the new short timing section and the older bars. Keep the host caveat immediately above the plot. Let the figure key explain fills and outlines. Put the dated ledger links and trial policies under a short source heading below it. Replace “Methods” in the benchmark navigation with precise destinations. Retain the H100 NVL/SXM conflict and CPU lower bound.

[Pairs](AUDIT.md#same-board-and-input) · [Long runs](AUDIT.md#long-run-throughput) · [Surfactants](AUDIT.md#twenty-surfactant-systems) · [Charged](AUDIT.md#charged-systems-and-exploratory-mixtures) · [History](AUDIT.md#historical-comparisons-with-stock)

Keep the missing-pair and stabilization verdicts visible. Move the detailed stock audit list into its existing uncertainty disclosure with the label “Uncertainty and audit findings”. Keep the numerical `BLOCK`, the reproduced flags and the link to findings in the main text. Keep the history of trial counts reachable from the sentence about matched blocks.

**[Surfactant pilot](SOLUBILIZATION.md)**

The strongest comparison is already in the introduction. Both neutral mixture box lengths round to 22.032 nm, yet mean aggregates contain 74 versus 157 molecules. Keep those values together, label the prior reference, and put the single-trajectory limitation above the structural figure.

Move the speed and early-energy pictures, their legends and full tables into the renamed “Rates, builds and timing windows” and “Energy plots and matched windows” disclosures. Leave the section headings, cross-host warning, unequal durations, nine unresolved pure stock controls, both unstable mixture controls, solver change and numerical `BLOCK` visible. This cuts the default image height at 358 px content width from about **5,458 to 2,003 px**. All three figures remain in the document.

**[Reproduce](REPRODUCE.md)**

Retain both read-only checks and the missing-input warning at the top. In “Files behind each figure”, use the five short source labels below. Preserve exact commands and the warning before any in-place rebuild. Add a separate link to the [12-file VAL-S6 manifest](../../results/public_val_s6_20261219/SHA256SUMS.txt). Keep those checks separate from the 69 inputs used by the figure suite and from the archive audit’s reported 1,328 checks. End this guide and the audit with links back to the science. Move their “Landing-page design” links to the benchmark archive.

</details>

<details>
<summary>Copy for all 65 disclosure labels</summary>

At the reviewed revision, 59 of the 65 labels exceed 45 characters. The median length is 59 characters. The replacements below use at most 34 characters. They remove 261 words from closed pages without shortening the methods.

Match the existing disclosures in source order within each guide **before** moving material. The numbers are for editing only. Retain the full explanation inside. Where an opening sentence repeats the visible result verbatim, start the expanded text with the first new detail. Keep headings and all scientific qualifications.

**Engine**

1. Converting times to µs/step
2. Ionic trace overlap
3. Stock builds and input files
4. CPU timers and V70 work
5. Five stages of a stock step
6. A 25-step GPU cycle
7. Bilayer trials through V72D
8. Spatial sorting and list lifetime
9. Neutral trials 22–48
10. Missed contacts by list age
11. PME and explicit Ewald
12. C03 steps and box limits
13. Charge tests through C04-D
14. Mesh, sum and transfer costs
15. Source and build records

**Systems**

1. Composition and box lengths
2. Lipids and temperature groups
3. SURF1268 head and tail
4. SURF762 charges and tails
5. Control mixtures and density
6. Run IDs and matching files
7. Cameras and box boundaries
8. Optional molecular close-ups

**Energy drift**

1. Slopes, increments and windows
2. Fit and endpoint formulas
3. State averages and water controls
4. Four bilayer slopes at 1 µs
5. 64 ns limits by pair
6. Neutral checks and uncertainty
7. V70 repeats and merger
8. Five ionic comparisons
9. Thermostat and merger effects
10. Earlier tests and references

**Audit**

1. Missing branched and DMSO trials
2. RTX 3090 and H100 host differences
3. Density and stabilization checks
4. Provisional GPU energy in J/ns
5. Trial counts and timing windows
6. Stock and V71.3 rates at 1 µs
7. Stock commands and pilot rates
8. Uncertainty and audit findings
9. Overflows and input matches
10. Run lengths and drift by build
11. Earlier commands and rates
12. Limits of the evidence
13. History through 19 December 2026

**Surfactant pilot**

1. Contacts and cutoff sensitivity
2. Rates, builds and timing windows
3. Mixture inputs and PME tuning
4. Energy plots and matched windows

**Reproduce**

1. Software and data versions
2. Verify 69 files in 10 manifests
3. Export screen and print figures
4. In-place rebuild and overlays
5. Speed and survey sources
6. Step and solver sources
7. Systems and trajectory sources
8. Drift and control sources
9. Surfactant pilot sources
10. Timing methods and windows
11. Reading energies and trajectories
12. Inspect and export energy data
13. Replay V72D bilayer checks
14. RF and charged cross-checks
15. Reproduce the input failure

</details>

<details>
<summary>Acceptance checks for the next review</summary>

**Read the default pages**

- [ ] The front page identifies one patch, the limited scope, both 2×2 completions, experimental status and three main links before the full-cell figure. Keep it under 135 visible words and 45 before the picture. Attribute previous timings and pilot counts to the builds tested.
- [ ] The benchmark article identifies the measured builds, stock version and timing scope before the figure. It has at most 180 visible words and nine visible links including the breadcrumb. Keep both disclosure labels within this budget.
- [ ] With the images unavailable, a reader can still distinguish the complete and provisional timing results, both failed bilayer settings, the provisional neutral result and the separate charged solver. No critical verdict or warning depends on a color or an expansion.

**Follow the links**

- [ ] Try the repository link and the README shortcut while signed out. From the front page, one click leads to each main destination. Two clicks reach stock versus patch in µs/day, the paired estimator or either 1 µs verdict. Verify the final visible heading after images load.
- [ ] A reader can find the +0.9653 full-window SURF1319 difference and the +0.0184 sensitivity result together without opening a disclosure. Check signs, units, reference version, distinct denominators and open structural questions.
- [ ] Eight dots represent complete comparisons, one dot a provisional estimate and five squares single runs. Trace each group to the files above. Keep controls from different hosts separate and preserve the distinction between GPU electricity and molecular energy.
- [ ] Test every old fragment, including named anchors and the µ character, using both repository and file views where applicable. Check both image paths and all link destinations in the two directory contexts. No jump should land inside a closed disclosure.

**Inspect the layouts**

- [ ] Check 390, 660, 661 and 1,363 px viewport widths with the GitHub sidebar visible where available. Try light and dark modes. At 660 px and below the narrow images should load. Verify the first wide image at 661 px, readable labels at normal zoom, comfortable wrapping and no page-wide horizontal scroll. Allow large data tables to scroll within their own bounds.
- [ ] Test navigation by keyboard. Open each disclosure independently. Check that the right figure appears, the label describes the contents and closing it restores the reading order. Avoid nested disclosures.
- [ ] Preserve all 18 wide/narrow figure pairs across the six files scanned by [the existing test](tools/test_figures.py). Follow [the read-only checks](REPRODUCE.md). Review a documentation-only diff. The 36 PNGs, source tables, patches and renderers must be unchanged.

**Measurement convention.** Count rendered words containing a letter or digit with disclosures closed. Include headings, link labels and summaries. Exclude markup, standalone punctuation, code blocks, alt text, link targets and image lettering. Count only text links with destinations. The phone figures above are calculated from narrow PNG aspect ratios at 358 px content width. The live measurements are desktop observations. The small-screen checks above are for implementation.

</details>
