# Faster Dynamics public release design

**Presentation only** · [Reviewed revision 932669b](https://github.com/aaltamimi2/faster-dynamics/tree/932669b574979405657ef43973f5813e17ee31bd) · 19 December 2026

**Lead with the systems. Put the benchmark one click away.** The [front page](../../README.md) and [validation index](README.md) repeat the same six-figure article. Let the first introduce one release and the second explain its evidence. Keep the full periodic boxes and the latest [dot-and-whisker chart](figures/paired.png) exactly as drawn.

## Two page previews

These examples use the current illustrations. Links open the existing project pages. The implementation team can review the layouts here before changing either README.

<details>
<summary>1 · Repository front page — full periodic cells</summary>

---

## Faster Dynamics for GROMACS

The V71.4 patch keeps neighbor searches, forces and integration on one NVIDIA GPU for selected neutral Martini 3 simulations.

[Benchmarks](README.md) · [How it works](ENGINE.md) · [Supported inputs](ENGINE.md#which-build-applies)

**Experimental.** Use a fresh working directory. General production use remains unverified.

<picture>
  <source media="(max-width: 660px)" srcset="figures/systems-narrow.png">
  <img src="figures/systems.png" alt="Three full periodic cells with solvent and box edges. The skin lipid bilayer and neutral micelles are shown at 100 ns. The ionic micelles are shown at 20 ns.">
</picture>

[Explore the systems](SYSTEMS.md) · Each box has its own scale. The ionic micelles used a separate experimental solver.

### What the tests show

All 16 surfactant simulations assigned to this build finished, including four systems that previously exceeded the neighbor-list limit.

The four-GPU survey measured the previous neutral build on one device at a time. In separate 1 µs comparisons, neutral micelles passed provisionally and both bilayer settings failed. The experimental charged solver failed synthetic drift and restart tests.

[Energy drift](DRIFT.md) · [Surfactant pilot](SOLUBILIZATION.md) · [Reproduce the figures](REPRODUCE.md)

---

</details>

<details>
<summary>2 · Benchmark page — comparison with stock GROMACS</summary>

---

## Performance against GROMACS 2026.4

The survey timed V71.3, the predecessor to V71.4, on one GPU at a time. Eight complete same-host comparisons measure **throughput only**.

<picture>
  <source media="(max-width: 660px)" srcset="figures/paired-narrow.png">
  <img src="figures/paired.png" alt="Speedups against stock by workload. Paired comparisons on the RTX 4090 and 5090 are separate from mixture pilots and single 1 µs runs. Both bilayer settings failed. Neutral micelles passed provisionally.">
</picture>

Dots show geometric mean speedups with 95% confidence intervals. Squares mark single runs. The RTX 4090 branched result is provisional with five pairs. Mixture pilots used shorter stock controls.

### Checks at 1 µs

Neutral micelles passed all 15 required checks provisionally. Both bilayer settings failed against a shared stock control. P denotes steps between inner-list refreshes.

[Exact rates](../../release/tables/table2_performance.csv) · [Methods](AUDIT.md#single-gpu-throughput) · [Drift tests](DRIFT.md#micelle-comparisons) · [Mixture pilot](SOLUBILIZATION.md)

---

</details>

**One public version.** V71.4 is the current neutral build at the reviewed revision. Mention the selected build once on the front page. Keep the actual tested versions and their caveats beside results on the supporting pages. If the advertised version changes, recheck every example sentence. Never reassign an earlier speedup.

## Reading budget

| Element | Today | Proposed default |
|---|---:|---:|
| Words before the first picture, including title and links | 166 | ≤45 |
| Visible words including captions and navigation | ≈1,490 | ≤150 |
| Links in the article | 53 | 7, each with one job |
| Full-width figures | 6 | 1 |
| Tables and command blocks | 1 of each | 0 |
| Image height alone at 358 px content width | ≈6,858 px | ≈1,448 px |

The six captions alone contain about 354 words. Figure 3’s caption carries 98 words and four links. Move the detailed methods to the audit. On phones the full-cell portrait still occupies almost two screens, so keep all three navigation links above it.

## Visual direction

- **Keep the cover simple.** Preserve solvent, box edges, scales and the printed legend. Skip the second banner, badges, extra logos and oversized speedup.
- **Let the title lead.** Left-align one scope sentence and three short links. Reserve bold for status. Use regular type for captions. Remove repeated color keys and panel-by-panel recitals.
- **Give each graphic one takeaway.** One blank line between blocks. One H2 on the front page. Send full tables and calculation details to the supporting pages.
- **Keep the existing [palette](tools/editorial.py).** Warm paper, slate stock marks and terracotta patch marks already tie the figures together. Preserve shape labels, accessible alt text and distinct molecular legends.
- **Use GitHub’s layout.** Retain the `<picture>` pairs and 660 px breakpoint. Let links wrap naturally. Avoid forced columns, custom CSS and shrunken figures beside text.

## Implementation notes

**Scope for this pass.** Edit the presentation of the two entry pages first. Follow with the supporting pages where needed. Preserve all measurements, scientific verdicts, version labels, safety warnings, source links, artwork and rendering code. These recommendations update the page sequence in the [earlier design brief](REDESIGN.md).

<details>
<summary>First pass · Where each front-page section goes</summary>

The mockup uses working links relative to this brief. On the root page, use the repository title as the sole H1, promote “What the tests show” to H2 and prefix the local links and both image paths with `docs/validation/`. Omit the preview disclosures and horizontal rules from both live pages.

| Current front-page material | Recommended home and treatment |
|---|---|
| Opening version history, hardware ranges, pilot paragraph and future membrane plan | Keep one scope sentence. Put the hardware comparison on the benchmark page, pilot findings on [Solubilization](SOLUBILIZATION.md) and planned work with the [study notes](drift-study/README.md). Keep the newer 2×2 target distinct from the earlier plan. |
| Figure 1 and its color-by-color caption | Keep [the complete boxes](figures/systems.png) first. Let the built-in legend carry the colors, dimensions and times. Put composition and provenance in [Systems](SYSTEMS.md). Keep close-ups optional. |
| Figure 2, bottleneck table and sparsity explanation | The [engine guide](ENGINE.md#what-runs-where) already contains the diagram and mechanism. Remove the repeat from the front page. |
| Figure 3 and its surrounding qualifications | Make [the latest chart](figures/paired.png) the first and only main visual on the benchmark page. Keep all points, whiskers, status labels and the phone version intact. |
| Figures 4–6, fitted slopes and criteria | [Energy drift](DRIFT.md) already has the traces, [bilayer diagnostic](DRIFT.md#the-64-ns-bilayer-comparison) and [micelle comparisons](DRIFT.md#micelle-comparisons). Leave the verdicts in the root summary. |
| “Start with the evidence” and “Technical index” | Use the seven links in the preview. Keep the versioned patches and build guidance under [Supported inputs](ENGINE.md#which-build-applies), verification commands in [Reproduce](REPRODUCE.md) and historical reports in [Audit](AUDIT.md). Retain every unique destination and the warnings before any runnable instructions. |

Use “Performance against GROMACS 2026.4” as the benchmark H1. Keep the benchmark page below 180 visible words. Reuse `paired.png` and its narrow companion without edits. The timing audit should retain exact rates, trial counts, estimation methods and host differences. Retain links to [mixture rates](../../results/public_binary2_stock_20261219/rates.tsv) and [long runs](../../results/public_val_s2_a_20261219/throughput.json) there. Keep the planning PDFs, benchmark matrix and figure kit together under **Planning documents** at the end of the benchmark page.

</details>

<details>
<summary>Second pass · How to lighten the six supporting pages</summary>

Use one short breadcrumb, one H1, one finding and the most relevant figure or procedure. Keep the current section anchors. Use a single level of named disclosures for supporting material, with the decision and essential caveat visible above each one.

| Page | Lead with | Move lower or fold |
|---|---|---|
| [Engine](ENGINE.md) | A one-sentence scope note and the stock versus patch step profiles. Keep elapsed, kernel and CPU timings labeled. | The guide has ten tables. Fold the complete CPU ledger and chronological trials beneath the corresponding explanation. Leave the mechanism diagrams and failure conclusions visible. |
| [Systems](SYSTEMS.md) | The full periodic cells. This is the one intentional repeat of the cover. | Retain the existing optional close-ups. Group camera, selection rules and file provenance together after the trajectory views. |
| [Energy drift](DRIFT.md) | Signed drift traces and a short jump line for bilayer, neutral and ionic comparisons. Keep the estimator, units, reference and judgment together. | Fold derivations, companion tables and older repeats. Keep every negative control and provisional label visible beside its pass. |
| [Audit](AUDIT.md) | Scope and [absolute throughput](AUDIT.md#single-gpu-throughput). Distinguish same-board measurements from other-host descriptions before readers meet the rates. | The first graphic currently follows about 450 words. Move the dated commit history after the results. Keep trial-level data accessible under named headings. |
| [Solubilization](SOLUBILIZATION.md) | Lead with the measured observation that box length agreed while aggregate size differed. Put the structure chart beside it. | Move the other two 20-system plots and repeated numeric tables under “Timing and retries” and “Early energy comparisons”. Keep single-run and unequal-window qualifications visible. |
| [Reproduce](REPRODUCE.md) | Dependencies and one read-only check sequence for an existing checkout. Keep the missing-input warning before any rerun guidance. | Preserve the manifest, file inventory, optional exports and original commands under descriptive headings. Group file links by figure instead of presenting one long index. |

Preserve discoverability. A link to a section should land on a visible heading, with the explanation directly below. Avoid hiding an entire linked section inside a disclosure. The [V70 build guide](../RF_SPEEDUP.md) belongs with the historical versions. Do not label it as an installer for the advertised release.

</details>

<details>
<summary>Repository appearance before the README</summary>

The reviewed repository has 17 top-level entries. GitHub’s About description and topics were empty. The most useful additional surface is the short description shown apart from the article.

**Suggested description**  
Experimental GROMACS acceleration for Martini 3 simulations on a single NVIDIA GPU, with benchmarks and validation data.

**Suggested topics**  
`gromacs` · `molecular-dynamics` · `martini` · `coarse-grained` · `cuda`

These are owner-facing suggestions only. Leave `BOARD.md`, `COMMS_PROTOCOL.md`, `LOG.md` and `TOKEN_LEDGER.md` at their existing paths. Avoid another navigation list for internal project files.

</details>

<details>
<summary>Acceptance checks · Desktop, phone and evidence links</summary>

- [ ] At 390 px, a reader sees the purpose, scope, warning and benchmark link before scrolling through the full-cell image. At 1,200 px, the first picture follows the short introduction. Judge the README from its title, separately from GitHub’s file list.
- [ ] At 660 and 661 px confirm the narrow and wide assets switch correctly. Check light and dark modes, legible legends, wrapping links, meaningful alt text and no page-wide horizontal scroll. Inspect the 661 px case closely because the wide layout is squeezed there.
- [ ] From the front page one click reaches each of the seven destinations. Two clicks reach exact timing results, the failed bilayer comparison, the preliminary micelle verdict and the experimental solver limitations. No standalone patch commands precede their warnings.
- [ ] A reviewer can name the advertised version, distinguish the timed predecessor and find the failed checks. The short page must never imply that a pilot or timing-only result establishes production equivalence.
- [ ] Preserve all 18 responsive figure pairs in the six validation documents scanned by [the existing figure test](tools/test_figures.py). Keep `paired` in the validation index. The root README alone does not count toward that test. Follow the [readback instructions](REPRODUCE.md#generate-the-tables-and-figures) and check relative links from both directory depths.
</details>

<details>
<summary>How the density estimates were measured</summary>

The review used the GitHub-flavored Markdown at [932669b](https://github.com/aaltamimi2/faster-dynamics/tree/932669b574979405657ef43973f5813e17ee31bd). Count whitespace-delimited visible text containing a letter or digit, including headings, link labels and table cells. Exclude code blocks, image text, alternative text, link targets and closed detail bodies. Image heights come from the PNG aspect ratios at a nominal 358 px content width. They exclude margins and text. Use the numbers as design targets, allowing for differences in GitHub rendering.

</details>
