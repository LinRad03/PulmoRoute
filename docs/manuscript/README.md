# PulmoRoute manuscript companion

Figures and aggregate results for the four-expert study. For model code, installation, and evaluation commands, see the [repository README](../../README.md).

## Figures and source tables

| Figure | What it shows | Files |
| --- | --- | --- |
| 2. Encoder and readout | Macro AUROC and AP for six visual backbones across three fitted readouts on the 1,871-patient CT-RATE development cohort. Error bars in panel C show training-seed SD. E4 and E5 are visual backbone adaptations trained with the common JEPA objective. | [PNG](figures/fig2-encoder-head-interaction.png) · [SVG](figures/fig2-encoder-head-interaction.svg) |
| 3. Expert count and cost | Eleven paired seeds for the 2-, 3-, and 4-expert configurations. The cost panels pair parameter counts with separately measured raw-CT timing. AB has a parameter count and no accepted raw-CT timing measurement. | [PNG](figures/fig3-expert-count-and-cost.png) · [SVG](figures/fig3-expert-count-and-cost.svg) · [By combination](results/manuscript/fig3_configuration_intervals.csv) · [By seed](results/manuscript/fig3_count_by_seed.csv) · [Paired effects](results/manuscript/fig3_count_contrasts.csv) |
| 4. Spatial correspondence | Aligned and permuted features with query and case-broadcast readouts on the CT-RATE development cohort. Panel a illustrates anonymous local query slots. The other panels report macro and exploratory target-level effects. | [PNG](figures/fig4-spatial-correspondence.png) · [SVG](figures/fig4-spatial-correspondence.svg) · [Macro results](results/manuscript/fig4_alignment_macro.csv) · [Paired effects](results/manuscript/fig4_alignment_effects.csv) · [Label effects](results/manuscript/fig4_label_effects.csv) |
| 5. Bulla cohort | The quantitative panels summarize 2D containment on 31 positive patients with 88 non-exhaustive reference boxes, and AP across 20, 40, and 80 supervised patients. The in-house exploratory test cohort has 80 patients. | [PNG](figures/fig5-bulla-cohort.png) · [SVG](figures/fig5-bulla-cohort.svg) · [Cohort counts](results/manuscript/fig5_test_case_flow.csv) · [Containment](results/manuscript/fig5_n80_coverage.csv) · [Budget AP](results/manuscript/fig5_budget_auprc.csv) |
| 6. Training data and matched performance | Published training scale for context and CT-RATE development results for the registered same-data backbone controls. The Merlin and CT-CLIP visual backbones used random initialization, the common CT-only JEPA objective, and the H1 logistic readout. | [PNG](figures/fig6-training-data-and-matched-performance.png) · [SVG](figures/fig6-training-data-and-matched-performance.svg) · [Training ledger](results/manuscript/fig6_training_ledger.csv) · [Comparison estimates](results/manuscript/fig6_matched_contrasts.csv) · [Literature data and sources](results/manuscript/fig6_literature_scale.csv) |
| S1. Fixed head and subset refits | Branch masking in the fitted four-expert system and heads refitted for each subset, evaluated on the same development patients. | [PNG](figures/figs1-fixed-vs-refitted-subsets.png) · [SVG](figures/figs1-fixed-vs-refitted-subsets.svg) · [Source table](results/manuscript/figS1_fixed_vs_refit.csv) |

Additional source tables include [parameter counts](results/manuscript/fig3_parameters.csv), [raw-CT timing](results/manuscript/fig3_raw_ct_timing.csv), [paired timing](results/manuscript/fig3_raw_ct_timing_pair.csv), [cached-head timing](results/manuscript/fig3_cached_head_timing.csv), [alignment by seed](results/manuscript/fig4_alignment_by_seed.csv), [permutation strength](results/manuscript/fig4_permutation_strength.csv), and [paired containment](results/manuscript/fig5_n80_coverage_pairs.csv).

The development figures share a viewed set of 1,871 patient index CTs and 18 report-derived labels. The separate bulla results summarize five frozen S2 supervision episodes on a previously viewed in-house test cohort. The reference boxes describe marked axial regions. Individual clinical images and case-level records remain in controlled storage.

## Official CT-RATE validation

The official held-out evaluation uses 1,304 patient index CTs from the corrected `valid_fixed` tree and 18 report-derived labels with a validity mask. All four-expert scores use the same 11 seeds, 40 through 90 in steps of 5. The official validation tables are separate from the development figures above.

| Download | Contents |
| --- | --- |
| [Macro summary](results/ct-rate-validation/macro_summary.csv) | M2_FULL AUROC, AP, and F1 at 0.50, with seed-repeat intervals |
| [Macro scores by seed](results/ct-rate-validation/macro_by_seed.csv) | One score per seed and metric |
| [Per-label summary](results/ct-rate-validation/per_label_summary.csv) | Target-level metrics, valid label counts, and seed-repeat intervals |
| [Per-seed label scores](results/ct-rate-validation/per_seed_label_metrics.csv) | Target-level metrics by seed |
| [Matched-control summaries](results/ct-rate-validation/matched_controls_macro.csv) and [paired contrasts](results/ct-rate-validation/matched_controls_paired_contrasts.csv) | Frozen comparisons on the same cases and masks. Contrast values are control minus M2_FULL in percentage points. Seed and patient intervals have different conditioning and are shown in separate columns. |

AP is a stepwise precision–recall summary. Metric columns named `AUPRC` in the archived tables refer to AP. Aggregate metric values are fractions unless the column specifies percentage points.

## Data access

- **CT-RATE.** Obtain access through the [official dataset card](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE). The [validation label viewer](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/viewer/labels/validation) and the [pinned publisher revision](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/tree/7d13bc33e987314ed0fbf285ae324fbcab6c99b3) may require authenticated access. The [input preparation guide](../../examples/CT_RATE_INPUTS.md) explains how to verify the files and reconstruct the index locally.
- **In-house bulla cohort.** Access is controlled. This companion provides cohort statistics and figure source tables.
