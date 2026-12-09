# PulmoRoute manuscript companion

PNG figures for the four-expert study. For model code, installation, and evaluation commands, see the [repository README](../../README.md).

## Figures

| Figure | What it shows | Files |
| --- | --- | --- |
| 2. Encoder and readout | Macro AUROC and AP for six visual backbones across three fitted readouts on the 1,871-patient CT-RATE development cohort. Error bars in panel C show training-seed SD. E4 and E5 are visual backbone adaptations trained with the common JEPA objective. | [PNG](figures/fig2-encoder-head-interaction.png) |
| 3. Expert count and cost | Eleven paired seeds for the 2-, 3-, and 4-expert configurations. The cost panels pair parameter counts with separately measured raw-CT timing. AB has a parameter count and no accepted raw-CT timing measurement. | [PNG](figures/fig3-expert-count-and-cost.png) |
| 4. Spatial correspondence | Aligned and permuted features with query and case-broadcast readouts on the CT-RATE development cohort. Panel a illustrates anonymous local query slots. The other panels report macro and exploratory target-level effects. | [PNG](figures/fig4-spatial-correspondence.png) |
| 5. Bulla cohort | The quantitative panels summarize 2D containment on 31 positive patients with 88 non-exhaustive reference boxes, and AP across 20, 40, and 80 supervised patients. The in-house exploratory test cohort has 80 patients. | [PNG](figures/fig5-bulla-cohort.png) |
| 6. Training data and matched performance | Published training scale for context and CT-RATE development results for the registered same-data backbone controls. The Merlin and CT-CLIP visual backbones used random initialization, the common CT-only JEPA objective, and the H1 logistic readout. | [PNG](figures/fig6-training-data-and-matched-performance.png) |
| S1. Fixed head and subset refits | Branch masking in the fitted four-expert system and heads refitted for each subset, evaluated on the same development patients. | [PNG](figures/figs1-fixed-vs-refitted-subsets.png) |

The development figures share a viewed set of 1,871 patient index CTs and 18 report-derived labels. The separate bulla results summarize five frozen S2 supervision episodes on a previously viewed in-house test cohort. The reference boxes describe marked axial regions. Individual clinical images and case-level records remain in controlled storage.

## Official CT-RATE validation

The official held-out evaluation uses 1,304 patient index CTs from the corrected `valid_fixed` tree and 18 report-derived labels with a validity mask. All four-expert scores use the same 11 seeds, 40 through 90 in steps of 5. The [evaluation instructions](../../README.md#reproduce-a-frozen-evaluation) describe how to generate scores locally.

## Data access

- **CT-RATE.** Obtain access through the [official dataset card](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE). The [validation label viewer](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/viewer/labels/validation) and the [pinned publisher revision](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/tree/7d13bc33e987314ed0fbf285ae324fbcab6c99b3) may require authenticated access. The [input preparation guide](../../examples/CT_RATE_INPUTS.md) explains how to verify the files and reconstruct the index locally.
- **In-house bulla cohort.** Access is controlled.
