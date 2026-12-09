# PulmoRoute

PulmoRoute is a four-expert model for classifying 18 report-derived findings in chest CT. A query-level gate combines features from four frozen encoders at 256 aligned positions in physical CT space. The encoders start from random initialization and learn with a shared CT-only joint-embedding predictive architecture (JEPA) objective.

[Manuscript figures and source tables](docs/manuscript/README.md) · [CT-RATE dataset](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) · [Official validation inputs](examples/CT_RATE_INPUTS.md) · [Training guide](TRAINING.md)

![PulmoRoute architecture showing multi-view CT encoder pretraining and spatial expert fusion for classification.](docs/manuscript/figures/fig2-pulmoroute-architecture.png)

*Figure 2. PulmoRoute architecture for classifying 18 chest CT findings. Panel A shows multi-view JEPA pretraining. Panel B shows query-level expert fusion and case-level classification.*

## Model

| Expert | Encoder |
| --- | --- |
| A / E0 | 3D Mamba-UNet |
| B / E1 | 3D multiscale |
| C / E2 | 3D feature pyramid network |
| D / E3 | Axial-slice YOLO11n |

Preprocessing produces one global CT view and 16 local views in RAS coordinates. Each frozen encoder supplies 64 global queries and 12 queries per local view. The classifier, `M2_FULL`, combines the experts at each valid query and pools the fused features with a class-specific NeuroCTA readout.

## Data and reported results

| Study stage | Cohort | Data role |
| --- | --- | --- |
| Encoder pretraining | 20,628 CT-RATE training records from 17,089 source patient groups | CT intensities and spatial coordinates |
| Classification head fitting | Registered CT-RATE training split | Frozen encoder features and 18 report-derived targets |
| Development experiments | 1,871 previously viewed CT-RATE patients, one index CT each | Encoder and readout comparisons, expert-count ablation, spatial correspondence |
| Official CT-RATE validation | 1,304 patients, one index CT each from the official validation split | Frozen 18-target evaluation |
| Exploratory bulla evaluation | Separate in-house test cohort of 80 patients, with 31 positives and 88 valid 2D reference boxes | Few-shot classification and patient-averaged 2D containment |

The official validation selects the first eligible volume by filename within each patient after applying the publisher's non-chest exclusions. The run used the corrected `dataset/valid_fixed` image tree at revision `7d13bc33e987314ed0fbf285ae324fbcab6c99b3`. See the [publisher dataset card and access terms](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE), [validation label viewer](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/viewer/labels/validation), and [CT-RATE paper](https://www.nature.com/articles/s41551-025-01599-y). The in-house bulla cohort is access-controlled.

### Official validation

M2_FULL was evaluated across 11 frozen repeats (seeds 40, 45, …, 90). Macro scores give all 18 targets equal weight. Average precision (AP) is the stepwise precision–recall summary reported as AUPRC in the manuscript.

| Macro metric | Mean | 95% seed-repeat interval |
| --- | ---: | ---: |
| AUROC | 0.7395 | 0.7361–0.7427 |
| AP (AUPRC) | 0.3758 | 0.3709–0.3809 |
| F1 at probability 0.50 | 0.4099 | 0.4064–0.4133 |

These intervals describe variation across seeds conditional on the fixed cohort. Download the [macro summary](docs/manuscript/results/ct-rate-validation/macro_summary.csv), [per-label summary](docs/manuscript/results/ct-rate-validation/per_label_summary.csv), or [matched-control comparison](docs/manuscript/results/ct-rate-validation/matched_controls_macro.csv).

## Installation

Use Python 3.10. For a CPU smoke test, install the package and run the synthetic test suite.

```bash
python -m pip install -e '.[test]'
CUDA_VISIBLE_DEVICES='' python -m pytest -q
```

Input preparation, scoring, and contribution rendering support CPU. Frozen encoder inference and encoder training require a BF16-capable CUDA GPU. The reference Linux environment used PyTorch 2.5.1 with CUDA 12.4.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e .
python -m pip install --no-deps monai==1.6.0
```

For the reference environment, the last command preserves the pinned PyTorch version because MONAI 1.6.0 package metadata requires PyTorch 2.8 or newer. The encoder paths also require Mamba 2.2.4 and its compatible CUDA dependencies, plus Ultralytics 8.4.208 at the revision listed in the [third-party notices](THIRD_PARTY_NOTICES.md). Follow the corresponding upstream installation and licensing instructions.

## Reproduce a frozen evaluation

1. Obtain authorized CT-RATE access and prepare `cases.csv` and `reference.npz` using the [input procedure](examples/CT_RATE_INPUTS.md).
2. Copy the [asset example](examples/assets.example.json) to `local/assets.json`. Populate the paths and SHA-256 digests for the four encoder EMA checkpoints, four train-only feature standardizers, and the fitted M2_FULL head for seed 40. Use trusted checkpoints and resolve relative paths from the asset manifest.
3. Run on one designated CUDA device. Use new output paths for each run.

```bash
python -m pulmoroute.inference --cases local/inputs/cases.csv \
  --assets local/assets.json --output local/predictions --device cuda:0 --seeds 40

python -m pulmoroute.scoring --reference local/inputs/reference.npz \
  --predictions-dir local/predictions --output local/scores --seeds 40
```

The example covers one seed and yields point estimates. For the reported seed-repeat results, register the assets for all 11 seeds and request the full seed set in both commands. The scorer writes macro and per-label tables. A second frozen prediction directory supplied with `--compare-dir` and `--compare-model` adds paired seed contrasts.

The repository includes aggregate results and manuscript figure files. Reproducing the historical scores requires the original fitted assets and authorized data. The [training guide](TRAINING.md) describes how to prepare views and frozen feature caches, train the four encoders, and fit the fusion head independently.

## Render an axial contribution map

On an authorized local case, add `--case-id`, a single `--seeds` value, and `--attribution-label` with one of the [18 target names](pulmoroute/constants.py) to the inference command. Use a dedicated private directory for the attribution archive and image.

```bash
python -m pulmoroute.attribution local/case/attribution.npz local/case/overlay.png
```

The renderer selects a native RAS axial plane using the estimated peak contribution. Blue and red mark lower and higher positive contributions to the case logit. The display uses up to ten valid positive queries and a floor of 0.02. The independent F1 classification threshold is 0.50. The overlay represents query-level classification support. Keep the attribution archive local because it contains the native CT.

## License and citation

The [MIT License](LICENSE) covers the PulmoRoute source. Datasets and dependencies have their own terms. If you use CT-RATE, cite the [publisher paper](https://www.nature.com/articles/s41551-025-01599-y) and follow the [dataset terms](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE). Cite the repository URL and used commit when referring to this code.
