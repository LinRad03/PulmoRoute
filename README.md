# PulmoRoute

This repository contains the four-expert PulmoRoute implementation for 18 report-derived chest CT labels. The four randomly initialized experts use 3D Mamba-UNet (E0), 3D multiscale (E1), 3D FPN (E2), and axial-slice YOLO11n (E3). Each encoder is pretrained with a shared CT-only JEPA objective. The M2_FULL classifier combines aligned features from frozen EMA encoders at 256 physical-space queries.

The code includes raw-HU view construction, encoder and fusion fitting, frozen classification, official CT-RATE index selection, masked macro and per-label scoring, seed-paired intervals, and axial query contribution rendering. Exact manuscript reruns additionally require authorized CT-RATE inputs, original split and training manifests, and the registered frozen checkpoints and feature standardizers.

## Install

Use Python 3.10 and install PyTorch for your CUDA runtime before installing the package. The accepted inference runtime used PyTorch 2.5.1 with CUDA 12.4, MONAI 1.6.0, Mamba 2.2.4, and Ultralytics 8.4.208 at the revision listed in the [third-party notices](THIRD_PARTY_NOTICES.md).

```bash
python -m pip install -e '.[test]'
CUDA_VISIBLE_DEVICES='' python -m pytest -q
```

CT preparation, scoring and attribution rendering support CPU. The E0–E3 training and frozen feature paths require BF16-capable CUDA and the matching encoder dependencies listed in the third-party notices. Install these separately according to upstream instructions and terms. Use a designated CUDA device.

## Frozen CT-RATE evaluation

Prepare access-approved, local publisher files through the [CT-RATE input procedure](examples/CT_RATE_INPUTS.md). It verifies the publisher's validation record set and selects the first eligible volume by filename for each of 1,304 patients. The prediction and scoring stages consume the same case and label index.

Use a local copy of [the asset-manifest example](examples/assets.example.json) and replace paths and hashes with your trusted artifacts. Paths resolve relative to that manifest. Each seed requires four EMA checkpoints, four train-only standardizers, and its fitted M2_FULL checkpoint. The loader validates SHA-256 before deserializing. PyTorch checkpoints can contain executable pickle data. Use only checkpoints from a trusted source.

```bash
python -m pulmoroute.inference --cases local/inputs/cases.csv \
  --assets local/assets.json --output local/predictions --device cuda:0

python -m pulmoroute.scoring --reference local/inputs/reference.npz \
  --predictions-dir local/predictions --output local/scores
```

The default seeds are 40, 45, …, 90. Use `--seeds` in both commands for an explicit subset. The scorer reports per-label and macro AUROC, average precision (AP, also called AUPRC in the study), and F1 with the fixed probability threshold 0.50. For a matched second set of predictions, supply `--compare-dir` and `--compare-model`. The resulting intervals summarize variation across paired seeds on the fixed set of cases.

## Train and render

See [TRAINING.md](TRAINING.md) for the CT view and feature caches, encoder and M2_FULL training, and checkpoint recovery.

For an authorized case, run frozen inference with `--case-id`, a single `--seeds` value, and `--attribution-label` from the 18 frozen targets to save `attribution.npz` in a dedicated private output directory. Render with

```bash
python -m pulmoroute.attribution local/case/attribution.npz local/case/overlay.png
```

The renderer selects the brighter axial plane in native RAS space and keeps the original field of view. The blue-to-red scale shows lower-to-higher positive contributions to the selected classification logit. It uses up to ten valid positive queries, a display floor of 0.02, gamma 0.5, and maximum opacity 0.72. The display floor is independent of the F1 threshold. The heatmap describes case-classification support at the query scale. Keep the evidence archive, predictions, and images in an authorized local directory.
