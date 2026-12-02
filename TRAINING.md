# Training the four-expert model

The training entry point accepts local inputs and writes checkpoints to an explicit output directory. Use a separate output directory for each expert and seed, and for each fusion fit. Install the CUDA runtime dependencies described in the README before training the encoders. The matched repeats use seeds 40, 45, …, 90.

## Encoder inputs

Use the original training-only case order for deterministic sampling. The optional view cache reads a CSV with `case_id,source_volume_name,patient_key,ct_path,ct_sha256,split` and requires `split=train` on every row.

```bash
python -m pulmoroute.cache views --cases local/train_cases.csv --output local/train_views
```

This creates `local/train_views/train_views.jsonl`. To use already accepted preprocessing, point the trainer at its equivalent JSONL manifest. Each line points to an uncompressed NumPy array and a geometry JSON file. Relative paths are resolved against the manifest directory. For example, one line can be

```json
{"hu": "cubes/volume1.npy", "geometry": "cubes/volume1.json", "split": "train"}
```

The `hu` array is float16 or float32 with shape `[17,64,64,64]`. Use the global physical CT view first, then the 16 local views in query order. Intensities are clipped to [−1000, 400] HU and mapped to [0, 1]. Geometry JSON supplies `view_affines_RAS` with shape `[17,4,4]` and `CT_origin_RAS` with shape `[3]`, in mm. For auditable inputs, record `hu_sha256` and `geometry_sha256` on each manifest line. The trainer checks those digests on first use and records the manifest digest in the checkpoint. Keep the inputs immutable throughout a run.

```bash
CUDA_VISIBLE_DEVICES=0 python -m pulmoroute.training encoder \
  --expert E0 --seed 40 --manifest local/train_views/train_views.jsonl --output outputs/E0_s40
```

Use E0, E1, E2 and E3 with the same manifest and seed. The defaults run 2,580 successful updates from random initialization, with an EMA teacher, BF16 CUDA compute and FP32 optimization. Each optimizer step draws 16 cases and includes one whole-volume and one sampled local view per case. Each forward pass holds two views. The physical coordinate channels rotate and flip with the image, and random masking acts on the intensity channel. Cases, views and masks are sampled from deterministic seed-based streams shared by the four experts. Encoder checkpoints use the `latest.pt` filename. The frozen encoder is the `teacher.*` substate of the checkpoint's `model` dictionary.

## Fusion inputs

Extract aligned frozen features using the seed-matched teacher checkpoints. The feature cache reads the checkpoint entries from the seed's `encoders` block in the asset manifest. For feature extraction, each expert entry needs only its checkpoint path and SHA-256. Fusion checkpoints and feature standardizers are added after fitting. The cache writes the three arrays below plus `case_order.csv`.

```bash
python -m pulmoroute.cache features --cases local/train_dev_cases.csv \
  --assets local/encoder_assets.json --seed 40 --output local/cached_s40
```

Build the target archive from authorized labels and select only the original training rows using `train_indices`. Use the exact case order recorded in the cache. Assemble the files below in one directory. Keep identical case and query order in every file. Expert order is E0, E1, E2, E3.

| File | Fields and dimensions |
| --- | --- |
| `features.npy` | Float array `[N,4,256,256]`. The last axes are spatial query and embedding dimension. Supply the cached query embeddings before feature standardization. |
| `mask.npy` | Boolean array `[N,4,256]`. True marks available expert/query tokens. |
| `geometry.npy` | Float array `[N,256,6]`. Use the same physical descriptors as frozen inference. |
| `targets.npz` | `labels` and boolean `valid` of shape `[N,18]`. Match the order in `pulmoroute.constants.LABELS`. Also provide unique integer `train_indices` and a one-dimensional, string or integer `patient_groups` array of length N. |

```bash
CUDA_VISIBLE_DEVICES=0 python -m pulmoroute.training fusion \
  --seed 40 --inputs local/cached_s40 --output outputs/M2_FULL_s40
```

The fit uses training-only feature means and standard deviations and class-balanced binary cross-entropy over valid labels. An inverse-volume loss weight gives each training patient the same total case weight. The head runs in FP32 with standardized features rounded to FP16 before the head. Defaults are 30 epochs and 64 cases per batch. The command writes `last.pt` and the four per-expert `normalization/E*_s40.npz` files. `--device cpu` is available for small fusion checks. Use a designated GPU for training.

Both commands support `--resume` with the same configuration and inputs. Encoder checkpoints are updated at the end and every 100 updates. Fusion checkpoints are updated after every completed epoch. Checkpoints contain model and optimizer state, RNG state and input provenance. Preserve the checkpoint and normalization files together for evaluation. Point evaluation at the trained checkpoints explicitly.

The reference fit used 20,628 CT-RATE training volumes from 17,089 patient groups. With the default batch size and epoch count, this gives 9,690 fusion updates. Exact historical encoder retraining requires the original cached preprocessing views and geometry, the original patient splits and case order, and the recorded CUDA environment. The portable `cache views` command regenerates views using the released raw-CT geometry. Refit outcomes depend on the input bytes and environment. The hosted source does not contain dataset contents or the historical fitted assets.
