"""Run the frozen four-expert model on a local, hash-registered CT manifest."""

import argparse
import csv
import io
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .constants import CASE_FIELDS, EXPERTS, LABELS, MODEL, SEEDS
from .geometry import checked_bytes, prepare_ct, queries, read_ct
from .output import local_output, private_directory

CASE_COLUMNS = (*CASE_FIELDS, "ct_path", "ct_sha256")


def read_cases(manifest):
    with manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not set(CASE_COLUMNS).issubset(reader.fieldnames or []):
            raise ValueError(f"Case manifest requires {', '.join(CASE_COLUMNS)}")
        rows = list(reader)
    if not rows or any(not row.get(k) for row in rows for k in CASE_COLUMNS):
        raise ValueError("The case manifest contains empty fields or no cases")
    for key in ("case_id", "source_volume_name"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate {key} in case manifest")
    return rows


def asset_bytes(root, record):
    if set(record) != {"path", "sha256"}:
        raise ValueError("Asset records require path and sha256")
    return checked_bytes(root / record["path"], record["sha256"])


def load_assets(manifest, seeds):
    document = json.loads(manifest.read_text(encoding="utf-8"))
    if document["model"] != MODEL:
        raise ValueError(f"Expected {MODEL} in asset manifest")
    records = [document["seeds"][str(seed)] for seed in seeds]
    for record in records:
        if set(record["encoders"]) != set(EXPERTS):
            raise ValueError("A seed must provide all four encoders")
    return dict(zip(seeds, records))


def configure_cuda(device):
    import torch

    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Frozen encoder inference requires a CUDA device")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The frozen encoder protocol requires CUDA BF16")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    return device


def checkpoint_state(root, asset):
    import torch

    payload = asset_bytes(root, asset)
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)["model"]


def load_encoder(root, asset, expert, seed, device):
    from .models import Encoder

    encoder = Encoder(expert, seed)
    state = checkpoint_state(root, asset)
    teacher = {key.removeprefix("teacher."): value for key, value in state.items()
               if key.startswith("teacher.")}
    encoder.load_state_dict(teacher, strict=True)
    return encoder.eval().requires_grad_(False).to(device)


def load_head(manifest_root, record, seed, device):
    import torch

    from .models import Fusion

    encoders, norms = [], []
    for expert in EXPERTS:
        spec = record["encoders"][expert]
        encoders.append(load_encoder(manifest_root, spec["checkpoint"], expert, seed, device))
        with np.load(io.BytesIO(asset_bytes(manifest_root, spec["normalization"])),
                     allow_pickle=False) as archive:
            mean, std = archive["mean"], archive["std"]
        if (mean.shape != (256,) or std.shape != (256,) or not np.isfinite(mean).all()
                or not np.isfinite(std).all() or not (std > 0).all()):
            raise ValueError("Invalid train-only feature normalization")
        norms.append(tuple(torch.as_tensor(item, device=device) for item in (mean, std)))

    head = Fusion(MODEL, seed)
    head.load_state_dict(checkpoint_state(manifest_root, record["fusion"]), strict=True)
    return encoders, norms, head.eval().requires_grad_(False).to(device)


def view_batches(ct, device):
    import torch

    batches = []
    for start in range(0, 17, 8):
        indices = range(start, min(start + 8, 17))
        x = torch.from_numpy(ct.input_batch(indices)).pin_memory().to(device, non_blocking=True)
        batches.append((indices, x))
    return batches


def encode_queries(encoder, batches, device):
    import torch
    from torch.nn import functional as F

    grid = torch.tensor(queries(True)[:, ::-1].copy(), device=device).reshape(1, 12, 1, 1, 3)
    tokens = []
    for indices, x in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            field = encoder(x)
        field = F.layer_norm(field.movedim(1, -1).float(), (256,)).movedim(-1, 1)
        for j, index in enumerate(indices):
            if index == 0:
                query = field[j].flatten(1).T
            else:
                query = F.grid_sample(field[j:j + 1], grid, mode="bilinear",
                                      padding_mode="border", align_corners=False)[0, :, :, 0, 0].T
            tokens.append(query.half())
    output = torch.cat(tokens)
    if output.shape != (256, 256) or not torch.isfinite(output).all():
        raise ValueError("Invalid frozen query features")
    return output


def predict(ct, batches, session, device, explain):
    import torch

    encoders, norms, head = session
    mask = torch.as_tensor(ct.valid, device=device)[None, None].expand(1, len(EXPERTS), -1)
    geometry = torch.as_tensor(ct.geometry, device=device)[None]
    normalized = []
    for encoder, (mean, std) in zip(encoders, norms):
        query = encode_queries(encoder, batches, device)
        normalized.append(((query.float() - mean) / std).half())
    out = head(torch.stack(normalized)[None].float(), mask, geometry, explain=explain)
    probability = out["probability"][0].cpu().numpy()
    if probability.shape != (len(LABELS),) or not np.isfinite(probability).all():
        raise ValueError("Invalid frozen head probability")
    return probability, out


def run(args):
    import torch

    cases = read_cases(args.cases)
    if args.case_id:
        cases = [row for row in cases if row["case_id"] == args.case_id]
        if not cases:
            raise ValueError("Requested case is absent from the manifest")
    if args.attribution_label and (not args.case_id or len(args.seeds) != 1):
        raise ValueError("Attribution export requires one explicitly selected case and one seed")
    records = load_assets(args.assets, args.seeds)
    device = configure_cuda(args.device)
    sessions = {seed: load_head(args.assets.parent, entry, seed, device) for seed, entry in records.items()}
    private_directory(args.output)
    with torch.inference_mode(), ExitStack() as stack:
        writers = {}
        for seed in args.seeds:
            stream = stack.enter_context(local_output(args.output / f"predictions_seed{seed}.csv", "w"))
            writer = csv.writer(stream)
            writer.writerow([*CASE_FIELDS, *LABELS])
            writers[seed] = writer
        for row in cases:
            raw, affine = read_ct(args.cases.parent / row["ct_path"], row["ct_sha256"])
            ct = prepare_ct(raw, affine)
            batches = view_batches(ct, device)
            for seed, session in sessions.items():
                probability, out = predict(ct, batches, session, device, bool(args.attribution_label))
                writers[seed].writerow([*(row[k] for k in CASE_FIELDS), *map(float, probability)])
                if args.attribution_label:
                    from .attribution import query_contributions

                    attention = out["attention"].cpu().numpy()
                    local = out["local_scores"].cpu().numpy()
                    head = session[2].head
                    contributions = query_contributions(
                        attention, local, head.output_scale.cpu().numpy(), head.output_bias.cpu().numpy(),
                        out["logits"].cpu().numpy(),
                    )
                    target = LABELS.index(args.attribution_label)
                    with local_output(args.output / "attribution.npz", "wb") as stream:
                        np.savez_compressed(
                            stream, native=raw, source_affine=affine,
                            view_affines_RAS=ct.meta["view_affines_RAS"],
                            center_RAS_mm=ct.centers, valid=ct.valid,
                            contribution=contributions[0, :, target],
                            label=args.attribution_label, seed=seed,
                        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--case-id")
    parser.add_argument("--attribution-label", choices=LABELS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    run(args)


if __name__ == "__main__":
    main()
