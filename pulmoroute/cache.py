"""Prepare registered local CT training views or frozen query features."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from .constants import CASE_FIELDS, EXPERTS
from .geometry import prepare_ct, read_ct
from .inference import configure_cuda, encode_queries, load_assets, load_encoder, read_cases, view_batches
from .output import local_output


def iter_ct(manifest, cases):
    for row in cases:
        raw, affine = read_ct(manifest.parent / row["ct_path"], row["ct_sha256"])
        yield prepare_ct(raw, affine)


def cache_views(manifest, cases, output):
    if any(row.get("split") != "train" for row in cases):
        raise ValueError("The views cache requires split=train on every input case")
    with local_output(output / "train_views.jsonl", "w") as index:
        for position, ct in enumerate(iter_ct(manifest, cases), 1):
            array = output / f"views_{position:06d}.npy"
            metadata = array.with_suffix(".json")
            with local_output(array, "wb") as stream:
                np.save(stream, ct.intensity, allow_pickle=False)
            with local_output(metadata, "w") as stream:
                json.dump(ct.meta, stream)
            record = {
                "hu": array.name, "geometry": metadata.name, "split": "train",
                "hu_sha256": hashlib.sha256(array.read_bytes()).hexdigest(),
                "geometry_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
            }
            index.write(json.dumps(record) + "\n")


def cache_features(args, cases, output):
    import torch

    device = configure_cuda(args.device)
    entry = load_assets(args.assets, [args.seed])[args.seed]
    encoders = [load_encoder(args.assets.parent, entry["encoders"][expert]["checkpoint"],
                             expert, args.seed, device) for expert in EXPERTS]
    n = len(cases)
    specifications = {
        "features": (np.float16, (n, 4, 256, 256)),
        "mask": (np.bool_, (n, 4, 256)),
        "geometry": (np.float32, (n, 256, 6)),
    }
    with ExitStack() as stack, torch.inference_mode():
        arrays = {}
        for name, (dtype, shape) in specifications.items():
            path = output / f"{name}.npy"
            array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
            path.chmod(0o600)
            stack.callback(array.flush)
            arrays[name] = array
        stream = stack.enter_context(local_output(output / "case_order.csv", "w"))
        writer = csv.DictWriter(stream, CASE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for position, (row, ct) in enumerate(zip(cases, iter_ct(args.cases, cases))):
            batches = view_batches(ct, device)
            for expert, encoder in enumerate(encoders):
                arrays["features"][position, expert] = encode_queries(encoder, batches, device).cpu().numpy()
            arrays["mask"][position] = ct.valid[None]
            arrays["geometry"][position] = ct.geometry
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    views = commands.add_parser("views")
    features = commands.add_parser("features")
    for subcommand in (views, features):
        subcommand.add_argument("--cases", type=Path, required=True)
        subcommand.add_argument("--output", type=Path, required=True)
    features.add_argument("--assets", type=Path, required=True)
    features.add_argument("--seed", type=int, required=True)
    features.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cases = read_cases(args.cases)
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(mkdtemp(prefix=".pulmoroute-cache-", dir=args.output.parent))
    try:
        if args.command == "views":
            cache_views(args.cases, cases, workspace)
        else:
            cache_features(args, cases, workspace)
        os.rename(workspace, args.output)
    finally:
        if workspace.exists():
            shutil.rmtree(workspace)


if __name__ == "__main__":
    main()
