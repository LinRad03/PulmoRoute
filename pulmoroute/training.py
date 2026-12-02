"""Single-device training entry points for the four-expert PulmoRoute protocol."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from .constants import EXPERTS, LABELS, SEEDS
from .geometry import coordinate_channels


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def exclusive_output(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("another trainer is using this output directory") from error
        yield


@contextmanager
def atomic_output(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def configure(seed, device_name, deterministic_algorithms):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(device_name)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("use cpu, cuda, or an explicit cuda:N device")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
        device = torch.device("cuda", torch.cuda.current_device())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(deterministic_algorithms)
    return device


def save_checkpoint(path, model, optimizer, config, device, **extra):
    algorithm, keys, position, gaussian, cached = np.random.get_state()
    rng = {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, gaussian, cached),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(device)
    with atomic_output(path) as stream:
        torch.save(
            dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=config, rng=rng, **extra),
            stream,
        )


def load_checkpoint(path, model, optimizer, config, device, resume):
    if not resume:
        if path.exists():
            raise ValueError(f"{path.name} already exists. Use --resume or a fresh output directory.")
        return {}
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["config"] != config:
        raise ValueError("training options, code, or input hashes differ from the checkpoint")
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    rng = checkpoint["rng"]
    random.setstate(rng["python"])
    algorithm, keys, position, gaussian, cached = rng["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)
    return checkpoint


def config_identity(args, device, **values):
    package = Path(__file__).parent
    return {
        **values,
        "seed": args.seed,
        "device_type": device.type,
        "torch": str(torch.__version__),
        "code_sha256": {
            name: file_sha256(package / name)
            for name in ("training.py", "models.py", "mamba_backbones.py", "geometry.py", "constants.py")
        },
    }


def case_manifest(path):
    cases = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split", "train") != "train":
                raise ValueError("encoder manifest must contain training cases only")
            hu, geometry = (path.parent / row[name] for name in ("hu", "geometry"))
            paths = (hu.resolve(strict=True), geometry.resolve(strict=True))
            expected = (row.get("hu_sha256"), row.get("geometry_sha256"))
            cases.append((paths, expected))
    if len(cases) < 2 or len({paths[0] for paths, _ in cases}) != len(cases):
        raise ValueError("provide at least two distinct training volumes")
    return cases


def augmented_view(case, seed, step, slot, local, checked):
    (hu_path, metadata), expected = case
    for path, digest in zip((hu_path, metadata), expected):
        if digest and (path, digest) not in checked:
            if file_sha256(path) != digest:
                raise ValueError(f"case input SHA-256 mismatch for {path.name}")
            checked.add((path, digest))
    rng = np.random.RandomState(seed * 100003 + step * 1009 + slot)
    index = int(rng.randint(1, 17)) if local else 0
    hu = np.load(hu_path, mmap_mode="r", allow_pickle=False)
    if hu.shape != (17, 64, 64, 64) or hu.dtype not in (np.float16, np.float32):
        raise ValueError("HU cubes must be float16 or float32 with shape [17,64,64,64]")
    cube = hu[index].astype(np.float32)
    if not np.isfinite(cube).all() or cube.min() < 0 or cube.max() > 1:
        raise ValueError("HU cubes must be finite and normalized to [0,1]")
    geometry = json.loads(metadata.read_text(encoding="utf-8"))
    affines = np.asarray(geometry["view_affines_RAS"], dtype=np.float64)
    origin = np.asarray(geometry["CT_origin_RAS"], dtype=np.float64)
    if affines.shape != (17, 4, 4) or origin.shape != (3,) or not (
        np.isfinite(affines).all() and np.isfinite(origin).all()
    ):
        raise ValueError("expected finite RAS affine matrices [17,4,4] and a CT origin [3]")
    features = np.concatenate((cube[None], coordinate_channels(geometry, index)))
    features = np.rot90(features, int(rng.randint(4)), axes=(1, 2))
    for axis in (1, 2, 3):
        if rng.rand() < 0.5:
            features = np.flip(features, axis=axis)
    features = np.ascontiguousarray(features)
    features[0] = np.clip(features[0] + rng.normal(0, 0.01, cube.shape).astype(np.float32), 0, 1)
    return features


def train_encoder(args):
    if not args.device.startswith("cuda") or args.steps < 1:
        raise ValueError("encoder training requires CUDA and at least one update")
    device = configure(args.seed, args.device, deterministic_algorithms=False)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("encoder training requires BF16 CUDA support")
    from .models import CommonJEPA, make_mask

    cases = case_manifest(args.manifest)
    config = config_identity(
        args, device, phase="encoder", expert=args.expert, steps=args.steps,
        manifest_sha256=file_sha256(args.manifest),
    )
    model = CommonJEPA(args.expert, args.seed).to(device)
    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            group = decay if parameter.ndim >= 2 and not getattr(parameter, "_no_weight_decay", False) else no_decay
            group.append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 1e-4}, {"params": no_decay, "weight_decay": 0}],
        lr=2e-4,
    )
    rng = np.random.RandomState(args.seed)
    order = np.concatenate([rng.permutation(len(cases)) for _ in range(math.ceil(args.steps * 16 / len(cases)))])
    path = args.output / "latest.pt"
    checked = set()
    with exclusive_output(args.output):
        checkpoint = load_checkpoint(path, model, optimizer, config, device, args.resume)
        start = checkpoint.get("successful_updates", 0)
        del checkpoint
        model.train()
        for step in range(start, args.steps):
            indices = order[step * 16:(step + 1) * 16]
            lr = (
                2e-4 * (step + 1) / 100 if step < 100
                else 1e-6 + (2e-4 - 1e-6) * 0.5 * (1 + math.cos(math.pi * (step - 100) / 2480))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for offset in range(0, 16, 2):
                for local in (False, True):
                    batch = np.stack([
                        augmented_view(cases[indices[slot]], args.seed, step, slot, local, checked)
                        for slot in (offset, offset + 1)
                    ])
                    images = torch.from_numpy(batch).to(device)
                    mask, _ = make_mask(2, args.seed, step, offset * 2 + int(local), device=device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss, _ = model(images, mask)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("non-finite JEPA loss")
                    (loss / 16).backward()
                    loss_sum += float(loss.detach()) / 16
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            if not grad > 0:
                raise FloatingPointError("zero encoder gradient")
            optimizer.step()
            model.ema(0.996)
            print(json.dumps({"update": step + 1, "loss": loss_sum, "lr": lr}), flush=True)
            if (step + 1) % 100 == 0 or step + 1 == args.steps:
                save_checkpoint(
                    path, model, optimizer, config, device, successful_updates=step + 1,
                    seed=args.seed, expert=args.expert, pretrained_weights_loaded=False,
                )


def training_targets(path, n):
    with np.load(path, allow_pickle=False) as data:
        labels, valid, indices, groups = (data[key] for key in ("labels", "valid", "train_indices", "patient_groups"))
    if labels.shape != (n, len(LABELS)) or valid.shape != labels.shape or valid.dtype != np.bool_:
        raise ValueError("labels and boolean valid mask must both have shape [N,18]")
    if indices.ndim != 1 or indices.dtype.kind not in "iu" or len(indices) == 0:
        raise ValueError("train_indices must be a non-empty integer vector")
    if (indices < 0).any() or (indices >= n).any() or len(np.unique(indices)) != len(indices):
        raise ValueError("train_indices must be unique in-range indices")
    if groups.shape != (n,) or groups.dtype.kind not in "USiu":
        raise ValueError("patient_groups must be a vector of strings or integers")
    if groups.dtype.kind in "US" and (np.char.str_len(groups[indices].astype(str)) == 0).any():
        raise ValueError("training patient groups must be present")
    if not np.isin(labels[valid], [0, 1]).all() or not valid[indices].any(axis=1).all():
        raise ValueError("valid labels must be binary and every training case needs a valid label")
    labels = np.where(valid, labels, 0).astype(np.float32)
    _, group_index, counts = np.unique(groups[indices], return_inverse=True, return_counts=True)
    patient_weights = 1 / counts[group_index]
    observed = (valid[indices] * patient_weights[:, None]).sum(0)
    positive = (labels[indices] * patient_weights[:, None]).sum(0)
    if (positive == 0).any() or (positive == observed).any():
        raise ValueError("each label needs positive and negative training examples")
    classes = np.stack([observed / (2 * (observed - positive)), observed / (2 * positive)], axis=1)
    cases = patient_weights * len(indices) / patient_weights.sum()
    return labels[indices], valid[indices], indices, classes.astype(np.float32), cases.astype(np.float32)


def feature_normalizers(features, mask, indices):
    shape = (len(EXPERTS), 256)
    sums, squares, counts = np.zeros(shape), np.zeros(shape), np.zeros(len(EXPERTS), dtype=np.int64)
    for start in range(0, len(indices), 128):
        batch = indices[start:start + 128]
        for expert in range(len(EXPERTS)):
            values = features[batch, expert].astype(np.float32)
            if not np.isfinite(values).all():
                raise ValueError("non-finite features in the training cache")
            selected = values[mask[batch, expert]]
            sums[expert] += selected.sum(0, dtype=np.float64)
            squares[expert] += (selected.astype(np.float64) ** 2).sum(0)
            counts[expert] += len(selected)
    if (counts == 0).any():
        raise ValueError("every expert needs valid training tokens")
    average = sums / counts[:, None]
    std = np.sqrt(np.maximum(squares / counts[:, None] - average ** 2, 1e-8))
    return average.astype(np.float32), std.astype(np.float32), counts


def train_fusion(args):
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    device = configure(args.seed, args.device, deterministic_algorithms=True)
    from .models import Fusion

    paths = {filename: args.inputs / filename for filename in ("features.npy", "mask.npy", "geometry.npy", "targets.npz")}
    features, mask, geometry = (np.load(paths[name], mmap_mode="r", allow_pickle=False) for name in (
        "features.npy", "mask.npy", "geometry.npy",
    ))
    n = len(features)
    if features.shape != (n, len(EXPERTS), 256, 256) or features.dtype not in (np.float16, np.float32):
        raise ValueError("features must be float16 or float32 with shape [N,4,256,256]")
    if mask.shape != (n, len(EXPERTS), 256) or mask.dtype != np.bool_:
        raise ValueError("mask must be boolean with shape [N,4,256]")
    if geometry.shape != (n, 256, 6) or geometry.dtype.kind != "f":
        raise ValueError("geometry must be floating point with shape [N,256,6]")
    y, valid, indices, class_weights, case_weights = training_targets(paths["targets.npz"], n)
    config = config_identity(
        args, device, phase="fusion", epochs=args.epochs, batch_size=args.batch_size,
        input_sha256={filename: file_sha256(path) for filename, path in paths.items()},
    )
    model = Fusion("M2_FULL", args.seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    sampler = torch.Generator().manual_seed(args.seed)
    path = args.output / "last.pt"
    with exclusive_output(args.output):
        checkpoint = load_checkpoint(path, model, optimizer, config, device, args.resume)
        start, updates = checkpoint.get("next_epoch", 0), checkpoint.get("successful_updates", 0)
        collapsed, balance = checkpoint.get("collapsed", 0), checkpoint.get("balance", False)
        if checkpoint:
            sampler.set_state(checkpoint["sampler_rng"])
            schedule.load_state_dict(checkpoint["scheduler"])
        del checkpoint

        average, std, counts = feature_normalizers(features, mask, indices)
        normalization = args.output / "normalization"
        normalization.mkdir(exist_ok=True)
        for i, expert in enumerate(EXPERTS):
            with atomic_output(normalization / f"{expert}_s{args.seed}.npz") as stream:
                np.savez(stream, mean=average[i], std=std[i], training_tokens=counts[i])
        mean = torch.as_tensor(average[None, :, None], device=device)
        scale = torch.as_tensor(std[None, :, None], device=device)
        classes = torch.as_tensor(class_weights, device=device)
        for epoch in range(start, args.epochs):
            order = torch.randperm(len(indices), generator=sampler).numpy()
            usage = torch.zeros(len(EXPERTS), device=device)
            loss_sum = 0.0
            model.train()
            for start_index in range(0, len(order), args.batch_size):
                rows = order[start_index:start_index + args.batch_size]
                ids = indices[rows]
                valid_tokens = torch.as_tensor(mask[ids], device=device)
                positions = torch.as_tensor(geometry[ids], dtype=torch.float32, device=device)
                if not valid_tokens.any(dim=(1, 2)).all() or not torch.isfinite(positions).all():
                    raise ValueError("empty token bag or non-finite geometry in the training cache")
                tokens = torch.as_tensor(features[ids], dtype=torch.float32, device=device)
                tokens = ((tokens - mean) / scale).half().float()
                truth = torch.as_tensor(y[rows], device=device)
                available = torch.as_tensor(valid[rows], device=device)
                weights = torch.as_tensor(case_weights[rows], device=device)
                optimizer.zero_grad(set_to_none=True)
                out = model(tokens, valid_tokens, positions)
                bce = F.binary_cross_entropy_with_logits(out["logits"], truth, reduction="none")
                label_weights = torch.where(truth.bool(), classes[:, 1], classes[:, 0])
                per_case = (bce * label_weights * available).sum(1) / available.sum(1)
                loss = (per_case * weights).mean()
                union, gate = out["union"], out["gate"]
                expert_use = (gate * union[:, None]).sum((0, 2)) / union.sum()
                if balance:
                    entropy = -(expert_use.clamp_min(1e-12).log() * expert_use).sum()
                    loss = loss + 0.001 * F.relu(0.35 - entropy).square()
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite fusion loss")
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                if not grad > 0:
                    raise FloatingPointError("zero fusion gradient")
                optimizer.step()
                updates += 1
                usage += expert_use.detach() * len(ids)
                loss_sum += float(loss.detach())
            schedule.step()
            share = (usage / len(indices)).cpu().tolist()
            collapsed = collapsed + 1 if max(share) > 0.95 else 0
            balance = balance or collapsed >= 3
            save_checkpoint(
                path, model, optimizer, config, device, successful_updates=updates, next_epoch=epoch + 1,
                scheduler=schedule.state_dict(), sampler_rng=sampler.get_state(), collapsed=collapsed,
                balance=balance, seed=args.seed, encoder_updates=0,
            )
            print(json.dumps({
                "epoch": epoch + 1, "updates": updates, "expert_usage": share,
                "mean_loss": loss_sum / math.ceil(len(order) / args.batch_size),
            }), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    encoder = commands.add_parser("encoder", help="train a common-objective encoder from normalized CT cubes")
    encoder.add_argument("--expert", choices=EXPERTS, required=True)
    encoder.add_argument("--manifest", type=Path, required=True)
    encoder.add_argument("--steps", type=int, default=2580)
    encoder.set_defaults(run=train_encoder)
    fusion = commands.add_parser("fusion", help="fit M2_FULL from a frozen feature cache")
    fusion.add_argument("--inputs", type=Path, required=True)
    fusion.add_argument("--epochs", type=int, default=30)
    fusion.add_argument("--batch-size", type=int, default=64)
    fusion.set_defaults(run=train_fusion)
    for command in (encoder, fusion):
        command.add_argument("--seed", type=int, choices=SEEDS, required=True)
        command.add_argument("--device", default="cuda")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
