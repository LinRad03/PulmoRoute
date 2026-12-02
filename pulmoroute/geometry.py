"""Registered native RAS resampling and query grid."""

import gzip
import hashlib
import itertools
import re
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, label


def local_centers(raw, affine):
    step = np.maximum(1, np.array(raw.shape) // 64)
    coarse = raw[::step[0], ::step[1], ::step[2]]
    components, count = label((coarse > -600) & (coarse < 4000))
    locations = np.empty((0, 3))
    if count:
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        locations = np.argwhere(components == sizes.argmax())
    if len(locations) < 100:
        lo, hi = np.zeros(3), np.array(raw.shape) - 1
    else:
        lo = locations.min(0) * step
        hi = np.minimum((locations.max(0) + 1) * step, np.array(raw.shape) - 1)
    ras = nib.affines.apply_affine(affine, np.array(list(itertools.product(*zip(lo, hi)))))
    lower, upper = ras.min(0), ras.max(0)
    pool = np.array(list(itertools.product([0.22, 0.5, 0.78], [0.35, 0.65], [0.15, 0.38, 0.62, 0.85])))
    indices = [int(np.argmin(((pool - 0.5) ** 2).sum(1)))]
    for _ in range(15):
        distance = ((pool[:, None] - pool[indices][None]) ** 2).sum(-1).min(1)
        distance[indices] = -1
        indices.append(int(distance.argmax()))
    centers = lower + pool[indices] * (upper - lower)
    native = nib.affines.apply_affine(np.linalg.inv(affine), centers)
    axis = int(abs(affine[2, :3]).argmax())
    native[:, axis] = native[:, axis].round()
    return nib.affines.apply_affine(affine, native)



def checked_bytes(path, expected_sha):
    if not isinstance(expected_sha, str) or not re.fullmatch("[a-f0-9]{64}", expected_sha):
        raise ValueError("A SHA-256 digest must have 64 lowercase hexadecimal characters")
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return payload


def read_ct(path, sha256):
    payload = checked_bytes(path, sha256)
    if payload.startswith(b"\x1f\x8b"):
        payload = gzip.decompress(payload)
    sizes = [int.from_bytes(payload[:4], endian) for endian in ("little", "big")]
    image = (nib.Nifti2Image if 540 in sizes else nib.Nifti1Image).from_bytes(payload)
    raw = np.asarray(image.dataobj, dtype=np.float32)
    return raw, np.asarray(image.affine)


def queries(local):
    axes = ([-0.25, 0.25], [-0.25, 0.25], [-0.5, 0, 0.5]) if local else (
        [-0.75, -0.25, 0.25, 0.75],
    ) * 3
    return np.array(list(itertools.product(*axes)), dtype=np.float32)


def coordinate_channels(meta, index):
    affine = np.array(meta["view_affines_RAS"][index])
    origin = np.array(meta["CT_origin_RAS"])
    matrix = affine[:3, :3]
    if not np.array_equal(np.diag(np.diag(matrix)), matrix):
        grid = np.stack(np.meshgrid(*[np.arange(64, dtype=np.float32)] * 3, indexing="ij"))
        ras = np.einsum("ij,jxyz->ixyz", matrix, grid) + affine[:3, 3, None, None, None]
        return ((ras - origin[:, None, None, None]) / 200).astype(np.float32)
    result = np.empty((3, 64, 64, 64), dtype=np.float32)
    for axis in range(3):
        shape = [1, 1, 1]
        shape[axis] = 64
        line = (affine[axis, axis] * np.arange(64, dtype=np.float64) + affine[axis, 3] - origin[axis]) / 200
        result[axis] = line.astype(np.float32).reshape(shape)
    return result


@dataclass
class PreparedCT:
    intensity: np.ndarray
    geometry: np.ndarray
    centers: np.ndarray
    valid: np.ndarray
    meta: dict

    def input_batch(self, indices):
        return np.stack([
            np.concatenate([self.intensity[i].astype(np.float32)[None], coordinate_channels(self.meta, i)])
            for i in indices
        ])


def prepare_ct(raw, affine):
    if raw.ndim != 3 or raw.nbytes > 3 * 2**30 or not np.isfinite(raw).all():
        raise ValueError("Invalid 3D CT")
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Invalid CT affine")
    inverse = np.linalg.inv(affine)
    origin = nib.affines.apply_affine(affine, (np.array(raw.shape) - 1) / 2)
    bounds = nib.affines.apply_affine(
        affine, np.array(list(itertools.product(*[(-0.5, size - 0.5) for size in raw.shape]))))
    lower, upper = bounds.min(0), bounds.max(0)
    global_view = np.diag([*((upper - lower) / 64), 1.0])
    global_view[:3, 3] = lower + (upper - lower) / 128
    views = [global_view]
    for index, center in enumerate(local_centers(raw, affine)):
        spacing = (48 if index % 2 == 0 else 64) / 64
        view = np.diag([spacing, spacing, spacing, 1.0])
        view[:3, 3] = center - 31.5 * spacing
        views.append(view)
    intensity, scales, centers = [], [], []
    for index, view in enumerate(views):
        transform = inverse @ view
        hu = affine_transform(raw, transform[:3, :3], transform[:3, 3], output_shape=(64, 64, 64),
                              order=1, prefilter=False, mode="grid-constant", cval=-1000)
        intensity.append(np.clip((hu + 1000) / 1400, 0, 1).astype(np.float16))
        size = np.linalg.norm(view[:3, :3], axis=0) * 64
        vox = (queries(index > 0) + 1) * 32 - 0.5
        centers.append(vox @ view[:3, :3].T + view[:3, 3])
        scales.append(np.tile(np.log(np.maximum(size, 1) / 64), (len(vox), 1)))
    cubes = np.stack(intensity)
    if not np.isfinite(cubes).all() or float(cubes[0].std(dtype=np.float32)) <= 1e-3:
        raise ValueError("Invalid registered HU input")
    xyz = np.concatenate(centers)
    native = xyz @ inverse[:3, :3].T + inverse[:3, 3]
    valid = ((native >= -0.5) & (native <= np.array(raw.shape) - 0.5)).all(1)
    if len(xyz) != 256 or not valid.any():
        raise ValueError("Invalid query geometry")
    xyz = xyz.astype(np.float32)
    geometry = np.concatenate([(xyz - origin) / 200, np.concatenate(scales)], axis=1).astype(np.float32)
    meta = {"view_affines_RAS": np.stack(views).tolist(), "CT_origin_RAS": origin.tolist(),
            "source_CT_affine_RAS": affine.tolist(), "source_shape": list(raw.shape)}
    return PreparedCT(cubes, geometry, xyz, valid, meta)
