"""Render an axial view of the frozen classifier's positive query contributions.

The CLI reads a local, non-pickled NPZ with ``native`` (3-D CT in HU),
``source_affine`` (4×4 voxel-to-RAS affine), ``view_affines_RAS`` (17×4×4),
``center_RAS_mm`` (256×3), ``valid`` (256 boolean flags), and ``contribution``
(256 signed logit contributions for one label). The output is a local PNG.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from .output import local_output, private_directory


DISPLAY_FLOOR = 0.02
DISPLAY_GAMMA = 0.5
MAX_OPACITY = 0.72
TOP_K = 10
WINDOW_LOW_HU = -1350
WINDOW_WIDTH_HU = 1500
MAX_DISPLAY_SIDE = 404
COLOR_STOPS = np.array([0, 0.10, 0.18, 0.25, 0.32, 0.40, 0.66, 1])
COLOR_RGB = np.array([
    [38, 104, 218], [46, 113, 235], [61, 113, 228], [111, 101, 204],
    [199, 75, 77], [235, 69, 56], [249, 57, 43], [255, 40, 33],
])


def query_contributions(attention, local_scores, output_scale, output_bias, logits=None):
    """Return signed contributions given batch × query × label head outputs.

    The classification logit is the query sum plus the label bias. Pass the
    recorded logit to check that the captured terms reproduce it.
    """
    attention, local_scores = np.asarray(attention), np.asarray(local_scores)
    if attention.ndim != 3 or attention.shape != local_scores.shape:
        raise ValueError("Expected attention and local scores with shape (batch, query, label)")
    contribution = attention * local_scores * np.asarray(output_scale)
    if not np.isfinite(contribution).all():
        raise ValueError("Query contributions must be finite")
    if logits is not None:
        reconstructed = contribution.sum(axis=1) + np.asarray(output_bias)
        np.testing.assert_allclose(reconstructed, logits, atol=2e-5, rtol=2e-5)
    return contribution


def query_supports(meta, centers):
    """Reconstruct the nominal pooled support bounds in RAS millimetres."""
    views = np.asarray(meta["view_affines_RAS"], dtype=np.float64)
    centers = np.asarray(centers)
    if views.shape != (17, 4, 4) or centers.shape != (256, 3):
        raise ValueError("Expected a global view, 16 local views, and 256 ordered query centers")
    if not np.isfinite(views).all() or not np.isfinite(centers).all():
        raise ValueError("View affines and query centers must be finite")

    global_grid = np.array(list(itertools.product(*([[-0.75, -0.25, 0.25, 0.75]] * 3))))
    local_grid = np.array(list(itertools.product([-0.25, 0.25], [-0.25, 0.25], [-0.5, 0, 0.5])))
    corner_indices = np.array(list(itertools.product([0, 1], repeat=3)))
    bounds, reconstructed = [], []
    for view, grid in zip(views, [global_grid, *([local_grid] * 16)]):
        linear, offset = view[:3, :3], view[:3, 3]
        reconstructed.extend(((grid + 1) * 32 - 0.5) @ linear.T + offset)
        cell = (grid + 1) * 2 - 0.5
        lower = np.floor(cell + 1e-8) * 16 - 0.5
        upper = (np.ceil(cell - 1e-8) + 1) * 16 - 0.5
        corners = lower[:, None, :] + (upper - lower)[:, None, :] * corner_indices
        ras = corners @ linear.T + offset
        bounds.extend(np.stack([ras.min(axis=1), ras.max(axis=1)], axis=1))
    np.testing.assert_allclose(reconstructed, centers, atol=1e-4, rtol=0)
    return np.array(bounds, dtype=np.float32)


def _taper(coords, lower, upper):
    width = upper - lower
    if width <= 0 or not np.isfinite(width):
        raise ValueError("Nominal support must have positive finite extent")
    distance = np.abs((2 * coords - upper - lower) / width)
    return np.where(distance < 1, 0.5 * (1 + np.cos(np.pi * distance)), 0)


def _native_xy(inverse, x, y):
    return tuple((a * x[None, :] + b * y[:, None] + offset).ravel()
                 for a, b, _, offset in inverse[:3])


def _eligible(native_xy, inverse, shape, z):
    valid = np.ones((len(z), len(native_xy[0])), dtype=bool)
    for axis, xy in enumerate(native_xy):
        index = xy[None, :] + inverse[axis, 2] * z[:, None]
        valid &= (index >= 0) & (index <= shape[axis] - 1)
    return valid


def _search_axis(low, high, anchors):
    samples = min(144, int(np.ceil((high - low) / 3.0)) + 1)
    anchors = anchors[(anchors >= low) & (anchors <= high)]
    return np.unique(np.r_[np.linspace(low, high, samples), anchors]), (high - low) / (samples - 1)


def _peak_on_grid(x, y, z, supports, values, inverse, shape):
    weights_xy = np.array([
        np.outer(_taper(y, low[1], high[1]), _taper(x, low[0], high[0])).ravel()
        for low, high in supports
    ], dtype=np.float32)
    weights_z = np.array([
        value * _taper(z, low[2], high[2])
        for (low, high), value in zip(supports, values)
    ], dtype=np.float32).T.copy()
    native_xy = _native_xy(inverse, x, y)
    best, best_score = None, 0.0
    for start in range(0, len(z), 16):
        slab = slice(start, start + 16)
        score = weights_z[slab] @ weights_xy
        score[~_eligible(native_xy, inverse, shape, z[slab])] = 0
        plane, pixel = np.unravel_index(np.argmax(score), score.shape)
        peak = score[plane, pixel]
        if peak > best_score:
            iy, ix = divmod(pixel, len(x))
            best, best_score = (x[ix], y[iy], z[start + plane]), peak
    if best is None:
        raise ValueError("No positive support overlaps the native CT search grid")
    return best


def _axial_field(x, y, z, supports, values):
    field = np.zeros((len(y), len(x)), dtype=np.float64)
    for (low, high), value in zip(supports, values):
        if low[2] < z < high[2]:
            x_weight = _taper(x, low[0], high[0])
            y_weight = _taper(y, low[1], high[1])
            z_weight = _taper(z, low[2], high[2])
            field += value * z_weight * np.outer(y_weight, x_weight)
    return field


def render_axial(native, affine, view_affines, centers, valid, contributions):
    """Return matched grayscale and BlueRed RGB images plus axial peak metadata.

    The radiological RAS plane spans the original field of view. Blue and red
    encode lower and higher positive contributions to the class logit. Scores
    use a common display scale across cases, and the CT stays visible below
    the display floor. The image has no dependency on the 0.50 F1 threshold.
    """
    native = np.asarray(native, dtype=np.float32)
    affine = np.asarray(affine, dtype=np.float64)
    centers, valid, contributions = map(np.asarray, (centers, valid, contributions))
    if native.ndim != 3 or min(native.shape) < 2 or not np.isfinite(native).all():
        raise ValueError("Expected a finite 3-D native CT with at least two voxels per axis")
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Expected a finite 4×4 voxel-to-RAS affine")
    if valid.shape != (256,) or valid.dtype != np.bool_ or contributions.shape != (256,):
        raise ValueError("Expected ordered length-256 contribution and boolean validity arrays")
    if not np.isfinite(contributions).all():
        raise ValueError("Expected finite contributions")

    nominal = query_supports({"view_affines_RAS": view_affines}, centers)
    order = np.flatnonzero(valid & (contributions > 0))
    if not len(order):
        raise ValueError("No valid query contributed positively")
    order = order[np.argsort(-contributions[order], kind="stable")[:TOP_K]]
    supports, weights, anchors = nominal[order], contributions[order], centers[order]
    corners = np.array(list(itertools.product(*[(-0.5, size - 0.5) for size in native.shape])))
    corners_ras = corners @ affine[:3, :3].T + affine[:3, 3]
    low, high = corners_ras.min(axis=0), corners_ras.max(axis=0)
    inverse = np.linalg.inv(affine)
    search_low = np.maximum(low, supports[:, 0].min(axis=0))
    search_high = np.minimum(high, supports[:, 1].max(axis=0))
    if np.any(search_high <= search_low):
        raise ValueError("The positive query supports lie outside the source CT envelope")
    grids, steps = zip(*(_search_axis(lo, hi, anchors[:, j])
                       for j, (lo, hi) in enumerate(zip(search_low, search_high))))
    coarse = _peak_on_grid(*grids, supports, weights, inverse, native.shape)
    grids = [np.unique(np.clip(center + step * np.linspace(-1, 1, 9), lo, hi))
             for center, step, lo, hi in zip(coarse, steps, search_low, search_high)]
    refined = _peak_on_grid(*grids, supports, weights, inverse, native.shape)

    extent = high[:2] - low[:2]
    width, height = np.maximum(np.rint(MAX_DISPLAY_SIDE * extent / extent.max()).astype(int), 2)
    x, y = np.linspace(high[0], low[0], width), np.linspace(high[1], low[1], height)
    native_xy = _native_xy(inverse, x, y)
    original_z = float(anchors[0, 2])
    candidate_planes = dict.fromkeys([float(refined[2]), float(coarse[2]), original_z])
    for z in candidate_planes:
        field = _axial_field(x, y, z, supports, weights)
        keep = _eligible(native_xy, inverse, native.shape, np.array([z])).reshape(field.shape)
        candidate_planes[z] = np.where(keep, field, 0)
    z, field = max(candidate_planes.items(), key=lambda item: item[1].max())
    iy, ix = np.unravel_index(np.argmax(field), field.shape)
    peak = float(field[iy, ix])
    if peak <= 0:
        raise ValueError("No positive contribution is visible in the source CT sample domain")

    coords = np.array([(plane + inverse[j, 2] * z).reshape(height, width)
                       for j, plane in enumerate(native_xy)])
    hu = map_coordinates(native, coords, order=1, mode="constant", cval=WINDOW_LOW_HU, prefilter=False)
    gray = np.rint(255 * np.clip((hu - WINDOW_LOW_HU) / WINDOW_WIDTH_HU, 0, 1)).astype(np.uint8)
    base = np.repeat(gray[:, :, None], 3, axis=2)
    strength = np.maximum((np.clip(field, 0, 1) - DISPLAY_FLOOR) / (1 - DISPLAY_FLOOR), 0) ** DISPLAY_GAMMA
    heat = np.stack([np.interp(strength, COLOR_STOPS, channel) for channel in COLOR_RGB.T], axis=-1)
    opacity = MAX_OPACITY * strength[:, :, None]
    overlay = np.rint(base * (1 - opacity) + heat * opacity).astype(np.uint8)
    metadata = {
        "peak_xy_px": (int(ix), int(iy)), "peak_z_RAS_mm": z,
        "peak_xy_RAS_mm": (float(x[ix]), float(y[iy])), "peak_raw": peak,
        "original_plane_z_RAS_mm": original_z,
        "original_plane_peak_raw": float(candidate_planes[original_z].max()),
        "positive_top_query_count": len(order), "display_floor": DISPLAY_FLOOR,
    }
    return Image.fromarray(base), Image.fromarray(overlay), metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_npz", type=Path)
    parser.add_argument("output_png", type=Path)
    args = parser.parse_args()
    with np.load(args.input_npz, allow_pickle=False) as payload:
        base, overlay, _ = render_axial(*(payload[key] for key in (
            "native", "source_affine", "view_affines_RAS", "center_RAS_mm", "valid", "contribution",
        )))
    gap, header = 8, 24
    pair = Image.new("RGB", (2 * base.width + gap, base.height + header), "white")
    pair.paste(base, (0, header))
    pair.paste(overlay, (base.width + gap, header))
    draw = ImageDraw.Draw(pair)
    draw.text((3, 5), "CT", fill="black")
    draw.text((base.width + gap + 3, 5), "Positive contribution", fill="black")
    private_directory(args.output_png.parent)
    with local_output(args.output_png, "wb") as output:
        pair.save(output, format="PNG", dpi=(300, 300))


if __name__ == "__main__":
    main()
