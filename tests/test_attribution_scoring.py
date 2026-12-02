import itertools

import numpy as np

from pulmoroute.attribution import DISPLAY_FLOOR, query_contributions, render_axial
from pulmoroute.constants import LABELS
from pulmoroute.scoring import THRESHOLD, evaluate, paired_rows, report_rows


def test_axial_display_floor_is_independent_of_case_threshold():
    global_grid = np.array(list(itertools.product([-0.75, -0.25, 0.25, 0.75], repeat=3)))
    local_grid = np.array(list(itertools.product([-0.25, 0.25], [-0.25, 0.25], [-0.5, 0, 0.5])))
    coordinates = np.concatenate([global_grid, np.tile(local_grid, (16, 1))])
    view_affine = np.diag([0.5, 0.5, 0.5, 1])
    view_affines = np.repeat(view_affine[None, :, :], 17, axis=0)
    centers = ((coordinates + 1) * 32 - 0.5) @ view_affine[:3, :3]
    volume = np.full((32, 32, 32), -600, dtype=np.float32)
    valid = np.ones(256, dtype=bool)
    valid[0] = False

    attention = np.zeros((1, 256, 1))
    attention[0, 64::12, 0] = 1 / 16
    local_scores = np.full_like(attention, 0.64)
    contributions = query_contributions(attention, local_scores, 1, 0, [[0.64]])[0, :, 0]
    contributions[0] = 100
    base, overlay, peak = render_axial(volume, np.eye(4), view_affines, centers, valid, contributions)
    assert base.size == overlay.size == (404, 404)
    assert DISPLAY_FLOOR < peak["peak_raw"] < THRESHOLD
    assert peak["positive_top_query_count"] == 10
    rgb = np.asarray(overlay).astype(np.int16)
    assert (rgb[:, :, 2] - rgb[:, :, 0] >= 10).any()
    assert (rgb[:, :, 0] - rgb[:, :, 2] >= 10).any()

    faint = contributions * 0.01
    base, overlay, peak = render_axial(volume, np.eye(4), view_affines, centers, valid, faint)
    assert 0 < peak["peak_raw"] < DISPLAY_FLOOR
    np.testing.assert_array_equal(np.asarray(base), np.asarray(overlay))


def test_fixed_threshold_valid_mask_and_seed_intervals():
    targets = np.broadcast_to([[0], [1], [0], [1]], (4, len(LABELS))).astype(np.uint8)
    valid = np.broadcast_to([[True], [True], [True], [False]], targets.shape)
    scores = np.broadcast_to([[[0.10], [0.50], [0.49], [0.99]],
                              [[0.50], [0.49], [0.10], [0.99]]], (2, *targets.shape))
    counts, estimates = evaluate(targets, valid, scores)
    assert [counts[0][field] for field in ("valid_patients", "positive", "excluded_by_reference_mask")] == [3, 1, 1]
    np.testing.assert_array_equal(estimates[:, 0, :], [[1, 1, 1], [0.5, 0.5, 0]])

    seeds = [40, 45]
    report = report_rows(counts, estimates, seeds, resamples=1000)
    f1 = next(row for row in report["macro_summary.csv"] if row["metric"] == "F1")
    assert f1["threshold"] == f1["mean_across_seeds"] == 0.50
    assert (f1["seed_repeat_CI95_low"], f1["seed_repeat_CI95_high"]) == (0, 1)
    pairs = paired_rows(counts, estimates, estimates[::-1], seeds, "A", "B", resamples=1000)
    macro_f1 = next(row for row in pairs if row["label"] == "Macro" and row["metric"] == "F1")
    assert macro_f1["mean_across_seeds"] == 0
    assert (macro_f1["seed_repeat_CI95_low"], macro_f1["seed_repeat_CI95_high"]) == (-1, 1)
