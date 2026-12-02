"""Score local CT-RATE predictions on one index scan per patient.

Reference NPZ keys: one-dimensional Unicode ``case_keys`` and ``label_names``,
binary ``targets``, and Boolean ``valid_mask``. Target and mask shape is
``(patients, 18)``. Each model directory holds ``predictions_seed{seed}.csv``.
Rows follow reference order and use ``case_id`` or ``patient_id`` followed by
the 18 ordered label columns. The official ``case_id,source_volume_name,patient_key``
identity prefix is also accepted. Scores are probabilities in [0, 1].
"""

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .constants import LABELS


SEEDS = tuple(range(40, 91, 5))
THRESHOLD = 0.50
METRICS = ("AUROC", "AP", "F1")
RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261119
OFFICIAL_ID_FIELDS = ("case_id", "source_volume_name", "patient_key")


def load_reference(path):
    """Return unique index case keys, binary references, and the valid mask."""
    with np.load(path, allow_pickle=False) as archive:
        keys, labels, targets, valid = (archive[field] for field in (
            "case_keys", "label_names", "targets", "valid_mask",
        ))
    if keys.ndim != 1 or len(keys) == 0 or keys.dtype.kind != "U":
        raise ValueError("case_keys must contain a nonempty vector of Unicode patient index keys")
    if len(set(keys)) != len(keys) or any(not key or key != key.strip() for key in keys):
        raise ValueError("case_keys must be unique and nonblank")
    if labels.dtype.kind != "U" or labels.tolist() != list(LABELS):
        raise ValueError("label_names must match the official 18-label order")
    _validate_reference(targets, valid)
    if len(targets) != len(keys):
        raise ValueError("Reference arrays and case keys have different patient counts")
    return keys.tolist(), targets, valid


def _validate_reference(targets, valid):
    if targets.ndim != 2 or targets.shape[1] != len(LABELS) or targets.shape[0] == 0:
        raise ValueError("targets must have shape (patients, 18)")
    if valid.shape != targets.shape or valid.dtype != np.bool_:
        raise ValueError("valid_mask must have the target shape and Boolean dtype")
    if targets.dtype.kind not in "iub" or not np.isin(targets, (0, 1)).all():
        raise ValueError("targets must be binary, including placeholders at masked entries")


def _load_prediction_csv(path, keys):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        prefix = tuple(header[:-len(LABELS)])
        if prefix not in (OFFICIAL_ID_FIELDS, ("case_id",), ("patient_id",)):
            raise ValueError(f"Unexpected prediction identity fields in {path.name}")
        if header[len(prefix):] != list(LABELS):
            raise ValueError(f"Unexpected prediction labels or column order in {path.name}")
        identity = []
        probability = np.empty((len(keys), len(LABELS)), dtype=np.float64)
        for position, expected_key in enumerate(keys):
            row = next(reader, [])
            if len(row) != len(header) or row[0] != expected_key:
                raise ValueError(f"Prediction keys, order or dimensions differ at row {position + 2} of {path.name}")
            identity.append(tuple(row[:len(prefix)]))
            probability[position] = row[len(prefix):]
        if next(reader, None) is not None:
            raise ValueError(f"Extra prediction rows in {path.name}")
    if any(len(set(column)) != len(keys) or any(not key or key != key.strip() for key in column)
           for column in zip(*identity)):
        raise ValueError(f"Prediction identity fields must be unique and nonblank in {path.name}")
    return probability, identity


def load_predictions(directory, keys, seeds=SEEDS):
    """Read (seed, patient, label) probabilities and consistent index identifiers."""
    predictions, identities = zip(*(_load_prediction_csv(Path(directory) / f"predictions_seed{seed}.csv", keys)
                                    for seed in seeds))
    if any(identity != identities[0] for identity in identities[1:]):
        raise ValueError("Patient or source identity differs across prediction seeds")
    return np.stack(predictions), identities[0]


def evaluate(targets, valid, probability):
    """Return label cohort counts and AUROC, average precision, and F1 by seed."""
    targets, valid, probability = map(np.asarray, (targets, valid, probability))
    _validate_reference(targets, valid)
    if probability.ndim != 3 or probability.shape[1:] != targets.shape or probability.shape[0] == 0:
        raise ValueError("Probabilities must have shape (seeds, patients, 18)")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Probabilities must be finite and between 0 and 1")

    counts = []
    estimates = np.full((len(probability), len(LABELS), len(METRICS)), np.nan)
    for column, label in enumerate(LABELS):
        mask = valid[:, column]
        observed = targets[mask, column]
        positive = int(observed.sum())
        negative = len(observed) - positive
        both = positive > 0 and negative > 0
        counts.append({"label": label, "valid_patients": len(observed), "positive": positive,
                       "negative": negative, "excluded_by_reference_mask": len(targets) - len(observed),
                       "both_classes": both})
        if len(observed):
            for k, scores in enumerate(probability[:, mask, column]):
                if both:
                    estimates[k, column, 0] = roc_auc_score(observed, scores)
                    estimates[k, column, 1] = average_precision_score(observed, scores)
                estimates[k, column, 2] = f1_score(observed, scores >= THRESHOLD, zero_division=0)
    return counts, estimates


def seed_resamples(n_seeds, resamples=RESAMPLES):
    """Generate the fixed protocol's shared seed bootstrap draws."""
    if n_seeds < 1 or resamples < 1:
        raise ValueError("At least one seed and one resample are required")
    return np.random.RandomState(BOOTSTRAP_SEED).randint(n_seeds, size=(resamples, n_seeds))


def repeat_summary(values, draws):
    """Summarize seed variability conditional on the shared fixed patient cohort."""
    values = np.asarray(values)
    finite = np.isfinite(values)
    aggregate = {"valid_seeds": int(finite.sum()), "required_seeds": len(values),
                 "mean_across_seeds": "", "SD_across_seeds": "", "seed_repeat_CI95_low": "",
                 "seed_repeat_CI95_high": "", "seed_repeat_bootstrap_draws": 0}
    if finite.all():
        aggregate["mean_across_seeds"] = float(values.mean())
        if len(values) > 1:
            low, high = np.quantile(values[draws].mean(axis=1), (0.025, 0.975))
            aggregate.update(SD_across_seeds=float(values.std(ddof=1)), seed_repeat_CI95_low=float(low),
                             seed_repeat_CI95_high=float(high), seed_repeat_bootstrap_draws=len(draws))
    return aggregate


def report_rows(counts, estimates, seeds=SEEDS, model="M2_FULL", *, resamples=RESAMPLES):
    """Build per-label and macro tables with the registered missing-class rule."""
    draws = seed_resamples(len(seeds), resamples)
    by_label, by_label_seed, macro, macro_seed = [], [], [], []
    supported = sum(record["both_classes"] for record in counts)
    all_targets = supported == len(LABELS)
    for index, counts_row in enumerate(counts):
        for j, metric in enumerate(METRICS):
            values = estimates[:, index, j]
            status = "ESTIMATED"
            if not np.isfinite(values).all():
                status = ("NOT_ESTIMABLE_NO_VALID_PATIENTS" if counts_row["valid_patients"] == 0
                          else "NOT_ESTIMABLE_ONE_REFERENCE_CLASS")
            context = dict(model=model, metric=metric, **counts_row, status=status,
                           threshold=THRESHOLD if metric == "F1" else "")
            by_label_seed.extend(dict(**context, seed=seed, value=float(value) if np.isfinite(value) else "")
                                 for seed, value in zip(seeds, values))
            by_label.append(dict(**context, **repeat_summary(values, draws)))
    for j, metric in enumerate(METRICS):
        values = estimates[:, :, j].mean(axis=1) if all_targets else np.full(len(seeds), np.nan)
        context = dict(model=model, metric=metric, required_labels=len(LABELS), labels_with_both_classes=supported,
                       patients=counts[0]["valid_patients"] + counts[0]["excluded_by_reference_mask"],
                       status="ESTIMATED" if all_targets else "NOT_ESTIMABLE_18",
                       threshold=THRESHOLD if metric == "F1" else "")
        macro_seed.extend(dict(**context, seed=seed, value=float(value) if np.isfinite(value) else "")
                          for seed, value in zip(seeds, values))
        macro.append(dict(**context, **repeat_summary(values, draws)))
    return {"per_seed_label_metrics.csv": by_label_seed, "per_label_summary.csv": by_label,
            "macro_by_seed.csv": macro_seed, "macro_summary.csv": macro}


def paired_rows(counts, first, second, seeds, first_name, second_name, *, resamples=RESAMPLES):
    """Summarize first-minus-second differences paired by the same ordered seeds."""
    if first.shape != second.shape or first.shape != (len(seeds), len(LABELS), len(METRICS)):
        raise ValueError("Paired metric arrays must share the ordered seed and label axes")
    difference = first - second
    draws = seed_resamples(len(seeds), resamples)
    all_targets = all(record["both_classes"] for record in counts)
    macro = difference.mean(axis=1) if all_targets else np.full((len(seeds), len(METRICS)), np.nan)
    rows = []
    for label, values in [("Macro", macro), *zip(LABELS, np.moveaxis(difference, 1, 0))]:
        for j, metric in enumerate(METRICS):
            context = dict(first_model=first_name, second_model=second_name, label=label, metric=metric,
                           threshold=THRESHOLD if metric == "F1" else "")
            rows.append(dict(**context, **repeat_summary(values[:, j], draws)))
    return rows


def _write_results(output, tables, protocol):
    if output.exists():
        raise FileExistsError(f"Output path already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pulmoroute-score-", dir=output.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir(mode=0o700)
        for filename, rows in tables.items():
            with (stage / filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (stage / "scoring_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"Output path appeared during scoring: {output}")
        os.rename(stage, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--model", default="M2_FULL")
    parser.add_argument("--compare-dir", type=Path)
    parser.add_argument("--compare-model", default="Comparator")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")

    keys, targets, valid = load_reference(args.reference)
    scores, identity = load_predictions(args.predictions_dir, keys, args.seeds)
    counts, estimates = evaluate(targets, valid, scores)
    tables = report_rows(counts, estimates, args.seeds, args.model, resamples=args.resamples)
    models = [args.model]
    if args.compare_dir is not None:
        comparison_scores, comparison_identity = load_predictions(args.compare_dir, keys, args.seeds)
        if identity != comparison_identity:
            raise ValueError("Patient and source identity must match in both model bundles")
        _, comparison = evaluate(targets, valid, comparison_scores)
        comparison_tables = report_rows(counts, comparison, args.seeds, args.compare_model, resamples=args.resamples)
        for filename, rows in comparison_tables.items():
            tables[filename].extend(rows)
        tables["paired_seed_contrasts.csv"] = paired_rows(
            counts, estimates, comparison, args.seeds, args.model, args.compare_model, resamples=args.resamples,
        )
        models.append(args.compare_model)

    protocol = {
        "models": models, "patients": len(keys), "seeds": list(args.seeds), "labels": list(LABELS),
        "reference": "One index scan per patient with report-derived reference labels and a valid mask",
        "metrics": {"AUROC": "Area under ROC", "AP": "Average precision (step-wise PR summary)",
                    "F1": "Probability >= 0.50"},
        "macro_rule": "Equal label weights. All 18 labels must have both reference classes.",
        "interval_scope": "Seed-only percentile bootstrap conditional on the fixed patient cohort",
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": args.resamples,
    }
    _write_results(args.output, tables, protocol)


if __name__ == "__main__":
    main()
