"""Prepare the frozen CT-RATE validation inputs using an authorized local download."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

import numpy as np

from .constants import LABELS


REPO_ID = "ibrahimhamamci/CT-RATE"
REVISION = "7d13bc33e987314ed0fbf285ae324fbcab6c99b3"
DOWNLOAD_RECEIPT = "OFFICIAL_DOWNLOAD_RECEIPT.json"
NON_CHEST = "dataset/metadata/no_chest_valid.txt"
IMAGE_VARIANTS = {"dataset/valid", "dataset/valid_fixed"}
PAPER_IMAGE_VARIANT = "dataset/valid_fixed"
PATIENTS = 1304
VOLUME_RECORDS = 3039
EXCLUDED_VOLUMES = 37
TRAINING_MANIFEST_SHA256 = "61fbc340c8b144fadc2c122d79b5792edd19ec93e7942194cfbfa97c700d7c92"
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
GIT_BLOB = re.compile(r"[0-9a-f]{40}\Z")
VOLUME_NAME = re.compile(r"(train|valid)_([0-9]+)_([a-z]+)_([0-9]+)\.nii\.gz\Z")
SPLIT_STATEMENT = re.compile(
    r"20,?000 patients were allocated to the training set and 1,?304 to the validation set",
    re.IGNORECASE,
)
REFERENCE_NAMES = {
    "labels": {"valid_predicted_labels.csv", "validation_predicted_labels.csv"},
    "metadata": {"valid_metadata.csv", "validation_metadata.csv"},
    "reports": {"valid_reports.csv", "validation_reports.csv"},
}
MISSING_LABELS = {"", "na", "n/a", "nan", "null"}
CASE_FIELDS = ("case_id", "source_volume_name", "patient_key", "ct_path", "ct_sha256")


class InputError(ValueError):
    """Input validation failed without exposing patient or volume identifiers."""


@dataclass(frozen=True)
class Volume:
    path: str
    sha256: str
    patient: str
    exam: str


def require(condition, message):
    if not condition:
        raise InputError(message)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def volume_parts(name: str, split: str) -> tuple[str, str]:
    match = VOLUME_NAME.fullmatch(name)
    require(match is not None and match.group(1) == split, "Unexpected official volume name.")
    return match.group(2), match.group(3)


def local_file(root: Path, relative: PurePosixPath) -> Path:
    path = root / relative
    resolved = path.resolve()
    if resolved != path:
        cache = root.parent.parent
        require(
            root.name == REVISION and root.parent.name == "snapshots"
            and cache.name == "datasets--ibrahimhamamci--CT-RATE"
            and resolved.is_relative_to(cache / "blobs"),
            "A local publisher file is linked outside its authorized location.",
        )
    require(path.is_file(), "A local publisher file is missing.")
    return path


def read_download_receipt(root: Path, raw: bytes):
    receipt = json.loads(raw)
    require(
        receipt.get("status") == "COMPLETE"
        and receipt.get("repo_id") == REPO_ID
        and receipt.get("revision") == REVISION
        and receipt.get("official_tree_complete") is True,
        "A complete validation download receipt for the pinned CT-RATE revision is required.",
    )
    variant = receipt.get("image_variant")
    require(variant in IMAGE_VARIANTS, "Unexpected official validation image tree.")
    entries = {}
    for entry in receipt["files"]:
        name = entry["path"]
        relative = PurePosixPath(name)
        require(
            relative.parts and not relative.is_absolute() and ".." not in relative.parts
            and relative.as_posix() == name and name not in entries,
            "The download receipt contains an unsafe or duplicate relative path.",
        )
        require(
            SHA256.fullmatch(entry.get("sha256") or "")
            and type(entry["bytes"]) is int and entry["bytes"] > 0,
            "The download receipt contains an invalid digest or size.",
        )
        path = local_file(root, relative)
        require(
            path.stat().st_size == entry["bytes"],
            "A receipt file has changed size.",
        )
        entries[name] = entry
    return variant, entries


def git_read(repository: Path, *args: str, stdin: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repository), *args], input=stdin, capture_output=True,
        env={**os.environ, "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"}, check=False,
    )
    require(result.returncode == 0, "The local publisher Git repository lacks the pinned objects.")
    return result.stdout


def git_blob_bytes(repository: Path, object_ids: list[str]) -> list[bytes]:
    query = "\n".join(object_ids).encode("ascii") + b"\n"
    batch = io.BytesIO(git_read(repository, "cat-file", "--batch", stdin=query))
    blobs = []
    for object_id in object_ids:
        fields = batch.readline().decode("ascii").split()
        require(len(fields) == 3 and fields[:2] == [object_id, "blob"], "An official Git blob is unavailable.")
        size = int(fields[2])
        require(0 < size < 1024, "Expected small Git LFS image pointer objects.")
        blob = batch.read(size)
        require(len(blob) == size and batch.read(1) == b"\n", "Invalid official Git blob response.")
        blobs.append(blob)
    return blobs


def read_git_tree(root: Path, repository: Path, variant: str) -> dict:
    raw_tree = git_read(repository, "ls-tree", "-rz", "--full-tree", REVISION, "--", "README.md", variant,
                        "dataset/metadata", "dataset/multi_abnormality_labels", "dataset/radiology_text_reports")
    entries = {}
    images = []
    names = set().union(*REFERENCE_NAMES.values())
    for raw in raw_tree.split(b"\0"):
        if not raw:
            continue
        metadata, name = raw.decode("utf-8").split("\t", maxsplit=1)
        path = PurePosixPath(name)
        is_image = name.startswith(variant + "/") and name.endswith(".nii.gz")
        is_document = name in {"README.md", NON_CHEST} or path.name in names
        if not (is_image or is_document):
            continue
        mode, kind, object_id = metadata.split()
        require(mode in {"100644", "100755"} and kind == "blob" and GIT_BLOB.fullmatch(object_id),
                "Unexpected official Git entry.")
        local_path = local_file(root, path)
        if is_image:
            images.append((name, object_id, local_path.stat().st_size))
        else:
            entries[name] = {"official_git_blob_id": object_id, "sha256": file_sha256(local_path)}

    require(len(images) == VOLUME_RECORDS, "The pinned Git tree does not contain all validation volume records.")
    blobs = git_blob_bytes(repository, [object_id for _, object_id, _ in images])
    for (name, _, file_size), blob in zip(images, blobs):
        pointer = re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n", blob)
        require(pointer is not None and int(pointer.group(2)) == file_size, "Invalid Git LFS pointer or mismatched local image size.")
        digest = pointer.group(1).decode("ascii")
        entries[name] = {"official_sha256": digest, "sha256": digest}
    return entries


def read_verified_document(root: Path, name: str, entry: dict) -> bytes:
    raw = (root / name).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == entry["sha256"], "An official reference SHA-256 has changed.")
    if entry.get("official_sha256"):
        require(digest == entry["official_sha256"], "An official LFS digest does not match.")
    else:
        git_digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        blob_id = entry.get("official_git_blob_id") or ""
        require(GIT_BLOB.fullmatch(blob_id) and git_digest == blob_id, "An official Git blob does not match.")
    return raw


def official_volumes(variant: str, entries: dict) -> dict[str, Volume]:
    volumes = {}
    hash_owners = {}
    for path, entry in entries.items():
        if not (path.startswith(variant + "/") and path.endswith(".nii.gz")):
            continue
        parts = PurePosixPath(path)
        name = parts.name
        patient, exam = volume_parts(name, "valid")
        expected = f"{variant}/valid_{patient}/valid_{patient}_{exam}/{name}"
        require(path == expected and name not in volumes, "Unexpected or duplicate validation image path.")
        digest = entry["sha256"]
        require(entry.get("official_sha256") == digest, "A validation image lacks a matching publisher digest.")
        require(
            hash_owners.setdefault(digest, patient) == patient,
            "Two validation patients share an exact image digest.",
        )
        volumes[name] = Volume(path, digest, patient, exam)
    require(
        len(volumes) == VOLUME_RECORDS and len({value.patient for value in volumes.values()}) == PATIENTS,
        "Validation membership does not match the pinned publisher cohort.",
    )
    return volumes


def index_chest_volumes(root: Path, entries: dict, volumes: dict[str, Volume]) -> list[str]:
    exclusion_text = read_verified_document(root, NON_CHEST, entries[NON_CHEST]).decode("utf-8-sig")
    excluded = set()
    for line in exclusion_text.splitlines():
        path = line.strip()
        if not path:
            continue
        name = PurePosixPath(path).name
        patient, exam = volume_parts(name, "valid")
        require(
            path == f"valid/valid_{patient}/valid_{patient}_{exam}/{name}"
            and name in volumes and name not in excluded,
            "Unexpected or duplicate publisher non-chest volume.",
        )
        excluded.add(name)
    require(len(excluded) == EXCLUDED_VOLUMES, "The non-chest exclusion count has changed.")

    selected = {}
    for name in sorted(volumes.keys() - excluded):
        selected.setdefault(volumes[name].patient, name)
    require(len(selected) == PATIENTS, "The chest rule did not retain exactly one volume per patient.")
    return list(selected.values())


def read_reference(root: Path, entries: dict, kind: str, volumes: dict):
    paths = [path for path in entries if path.startswith("dataset/")
             and PurePosixPath(path).name in REFERENCE_NAMES[kind]]
    require(len(paths) == 1, f"A unique official {kind} file is required.")
    path = paths[0]
    raw = read_verified_document(root, path, entries[path])
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    fields = reader.fieldnames or []
    require(len(set(fields)) == len(fields) and "VolumeName" in fields, f"Unexpected {kind} columns.")
    is_labels = kind == "labels"
    if is_labels:
        require(set(fields) == {"VolumeName", *LABELS}, "The 18 official label names do not match.")

    values = {}
    for row in reader:
        require(None not in row and all(value is not None for value in row.values()), f"Malformed {kind} row.")
        name = row["VolumeName"]
        require(name in volumes and name not in values, f"Unknown or duplicate official {kind} volume.")
        if is_labels:
            states = [row[label].strip().lower() for label in LABELS]
            require(
                all(state in {"0", "1", "0.0", "1.0"} | MISSING_LABELS for state in states),
                "Unknown binary reference label encoding.",
            )
            values[name] = [None if state in MISSING_LABELS else int(state.startswith("1")) for state in states]
        else:
            values[name] = None
    require(len(values) == len(volumes), f"Official {kind} file does not cover all validation volumes.")
    return values, {"path": path, "sha256": entries[path]["sha256"], "same_volume_links": len(values)}


def check_frozen_manifest(path: Path, volumes: dict[str, Volume]):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TRAINING_MANIFEST_SHA256, "Frozen imaging manifest SHA-256 mismatch.")
    official_hashes = {volume.sha256 for volume in volumes.values()}
    counts = Counter()
    for line in raw.splitlines():
        row = json.loads(line)
        name = row["source_volume_name"]
        volume_parts(name, "train")
        require(
            name not in volumes and row["ct_sha256"] not in official_hashes,
            "The validation cohort overlaps the frozen training or development inputs.",
        )
        counts[row["split"]] += 1
    require(counts == {"train": 20628, "dev": 2284}, "Unexpected frozen input counts.")
    return dict(counts)


def opaque_key(prefix: str, value: str) -> str:
    digest = hashlib.sha256("\0".join((REPO_ID, REVISION, value)).encode()).hexdigest()
    return prefix + digest[:24]


def build_arrays(selected: list[str], labels: dict):
    states = [labels[name] for name in selected]
    mask = np.asarray([[item is not None for item in row] for row in states], dtype=bool)
    targets = np.asarray([[0 if item is None else item for item in row] for row in states], dtype=np.uint8)
    positive = np.count_nonzero(mask & (targets == 1), axis=0)
    negative = np.count_nonzero(mask & (targets == 0), axis=0)
    require(np.all((positive > 0) & (negative > 0)), "The validation cohort cannot estimate all 18 AUROCs.")
    support = [
        {"label": label, "positive": int(pos), "negative": int(neg), "missing": len(selected) - int(pos + neg)}
        for label, pos, neg in zip(LABELS, positive, negative)
    ]
    return targets, mask, support


def write_outputs(output: Path, cases: list[dict], targets: np.ndarray, mask: np.ndarray, result: dict):
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    case_file = output / "cases.csv"
    reference = output / "reference.npz"
    gate = output / "GATE_RESULT.json"
    try:
        with os.fdopen(os.open(case_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CASE_FIELDS)
            writer.writeheader()
            writer.writerows(cases)
        with os.fdopen(os.open(reference, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            np.savez_compressed(stream, case_keys=np.asarray([row["case_id"] for row in cases]),
                                label_names=np.asarray(LABELS), targets=targets, valid_mask=mask)
        result["artifacts"] = {file.name: {"sha256": file_sha256(file), "rows": len(cases)}
                               for file in (case_file, reference)}
        with os.fdopen(os.open(gate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    except Exception:
        for file in (case_file, reference, gate):
            file.unlink(missing_ok=True)
        output.rmdir()
        raise


def prepare(
    official_root: Path,
    output: Path,
    *,
    receipt_path: Path | None = None,
    publisher_git_repo: Path | None = None,
    image_variant: str | None = None,
    frozen_manifest: Path | None = None,
    verify_index_images: bool = False,
) -> dict:
    """Verify the pinned source and write local, private inference and scoring inputs."""
    root = official_root.resolve(strict=True)
    if receipt_path is None and publisher_git_repo is None and (root / DOWNLOAD_RECEIPT).is_file():
        receipt_path = root / DOWNLOAD_RECEIPT
    require(receipt_path is None or publisher_git_repo is None, "Choose either a download receipt or a local publisher Git repository.")
    require(image_variant is None or image_variant in IMAGE_VARIANTS, "Unexpected official validation image tree.")
    receipt_sha = None
    if receipt_path is not None:
        raw_receipt = receipt_path.read_bytes()
        receipt_sha = hashlib.sha256(raw_receipt).hexdigest()
        variant, entries = read_download_receipt(root, raw_receipt)
        require(image_variant is None or image_variant == variant, "Requested image variant differs from the download receipt.")
    else:
        variant = image_variant or PAPER_IMAGE_VARIANT
        entries = read_git_tree(root, publisher_git_repo or root, variant)
    readme = read_verified_document(root, "README.md", entries["README.md"]).decode("utf-8-sig")
    require(SPLIT_STATEMENT.search(" ".join(readme.split())), "Publisher patient split statement is missing.")
    volumes = official_volumes(variant, entries)
    selected = index_chest_volumes(root, entries, volumes)

    references = {}
    labels, references["labels"] = read_reference(root, entries, "labels", volumes)
    for kind in ("metadata", "reports"):
        _, references[kind] = read_reference(root, entries, kind, volumes)
    targets, mask, support = build_arrays(selected, labels)

    frozen_counts = None if frozen_manifest is None else check_frozen_manifest(frozen_manifest, volumes)
    cases = []
    for name in selected:
        volume = volumes[name]
        path = root / volume.path
        if verify_index_images:
            require(file_sha256(path) == volume.sha256, "An indexed image SHA-256 has changed.")
        cases.append({"case_id": opaque_key("CTRVAL-", name), "source_volume_name": name,
                      "patient_key": opaque_key("CTRVALP-", volume.patient), "ct_path": str(path),
                      "ct_sha256": volume.sha256})

    if receipt_path is not None:
        require(file_sha256(receipt_path) == receipt_sha, "The official download receipt changed during preparation.")
    result = {
        "status": "PASS_FROZEN_OFFICIAL_INPUTS",
        "repo_id": REPO_ID,
        "revision": REVISION,
        "image_variant": variant,
        "download_receipt_sha256": receipt_sha,
        "publisher_membership_proof": "verified_download_receipt" if receipt_sha else "pinned_publisher_git_tree",
        "publisher_card_sha256": entries["README.md"]["sha256"],
        "publisher_non_chest_sha256": entries[NON_CHEST]["sha256"],
        "official_volume_records": len(volumes),
        "excluded_non_chest_volume_records": EXCLUDED_VOLUMES,
        "official_index_patient_records": len(selected),
        "index_rule": "Exclude publisher non-chest volumes, then select the first eligible lexicographic VolumeName per patient.",
        "reference": references,
        "reference_scope": "Official report-derived validation labels.",
        "label_support_index_patients": support,
        "indexed_image_sha256_reverified": verify_index_images,
        "frozen_imaging_manifest_sha256": TRAINING_MANIFEST_SHA256 if frozen_counts else None,
        "frozen_input_counts": frozen_counts,
    }
    write_outputs(output, cases, targets, mask, result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True, help="Local CT-RATE publisher tree.")
    parser.add_argument("--output", type=Path, required=True, help="New private directory for generated inputs.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--download-receipt", type=Path, help=f"Use an existing {DOWNLOAD_RECEIPT}.")
    source.add_argument("--publisher-git-repo", type=Path, help="Use a local CT-RATE Git clone with the pinned Git objects.")
    parser.add_argument("--image-variant", choices=sorted(IMAGE_VARIANTS), help=f"Git tree variant, default {PAPER_IMAGE_VARIANT}.")
    parser.add_argument("--frozen-imaging-manifest", type=Path, help="Optional original frozen input manifest for overlap checks.")
    parser.add_argument("--verify-index-images", action="store_true", help="Re-read the indexed image files and verify SHA-256.")
    args = parser.parse_args(argv)
    try:
        result = prepare(args.official_root, args.output, receipt_path=args.download_receipt,
                         publisher_git_repo=args.publisher_git_repo, image_variant=args.image_variant,
                         frozen_manifest=args.frozen_imaging_manifest, verify_index_images=args.verify_index_images)
    except InputError as error:
        print(json.dumps({"status": "BLOCKED", "reason": str(error)}), file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError, AttributeError, csv.Error) as error:
        print(json.dumps({"status": "BLOCKED", "reason": type(error).__name__}), file=sys.stderr)
        return 2
    print(json.dumps({"status": result["status"], "official_index_patient_records": result["official_index_patient_records"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
