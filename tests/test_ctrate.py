import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from pulmoroute import ctrate


class CTValidationInputs(unittest.TestCase):
    variant = "dataset/valid_fixed"
    names = ("valid_1_a_1.nii.gz", "valid_1_a_10.nii.gz", "valid_1_a_2.nii.gz",
             "valid_2_a_1.nii.gz", "valid_3_a_1.nii.gz")

    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name) / "publisher"
        self.output = Path(workspace.name) / "prepared"
        self.git_repo = Path(workspace.name) / "git"
        self.entries = []
        self.patch_counts = mock.patch.multiple(ctrate, PATIENTS=3, VOLUME_RECORDS=5, EXCLUDED_VOLUMES=1)
        self.patch_counts.start()
        self.addCleanup(self.patch_counts.stop)
        for name in self.names:
            _, patient, exam, _ = name.split("_")
            path = f"{self.variant}/valid_{patient}/valid_{patient}_{exam}/{name}"
            self.file(path, name.encode(), is_image=True)
        self.file("README.md", b"20,000 patients were allocated to the training set and 1,304 to the validation set.")
        self.file(ctrate.NON_CHEST, f"valid/valid_1/valid_1_a/{self.names[0]}\n".encode())
        label_states = ["0", "1.0", "0", "0.0", "n/a"]
        self.table("dataset/multi_abnormality_labels/valid_predicted_labels.csv", ctrate.LABELS,
                   [[state] * len(ctrate.LABELS) for state in label_states])
        self.table("dataset/metadata/validation_metadata.csv", ["SyntheticMetadata"], [["Example"]] * 5)
        self.table("dataset/radiology_text_reports/validation_reports.csv", ["SyntheticText"], [["Fixture"]] * 5)
        self.receipt = self.root / ctrate.DOWNLOAD_RECEIPT
        self.receipt.write_text(json.dumps({"status": "COMPLETE", "repo_id": ctrate.REPO_ID, "revision": ctrate.REVISION,
                                            "official_tree_complete": True, "image_variant": self.variant,
                                            "files": self.entries}), encoding="utf-8")

    def file(self, relative, content, is_image=False):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        sha256 = hashlib.sha256(content).hexdigest()
        entry = {"path": relative, "bytes": len(content), "sha256": sha256}
        if is_image:
            entry["official_sha256"] = sha256
        else:
            entry["official_git_blob_id"] = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        self.entries.append(entry)

    def table(self, relative, columns, rows):
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["VolumeName", *columns])
        writer.writerows([name, *row] for name, row in zip(self.names, rows))
        self.file(relative, stream.getvalue().encode("utf-8"))

    def verify_outputs(self, result):
        self.assertEqual(result["official_index_patient_records"], 3)
        index = [self.names[1], self.names[3], self.names[4]]
        with (self.output / "cases.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(tuple(reader.fieldnames), ctrate.CASE_FIELDS)
            cases = list(reader)
        self.assertEqual([item["source_volume_name"] for item in cases], index)
        with np.load(self.output / "reference.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["case_keys"].tolist(), [item["case_id"] for item in cases])
            self.assertEqual(archive["label_names"].tolist(), list(ctrate.LABELS))
            self.assertEqual(archive["targets"][:, 0].tolist(), [1, 0, 0])
            self.assertEqual(archive["valid_mask"][:, 0].tolist(), [True, True, False])
        self.assertEqual(stat.S_IMODE((self.output / "cases.csv").stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE((self.output / "reference.npz").stat().st_mode), 0o600)

    def test_receipt_uses_lexicographic_index_and_masks_missing_labels(self):
        result = ctrate.prepare(self.root, self.output, verify_index_images=True)
        self.verify_outputs(result)
        self.assertTrue(result["indexed_image_sha256_reverified"])
        self.assertEqual(result["publisher_membership_proof"], "verified_download_receipt")

    def test_reverification_rejects_changed_selected_image(self):
        path = self.root / self.entries[1]["path"]
        path.write_bytes(b"x" * path.stat().st_size)
        with self.assertRaisesRegex(ctrate.InputError, "image SHA-256"):
            ctrate.prepare(self.root, self.output, verify_index_images=True)
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(shutil.which("git"), "Git is needed for the offline provenance test")
    def test_offline_publisher_git_tree_validates_local_snapshot(self):
        self.git_repo.mkdir()

        def git(*args):
            return subprocess.run(["git", "-C", str(self.git_repo), "-c", "core.hooksPath=/dev/null", *args],
                                  capture_output=True, text=True, check=True).stdout.strip()

        git("init")
        for entry in self.entries:
            path = self.git_repo / entry["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if "official_sha256" in entry:
                path.write_text(f"version https://git-lfs.github.com/spec/v1\noid sha256:{entry['sha256']}\n"
                                f"size {entry['bytes']}\n", encoding="utf-8")
            else:
                shutil.copyfile(self.root / entry["path"], path)
        git("add", ".")
        git("-c", "user.name=Synthetic Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "Fixture")
        with mock.patch.object(ctrate, "REVISION", git("rev-parse", "HEAD")):
            result = ctrate.prepare(self.root, self.output, publisher_git_repo=self.git_repo)
        self.verify_outputs(result)
        self.assertEqual(result["publisher_membership_proof"], "pinned_publisher_git_tree")


if __name__ == "__main__":
    unittest.main()
