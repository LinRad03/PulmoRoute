import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from pulmoroute.attribution import query_supports
from pulmoroute.geometry import prepare_ct, read_ct
from pulmoroute.models import Fusion, make_mask


class ModelGeometry(unittest.TestCase):
    def test_prepares_vendor_neutral_nifti_with_verified_bytes(self):
        raw = np.full((18, 24, 24), -900, dtype=np.float32)
        raw[4:14, 5:20, 3:20] = 25
        affine = np.diag([0.8, -0.9, 4, 1])
        affine[:3, 3] = [-12, 18, -32]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "scan.nii.gz"
            path.write_bytes(gzip.compress(nib.Nifti1Image(raw, affine).to_bytes()))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_ct(path, "0" * 64)
            decoded, from_file = read_ct(path, digest)
            np.testing.assert_array_equal(decoded, raw)
            np.testing.assert_allclose(from_file, affine, rtol=1e-6)
        prepared = prepare_ct(decoded, from_file)
        self.assertEqual(prepared.input_batch(range(2)).shape, (2, 4, 64, 64, 64))
        self.assertEqual(prepared.geometry.shape, (256, 6))
        np.testing.assert_allclose(
            prepared.geometry[:, :3],
            (prepared.centers - np.asarray(prepared.meta["CT_origin_RAS"])) / 200,
            rtol=1e-6,
        )
        self.assertEqual(query_supports(prepared.meta, prepared.centers).shape, (256, 2, 3))

    def test_masked_fusion_and_logit_decomposition(self):
        rng = torch.Generator().manual_seed(123)
        features = torch.randn((2, 4, 256, 256), generator=rng)
        geometry = torch.randn((2, 256, 6), generator=rng)
        valid = torch.ones((2, 4, 256), dtype=torch.bool)
        valid[:, :, 23] = False
        valid[0, 1] = False
        model = Fusion("M2_FULL", 40).eval()
        with torch.inference_mode():
            out = model(features, valid, geometry, explain=True)
        self.assertEqual(out["probability"].shape, (2, 18))
        torch.testing.assert_close(out["gate"].sum(1), valid.any(1).float())
        self.assertTrue((out["attention"][:, 23] == 0).all())
        scores = (out["attention"] * out["local_scores"]).sum(1)
        torch.testing.assert_close(scores * model.head.output_scale + model.head.output_bias, out["logits"])

    def test_reproducible_25_of_64_mask(self):
        first, serial = make_mask(2, 40, 1, 0, device="cpu")
        second, second_serial = make_mask(2, 40, 1, 0, device="cpu")
        torch.testing.assert_close(first, second)
        self.assertEqual(serial, second_serial)
        self.assertEqual(int(first.sum()), 2 * 25 * 16 ** 3)
