# Prepare the official CT-RATE validation inputs

Obtain authorized access to [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) and keep the publisher files in a local directory outside this repository. Use revision `7d13bc33e987314ed0fbf285ae324fbcab6c99b3` and image tree `dataset/valid_fixed` to match the manuscript's official validation run. Retain the publisher card, validation non-chest list, 18-label CSV, validation metadata CSV, and validation reports CSV in their original relative paths. The reports provide a volume-level join check. Their text is never included in the outputs.

If your authorized download has the original `OFFICIAL_DOWNLOAD_RECEIPT.json`, place it next to the publisher tree or supply `--download-receipt /path/to/receipt.json`.

```bash
python -m pulmoroute.ctrate \
  --official-root /path/to/authorized/CT-RATE \
  --output /path/to/private/run/inputs
```

For a Hugging Face snapshot without a receipt, the command can read the publisher's pinned Git objects from an authorized local Git clone. The clone only needs the Git metadata and LFS pointer objects. To prepare this metadata clone separately, run `GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://huggingface.co/datasets/ibrahimhamamci/CT-RATE /path/to/CT-RATE-git` using an account with dataset access. The preparation command reads the existing local snapshot and Git objects offline.

```bash
python -m pulmoroute.ctrate \
  --official-root /path/to/authorized/snapshots/7d13bc33e987314ed0fbf285ae324fbcab6c99b3 \
  --publisher-git-repo /path/to/CT-RATE-git \
  --output /path/to/private/run/inputs
```

The command verifies the 3,039 official validation volume records and the publisher's 37 non-chest exclusions. It selects the lexicographically first eligible `VolumeName` for each of the 1,304 patients before reading outcome labels. Each label must have positive and negative support among known labels. Missing binary reference labels remain masked. The frozen inference command checks each selected image against its publisher SHA-256 before use. Pass `--verify-index-images` to check the same hashes during input preparation as well. If you have authorized access to the original frozen PulmoRoute input manifest, pass `--frozen-imaging-manifest` to check for exact file overlaps with the original training and development inputs.

The new private output directory contains `cases.csv`, `reference.npz`, and `GATE_RESULT.json`. `cases.csv` contains source volume identifiers and local paths. `reference.npz` contains individual report-derived labels and their validity masks. Keep these files local. The gate receipt records aggregate counts, verification steps and output hashes.
