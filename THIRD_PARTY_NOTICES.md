# Third-party dependencies

The PulmoRoute source ships with the repository's MIT license. Dependencies retain their upstream licenses and terms.

- [PyTorch](https://github.com/pytorch/pytorch), [MONAI](https://github.com/Project-MONAI/MONAI), and [Mamba](https://github.com/state-spaces/mamba) provide the array, neural-network and CUDA operations used by the three-dimensional experts. The frozen runtime used PyTorch 2.5.1+cu124, MONAI 1.6.0 and Mamba 2.2.4. Install the Mamba CUDA extension and its compatible causal-conv1d dependency using upstream guidance.
- The E3 expert uses [Ultralytics](https://github.com/ultralytics/ultralytics/tree/675c5569220bc7b6695ef552610882e6dca5e9a9) through a separately installed package. The frozen run used version 8.4.208 at commit `675c5569220bc7b6695ef552610882e6dca5e9a9`. Review the upstream AGPL-3.0 and commercial licensing terms before use or redistribution. The package initializes a four-channel YOLO11 trunk from its architecture configuration.
- [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) is a separate dataset. Obtain access from the publisher and abide by its terms. The original checkpoints, data and patient-level artifacts are held separately.
