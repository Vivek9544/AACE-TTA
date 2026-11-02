"""
Continual corruption stream for CIFAR-10-C / CIFAR-100-C.

Yields the 15 standard corruptions one after another, in the canonical order
used by TENT / CoTTA / SAR, as batches of test images. The stream never
restarts between corruptions: the model sees all 15 x 10,000 images in a
single pass, which is the continual protocol of the CoTTA paper.

Produces exactly the same tensors as RobustBench's load_cifar10c /
load_cifar100c (shuffle=False), but loads one corruption at a time and reads
only the requested severity block from disk. Optionally shuffles the image
order within each corruption (seeded) to create run-to-run variation (WP6).
"""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

# The 15 standard corruptions, in the order used by TENT / CoTTA / SAR.
# Do NOT use RobustBench's default CORRUPTIONS tuple: it has a different order.
CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
)
FOLDERS = {"cifar10": "CIFAR-10-C", "cifar100": "CIFAR-100-C"}
N_PER_SEVERITY = 10000          # each .npy file = 5 severities x 10,000 images


def load_corruption(dataset, corruption, severity=5, data_dir="data", n_examples=N_PER_SEVERITY):
    """Returns (x, y) for one corruption: x float32 in [0, 1], shape (N, 3, 32, 32); y int64."""
    assert dataset in FOLDERS, f"unknown dataset {dataset!r}"
    assert 1 <= severity <= 5 and 0 < n_examples <= N_PER_SEVERITY
    folder = Path(data_dir) / FOLDERS[dataset]
    start = (severity - 1) * N_PER_SEVERITY                       # severity 5 -> 40,000
    images = np.load(folder / f"{corruption}.npy", mmap_mode="r")[start:start + n_examples]
    labels = np.load(folder / "labels.npy")[start:start + n_examples]
    x = torch.from_numpy(images.transpose(0, 3, 1, 2).astype(np.float32) / 255)   # NHWC -> NCHW
    y = torch.from_numpy(labels.astype(np.int64))
    return x, y


def continual_stream(dataset, batch_size=200, severity=5, corruptions=CORRUPTIONS,
                     data_dir="data", n_examples=N_PER_SEVERITY, shuffle_seed=None):
    """Yields (corruption, x, y) batches through all corruptions in order, with no reset.

    shuffle_seed=None keeps the canonical image order (as RobustBench / CoTTA). An integer
    shuffles the images WITHIN each corruption with a private generator, so the stream for a
    given seed is identical for every method (the methods cannot consume its random numbers);
    the order of the corruptions never changes.
    """
    generator = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
    for corruption in corruptions:
        x, y = load_corruption(dataset, corruption, severity, data_dir, n_examples)
        if generator is not None:
            perm = torch.randperm(len(x), generator=generator)
            x, y = x[perm], y[perm]                    # images and labels move together
        loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)
        for xb, yb in loader:
            yield corruption, xb, yb
