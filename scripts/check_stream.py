"""
Pipeline check 6: continual corruption stream (WP2 step 1).
Verifies src/datasets/cifar_c.py: the corruption order, exact equality with
RobustBench's own loader, and the structure of the full continual stream.
"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torchvision
from robustbench.data import load_cifar10c, load_cifar100c, CORRUPTIONS as RB_CORRUPTIONS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # project root, so "src" imports
from src.datasets.cifar_c import CORRUPTIONS, load_corruption, continual_stream

DATA = "data"
BATCH = 200
results = []

def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{name:<48}{'OK' if ok else 'FAILED':<8}{detail}")

print("=" * 90)
print("1. Corruption order")
check("15 distinct corruptions", len(set(CORRUPTIONS)) == 15)
check("first / last corruption", CORRUPTIONS[0] == "gaussian_noise" and CORRUPTIONS[-1] == "jpeg_compression",
      f"{CORRUPTIONS[0]} ... {CORRUPTIONS[-1]}")
print(f"   RobustBench default order starts with: {RB_CORRUPTIONS[0]}  (different - never use it)")

print("=" * 90)
print("2. Identical to RobustBench's loader (severity 5, all 15 corruptions)")
for dataset, rb_loader in [("cifar10", load_cifar10c), ("cifar100", load_cifar100c)]:
    mismatches = []
    for c in CORRUPTIONS:
        x, y = load_corruption(dataset, c, severity=5, data_dir=DATA)
        x_rb, y_rb = rb_loader(n_examples=10000, severity=5, data_dir=DATA,
                               shuffle=False, corruptions=[c])
        if not (torch.equal(x, x_rb) and torch.equal(y, y_rb.long())):
            mismatches.append(c)
    check(f"{dataset}: images and labels bit-identical", not mismatches,
          "15 / 15 corruptions" if not mismatches else "mismatch: " + ", ".join(mismatches))

print("=" * 90)
print("3. Severity slicing")
x1, _ = load_corruption("cifar10", "gaussian_noise", severity=1, data_dir=DATA, n_examples=200)
x5, _ = load_corruption("cifar10", "gaussian_noise", severity=5, data_dir=DATA, n_examples=200)
noise = lambda x: (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean().item()   # pixel-to-pixel jumps
check("severity 5 noisier than severity 1", noise(x5) > noise(x1),
      f"mean neighbour difference {noise(x1):.4f} -> {noise(x5):.4f}")

print("=" * 90)
print(f"4. Full continual stream, batch size {BATCH}")
for dataset, cls in [("cifar10", torchvision.datasets.CIFAR10),
                     ("cifar100", torchvision.datasets.CIFAR100)]:
    clean_labels = torch.tensor(cls(root=DATA, train=False, download=False).targets)
    order, counts, labels, shapes_ok = [], {}, {}, True
    t0 = time.perf_counter()
    for c, xb, yb in continual_stream(dataset, batch_size=BATCH, data_dir=DATA):
        if not order or order[-1] != c:
            order.append(c)
        counts[c] = counts.get(c, 0) + 1
        labels.setdefault(c, []).append(yb)
        shapes_ok &= (tuple(xb.shape) == (BATCH, 3, 32, 32) and xb.dtype == torch.float32
                      and yb.dtype == torch.int64 and 0 <= xb.min() and xb.max() <= 1)
    seconds = time.perf_counter() - t0
    n_batches = sum(counts.values())
    check(f"{dataset}: canonical order, each once", tuple(order) == CORRUPTIONS)
    check(f"{dataset}: 750 batches (15 x 50)", n_batches == 750 and set(counts.values()) == {50},
          f"{n_batches} batches in {seconds:.1f} s")
    check(f"{dataset}: batch shape / dtype / range", shapes_ok, f"x ({BATCH}, 3, 32, 32) float32 in [0, 1]")
    check(f"{dataset}: labels = clean test labels", all(torch.equal(torch.cat(v), clean_labels)
                                                        for v in labels.values()))

print("=" * 90)
print("ALL STREAM CHECKS PASSED" if all(results) else "SOME CHECKS FAILED")
