"""
Environment check 3: datasets.
Verifies that the clean CIFAR-10/100 test sets and CIFAR-10-C / CIFAR-100-C
are present, complete and loadable, and saves a sample figure for the report.
"""
from pathlib import Path
import numpy as np
import torchvision
import matplotlib
matplotlib.use("Agg")            # save figures to a file without opening a window
import matplotlib.pyplot as plt

DATA = Path("data")
FIG_DIR = Path("docs") / "figures"
# The 15 standard corruptions, in the order used by TENT / CoTTA / SAR
CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
]
results = []

def check(name, condition, detail=""):
    results.append(bool(condition))
    print(f"{name:<42}{'OK' if condition else 'FAILED':<8}{detail}")

print("=" * 80)
print("Dataset check")
print("=" * 80)

# 1. Clean test sets (used to measure forgetting)
clean_labels, clean_images = {}, {}
for name, cls in [("CIFAR-10", torchvision.datasets.CIFAR10),
                  ("CIFAR-100", torchvision.datasets.CIFAR100)]:
    try:
        ds = cls(root=str(DATA), train=False, download=False)
        clean_labels[name], clean_images[name] = np.array(ds.targets), ds.data
        check(f"{name} clean test set", len(ds) == 10000, f"{len(ds)} images")
    except Exception as e:
        check(f"{name} clean test set", False, str(e))

# 2. Corrupted test sets: every file present, correct shape and type
for name in ["CIFAR-10", "CIFAR-100"]:
    folder = DATA / f"{name}-C"
    if not folder.is_dir():
        check(f"{name}-C folder", False, f"{folder} not found")
        continue
    labels = np.load(folder / "labels.npy")
    check(f"{name}-C labels.npy", labels.shape == (50000,), f"shape {labels.shape}")
    if name in clean_labels:
        check(f"{name}-C labels match clean test set",
              np.array_equal(labels[:10000], clean_labels[name]))
    problems = []
    for c in CORRUPTIONS:
        f = folder / f"{c}.npy"
        if not f.exists():
            problems.append(f"{c} missing")
            continue
        arr = np.load(f, mmap_mode="r")        # memory-mapped: reads header only, fast
        if arr.shape != (50000, 32, 32, 3) or arr.dtype != np.uint8:
            problems.append(f"{c} {arr.shape} {arr.dtype}")
    check(f"{name}-C 15 corruption files", not problems,
          "all (50000, 32, 32, 3) uint8" if not problems else "; ".join(problems))

# 3. The standard RobustBench loader (the one TENT / SAR / CoTTA use)
if (DATA / "CIFAR-10-C").is_dir():
    from robustbench.data import load_cifar10c
    x, y = load_cifar10c(n_examples=1000, severity=5, data_dir=str(DATA),
                         shuffle=False, corruptions=["gaussian_noise"])
    check("RobustBench load_cifar10c",
          tuple(x.shape) == (1000, 3, 32, 32) and x.min() >= 0 and x.max() <= 1,
          f"x {tuple(x.shape)}, values in [{x.min():.2f}, {x.max():.2f}], y {tuple(y.shape)}")

    # 4. Sample figure for the Setup Report
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    idx = 7                              # any one test image
    sev5 = 4 * 10000 + idx               # the same image in the severity-5 block
    panels = [("clean", clean_images["CIFAR-10"][idx])] + [
        (c, np.load(DATA / "CIFAR-10-C" / f"{c}.npy", mmap_mode="r")[sev5])
        for c in CORRUPTIONS
    ]
    fig, axes = plt.subplots(4, 4, figsize=(8, 8.6))
    for ax, (title, img) in zip(axes.flat, panels):
        ax.imshow(img)
        ax.set_title(title.replace("_", " "), fontsize=8)
        ax.axis("off")
    fig.suptitle("CIFAR-10-C: one test image under the 15 corruptions (severity 5)")
    fig.tight_layout()
    out = FIG_DIR / "cifar10c_samples_severity5.png"
    fig.savefig(out, dpi=150)
    print(f"Sample figure saved to: {out}")

print("=" * 80)
print("ALL DATASET CHECKS PASSED" if results and all(results) else "SOME CHECKS FAILED")