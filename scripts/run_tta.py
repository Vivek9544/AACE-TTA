"""
Runs one test-time adaptation experiment, fully described by a YAML config.
Streams the 15 corruptions back-to-back (no reset), reports the online error
per corruption and the mean, and saves them to results/<config name>.csv.

Usage:  python scripts\\run_tta.py configs\\source_cifar10.yaml
"""
import csv
import sys
import time
from pathlib import Path
import torch
import yaml
from robustbench.utils import load_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                                   # project root, so "src" imports
from src.datasets.cifar_c import continual_stream
from src.methods.source import Source
from src.utils.metrics import ErrorMeter
from src.utils.seed import set_seed


def build_method(cfg, model):
    if cfg["method"] == "source":
        return Source(model)
    raise ValueError(f"unknown method {cfg['method']!r}")


config_path = Path(sys.argv[1])
cfg = yaml.safe_load(config_path.read_text())
print("=" * 80)
print(f"Config: {config_path}")
for key, value in cfg.items():
    print(f"   {key:<16}{value}")

set_seed(cfg["seed"])
device = "cuda"
model = load_model(model_name=cfg["model"], dataset=cfg["dataset"],
                   model_dir=cfg["checkpoint_dir"], threat_model="corruptions").to(device)
method = build_method(cfg, model)

print("=" * 80)
print(f"{'corruption':<22}{'error %':>8}")
meter = ErrorMeter()
current = None
t0 = time.perf_counter()
for corruption, x, y in continual_stream(cfg["dataset"], batch_size=cfg["batch_size"],
                                         severity=cfg["severity"], data_dir=cfg["data_dir"]):
    if current is not None and corruption != current:
        print(f"{current:<22}{meter.errors()[current]:>8.2f}")
    current = corruption
    logits = method(x.to(device))                               # predict (and adapt, if the method does)
    meter.update(corruption, logits, y.to(device))
print(f"{current:<22}{meter.errors()[current]:>8.2f}")
minutes = (time.perf_counter() - t0) / 60

print("-" * 80)
print(f"{'MEAN':<22}{meter.mean_error():>8.2f}")
print(f"time: {minutes:.1f} min   peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")

out = ROOT / "results" / f"{config_path.stem}.csv"
with open(out, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["corruption", "error"])
    for c, e in meter.errors().items():
        writer.writerow([c, f"{e:.2f}"])
    writer.writerow(["mean", f"{meter.mean_error():.2f}"])
print(f"saved: {out.relative_to(ROOT)}")
print("=" * 80)
