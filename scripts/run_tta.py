"""
Runs one test-time adaptation experiment, fully described by a YAML config.
Streams the 15 corruptions back-to-back (no reset), reports the online error
per corruption and the mean, measures clean accuracy (forgetting) after each
corruption, and saves everything to results/<group>/<config name>.csv
(see src/utils/paths.py and results/README.md for the subfolder layout).

Everything printed is also written to logs/<config name>.log, so a long run can
be watched from a second terminal:   Get-Content logs\\tent_cifar10.log -Wait

Usage:  python scripts\\run_tta.py configs\\tent_cifar10.yaml
        python scripts\\run_tta.py configs\\tent_cifar10.yaml --log-every 10
        python scripts\\run_tta.py configs\\tent_cifar10.yaml --max-batches 50   (quick test, nothing saved)
"""
import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

# Must be set before torch is imported. The default allocator reserved 7.3 GB for TENT on
# CIFAR-100 (6.9 GB free) and the driver spilled into system RAM: ~10x slower. Expandable
# segments reserved 5.2 GB for the same step (scripts/check_memory.py). Numerics unchanged.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import yaml
from robustbench.utils import load_model
from robustbench.data import load_cifar10, load_cifar100

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                                   # project root, so "src" imports
from src.datasets.cifar_c import CORRUPTIONS, N_PER_SEVERITY, continual_stream
from src.methods.aace_tta import AACETTA
from src.methods.sar import SAR
from src.methods.source import Source
from src.methods.tent import Tent
from src.utils.forgetting import bn_source_stats, clean_accuracy
from src.utils.metrics import ErrorMeter
from src.utils.paths import result_csv_path
from src.utils.seed import set_seed

NUM_CLASSES = {"cifar10": 10, "cifar100": 100}


def build_method(cfg, model):
    if cfg["method"] == "source":
        return Source(model)
    if cfg["method"] == "tent":
        return Tent(model, lr=cfg["lr"], beta=cfg["beta"], weight_decay=cfg["weight_decay"])
    if cfg["method"] in ("sar", "aace_tta"):                     # same settings; only the perturbation differs
        cls = SAR if cfg["method"] == "sar" else AACETTA
        return cls(model, NUM_CLASSES[cfg["dataset"]], lr=cfg["lr"], momentum=cfg["momentum"],
                   rho=cfg["rho"], margin_factor=cfg["margin_factor"], reset_em=cfg["reset_em"],
                   use_filter=cfg.get("filter", True), use_reset=cfg.get("reset", True),
                   normalize=cfg.get("normalize", True))
    raise ValueError(f"unknown method {cfg['method']!r}")


parser = argparse.ArgumentParser(description="Run one TTA experiment from a YAML config.")
parser.add_argument("config", type=Path, help="path to configs/<name>.yaml")
parser.add_argument("--log-every", type=int, default=25, metavar="N",
                    help="print a progress line every N batches (default 25; 0 = off)")
parser.add_argument("--max-batches", type=int, default=0, metavar="N",
                    help="stop after N batches, for a quick timing test; results are NOT saved")
args = parser.parse_args()

cfg = yaml.safe_load(args.config.read_text())
log_path = ROOT / "logs" / f"{args.config.stem}.log"
log_path.parent.mkdir(exist_ok=True)
log_file = open(log_path, "w", encoding="utf-8")

def log(message=""):
    """Prints to the terminal and appends to the log file immediately."""
    print(message, flush=True)
    log_file.write(message + "\n")
    log_file.flush()

def gpu_memory():
    return (f"GPU alloc {torch.cuda.memory_allocated() / 1024**3:.2f} GB, "
            f"reserved {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

log("=" * 80)
log(f"Config: {args.config}   (log: {log_path.relative_to(ROOT)})")
for key, value in cfg.items():
    log(f"   {key:<16}{value}")

set_seed(cfg["seed"])
device = "cuda"
log(f"GPU: {torch.cuda.get_device_name(0)}   allocator: {os.environ['PYTORCH_CUDA_ALLOC_CONF']}   "
    f"free VRAM {torch.cuda.mem_get_info()[0] / 1024**3:.2f} GB")
model = load_model(model_name=cfg["model"], dataset=cfg["dataset"],
                   model_dir=cfg["checkpoint_dir"], threat_model="corruptions").to(device).eval()
load_clean = {"cifar10": load_cifar10, "cifar100": load_cifar100}[cfg["dataset"]]
x_clean, y_clean = load_clean(n_examples=10000, data_dir=cfg["data_dir"])
source_stats = bn_source_stats(model)                           # saved before any method touches BN
measure_clean = cfg.get("forgetting", True)                     # false only for tuning runs (saves ~1/3 time)
clean_source = clean_accuracy(model, x_clean, y_clean, cfg["batch_size"]) if measure_clean else None
method = build_method(cfg, model)
for key, value in getattr(method, "derived", {}).items():       # values the method computes from the config
    log(f"   {key:<22}{value:.4f}")

corruptions = tuple(cfg.get("corruptions", CORRUPTIONS))       # the held-out 4 are used only for tuning
shuffle_seed = cfg["seed"] if cfg.get("shuffle", False) else None
log(f"   stream: {len(corruptions)} corruptions, "
    + ("canonical image order" if shuffle_seed is None else f"images shuffled within each corruption (seed {shuffle_seed})"))
n_total = len(corruptions) * math.ceil(N_PER_SEVERITY / cfg["batch_size"])
if args.max_batches:
    n_total = min(n_total, args.max_batches)
    log(f"QUICK TEST: stopping after {n_total} batches; results will NOT be saved")

log("=" * 80)
if measure_clean:
    log(f"Clean accuracy before adaptation: {clean_source:.2f}%")
    log(f"{'corruption':<22}{'error %':>8}{'clean %':>10}{'clean, src stats %':>21}")
else:
    log("Forgetting measurement OFF (tuning run)")
    log(f"{'corruption':<22}{'error %':>8}")
meter = ErrorMeter()
clean = {}                                                      # corruption -> (as deployed, source stats)
t_eval = 0.0                                                    # seconds spent on clean evaluation

def end_of(corruption):
    global t_eval
    if not measure_clean:
        log(f"{corruption:<22}{meter.errors()[corruption]:>8.2f}")
        return
    t = time.perf_counter()
    clean[corruption] = (clean_accuracy(model, x_clean, y_clean, cfg["batch_size"]),
                         clean_accuracy(model, x_clean, y_clean, cfg["batch_size"], source_stats))
    t_eval += time.perf_counter() - t
    log(f"{corruption:<22}{meter.errors()[corruption]:>8.2f}"
        f"{clean[corruption][0]:>10.2f}{clean[corruption][1]:>21.2f}")

batch_rows = []                                                 # per-batch log: error + method stats (RQ3)
resets = []                                                     # batch numbers where the method reset itself
current = None
t0 = t_window = time.perf_counter()
n_window = 0                                                    # batches timed since t_window
for i, (corruption, x, y) in enumerate(continual_stream(cfg["dataset"], batch_size=cfg["batch_size"],
                                                        severity=cfg["severity"], corruptions=corruptions,
                                                        data_dir=cfg["data_dir"], shuffle_seed=shuffle_seed),
                                       start=1):
    if current is not None and corruption != current:
        end_of(current)
        t_window, n_window = time.perf_counter(), 0             # keep eval time out of ms/batch
    current = corruption
    logits = method(x.to(device))                               # predict (and adapt, if the method does)
    y = y.to(device)
    meter.update(corruption, logits, y)                         # .item() inside waits for the GPU
    stats = getattr(method, "stats", {})
    batch_rows.append({"batch": i, "corruption": corruption,
                       "error": 100 * (logits.argmax(1) != y).float().mean().item(), **stats})
    if stats.get("reset"):
        resets.append(i)
        log(f"   reset at batch {i} ({corruption}): EMA of entropy {stats['ema']:.4f} < threshold")
    n_window += 1
    if args.log_every and (i % args.log_every == 0 or i == 1):
        now = time.perf_counter()
        ms = 1000 * (now - t_window) / n_window
        elapsed = (now - t0) / 60
        eta = elapsed / i * (n_total - i)
        log(f"   [{i:>4}/{n_total}] {corruption:<18} {ms:6.0f} ms/batch   "
            f"elapsed {elapsed:5.1f} min   ETA {eta:5.1f} min   {gpu_memory()}")
        t_window, n_window = now, 0
    if i == n_total:
        break
end_of(current)
minutes = (time.perf_counter() - t0) / 60

log("-" * 80)
log(f"{'MEAN error':<22}{meter.mean_error():>8.2f}")
if measure_clean:
    final = clean[current]
    log(f"Forgetting after the stream (clean accuracy drop): "
        f"{clean_source - final[0]:.2f} points as deployed, {clean_source - final[1]:.2f} with source stats")
if resets:
    log(f"Model resets: {len(resets)}  (first at batch {resets[0]}, last at batch {resets[-1]})")
elif "reset" in batch_rows[0]:
    log("Model resets: 0")
log(f"time: {minutes:.1f} min total = {minutes - t_eval / 60:.1f} adapting + {t_eval / 60:.1f} clean evaluation")
log(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB allocated, "
    f"{torch.cuda.max_memory_reserved() / 1024**2:.0f} MB reserved")

if args.max_batches:
    log("QUICK TEST finished: results NOT saved")
else:
    out = result_csv_path(args.config.stem, dataset=cfg["dataset"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["corruption", "error", "clean_acc", "clean_acc_source_stats"])
        fmt = lambda v: "" if v is None else f"{v:.2f}"                  # blank when not measured
        writer.writerow(["before_adaptation", "", fmt(clean_source), fmt(clean_source)])
        for c, e in meter.errors().items():
            a, b = clean.get(c, (None, None))
            writer.writerow([c, f"{e:.2f}", fmt(a), fmt(b)])
        writer.writerow(["mean", f"{meter.mean_error():.2f}", "", ""])
    out_batches = result_csv_path(args.config.stem, dataset=cfg["dataset"], batches=True)
    with open(out_batches, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(batch_rows[0]))
        writer.writeheader()
        writer.writerows(batch_rows)
    log(f"saved: {out.relative_to(ROOT)}, {out_batches.relative_to(ROOT)}")
log("=" * 80)
log_file.close()
