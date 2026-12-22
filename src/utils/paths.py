"""
Shared mapping from experiment config stems to organized results/ paths.

Layout:
    results/main/{cifar10,cifar100}/    WP6 3-seed shuffled main runs (main_seed*)
    results/tuning/{cifar10,cifar100}/  held-out 4-corruption rho tuning runs (tune_*)
    results/baselines/                  canonical-order single-seed baselines (source_*, tent_*, sar_*)
    results/pilot/                      canonical-order single-seed initial AACE-TTA runs (aace_tta_*)
    results/                            fallback for any other custom config
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = ROOT / "results"


def _infer_dataset(stem, dataset=None):
    if dataset in ("cifar10", "cifar100"):
        return dataset
    if re.search(r"(?:^|_)cifar100(?:_|$)", stem):
        return "cifar100"
    if re.search(r"(?:^|_)cifar10(?:_|$)", stem):
        return "cifar10"
    return None


def result_dir(stem, dataset=None):
    """Return the results/ subdirectory for an experiment config stem."""
    ds = _infer_dataset(stem, dataset)
    if stem.startswith("main_") and ds is not None:
        return RESULTS_ROOT / "main" / ds
    if stem.startswith("tune_") and ds is not None:
        return RESULTS_ROOT / "tuning" / ds
    if stem.startswith("aace_tta_"):
        return RESULTS_ROOT / "pilot"
    if stem.startswith(("source_", "tent_", "sar_")):
        return RESULTS_ROOT / "baselines"
    return RESULTS_ROOT


def result_csv_path(stem, dataset=None, batches=False):
    """Return the summary (or *_batches) CSV path for an experiment config stem."""
    suffix = "_batches.csv" if batches else ".csv"
    return result_dir(stem, dataset=dataset) / f"{stem}{suffix}"
