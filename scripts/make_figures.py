"""
Report figures (WP7 D). Reads only results that already exist - the WP6 main runs
(results/main/{cifar10,cifar100}/main_seed{0,1,2}_*.csv and *_batches.csv) and the Source
runs (results/baselines/source_*.csv) - plus one analytic figure from src/losses; no
adaptation is run. Writes PNGs to docs/figures/.

Every curve is the mean over the 3 seeds. Colours follow the entity in every figure:
AACE / AACE-TTA blue, entropy / SAR orange, no-SAM control aqua, TENT and references gray.

Usage:  python scripts\\make_figures.py
"""
import csv
import math
import sys
import warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")                                           # files only, no window
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                                   # project root, so "src" imports
from src.datasets.cifar_c import CORRUPTIONS
from src.losses.aace import aace
from src.losses.entropy import entropy
from src.utils.paths import result_csv_path

OUT = ROOT / "docs" / "figures"
SEEDS = (0, 1, 2)
DATASETS = {"cifar10": "CIFAR-10-C", "cifar100": "CIFAR-100-C"}
# fixed entity -> colour (validated: blue / orange / aqua pass the CVD and normal-vision checks;
# aqua is below 3:1 contrast, so every figure names its lines in a legend or a direct label)
STYLE = {
    "aace_tta_norm": dict(label="AACE-TTA", color="#2a78d6", lw=2.0),
    "sar_norm":      dict(label="SAR", color="#eb6834", lw=2.0),
    "nosam":         dict(label="No SAM (ρ = 0)", color="#1baf7a", lw=2.0),
    "tent":          dict(label="TENT", color="#52514e", lw=1.6, ls="--"),
    "source":        dict(label="Source (no adaptation)", color="#a3a29d", lw=1.6, ls=":"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SHORT = {"gaussian_noise": "gauss", "shot_noise": "shot", "impulse_noise": "impulse",
         "defocus_blur": "defocus", "glass_blur": "glass", "motion_blur": "motion", "zoom_blur": "zoom",
         "snow": "snow", "frost": "frost", "fog": "fog", "brightness": "bright", "contrast": "contrast",
         "elastic_transform": "elastic", "pixelate": "pixel", "jpeg_compression": "jpeg"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


def summary(stem):
    """Summary CSV for <stem> -> {corruption: row}."""
    return {r["corruption"]: r for r in csv.DictReader(open(result_csv_path(stem)))}

def batches(stem, column):
    """One column of the *_batches.csv for <stem> as floats (NaN where empty)."""
    rows = csv.DictReader(open(result_csv_path(stem, batches=True)))
    return np.array([float(r[column]) if r[column] not in ("", "nan") else math.nan for r in rows])

def over_seeds(ds, setting, fn):
    with warnings.catch_warnings():                             # batch 1 has no cosine in any seed
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean([fn(f"main_seed{s}_{ds}_{setting}") for s in SEEDS], axis=0)

def errors(stem, column="error"):
    row = summary(stem)
    return [float(row[c][column]) for c in CORRUPTIONS]

def rolling(x, window=25):
    """Centred moving average that ignores NaN (the first cosine is NaN)."""
    out = np.full_like(x, math.nan)
    for i in range(len(x)):
        chunk = x[max(0, i - window // 2):i + window // 2 + 1]
        if np.isfinite(chunk).any():
            out[i] = np.nanmean(chunk)
    return out

def signed(v):
    return f"{round(v, 2) + 0.0:+.2f}"                          # never prints "-0.00"

def two_panels(title, sharey=False):
    """Two side-by-side panels with room above for a title and a one-row legend."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=sharey)
    fig.subplots_adjust(top=0.78, wspace=0.12 if sharey else 0.22)
    fig.suptitle(title, x=0.01, y=0.99, ha="left", fontsize=10)
    return fig, axes

def legend_row(fig, handles):
    """One shared legend row under the title."""
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=len(handles), fontsize=8)

def line_handle(key, label=None):
    style = {k: v for k, v in STYLE[key].items() if k != "label"}
    return plt.Line2D([], [], label=label or STYLE[key]["label"], **style)

def corruption_axis(ax, every_batch=False):
    if every_batch:                                             # 750 batches, 50 per corruption
        for k in range(1, 15):
            ax.axvline(50 * k, color=GRID, lw=0.6, zorder=0)
        ax.set_xticks([50 * k + 25 for k in range(15)])
        ax.set_xlim(0, 750)
    else:
        ax.set_xticks(range(15))
        ax.set_xlim(-0.3, 14.3)
    ax.set_xticklabels([SHORT[c] for c in CORRUPTIONS], rotation=45, ha="right")
    ax.grid(axis="x", visible=False)

def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"   wrote docs/figures/{name}")


print("=" * 80)
print("1. Gradient of the label logit vs confidence (analytic, 10 classes)")
top = torch.linspace(-0.5, 9.0, 400)
logits = torch.zeros(len(top), 10)
logits[:, 0] = top
logits.requires_grad_(True)
label = torch.zeros(len(top), dtype=torch.long)
curves = {}
for name, loss in [("cross-entropy", lambda z: F.cross_entropy(z, label, reduction="sum")),
                   ("entropy", lambda z: entropy(z).sum()),
                   ("AACE", lambda z: aace(z, label).sum())]:
    grad, = torch.autograd.grad(loss(logits), logits)
    curves[name] = grad[:, 0].abs().numpy()
p = logits.softmax(1)[:, 0].detach().numpy()
fig, ax = plt.subplots(figsize=(5.6, 3.5))
ax.plot(p, curves["AACE"], color="#2a78d6", lw=2.0)
ax.plot(p, curves["entropy"], color="#eb6834", lw=2.0)
ax.plot(p, curves["cross-entropy"], color="#a3a29d", lw=2.0, ls=":")
# inline labels placed where each curve is alone
ax.annotate("AACE (AACE-TTA): grows to 1", (0.97, 0.97), xytext=(-6, 0), textcoords="offset points",
            ha="right", va="bottom", fontsize=8)
ax.annotate("entropy (SAR):\nvanishes when confident", (0.93, 0.25), xytext=(6, 0), textcoords="offset points",
            ha="left", va="center", fontsize=8)
ax.annotate("cross-entropy", (0.2, 0.8), xytext=(6, 4), textcoords="offset points", fontsize=8)
ax.set_xlabel("confidence in the predicted class, $p_{\\hat y}$")
ax.set_ylabel("|∂ loss / ∂ label logit|")
ax.set_title("Perturbation-loss gradient as the model becomes confident", loc="left")
ax.set_xlim(0.1, 1.0)
ax.set_ylim(0, 1.08)
save(fig, "fig1_gradient_vs_confidence.png")

print("=" * 80)
print("2. Online error per corruption (continual stream)")
fig, axes = two_panels("Online error per corruption, mean of 3 seeds (SAR, AACE-TTA and no SAM overlap; "
                       "Fig. 3 shows their differences)", sharey=True)
for ax, (ds, title) in zip(axes, DATASETS.items()):
    ax.plot(range(15), errors(f"source_{ds}"), marker="o", ms=3, **STYLE["source"])
    for s in ("tent", "sar_norm", "nosam", "aace_tta_norm"):
        ax.plot(range(15), over_seeds(ds, s, errors), marker="o", ms=3, **STYLE[s])
    corruption_axis(ax)
    ax.set_ylim(0, 100)
    ax.set_title(title, loc="left")
axes[0].set_ylabel("online error (%)")
legend_row(fig, [line_handle(s) for s in ("source", "tent", "sar_norm", "nosam", "aace_tta_norm")])
save(fig, "fig2_error_per_corruption.png")

print("=" * 80)
print("3. Paired difference to the no-SAM control, per corruption")
fig, axes = two_panels("Error difference to the no-SAM control on the same image order "
                       "(large dot = mean of 3 seeds, small dots = seeds)", sharey=True)
for ax, (ds, title) in zip(axes, DATASETS.items()):
    ax.axhline(0, color=MUTED, lw=1.0)
    means = {}
    for k, s in enumerate(("sar_norm", "aace_tta_norm")):
        per_seed = np.array([np.subtract(errors(f"main_seed{sd}_{ds}_{s}"), errors(f"main_seed{sd}_{ds}_nosam"))
                             for sd in SEEDS])
        x = np.arange(15) + (k - 0.5) * 0.28
        for row in per_seed:
            ax.scatter(x, row, s=9, color=STYLE[s]["color"], alpha=0.45, lw=0)
        ax.scatter(x, per_seed.mean(0), s=30, color=STYLE[s]["color"], edgecolor="white", lw=0.8, zorder=3)
        means[s] = per_seed.mean()
    corruption_axis(ax)
    ax.set_title(f"{title}    mean: SAR {signed(means['sar_norm'])},  AACE-TTA {signed(means['aace_tta_norm'])}",
                 loc="left")
axes[0].set_ylabel("error difference (points)\nabove 0 = worse than no SAM")
dot = lambda s: plt.Line2D([], [], ls="", marker="o", ms=6, color=STYLE[s]["color"],
                           label=f"{STYLE[s]['label']} − no SAM")
legend_row(fig, [dot("sar_norm"), dot("aace_tta_norm")])
save(fig, "fig3_difference_to_no_sam.png")

print("=" * 80)
print("4. Perturbation-gradient norm over the stream")
fig, axes = two_panels("Size of the perturbation-loss gradient ‖g‖ over the stream (log scale, 25-batch average): "
                       "AACE's stays 3–9× larger and declines about half as much")
for ax, (ds, title) in zip(axes, DATASETS.items()):
    change = {}
    for s in ("aace_tta_norm", "sar_norm"):
        g = over_seeds(ds, s, lambda st: batches(st, "grad_norm"))
        ax.plot(np.arange(1, 751), rolling(g), **STYLE[s])
        change[s] = 100 * (np.nanmean(g[500:]) / np.nanmean(g[:250]) - 1)   # raw values, as in CLAUDE.md §6
    ax.set_yscale("log")                                        # equal relative change = equal height
    ax.yaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 3, 5, 7]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    corruption_axis(ax, every_batch=True)
    ax.set_title(f"{title}    last vs first third: AACE {change['aace_tta_norm']:+.0f}%, "
                 f"SAR {change['sar_norm']:+.0f}%", loc="left")
axes[0].set_ylabel("‖g‖ (log scale)")
legend_row(fig, [line_handle("aace_tta_norm", "AACE-TTA (AACE loss)"), line_handle("sar_norm", "SAR (entropy)")])
save(fig, "fig4_gradient_norm_stream.png")

print("=" * 80)
print("5. Consistency of the perturbation direction over the stream")
fig, axes = two_panels("Cosine between consecutive perturbation directions (25-batch average): "
                       "the AACE direction is consistent, SAR's is close to random (0)", sharey=True)
for ax, (ds, title) in zip(axes, DATASETS.items()):
    ax.axhline(0, color=MUTED, lw=1.0)
    mean = {}
    for s in ("aace_tta_norm", "sar_norm"):
        c = over_seeds(ds, s, lambda st: batches(st, "cosine"))
        ax.plot(np.arange(1, 751), rolling(c), **STYLE[s])
        mean[s] = np.nanmean(c)
    corruption_axis(ax, every_batch=True)
    ax.set_title(f"{title}    mean: AACE {mean['aace_tta_norm']:.2f}, SAR {mean['sar_norm']:.2f}", loc="left")
axes[0].set_ylabel("cosine")
legend_row(fig, [line_handle("aace_tta_norm"), line_handle("sar_norm")])
save(fig, "fig5_direction_consistency.png")

print("=" * 80)
print("6. Clean accuracy after each corruption (forgetting, variant A)")
fig, axes = two_panels("Forgetting: clean accuracy of the adapted model after each corruption (mean of 3 seeds); "
                       "SAR, AACE-TTA and no SAM overlap", sharey=True)
for ax, (ds, title) in zip(axes, DATASETS.items()):
    before = over_seeds(ds, "sar_norm", lambda st: float(summary(st)["before_adaptation"]["clean_acc"]))
    ax.axhline(before, color=STYLE["source"]["color"], lw=1.4, ls=":")
    ax.annotate(f"before adaptation: {before:.1f}%", (14.2, before), xytext=(0, 4), textcoords="offset points",
                ha="right", fontsize=8)
    for s in ("tent", "sar_norm", "nosam", "aace_tta_norm"):
        ax.plot(range(15), over_seeds(ds, s, lambda st: errors(st, "clean_acc")), marker="o", ms=3, **STYLE[s])
    corruption_axis(ax)
    ax.set_ylim(0, 100)
    ax.set_title(title, loc="left")
axes[0].set_ylabel("clean CIFAR accuracy (%)")
legend_row(fig, [line_handle(s) for s in ("tent", "sar_norm", "nosam", "aace_tta_norm")])
save(fig, "fig6_forgetting.png")

print("=" * 80)
print("ALL FIGURES WRITTEN")
