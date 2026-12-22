# Experiment Results

This directory contains all 180 raw CSV files produced by the evaluation runs, organized by experiment stage and dataset. Path resolution is centralized in [`src/utils/paths.py`](../src/utils/paths.py) and shared by `scripts/run_tta.py`, `scripts/run_queue.py`, and `scripts/make_figures.py`.

## Folder layout

| Folder | Files | Protocol | Corresponding configs | Description |
|---|---:|---|---|---|
| `main/cifar10/` | 36 | Continual (15 corruptions, severity 5, shuffled per seed 0–2, batch 200) | `configs/main/main_seed*_cifar10_*.yaml` | Main comparison (18 summary + 18 batch CSVs): TENT, SAR (norm/unnorm), AACE-TTA (norm/unnorm), No SAM ($\rho = 0$) |
| `main/cifar100/` | 36 | Continual (15 corruptions, severity 5, shuffled per seed 0–2, batch 200) | `configs/main/main_seed*_cifar100_*.yaml` | Same main comparison on CIFAR-100-C |
| `tuning/cifar10/` | 48 | Held-out 4-corruption stream (speckle noise, Gaussian blur, spatter, saturate; forgetting off) | `configs/tune/tune_cifar10_*.yaml` | Unnormalized $\rho$ grid (`0.005`–`0.5`), $\rho = 0$ control, normalized $\rho = 0.05$, and 3-seed noise-floor runs (24 summary + 24 batch CSVs) |
| `tuning/cifar100/` | 48 | Held-out 4-corruption stream (forgetting off) | `configs/tune/tune_cifar100_*.yaml` | Same held-out tuning sweep on CIFAR-100-C |
| `baselines/` | 8 | Continual, canonical image order, seed 0 | `configs/{source,tent,sar}_cifar{10,100}.yaml` | Baseline reproduction checks against CoTTA (Source, TENT) and PSMT (SAR). Includes `*_batches.csv` for SAR |
| `pilot/` | 4 | Continual, canonical image order, seed 0 | `configs/aace_tta_cifar{10,100}.yaml` | Initial canonical-order AACE-TTA runs before the 3-seed shuffled main study (2 summary + 2 batch CSVs) |

## File naming conventions

- `<config_stem>.csv` — per-corruption summary metrics for one run.
- `<config_stem>_batches.csv` — per-batch diagnostics recorded during adaptation (written for SAR, AACE-TTA, and No SAM runs).
- `main_seed{0,1,2}_{dataset}_{setting}.csv` where `setting` is one of `tent`, `sar_norm`, `sar_unnorm`, `aace_tta_norm`, `aace_tta_unnorm`, `nosam`.
- `tune_{dataset}_{method}_{norm|unnorm}_rho{value}[_seed{0,1,2}].csv` (and `tune_{dataset}_{method}_rho0.csv`).

## Column schemas

### Summary CSV (`<config_stem>.csv`)

| Column | Meaning |
|---|---|
| `corruption` | `before_adaptation`, one of the 15 test corruptions (or 4 held-out corruptions in `tuning/`), or `mean` |
| `error` | Online classification error (%) scored on each batch **before** updating on it |
| `clean_acc` | Accuracy (%) on all 10,000 clean test images after finishing that corruption (blank for `source_*.csv` and `tuning/` runs) |
| `clean_acc_source_stats` | Same clean accuracy evaluated with frozen source BatchNorm running statistics (blank when not measured) |

### Per-batch CSV (`<config_stem>_batches.csv`)

| Column | Meaning |
|---|---|
| `batch` | 1-indexed batch number across the stream (`1`–`750` for full 15-corruption runs at batch size 200) |
| `corruption` | Active corruption for that batch |
| `error` | Batch online error (%) |
| `grad_norm` | Perturbation-loss gradient norm $\lVert g \rVert$ before perturbation (`0.0` for `nosam`) |
| `cosine` | Cosine similarity between consecutive perturbation directions (empty/NaN on batch 1) |
| `reliable` / `reliable2` | Number of samples passing the entropy filter $E_0 = 0.4 \ln C$ before / after perturbation |
| `loss2` | Mean entropy of reliable samples at the perturbed point $\theta + \epsilon$ |
| `ema` | Exponential moving average of `loss2` used for model recovery |
| `reset` | `1` if the model triggered a recovery reset on that batch, else `0` |

## Reproducing figures from these CSVs

```powershell
python scripts\make_figures.py
```

This script reads `results/main/{cifar10,cifar100}/` and `results/baselines/source_*.csv` (plus an analytic curve from `src/losses/`) and writes `fig1`–`fig6` to [`docs/figures/`](../docs/figures/). No GPU or dataset download is required.
