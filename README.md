# AACE-TTA: Adaptive Adversarial Cross-Entropy Perturbation for Sharpness-Aware Continual Test-Time Adaptation

Bachelor Thesis Project (BTP-I), Department of Electronics and Electrical Communication Engineering, Indian Institute of Technology Kharagpur.

AACE-TTA is a PyTorch research framework that studies continual test-time adaptation (TTA) under image corruptions. It replaces the entropy-based perturbation step in [SAR](https://arxiv.org/abs/2302.12400) with a perturbation computed from the [AACE](https://www.vip.sc.eng.isct.ac.jp/proj/AACE/) loss on the model's own pseudo-labels, while keeping the weight update as unsupervised entropy minimization.

> **TL;DR (CIFAR-10-C & CIFAR-100-C, severity 5, continual stream, 3 seeds, batch size 200):**
> All re-implemented baselines match published continual numbers. On CIFAR-100-C, AACE-TTA avoids TENT's collapse (**32.26%** vs. **64.65%** error; forgetting **0.34** vs. **73.58** points) and lowers SAR's error from **32.48%** to **32.26%** (better in 44 of 45 seed–corruption pairs). However, a no-perturbation control (`ρ = 0`) achieves **32.29%**: the gain over SAR comes from removing a harmful effect of SAR's entropy perturbation, not from an added benefit of sharpness-aware adaptation at batch size 200.

---

## Problem

Image classifiers trained on clean data lose accuracy sharply when deployed on corrupted images (noise, blur, weather, digital compression). On CIFAR-10-C at severity 5, a WideResNet-28-10 with **94.77%** clean accuracy misclassifies **43.52%** of corrupted images.

**Test-time adaptation (TTA)** updates the deployed model online using only unlabeled test batches as they arrive. Standard entropy minimization (**TENT**) updates only batch-normalization (BN) scale and shift parameters (~0.05% of weights), but on long, continually changing corruption streams without resetting, confident wrong predictions reinforce themselves and the model can collapse — on CIFAR-100-C, TENT degrades to **64.65%** error (worse than **46.44%** with no adaptation).

**SAR** stabilizes TTA using sharpness-aware minimization (SAM), reliable-sample filtering, and model recovery resets. However, SAR picks its SAM perturbation using the gradient of the entropy loss, which **vanishes as predictions become confident** — weakening the perturbation signal exactly as adaptation proceeds.

---

## Approach

AACE-TTA tests whether replacing SAR's entropy-based perturbation with one from the **Adaptive Adversarial Cross-Entropy (AACE)** loss improves stability and accuracy. For a pseudo-label `ŷ = argmax f_θ(x)` and softmax probabilities `p = softmax(f_θ(x))`, AACE builds a stop-gradient adversarial target `t` that puts `0` on `ŷ` and distributes mass across the remaining classes proportionally to `p`, then computes `L_AACE = KL(t || p)`. Its gradient with respect to the predicted-class logit equals `p_ŷ`, so it **grows toward 1** as confidence increases instead of vanishing.

In this repo, `AACETTA` ([`src/methods/aace_tta.py`](src/methods/aace_tta.py)) subclasses `SAR` ([`src/methods/sar.py`](src/methods/sar.py)) and overrides **only** `perturbation_loss()` and `sam_sign = -1`:

1. Predict logits `f_θ(x)` on the incoming test batch, compute per-sample entropy, keep reliable samples `R = {i : H(x_i) < 0.4 ln C}`, and form pseudo-labels `ŷ = argmax f_θ(x)` (no gradient).
2. Compute the perturbation gradient `g = ∇_θ mean_{i ∈ R} L_AACE(f_θ(x_i), ŷ_i)`.
3. **Descend** AACE to move to a nearby worse point `θ + ε`, using either:
   - **normalized** perturbation `ε = −ρ · g / ‖g‖` (matches SAR's fixed radius `ρ = 0.05`), or
   - **unnormalized** perturbation `ε = −ρ · g` (lets the length follow `‖g‖`; matched-length `ρ` tuned on held-out corruptions).
4. Recompute entropy at `θ + ε`, filter again, and take the entropy gradient `g_2`.
5. Restore `θ` and update BN `γ, β` using `g_2` (SGD, lr `0.00025`, momentum `0.9`).
6. Update the entropy EMA and reset the model + optimizer if it drops below the rescaled recovery threshold `0.2 ln C / ln 1000`.

> **Important design correction:** Descending AACE moves the model *away* from `ŷ`, which is why the sign is `−1` during SAM's perturbation step (whereas SAR ascends entropy with sign `+1`). AACE is **never** descended as the weight-update loss; the update remains unsupervised entropy minimization.

---

## My Contributions

This repository distinguishes original project work from prior methods and external assets:

**Work done in this project:**
- Formulated **AACE-TTA**: using AACE on pseudo-labels strictly as SAR's SAM perturbation in continual unsupervised TTA, correcting an error in the initial proposal where AACE would have been descended as the weight update.
- Re-implemented the unified continual TTA benchmark (`Source`, `TENT`, `SAR`, `AACE-TTA`, and the `No SAM` control) in one PyTorch framework sharing identical models, BN configuration, data stream, and online evaluation.
- Verified correctness before running new experiments:
  - Stream loader is bit-identical to RobustBench's loader (`docs/verification/6_stream.txt`).
  - AACE loss and gradient match the authors' reference implementation to `0.0e+00` (`docs/verification/8_aace_loss.txt`).
  - At `ρ = 0`, `SAR` and `AACE-TTA` reduce to the same algorithm and produce identical results.
  - Diagnosed and fixed a Windows GPU-to-system-RAM memory spill using `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`docs/verification/7_memory.txt`).
- Designed the leak-free evaluation protocol: `ρ` tuned only on 4 held-out corruptions (using matched perturbation length `ρ = 0.05 / mean ‖g‖`), 3 seeded image orders with paired seed–corruption comparisons, clean-accuracy forgetting tracking after every corruption, and the `ρ = 0` no-SAM control.
- Executed 48 tuning runs + 36 main runs (~11 GPU hours) and generated the analysis figures and BTP-I report.

**Prior work and external assets used (not claimed as original):**
- **TENT** (Wang et al., ICLR 2021) — BN-only entropy minimization baseline and adaptation recipe.
- **SAR** (Niu et al., ICLR 2023) — reliable-sample filter, SAM-based TTA framework, and recovery reset.
- **AACE** (Ratchatorn & Tanaka, ICIP 2024) — adversarial cross-entropy loss originally proposed for supervised SAM.
- **CoTTA** (Wang et al., CVPR 2022) — 15-corruption continual protocol and published Source/TENT targets.
- **PSMT** (Tian & Lyu, ACCV 2024) — published SAR reference numbers used for reproduction verification.
- **CIFAR-10-C / CIFAR-100-C** (Hendrycks & Dietterich, ICLR 2019) and **RobustBench** pre-trained checkpoints (Croce et al., NeurIPS 2021) — no source models were trained from scratch.
- Reference repos cloned into `third_party/` (git-ignored) are **never imported**; they are used read-only by verification scripts only.

---

## Results

All metrics are computed directly from the committed CSVs in [`results/`](results/README.md). Every run streams 15 corruptions at **severity 5** in the canonical continual order (150,000 images, batch size 200, 750 adaptation steps, no reset between corruptions). **Online error** is scored on each batch *before* updating on it; **forgetting** is the drop in accuracy on all 10,000 clean test images after the full stream (percentage points).

### 1. Baseline reproduction check (canonical image order, seed 0)

| Method | CIFAR-10-C (ours) | CIFAR-10-C (published) | CIFAR-100-C (ours) | CIFAR-100-C (published) | Published source |
|---|---:|---:|---:|---:|---|
| Source | 43.52% | 43.5% | 46.44% | 46.4% | CoTTA (CVPR 2022) |
| TENT | 21.08% | 20.7% | 60.86% | 60.9% | CoTTA (CVPR 2022) |
| SAR | 20.12% | 20.3% | 32.37% | 31.9% | PSMT (ACCV 2024) |

*(Initial canonical-order AACE-TTA runs are archived in `results/pilot/`: `20.08%` on CIFAR-10-C and `32.18%` on CIFAR-100-C.)*

### 2. Main continual comparison (3 seeds, shuffled image order within each corruption)

Values are mean ± SD over seeds `0, 1, 2` (source does not adapt, so its error is order-invariant). Unnormalized `ρ` was chosen on the 4 held-out corruptions to match average perturbation length: `0.1` (SAR, C10), `0.02` (SAR, C100), and `0.01` (AACE-TTA, both).

| Method | CIFAR-10-C Error (%) | CIFAR-10-C Forgetting (pts) | CIFAR-100-C Error (%) | CIFAR-100-C Forgetting (pts) |
|---|---:|---:|---:|---:|
| Source (no adaptation) | 43.52 | — | 46.44 | — |
| TENT | 20.47 ± 0.51 | 8.16 ± 0.79 | 64.65 ± 1.51 | 73.58 ± 1.36 |
| SAR (normalized, `ρ = 0.05`) | 20.12 ± 0.02 | 0.76 ± 0.01 | 32.48 ± 0.05 | 0.35 ± 0.01 |
| SAR (unnormalized, matched `ρ`) | 20.14 ± 0.04 | 0.76 ± 0.02 | 32.48 ± 0.05 | 0.33 ± 0.06 |
| **AACE-TTA (normalized, `ρ = 0.05`)** | **20.09 ± 0.03** | 0.77 ± 0.01 | **32.26 ± 0.03** | 0.34 ± 0.04 |
| AACE-TTA (unnormalized, matched `ρ`) | 20.09 ± 0.04 | 0.75 ± 0.02 | 32.27 ± 0.03 | 0.32 ± 0.04 |
| No SAM (`ρ = 0` control) | 20.12 ± 0.04 | 0.75 ± 0.01 | 32.29 ± 0.01 | 0.31 ± 0.10 |

Clean accuracy before adaptation: **94.77%** (CIFAR-10) and **78.89%** (CIFAR-100). On CIFAR-100, TENT drops to ~**5.3%** clean accuracy after the stream; SAR, AACE-TTA, and No SAM all stay above **78.5%**.

### 3. Key findings and mechanism

- **Paired comparison vs. SAR and No SAM (45 seed–corruption pairs, normalized):**
  - On **CIFAR-100-C**, AACE-TTA beats SAR in **44/45** pairs (`−0.22` pts mean; `−0.24, −0.17, −0.24` by seed). However, SAR is *worse* than No SAM in **41/45** pairs (`+0.19` pts), while AACE-TTA is level with No SAM (`−0.03` pts, `31/1/13`).
  - On **CIFAR-10-C**, all methods with filtering/reset are within `0.03` pts (`AACE-TTA − SAR = −0.03`, `SAR − No SAM = 0.00`, `AACE-TTA − No SAM = −0.03`).
- **Perturbation behavior (`*_batches.csv`, mean of 3 seeds):**
  - The AACE perturbation gradient `‖g‖` is **6–9× larger** than SAR's on CIFAR-10-C (mean `4.44` vs. `0.62`) and **~3× larger** on CIFAR-100-C (mean `5.82` vs. `1.89`), declining less from the first to the last third of the stream (`−14%` / `−11%` vs. `−24%` / `−28%`).
  - Consecutive-batch direction cosine similarity is higher and steadier for AACE (`0.27` on C10-C, `0.14` on C100-C) than for SAR (`0.03` and `0.06`, close to random).

![Paired error difference of SAR and AACE-TTA relative to the no-SAM control](docs/figures/fig3_difference_to_no_sam.png)
*Figure 1 (`fig3_difference_to_no_sam.png`): Error difference to the no-SAM control (`ρ = 0`) on identical image orders. Above 0 means worse than not perturbing.*

![Perturbation-loss gradient norm over the 750-batch continual stream](docs/figures/fig4_gradient_norm_stream.png)
*Figure 2 (`fig4_gradient_norm_stream.png`): Perturbation gradient norm `‖g‖` over the continual stream (log scale, 25-batch moving average, mean of 3 seeds).*

### Limitations

- Evaluated across **3 seeds** without formal significance tests; differences on CIFAR-10-C are close to run-to-run variation.
- Tested at a **single batch size (200)**; SAR argues SAM helps most at small batches, which remains untested here (BTP-II future work).
- Only two CIFAR benchmarks with **BN-based CNNs** (no ImageNet-C, GroupNorm, or Vision Transformers; EATA and CoTTA were not re-run).
- `ρ` was selected on a short 4-corruption held-out stream (`speckle_noise`, `gaussian_blur`, `spatter`, `saturate`), which may not capture the full 15-corruption dynamics.
- Reset counts depend on `ρ` (since resets inspect entropy at `θ + ε`), so they are not used as a standalone stability metric.

---

## Tech Stack and Datasets

- **Language & ML:** Python 3.11.9, PyTorch `2.14.0+cu130`, torchvision `0.29.0+cu130`, RobustBench, NumPy 2.4.6, SciPy 1.17.1, Pandas 2.3.3, Matplotlib 3.11.2, PyYAML 6.0.3
- **Hardware used:** Windows 11, NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM, Blackwell / `sm_120`)
- **Datasets:** CIFAR-10 / CIFAR-100 (clean test sets, 10,000 images each) and CIFAR-10-C / CIFAR-100-C (15 standard test corruptions + 4 held-out tuning corruptions, severity 5)
- **Pre-trained models (RobustBench, `threat_model="corruptions"`):**
  - CIFAR-10: `Standard` (WideResNet-28-10, 94.77% clean accuracy)
  - CIFAR-100: `Hendrycks2020AugMix_ResNeXt` (AugMix ResNeXt-29, 78.89% clean accuracy)

---

## Project Structure

```text
aace-tta/
├── configs/                  YAML configs (8 canonical, 48 tuning, 36 main)
│   ├── main/                 WP6 3-seed shuffled main experiment configs
│   └── tune/                 Held-out 4-corruption ρ tuning configs
├── docs/
│   ├── figures/              Report figures (fig1–fig6) and corruption sample grid
│   └── verification/         Saved outputs of environment and unit verification checks
├── report/
│   ├── AACE-TTA_BTP_Report.pdf           Final BTP-I report
│   ├── AACE-TTA_BTP_Presentation_v3.pptx BTP-I evaluation presentation
│   ├── main.tex, Bibliography.bib        Self-contained LaTeX report source
│   └── Pictures/                         Report figures and institute logo
├── results/                  180 raw CSVs + results/README.md
│   ├── baselines/            Canonical-order Source, TENT, SAR (8 CSVs)
│   ├── pilot/                Canonical-order initial AACE-TTA runs (4 CSVs)
│   ├── tuning/{cifar10,cifar100}/   Held-out ρ sweep CSVs (96 CSVs)
│   └── main/{cifar10,cifar100}/     3-seed main comparison CSVs (72 CSVs)
├── scripts/
│   ├── run_tta.py            Run one YAML config (logs to logs/, saves to results/)
│   ├── run_queue.py          Run multiple configs sequentially; skips completed runs
│   ├── make_figures.py       Regenerate fig1–fig6 from committed CSVs
│   ├── download_*.py         Dataset download helpers
│   └── check_*.py            Environment, data, model, stream, memory, and loss checks
├── src/
│   ├── datasets/cifar_c.py   Continual CIFAR-C stream loader (seeded within-corruption shuffle)
│   ├── losses/               entropy.py, aace.py
│   ├── methods/              bn.py, sam.py, source.py, tent.py, sar.py, aace_tta.py
│   └── utils/                metrics.py, forgetting.py, paths.py, seed.py
├── constraints.txt           Reference version constraints (see setup notes below)
├── requirements.txt          Pinned pip freeze from the working environment
└── README.md
```

*(Git-ignored local directories created during setup: `.venv/`, `data/`, `checkpoints/`, `logs/`, `third_party/`.)*

---

## Setup and Reproducibility

Run in PowerShell from the repository root. Quote paths containing spaces.

### 1. Create environment and install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel "setuptools<81"
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

Install PyTorch **first**: the `+cu130` wheel (required for Blackwell / `sm_120` GPUs) exists only on PyTorch's index. Do **not** pass `-c constraints.txt` when installing `requirements.txt` (pip reports a false conflict between `torch==2.14.0+cu130` and `torch==2.14.0`).

### 2. Regenerate all figures without GPU or dataset downloads

The 180 raw CSVs are committed in `results/`, so all six report figures can be regenerated immediately after setting up Python (with `torch`, `numpy`, `matplotlib`):

```powershell
python scripts\make_figures.py
```

### 3. Download datasets (required to run adaptation experiments)

1. Clean CIFAR-10 and CIFAR-100 test sets:
   ```powershell
   python scripts\download_clean_cifar.py
   ```
2. Download the corrupted archives into `data\`, verify MD5 checksums, and extract:
   - `CIFAR-10-C.tar` (MD5 `56bf5dcef84df0e2308c6dcbcbbd8499`): https://zenodo.org/records/2535967
   - `CIFAR-100-C.tar` (MD5 `11f0ed0f1191edbf9fa23466ae6021d3`): https://zenodo.org/records/3555552
   ```powershell
   tar -xf data\CIFAR-10-C.tar -C data
   tar -xf data\CIFAR-100-C.tar -C data
   ```

Pre-trained RobustBench weights download automatically into `checkpoints\` on first run (always pass `model_dir="checkpoints"` to `load_model`).

### 4. Clone reference repositories (optional, verification only)

Only needed for `scripts\check_aace_loss.py` and read-only cross-checks; none of these repos are imported by `src/`.

```powershell
git clone --depth 1 https://github.com/T-Ratchatorn/AACE.git third_party\AACE
git clone --depth 1 https://github.com/DequanWang/tent.git third_party\tent
git clone --depth 1 https://github.com/mr-eggplant/SAR.git third_party\SAR
```

### 5. Verify environment and run experiments

Verification scripts (saved reference outputs live in [`docs/verification/`](docs/verification/)):

```powershell
python scripts\check_torch_gpu.py
python scripts\check_libraries.py
python scripts\check_datasets.py
python scripts\check_models.py
python scripts\check_stream.py
python scripts\check_memory.py --expandable
python scripts\check_aace_loss.py
python scripts\check_end_to_end.py
```

Quick smoke test (5 batches, saves nothing):

```powershell
python scripts\run_tta.py configs\aace_tta_cifar10.yaml --max-batches 5
```

Full single experiment (~13–18 min for SAR/AACE-TTA and ~9–12 min for TENT on an RTX 5050 Laptop GPU):

```powershell
python scripts\run_tta.py configs\main\main_seed0_cifar100_aace_tta_norm.yaml
```

Run an entire config queue (automatically skips configs whose CSV already exists in `results/`):

```powershell
python scripts\run_queue.py configs\main\*.yaml
```

### Known setup issues

- Windows Smart App Control blocked `pandas 3.0.6` → pinned `pandas==2.3.3`.
- `setuptools >= 81` removed `pkg_resources` (needed by RobustBench) → install `setuptools<81`.
- `pip install -r requirements.txt -c constraints.txt` fails (`torch==2.14.0+cu130` vs. `torch==2.14.0`) → install PyTorch first, then `requirements.txt` without `-c constraints.txt`.
- RobustBench downloads weights to `models\` by default (not git-ignored) → always pass `model_dir="checkpoints"`.
- Evaluating thousands of images in one batch triggers CUDA OOM → use mini-batches of 200.
- On 8 GB Windows GPUs, the default PyTorch allocator can spill into system RAM without raising an error → `scripts/run_tta.py` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before importing `torch`.

---

## Report, Figures, and Documentation

- **Final report (PDF):** [`report/AACE-TTA_BTP_Report.pdf`](report/AACE-TTA_BTP_Report.pdf)
- **LaTeX source:** [`report/main.tex`](report/main.tex) and [`report/Bibliography.bib`](report/Bibliography.bib) (self-contained `report` class; compile with pdfLaTeX + BibTeX)
- **Presentation (PPTX):** [`report/AACE-TTA_BTP_Presentation_v3.pptx`](report/AACE-TTA_BTP_Presentation_v3.pptx)
- **Results index & schemas:** [`results/README.md`](results/README.md)
- **All figures:** [`docs/figures/`](docs/figures/) (`cifar10c_samples_severity5.png`, [`fig1`](docs/figures/fig1_gradient_vs_confidence.png), [`fig2`](docs/figures/fig2_error_per_corruption.png), [`fig3`](docs/figures/fig3_difference_to_no_sam.png), [`fig4`](docs/figures/fig4_gradient_norm_stream.png), [`fig5`](docs/figures/fig5_direction_consistency.png), [`fig6`](docs/figures/fig6_forgetting.png))
- **Verification logs:** [`docs/verification/`](docs/verification/)

## References

- Ratchatorn, T., & Tanaka, M. (2024). *Adaptive Adversarial Cross-Entropy Loss for Sharpness-Aware Minimization.* Proc. IEEE ICIP.
- Niu, S., Wu, J., Zhang, Y., Wen, Z., Chen, Y., Zhao, P., & Tan, M. (2023). *Towards Stable Test-Time Adaptation in Dynamic Wild World.* Proc. ICLR.
- Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell, T. (2021). *Tent: Fully Test-Time Adaptation by Entropy Minimization.* Proc. ICLR.
- Wang, Q., Fink, O., Van Gool, L., & Dai, D. (2022). *Continual Test-Time Domain Adaptation.* Proc. IEEE/CVF CVPR.
- Foret, P., Kleiner, A., Mobahi, H., & Neyshabur, B. (2021). *Sharpness-Aware Minimization for Efficiently Improving Generalization.* Proc. ICLR.
- Tian, J., & Lyu, F. (2024). *Parameter-Selective Continual Test-Time Adaptation.* Proc. ACCV.
- Hendrycks, D., & Dietterich, T. (2019). *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* Proc. ICLR.
- Croce, F., et al. (2021). *RobustBench: A Standardized Adversarial Robustness Benchmark.* Proc. NeurIPS Datasets and Benchmarks Track.
