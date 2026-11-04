# CLAUDE.md — AACE-TTA (BTP)

> **Persistent project context for Claude sessions.** Read this file completely before any
> action. The companion file `PROJECT_HANDOVER.md` holds the full history, experiment logs,
> debugging records and the detailed roadmap. Read that too before writing code.

---

## 0. INSTRUCTIONS FOR THE NEXT CLAUDE SESSION

1. **Read this entire file and `PROJECT_HANDOVER.md` before doing anything else.**
2. **Inspect the actual codebase before trusting this document.** This documentation was written
   from conversation history by a session that had **no filesystem access to the user's machine**.
   Every file description is "as authored in conversation", not "as verified on disk".
   Start by running the verification block in §7 and compare the output with §5.
3. **Report any discrepancy** between this document and the real repository to the user *before*
   modifying anything.
4. Treat this documentation as the primary source of project context, superseded only by the
   actual code and by the user.
5. **Preserve existing implementation decisions** unless there is a strong technical reason to
   change them. Decisions marked 🔒 in §4 must not be changed without explicit discussion.
6. **Do not rewrite working code.** The five check scripts in `scripts/` are verified working.
7. **Never assume a discussed feature exists.** `src/` currently contains the WP2 framework
   (stream, error metric, seeding, forgetting measurement), the shared BN setup, the entropy
   loss, the verified AACE loss, the SAM perturb/restore helper, and four methods: Source, TENT,
   SAR and AACE-TTA (§5, §9), plus the WP6 infrastructure (seeded shuffle, `normalize:` key,
   run queue, held-out ρ tuning) and the 36 WP6 main runs. No WP7 ablations and no analysis
   notebooks/figures yet.
8. **Never fabricate experimental results.** Every number in §6 and in `PROJECT_HANDOVER.md` §7
   came from a command the user actually ran and pasted back. Numbers taken from papers are
   explicitly labelled as such. If you produce a new number, it must come from a real run whose
   output the user has shown you.
9. **Match existing conventions** (§8): module docstring, numbered print sections, a `check()`
   helper that appends to `results`, and a final `ALL ... PASSED` / `SOME CHECKS FAILED` line.
10. **Continue from §9 "Immediate next step".** Source-only, TENT and SAR all match published
    numbers; WP3–WP5 are complete (AACE-TTA has first single-run results); WP6 preparation is
    complete (decisions + held-out tuning, §6/§9); WP6 main runs are complete (§6); the user
    stopped experiments after WP6 — only WP7 D (figures) was done; next is the report (§9).
11. **Do not ask the user questions answered in this file** (hardware, versions, paths, decisions,
    professor's approval, dataset locations).
12. **Update this file and `PROJECT_HANDOVER.md`** whenever an architectural decision, experiment,
    milestone or significant bug fix occurs.

### Working style the user has explicitly requested (non-negotiable)

| Preference | What it means in practice |
|---|---|
| **Teach, don't just instruct** | This is the user's **first ML/DL project**. For every step explain *why this way*, the alternatives, the advantages, and the concepts/pitfalls a beginner needs. Explanations should be clear on every point unless it is very fundamental. |
| **One stage at a time** | Give **one** step, then **stop and wait** for the user to run it and paste the output. Verify the output before giving the next step. Never dump a whole implementation. |
| **Debug, don't skip** | If something fails, fix that issue before moving on. |
| **Never claim unverified success** | Do not state that something is installed, tested, implemented or working unless the user has run it and shown the result. |
| **No timelines** | Reports and plans must contain **no dates, durations or schedules**. Use ordered work packages instead. |
| **Reports are the user's own work** | Project documents are written in the **first person as the student** ("I propose…", "I refined…"). No meta-commentary about the report or about an assistant. |

---

## 1. Project identity

| Field | Value |
|---|---|
| **Title** | AACE-TTA: Stabilizing Unsupervised Test-Time Adaptation via Adaptive Adversarial Cross-Entropy |
| **Type** | Bachelor Thesis Project (BTP), single student |
| **Student** | Vivek (first name only given; full name/roll/department **not supplied** — title block of the proposal PDF still says only "Vivek") |
| **Domain** | Deep learning · Test-Time Adaptation (TTA) · out-of-distribution robustness · sharpness-aware optimization |
| **Status** | Setup phase **complete and approved by the supervisor**. WP2 evaluation framework built; **Source-only, TENT and SAR match published numbers**, including TENT's CIFAR-100-C collapse (§6). WP3–WP5 complete: **AACE-TTA 20.08% / 32.18% vs SAR 20.12% / 32.37%** (single deterministic run). WP6 complete (3 seeds): **AACE-TTA 20.09 / 32.26 vs SAR 20.12 / 32.48 vs no-SAM control 20.12 / 32.29** — the gain over SAR is removal of SAR's SAM harm (§6). Experiments stopped (user); figures done; report next. |
| **Project root** | `C:\E drive\Anti Gravity\BTP\aace-tta` (Windows; **path contains spaces — always quote it**) |
| **Git** | Local repository, branch `main`. No remote configured. |

### One-paragraph summary

A pre-trained image classifier loses accuracy when test images are corrupted (noise, blur, fog).
Test-Time Adaptation updates the deployed model online using only the unlabeled test stream.
The standard method, entropy minimization (TENT), is unstable: on long, continually shifting
streams it can collapse or forget the source domain. SAR (ICLR 2023) stabilizes TTA with
Sharpness-Aware Minimization (SAM), but computes its SAM perturbation from the **entropy
gradient, which vanishes as predictions become confident**. The AACE loss (ICIP 2024) was built
for exactly that failure in *supervised* SAM: its gradient *grows* near convergence. **This
project replaces SAR's entropy-based perturbation with an AACE-based perturbation computed from
the model's own pseudo-labels, while the weight update remains unsupervised entropy
minimization on the Batch-Normalization affine parameters.**

---

## 2. The method (corrected — this is the single most important section)

### ⚠️ The error that was found and fixed in the original proposal

The student's initial proposal said to update the BN parameters by gradient descent on AACE:

```
θ_BN ← θ_BN − η ∇L_AACE          ← WRONG. Do not implement this.
```

Reading the authors' reference implementation
(`third_party/AACE/adversarial_cross_entropy.py`) shows the AACE target assigns **zero
probability to the label/pseudo-label class**. Descending on AACE therefore pushes the model
*away from its own prediction* — it would actively unlearn. AACE is an **adversarial** objective,
usable only to pick SAM's worst-case direction. The authors use it in SAM's *perturbation step*
only; their weight update uses label-smoothed cross-entropy (see `third_party/AACE/train.py`).

### The corrected AACE-TTA update (per test batch)

```
1. logits = f_θ(x);  ŷ = argmax(logits).detach()        # pseudo-labels, no gradient
2. g = ∇_θ  L_AACE(f_θ(x), ŷ)                           # perturbation gradient
3. ε = −ρ · g / ||g||          (normalized; unnormalized ε = −ρ·g is an ablation)
4. θ ← θ + ε                                             # move to worst-case neighbour
5. g₂ = ∇_θ L_ent(f_{θ+ε}(x))                            # entropy gradient AT perturbed point
6. θ ← restore saved θ
7. optimizer.step() using g₂                             # update original θ
```

- Only BN affine parameters (`weight` = scale γ, `bias` = shift β) are trainable.
- The update objective stays **entropy** — fully unsupervised. Only the *choice of perturbation
  direction* differs from SAR. This isolates AACE's contribution.

### AACE loss definition (adaptive mode, threshold 0 — the reference default)

For logits z, p = softmax(z), pseudo-label ŷ, C classes:

```latex
t_{\hat{y}} = 0, \qquad
t_j = \frac{p_j}{\sum_{k \neq \hat{y}} p_k}\ (j \neq \hat{y}), \qquad
\mathcal{L}_{\mathrm{AACE}} = \mathrm{KL}(t \,\|\, p)
```

With t treated as a constant, ∂L_AACE/∂z = p − t, so |∂L_AACE/∂z_ŷ| = p_ŷ → 1 as the model
becomes confident, whereas |∂L_CE/∂z_ŷ| = 1 − p_ŷ → 0. **This non-vanishing gradient is the
entire premise of the project, and it has been verified numerically (§6).**

### 🔑 Sign convention — verified by reading both repositories

| File | Perturbation line | Direction |
|---|---|---|
| `third_party/AACE/sam.py` → `first_step` | `p.sub_(e_w)` | **Descends** the AACE loss |
| `third_party/SAR/sam.py` → `first_step` | `p.add_(e_w)` | **Ascends** the entropy loss |

Both move towards a *worse* (less confident / less correct) nearby point, which is what SAM
requires. For AACE-TTA use **`sub_`** (descend AACE), matching the AACE authors.

---

## 3. Research questions and scope

| ID | Question |
|---|---|
| **RQ1** (accuracy) | Does AACE-TTA reduce target error on CIFAR-10-C / CIFAR-100-C vs TENT and SAR under **continual** adaptation? |
| **RQ2** (forgetting) | Does it retain more clean-data accuracy after adapting through a long corruption sequence? |
| **RQ3** (mechanism) | Does the AACE perturbation keep larger / more consistent magnitude and direction over the stream than SAR's, and is that associated with fewer collapse events? |
| **RQ4** (robustness) | How do the effects change with batch size, perturbation radius ρ, and learning rate η? |

**In scope:** image classification; fully test-time adaptation (no source data, no labels used for
adaptation); BN-affine-only updates; CIFAR-10-C and CIFAR-100-C at severity 5; **continual**
protocol (15 corruptions in sequence, never reset).
**Optional if compute allows:** ImageNet-C; a GroupNorm/LayerNorm backbone for batch size 1.
**Out of scope:** training new source models; adversarial robustness; non-classification tasks.

**Hypotheses (not yet tested — label them as such):** H1 the AACE perturbation stays larger and
more consistent late in the stream; H2 this gives error ≤ SAR and < TENT; H3 forgetting is lower
than TENT, with the largest advantage over SAR at small batch sizes. **A negative result is an
acceptable outcome** provided the stability measurements explain it.

---

## 4. Locked decisions (🔒 = do not change without discussing with the user)

| # | Decision | Reason |
|---|---|---|
| 1 🔒 | **AACE only in the perturbation step; entropy for the update** | §2. Descending AACE directly destroys the model. |
| 2 🔒 | **SAR is the primary baseline**, and the stated research gap is "replace SAR's entropy perturbation with AACE" | SAR already combines SAM + TTA; the original "nobody has modified the loss surface" claim was indefensible. |
| 3 🔒 | **Continual protocol, no reset between corruptions** | Harder and more realistic than TENT's own episodic protocol. Dictates which published numbers are valid comparisons (§6). |
| 4 🔒 | **RobustBench standard checkpoints**, not self-trained models | Makes results directly comparable with TENT/SAR/CoTTA papers. No training needed. |
| 5 🔒 | **Only BN affine parameters adapted** (0.05% of weights) | Matches TENT/SAR; limits forgetting; cheap. |
| 6 | Baselines **required**: Source-only, TENT, SAR. **Optional**: EATA, CoTTA, FATA | Supervisor approved the plan without singling this out → treated as the report proposed. |
| 7 | Cost is **~2× TENT**, measured and reported, not claimed to be free | Two forward–backward passes per step. Verified: 2.01×. |
| 8 | BN models tested at **batch size ≥ 4**; batch size 1 only with GroupNorm/LayerNorm | BN statistics from one image are meaningless; SAR identifies BN as a main instability source. |
| 9 | **Re-implement every method in `src/`**; never import from `third_party/` | A fair comparison requires that everything except the adaptation rule be identical. |
| 10 | Project path keeps its spaces (`C:\E drive\Anti Gravity\BTP\aace-tta`) | User's explicit choice after being warned. **Quote all paths.** |
| 11 | PyTorch pinned to the **`cu130`** build | RTX 5050 is Blackwell (sm_120); the cu126 build has no sm_120 kernels and cu132 exceeds the driver's CUDA 13.1. |

### Rejected alternatives

- Minimizing AACE directly (decision 1) — breaks the model.
- Importing/running the reference repos' own `main.py` — written for ImageNet, old PyTorch (SAR
  requires 1.9), extra deps (`pycm`), and each has its own evaluation loop → unfair comparison.
- `pandas` 3.x — blocked by Windows Smart App Control (§ handover). Pinned to 2.3.3.
- `setuptools` ≥ 81 — removed `pkg_resources`, which RobustBench imports. Pinned `<81`.
- Using `-c constraints.txt` on the `requirements.txt` install — pip reads
  `torch==2.14.0+cu130` vs `torch==2.14.0` as a conflict. Install PyTorch first instead.

---

## 5. Repository structure (verified on disk at the start of the WP2 session)

```text
C:\E drive\Anti Gravity\BTP\aace-tta\
├── .venv/                     Python 3.11.9 venv                    [gitignored]
├── .vscode/
│   └── settings.json          interpreter path + "PowerShell (venv)" terminal profile
├── checkpoints/                                                      [gitignored]
│   ├── cifar10/corruptions/Standard.pt                      292 MB
│   └── cifar100/corruptions/Hendrycks2020AugMix_ResNeXt.pt   27.7 MB
├── configs/                   {source,tent,sar,aace_tta}_cifar{10,100}.yaml (one config per run)
│   └── tune/                  48 held-out tuning configs (4 held-out corruptions, forgetting off):
│                              unnorm ρ grid, normalized ρ 0.05, ρ = 0 control, normalized × seeds 0-2
│   └── main/                  36 WP6 main-run configs main_seed{0,1,2}_{dataset}_{setting}.yaml
├── data/                                                             [gitignored]
│   ├── cifar-10-batches-py/   clean CIFAR-10 (10,000 test images)
│   ├── cifar-100-python/      clean CIFAR-100 (10,000 test images)
│   ├── CIFAR-10-C/            20 files: 15 standard + 4 held-out corruptions + labels.npy
│   └── CIFAR-100-C/           21 files: the same + README.txt
├── docs/
│   ├── .gitkeep
│   ├── figures/cifar10c_samples_severity5.png    16-panel corruption figure
│   ├── figures/fig1…fig6_*.png    report figures from scripts/make_figures.py (WP7 D)
│   └── verification/1_gpu.txt … 7_memory.txt     saved check outputs
├── logs/                      <config>.log written live by run_tta.py  [gitignored]
├── notebooks/                 EMPTY (.gitkeep)
├── results/                   <config>.csv per run (source: error only; tent/sar: error + 2 clean-accuracy columns)
│                              + <config>_batches.csv (per batch: error + method stats; sar onwards)
├── scripts/                   check/download scripts + run_tta.py — see §5.1
├── src/
│   ├── __init__.py
│   ├── datasets/cifar_c.py    ✅ continual stream: CORRUPTIONS, load_corruption(), continual_stream()
│   ├── losses/entropy.py      ✅ entropy(logits)
│   ├── losses/aace.py         ✅ aace_target(logits, y, mode), aace(...): per-sample KL(t‖p); modes ada/rand/const
│   ├── methods/source.py      ✅ Source(model): eval() + no_grad(); defines the method interface
│   ├── methods/bn.py          ✅ configure_bn(model): TENT's BN-only recipe, shared by all methods
│   ├── methods/tent.py        ✅ Tent(model, lr, beta, weight_decay): Adam, 1 step, no reset
│   ├── methods/sam.py         ✅ SAM(params, rho, sign, normalize): perturb() / restore(); sign +1 = SAR, −1 = AACE; .cosine
│   ├── methods/sar.py         ✅ SAR(model, num_classes, ..., use_filter, use_reset): perturbation_loss() hook; .stats
│   ├── methods/aace_tta.py    ✅ AACETTA(SAR): sam_sign = −1, perturbation_loss = AACE on reliable pseudo-labels
│   ├── utils/metrics.py       ✅ ErrorMeter: online error per corruption + mean
│   ├── utils/forgetting.py    ✅ bn_source_stats(), clean_accuracy() on a deepcopy (variants A and B)
│   └── utils/seed.py          ✅ set_seed()
├── third_party/               reference code, READ-ONLY              [gitignored]
│   ├── AACE/    18 files, NO LICENSE  — T-Ratchatorn/AACE
│   ├── tent/    11 files, MIT         — DequanWang/tent
│   └── SAR/     40 files, BSD-3-Clause— mr-eggplant/SAR
├── .gitignore
├── constraints.txt            torch==2.14.0 / torchvision==0.29.0 / setuptools<81
├── requirements.txt           full `pip freeze` of the working environment
└── README.md                  rebuild instructions (updated after the folder move)
```

### 5.1 `scripts/` — the only executable code that exists

| File | Purpose | Status |
|---|---|---|
| `check_torch_gpu.py` | PyTorch/CUDA/cuDNN versions, sm_120 presence, CPU-vs-GPU matmul, Conv+BN forward/backward, peak memory | ✅ passes |
| `check_libraries.py` | Imports 10 libraries, prints versions, re-confirms torch is still `+cu130` | ✅ passes |
| `check_datasets.py` | All 4 datasets: counts, array shapes/dtype, label alignment, RobustBench loader, writes the 16-panel figure | ✅ passes |
| `check_models.py` | Loads both RobustBench models from `checkpoints/`, clean accuracy in mini-batches of 200, peak memory | ✅ passes |
| `check_end_to_end.py` | 6 sections: gradient behaviour, source accuracy under corruption, BN-only setup, one AACE-TTA update, 5-batch stream, TENT-vs-AACE timing | ✅ passes |
| `check_stream.py` | Verifies `src/datasets/cifar_c.py`: order, **bit-identical to RobustBench's loader** (15/15, both datasets), severity slicing, 750-batch structure, labels; section 5 (WP6): seeded shuffle reproducible, unaffected by the global RNG, a permutation with labels attached | ✅ passes (incl. section 5) |
| `run_queue.py` | Runs configs back-to-back, each in its own `run_tta.py` process: `python scripts\run_queue.py configs\tune\*.yaml [--force] [--max-batches N]`. Expands wildcards itself (PowerShell does not); **skips configs whose results CSV has a mean row**; appends to `logs/queue.log`; ends with a summary table; exit 1 if any run failed. In smoke-test mode the error column is blank | ✅ works (48 tuning runs) |
| `run_tta.py` | **Experiment entry point.** `python scripts\run_tta.py configs\<name>.yaml [--log-every N] [--max-batches N]` → per-corruption online error, clean accuracy after each corruption (forgetting A and B), mean, saved to `results/<name>.csv`; live log in `logs/<name>.log` (`Get-Content logs\<name>.log -Wait`). `--max-batches` = quick timing test, saves nothing. Sets `expandable_segments` before importing torch. `build_method()` maps `cfg["method"]` to a class; logs the method's `derived` values and every reset; writes `results/<name>_batches.csv` from the method's `.stats`. Optional config keys: `corruptions` (default the 15), `shuffle` (default false; true → images shuffled within each corruption with seed `seed`), `normalize`, `filter`, `reset` (default true), `forgetting` (default true; false skips clean evaluation, CSV clean columns blank) | ✅ works (all four methods) |
| `make_figures.py` | Report figures from existing results only (WP6 main runs + Source; fig 1 analytic): fig1 gradient vs confidence, fig2 error per corruption, fig3 paired difference to no SAM, fig4 ‖g‖ over the stream, fig5 direction cosine, fig6 forgetting → `docs/figures/`. Means over 3 seeds; fixed colours (AACE blue, SAR orange, no SAM aqua, TENT gray) | ✅ all 6 written and inspected |
| `check_aace_loss.py` | `src/losses/aace.py` vs `third_party/AACE` (read only here): values + gradients, all 3 modes, target properties, grad = p − t, growing label gradient, saturation, GPU | ✅ passes (`docs/verification/8_aace_loss.txt`) |
| `check_memory.py` | VRAM free at start; 6 TENT steps on each model: ms/step, peak allocated/reserved, fits-in-VRAM check. `--expandable` flag | ✅ passes with `--expandable` |
| `download_clean_cifar.py` | torchvision download of clean CIFAR-10/100 | ✅ ran |
| `download_corruptions.py` | Resumable downloader for the two `.tar` archives | ⚠️ **written and committed but never used** — archives were downloaded via Chrome instead |

**`check_end_to_end.py` is the reference implementation to copy from for WP5.** It already
contains a correct, working `entropy()`, `aace()` and `aace_tta_step()` written longhand.

---

## 6. Verified measurements (real runs — safe to quote)

### Environment (`docs/verification/1_gpu.txt`, `2_libraries.txt`)

| Item | Value |
|---|---|
| OS / RAM | Windows 11 Home Single Language, build 26200, x64 / 24,205 MB |
| GPU | NVIDIA GeForce RTX 5050 Laptop, **7.96 GB** usable (8151 MiB), compute capability **12.0 (sm_120)**, Blackwell |
| NVIDIA driver | 592.82 (supports CUDA ≤ 13.1) |
| PyTorch / torchvision | **2.14.0+cu130 / 0.29.0+cu130**, CUDA 13.0, cuDNN 9.24.0 |
| Build architectures | sm_75, sm_80, sm_86, sm_90, sm_100, **sm_120** ✓ |
| Python / Git / IDE | 3.11.9 (python.org, 64-bit) / 2.55.0 / Antigravity 2.5.5 (VS Code OSS 1.107.0) |
| Matmul 4096² | CPU 0.279 s, GPU 0.0168 s → **16.6×**; max |CPU−GPU| = 1.19e-03 (TF32, expected) — archived run; an earlier run gave 0.251 s / 0.0183 s / 13.7× |

### Datasets (`3_datasets.txt`)

| Item | Value |
|---|---|
| CIFAR-10-C.tar | 2,918,471,680 B, MD5 `56bf5dcef84df0e2308c6dcbcbbd8499` ✓ matches Zenodo |
| CIFAR-100-C.tar | 2,918,473,216 B, MD5 `11f0ed0f1191edbf9fa23466ae6021d3` ✓ matches Zenodo |
| Every corruption file | shape (50000, 32, 32, 3), dtype uint8 ✓ |
| Label alignment | first 10,000 CIFAR-C labels == clean test labels ✓ |

### Source models (`4_models.txt`)

| Model | Dataset | Clean accuracy (2,000 images) |
|---|---|---|
| `Standard` (WideResNet-28-10) | CIFAR-10 | **94.25%** |
| `Hendrycks2020AugMix_ResNeXt` (ResNeXt-29) | CIFAR-100 | **78.45%** |

Peak GPU memory 1,155 MB with mini-batches of 200.

### End-to-end AACE-TTA smoke test (`5_end_to_end.txt`)

Settings: seed 0, batch 200, SGD lr 1e-3 momentum 0.9, **ρ = 0.05**, CIFAR-10 `Standard` model,
`gaussian_noise` severity 5.

| Measurement | Result |
|---|---|
| Gradient norm w.r.t. logits, p_ŷ = 0.23 → 0.997 | cross-entropy **0.8096 → 0.0032**; entropy **0.1878 → 0.0253**; **AACE 0.2445 → 1.0509** |
| Source accuracy, gaussian_noise sev 5, 200 images | **24.5%** (clean = 94.25%) |
| Trainable parameters | **17,952 / 36,479,194 = 0.05%** (all BN γ, β) |
| One update | ‖g‖ = 5.2112; BN params moved 8.66e-04; conv weights unchanged ✓; batch entropy 0.2201 → 0.2194 |
| 5 consecutive updates, no reset | all values finite ✓ |
| Time per batch of 200 | TENT **1215 ms**, AACE-TTA **2442 ms** → **2.01×** |
| Peak GPU memory | **3,824 MB** of 8,151 MB |

### ✅ Source-only, continual stream (`run_tta.py`, results/source_cifar*.csv) — WP2 acceptance PASSED

Batch 200, severity 5, 15 corruptions in canonical order, `model.eval()` + `no_grad()`.

| | CIFAR-10-C (`Standard`) | CIFAR-100-C (`Hendrycks2020AugMix_ResNeXt`) |
|---|---|---|
| **Mean error (ours)** | **43.52%** | **46.44%** |
| Published (CoTTA Tables 2 / 4) | 43.5% | 46.4% |
| Per-corruption | all 15 match the published row after rounding to 0.1 | all 15 match after rounding |
| Wall time / peak GPU memory | 3.0 min / 691 MB | 2.0 min / 1,155 MB |

Ours, CIFAR-10-C: 72.32 65.72 72.92 46.95 54.32 34.75 42.02 25.09 41.32 26.00 9.31 46.72 26.58 58.45 30.30.
Ours, CIFAR-100-C: 72.98 67.99 39.37 29.33 54.12 30.80 28.76 39.47 45.80 50.28 29.51 55.05 37.21 74.69 41.22.
(Published per-corruption rows checked against the CoTTA paper on 2026-11-02.)

### ✅ TENT, continual stream (results/tent_cifar*.csv) — WP3 TENT acceptance PASSED

Adam lr 0.001, β₁ 0.9, wd 0, 1 step, batch 200, no reset, seed 0.

| | CIFAR-10-C | CIFAR-100-C |
|---|---|---|
| **Mean error (ours)** | **21.08%** | **60.86%** |
| Published TENT-continual (CoTTA) | 20.7% | 60.9% |
| Clean accuracy before → after stream, **A (as deployed, RQ2 number)** | 94.77% → 84.64% (**−10.13**) | 78.89% → 7.66% (**−71.23**) |
| Clean accuracy after stream, B (source BN stats restored, diagnostic) | 37.14% | 1.26% |

Ours, C10: 24.78 20.52 28.64 14.47 31.81 16.97 15.62 20.53 19.94 18.31 12.04 17.44 24.67 21.31 29.12.
CoTTA, C10: 24.8 20.6 28.6 14.4 31.1 16.5 14.1 19.1 18.6 18.6 12.2 20.3 25.7 20.8 24.9 — first four
match to 0.1, later drift ±4 (accumulated numerical differences over 750 updates; seed spread to
be quantified in WP6).
Ours, C100: 37.18 35.71 41.76 37.53 50.60 47.63 47.61 57.57 63.32 70.62 71.15 81.74 87.30 90.20 92.94.
CoTTA, C100: 37.2 35.8 41.7 37.9 51.2 48.3 48.5 58.4 63.7 71.1 70.4 82.3 88.0 88.5 90.4. **The
collapse is reproduced**: error rises 37% → 93%, worse than Source (46.4%).
Clean accuracy at 10,000 images (first full-set measurement): C10 94.77%, C100 78.89%.

### ✅ SAR, continual stream (results/sar_cifar*.csv, *_batches.csv) — WP3 SAR sanity PASSED

SGD lr 0.00025 momentum 0.9, SAM ρ 0.05 (ascend, normalized), all BN layers, E₀ = 0.4·ln C
(0.921 / 1.842), e_m = 0.2·ln C/ln 1000 (0.0667 / 0.1333), EMA 0.9, recovery resets model +
optimizer. Cross-checked against `third_party/SAR` on a toy model: parameters identical (0.00) in
the empty / partial / full filter and reset paths.

| | CIFAR-10-C | CIFAR-100-C |
|---|---|---|
| **Mean error (ours)** | **20.12%** | **32.37%** |
| Published SAR (PSMT, ACCV 2024 Tables 1–2; settings unpublished) | 20.3% | 31.9% |
| Clean accuracy before → after, A | 94.77 → 94.00 (**−0.77**) | 78.89 → 78.66 (**−0.23**) |
| Clean accuracy after, B | 94.83 | 76.45 |
| Model resets | 3 (batches 520–522, `brightness`) | 0 |
| Time (adapt + clean eval) / peak reserved | 17.3 min (11.4 + 5.9), ~909 ms/batch / 3.96 GB | 13.1 min (9.1 + 4.0), ~726 ms/batch / 5.48 GB |

Ours, C10: 27.90 25.80 35.82 12.69 34.62 13.96 11.79 16.97 16.92 14.56 8.34 12.59 23.63 19.37 26.86.
PSMT, C10: 28.3 26.0 35.8 12.7 34.8 13.9 12.0 17.5 17.6 14.9 8.2 13.0 23.5 19.5 27.2 (all within 0.7).
Ours, C100: 41.44 38.23 39.91 25.92 38.32 27.67 25.38 32.07 30.93 37.21 24.19 27.26 31.57 28.53 36.93.
PSMT, C100: 40.5 34.9 37.1 25.7 37.2 28.1 25.6 31.9 30.9 35.9 25.1 27.8 31.8 29.0 37.3 (early noise
corruptions differ by up to 3.3, later ones within 1.3).
**No collapse**: CIFAR-100 error stays 24–41% across the stream (TENT: 37% → 93%).
The 3 CIFAR-10 resets are *false alarms*: `brightness` is easy (Source error 9.3%), so a healthy
model's entropy falls below e_m; after a reset the EMA restarts from one batch, hence 3 in a row.
⚠️ **Confound to remember:** SAR also uses a 4× smaller lr with SGD than TENT's Adam 0.001, so
"SAR forgets less than TENT" mixes SAM with step size. AACE-TTA vs SAR is clean (same lr).

### 🔬 AACE-TTA vs SAR — first results (results/aace_tta_cifar*.csv, *_batches.csv)

Identical settings to SAR (same configs except `method`); single run each, and the pipeline is
**fully deterministic** (two CIFAR-10 runs identical to every decimal), so there is no
variance estimate yet.

| | SAR C10 | AACE-TTA C10 | SAR C100 | AACE-TTA C100 |
|---|---|---|---|---|
| **Mean error** | 20.12 | **20.08** | 32.37 | **32.18** |
| Corruptions better / equal / worse vs SAR | — | 11 / 3 / 1 | — | **15 / 0 / 0** |
| Batches better / equal / worse (of 750) | — | 91 / 624 / 35 | — | 306 / 281 / 163 |
| Clean acc. after stream, A (drop) | 94.00 (0.77) | 94.00 (0.77) | 78.66 (0.23) | 78.50 (0.39) |
| Resets | 3 | 1 | 0 | 0 |
| Time / ms per batch | 17.3 min / ~909 | 17.3 min / ~911 | 13.1 min / ~726 | 13.2 min / ~730 |

Ours AACE-TTA C10: 27.90 25.78 35.72 12.68 34.51 13.88 11.81 16.89 16.85 14.47 8.34 12.57 23.57 19.37 26.82.
Ours AACE-TTA C100: 41.42 38.02 39.72 25.75 38.03 27.51 25.32 31.86 30.52 36.71 24.12 27.01 31.43 28.47 36.84.
Largest C100 gains mid-stream: fog −0.50, frost −0.41, glass −0.29.

**Mechanism (RQ3), mean perturbation-gradient norm ‖g‖ by thirds of the stream:**

| Batches | SAR C10 | AACE C10 | SAR C100 | AACE C100 |
|---|---|---|---|---|
| 1–250 | 0.766 | 4.956 | 2.306 | 6.273 |
| 251–500 | 0.534 | 4.089 | 1.730 | 5.595 |
| 501–750 | 0.576 | 4.273 | 1.651 | 5.574 |

- AACE's ‖g‖ is 6–9× SAR's on C10 and 2.5–3.8× on C100; the ratio is largest on the easiest
  (most confident) corruptions — e.g. C10 brightness 9.2×.
- On C100 SAR's ‖g‖ falls 28% from the first to the last third, AACE's only 11% — partial support
  for H1. On C10 neither declines with stream position (it tracks corruption difficulty).
- AACE perturbation cosine between consecutive batches: ~0.17–0.36 (C10), ~0.08–0.24 (C100).
  SAR's cosine is not logged (its runs predate the statistic) — rerun needed.
- ⚠️ **Normalized perturbation**: ε = −ρ·g/‖g‖ has length ρ regardless of ‖g‖, so AACE's larger
  gradient changes only the *direction*. This likely explains why the gains are small. The
  unnormalized variant (the AACE authors' default) and the ρ sweep are where magnitude matters.
- ⚠️ Effects are 0.04 (C10) and 0.19 (C100) points from one deterministic run each: **not yet
  evidence**. Batches and corruptions in a continual stream are not independent samples.

### ✅ AACE loss module (`check_aace_loss.py`) — WP4 acceptance PASSED

- Matches the authors' implementation **exactly** (max |diff| 0.0 in loss and gradient) for
  C = 10 and 100, four logit scales, pseudo-labels and random labels; `const` and `rand` modes
  also 0.0. GPU vs CPU reference: 4.3e-07.
- Target is 0 on the label, sums to 1, has no gradient; gradient w.r.t. logits = p − t.
- **Label-logit gradient vs confidence** (10 classes, logits [top, 0, …]) — thesis-figure data:

| p_ŷ | cross-entropy | entropy | AACE |
|---|---|---|---|
| 0.100 | 0.9000 | 0.0000 | 0.1000 |
| 0.232 | 0.7680 | 0.1782 | 0.2320 |
| 0.451 | 0.5491 | 0.4952 | 0.4509 |
| 0.858 | 0.1415 | 0.4859 | 0.8585 |
| 0.978 | 0.0218 | 0.1281 | 0.9782 |
| 0.997 | 0.0030 | 0.0240 | 0.9970 |
| 1.000 | 0.0004 | 0.0041 | 0.9996 |

  AACE = p_ŷ at every point. Entropy's gradient is 0 at the uniform prediction, peaks at middling
  confidence and vanishes when confident. (These are gradients w.r.t. *logits* on synthetic inputs;
  behaviour w.r.t. BN parameters on real data is what RQ3 measures.)
- Saturated logits (gap 120): reference returns NaN, ours 0.0 (deliberate `clamp_min(1e-12)`).

### 🎛️ WP6 held-out tuning (configs/tune/, results/tune_*.csv) — 48 runs

Stream: the 4 **held-out** corruptions (speckle_noise → gaussian_blur → spatter → saturate,
severity 5, 200 batches), never the 15 test corruptions. Everything else as the main SAR /
AACE-TTA configs; `forgetting: false`. ~2.5 (C100) / ~3.1 (C10) min per run.

**Mean held-out error (%), canonical image order:**

| ρ | 0 (no SAM) | 0.005 | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 | 0.5 | norm. 0.05 |
|---|---|---|---|---|---|---|---|---|---|
| SAR C10 | 15.98 | 15.97 | 15.99 | 15.97 | 15.97 | 15.98 | 15.97 | 15.99 | 15.97 |
| AACE C10 | 15.98 | 15.98 | 15.96 | 15.94 | 15.97 | 15.97 | 15.93 | 15.86 | 15.95 |
| SAR C100 | 29.41 | 29.44 | 29.48 | 29.55 | 29.69 | 29.86 | 29.74 | 29.58 | 29.56 |
| AACE C100 | 29.41 | 29.39 | 29.41 | 29.41 | 29.62 | 29.77 | 29.72 | 30.51 | 29.39 |

(ρ columns 0.005–0.5 are unnormalized, ε = ρ·g.) Mean ‖g‖ on this stream: SAR 0.567 / 1.95,
AACE 4.27 / 6.22 (C10 / C100).

**Noise floor — normalized ρ 0.05, `shuffle: true`, seeds 0 / 1 / 2:**

| | seeds | SD | AACE − SAR, same seed |
|---|---|---|---|
| SAR C10 | 16.08 / 15.96 / 15.88 | 0.10 | |
| AACE C10 | 16.06 / 15.95 / 15.88 | 0.09 | −0.02 / −0.01 / 0.00 |
| SAR C100 | 29.78 / 29.69 / 29.74 | 0.05 | |
| AACE C100 | 29.58 / 29.53 / 29.59 | 0.03 | **−0.20 / −0.16 / −0.15** |

Findings:
- **ρ = 0 correctness test passed:** SAR and AACE-TTA at ρ = 0 are bit-identical (all 200
  per-batch errors, loss2 difference 0.0, same resets) on both datasets — the methods differ only
  in the perturbation, nothing leaks between the two passes.
- **C10: ρ has no measurable effect** — the whole grid spans 0.13 points, less than the 0.20
  seed range. The apparent best (AACE ρ 0.5) is noise.
- **C100: smaller ρ is better for both**, sliding towards ρ = 0. On this short stream SAR's
  normalized SAM is 0.15 worse than no SAM (~3 SD); AACE's perturbation is neutral (29.39 vs
  29.41). So "AACE beats SAR" may be "AACE avoids SAR's harm" — the full-stream ρ = 0 control
  must separate these (SAM's claimed benefit is long-stream stability).
- **C100: AACE-TTA < SAR on every seed** by 0.15–0.20 (paired; image-order luck moves both
  methods together) — consistent with the full-stream −0.19. First evidence-like result for H2;
  held-out, short stream.
- **Resets are confounded with ρ:** C10 ρ = 0 has 8 (false-alarm, `saturate`) resets vs 0–4 with
  SAM, because the reset EMA uses entropy *at the perturbed point*, which a perturbation raises.
  Reset counts partly measure perturbation size, not model health — caveat for RQ3.

**Decision (user, WP6): matched-length unnormalized ρ** = 0.05 / mean held-out ‖g‖, rounded to
the grid — **SAR C10 0.1, SAR C100 0.02, AACE C10 0.01, AACE C100 0.01**. Argmin selection was
rejected (C10 is noise; C100 slides to ρ = 0). Matched length makes normalized vs unnormalized
differ only in whether ε's size follows ‖g‖ over the stream (H1).

### ✅ WP6 main runs (configs/main/, results/main_seed{0,1,2}_*.csv) — 36 runs, mean ± SD over 3 seeds

Full 15-corruption continual stream, batch 200, severity 5, `shuffle: true` (seed = image order
within each corruption), forgetting on. Settings as §9 decisions. Source is order-independent
(no adaptation) → `results/source_cifar*.csv` (43.52 / 46.44) applies to every seed.

| Setting | C10 error | C10 forget A | C100 error | C100 forget A |
|---|---|---|---|---|
| TENT | 20.47 ± 0.51 | 8.16 ± 0.79 | **64.65 ± 1.51** | **73.58 ± 1.36** |
| SAR, normalized ρ 0.05 | 20.12 ± 0.02 | 0.76 ± 0.01 | 32.48 ± 0.05 | 0.35 ± 0.01 |
| SAR, unnormalized ρ 0.1 / 0.02 | 20.14 ± 0.04 | 0.76 ± 0.02 | 32.48 ± 0.05 | 0.33 ± 0.06 |
| **AACE-TTA, normalized ρ 0.05** | **20.09 ± 0.03** | 0.77 ± 0.01 | **32.26 ± 0.03** | 0.34 ± 0.04 |
| AACE-TTA, unnormalized ρ 0.01 | 20.09 ± 0.04 | 0.75 ± 0.02 | 32.27 ± 0.03 | 0.32 ± 0.04 |
| ρ = 0 control (no SAM) | 20.12 ± 0.04 | 0.75 ± 0.01 | 32.29 ± 0.01 | 0.31 ± 0.10 |

Per seed (C10 / C100): TENT 20.59 20.90 19.91 / 63.95 66.38 63.61; SAR norm 20.13 20.09 20.13 /
32.53 32.43 32.48; AACE norm 20.10 20.05 20.11 / 32.29 32.26 32.24; ρ = 0 20.12 20.08 20.15 /
32.30 32.29 32.29.

**Paired differences** (same seed = same image order; per-seed mean-error difference, and
better / equal / worse over the 45 seed × corruption pairs):

| Comparison | C10 | C100 |
|---|---|---|
| AACE norm − SAR norm | −0.03, −0.04, −0.02 (31/8/6) | **−0.24, −0.17, −0.24 (44/0/1)** |
| AACE unnorm − SAR unnorm | −0.06, −0.05, −0.04 (35/2/8) | −0.24, −0.20, −0.19 (44/0/1) |
| SAR norm − ρ = 0 | +0.01, +0.01, −0.02 (17/11/17) | **+0.23, +0.14, +0.19 (4/0/41)** |
| AACE norm − ρ = 0 | −0.02, −0.03, −0.04 (34/4/7) | −0.01, −0.03, −0.05 (31/1/13) |
| AACE unnorm − AACE norm | −0.01, 0.00, +0.02 | +0.01, −0.01, +0.03 |
| SAR unnorm − SAR norm | +0.02, +0.01, +0.04 (11/1/33) | +0.01, +0.02, −0.02 |

**Mechanism (RQ3), mean over seeds, by thirds of the stream:**

| | ‖g‖ C10 | cosine C10 | ‖g‖ C100 | cosine C100 |
|---|---|---|---|---|
| SAR | 0.765 → 0.528 → 0.577 (−24%) | 0.032 / 0.031 / 0.036 | 2.293 → 1.721 → 1.657 (−28%) | 0.094 / 0.045 / 0.036 |
| AACE-TTA | 4.95 → 4.09 → 4.27 (−14%) | 0.231 / 0.291 / 0.279 | 6.27 → 5.59 → 5.59 (−11%) | 0.176 / 0.126 / 0.117 |

Resets (C10, per seed): SAR norm 2/2/1, AACE norm 1/1/1, ρ = 0 7/4/4 (confounded with ρ, §6
tuning); C100: none.

**Conclusions (WP6):**
1. **AACE-TTA < SAR**: −0.22 points on C100 (44 of 45 pairs, every seed), −0.03 on C10 (every
   seed, small). Same in both perturbation forms.
2. **The gain is removal of harm, not added benefit:** SAR's entropy perturbation is *worse than
   no SAM* on C100 (+0.19, 41 of 45 pairs); AACE-TTA ≈ ρ = 0 (−0.03 C100, −0.03 C10; negative in
   all 6 seed × dataset pairs for the normalized form, but only a few hundredths — not a
   practically meaningful gain).
3. **Normalized vs unnormalized (matched length): no difference** for AACE; SAR unnormalized is
   marginally worse on C10. H1's magnitude argument does not show up in accuracy here.
4. **H1 (mechanism) supported:** AACE's perturbation gradient is 6–9× / 3× larger, declines half
   as much over the stream, and its direction is 4–9× more consistent between batches (SAR's is
   nearly random, cosine ≈ 0.03). This does not translate into lower error than no SAM.
5. **Stability does not come from SAM:** ρ = 0 does not collapse (C100 32.29, forgetting 0.31)
   while TENT does (64.65, forgetting 73.6). The difference is filter / reset / optimizer and lr —
   WP7 must isolate which.
6. **Forgetting (RQ2):** all SAM-family settings ≈ 0.3 (C100) / 0.76 (C10) points, no differences
   between them; TENT 73.6 / 8.2. H3's "vs SAR" part is untested at batch 200 (small batches: WP7).
7. TENT is order-sensitive (C100 SD 1.51; canonical 60.86); the collapse occurs for every seed.

### GPU memory and speed (`check_memory.py`, `run_tta.py --max-batches 50`)

| | Default allocator | `expandable_segments:True` |
|---|---|---|
| VRAM free at start (8 GB card) | 6.90 GB | 6.90 GB |
| TENT C100 step: peak allocated / reserved | 5.30 / **7.29 GB** ❌ spills to system RAM | 5.30 / **5.48 GB** ✅ |
| TENT C100 ms/batch (run_tta) | 5,000–15,000 | **~360** (after warm-up) |
| Clean eval, 2 × 10,000 images | 10.1 min | 0.3 min |
| Full TENT C100 run | **292.5 min** (numbers still valid) | not yet measured |
| TENT C10 full run (default allocator, 3.8 GB, fits) | 11.6 min | — |

Numerics identical: first-corruption C100 values 37.18 / 74.49 / 66.18 under both allocators.

**Derived estimate (not measured):** a full continual run = 15 × 10,000 / 200 = **750 batches**.
AACE-TTA ≈ 2× TENT's adaptation time. Always measure with `--max-batches 50` first.

### 📌 Published acceptance targets — **verified from the CoTTA paper, 2026-11-02**

Severity 5, **continual** protocol, mean error over the 15 corruptions:

| Method | CIFAR-10-C | CIFAR-100-C |
|---|---|---|
| Source (no adaptation) | **43.5%** | **46.4%** |
| BN-Stats Adapt | 20.4% | 35.4% |
| **TENT-continual** | **20.7%** | **60.9%** ⚠️ |
| CoTTA | 16.2% | 32.5% |

Source: Wang et al., *Continual Test-Time Domain Adaptation*, CVPR 2022, Tables 2 and 4
(<https://arxiv.org/pdf/2203.13591>).

> **Note the 60.9%.** On CIFAR-100-C, continual TENT ends up **worse than no adaptation at all**
> (60.9% vs 46.4%). This is published, independent evidence of exactly the collapse this project
> aims to prevent, and it is the strongest motivating number available. Use it.

These values are the **acceptance criteria** for WP2 (Source) and WP3 (TENT). They must be
reproduced before any AACE-TTA result is trustworthy. The user's own run must use RobustBench's
`Standard` (CIFAR-10) / `Hendrycks2020AugMix_ResNeXt` (CIFAR-100) models and batch size 200 to be
comparable.

---

## 7. Environment: commands that are known to work

Every command runs in the **Antigravity integrated terminal**, which auto-activates the venv via
`.vscode/settings.json`. The prompt must show `(.venv)`.

```powershell
# sanity: must print  C:\E drive\Anti Gravity\BTP\aace-tta\.venv\Scripts\python.exe
python -c "import sys; print(sys.executable)"

# manual activation if the prompt lacks (.venv)
.\.venv\Scripts\Activate.ps1

# full verification sweep (run this first in a new session)
python scripts\check_torch_gpu.py
python scripts\check_libraries.py
python scripts\check_datasets.py
python scripts\check_models.py
python scripts\check_end_to_end.py
```

### Rebuilding the environment from scratch (order matters)

```powershell
python -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel "setuptools<81"
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt        # NO -c constraints.txt here (see §4 rejected)
```

### Key API facts (learned the hard way)

```python
# RobustBench load_model: ALWAYS name the arguments, and ALWAYS pass model_dir
from robustbench.utils import load_model
model = load_model(model_name="Standard", dataset="cifar10",
                   model_dir="checkpoints", threat_model="corruptions")
# positional misuse -> TypeError: got multiple values for argument 'model_dir'
# omitting model_dir -> weights land in an untracked ./models/ folder (292 MB!)

from robustbench.data import load_cifar10c
x, y = load_cifar10c(n_examples=1000, severity=5, data_dir="data",
                     shuffle=False, corruptions=["gaussian_noise"])
# returns x as float in [0,1], shape (N, 3, 32, 32)
```

**Always evaluate in mini-batches of ≤ 200.** Passing 2,000 images at once triggered a
6.6 GB cuDNN workspace request and a CUDA OOM warning on the 8 GB card.

**Windows silently spills GPU memory into system RAM** (NVIDIA "sysmem fallback") instead of
raising out-of-memory — a run just becomes 10–50× slower. Only ~6.9 GB of the 8 GB is free.
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (set at the top of `run_tta.py`, before
`import torch`) keeps reserved ≈ allocated. Watch "reserved" in the progress lines; anything near
6.9 GB means trouble. Before every new long run: `--max-batches 50` quick test.

**PyYAML reads `1e-3` as a string.** Write `0.001` in configs.

---

## 8. Coding conventions in this project

- Scripts live in `scripts/` and are **run**; reusable code lives in `src/` and is **imported**.
- Every script opens with a `"""Environment check N: <subject>."""`-style module docstring.
- Library code in `src/` opens with a plain module docstring; `scripts/run_tta.py` adds the
  project root to `sys.path` so `from src...` imports work when a script is run directly.
- Checks use the shared pattern (followed by `check_datasets.py`, `check_end_to_end.py`,
  `check_stream.py`; the older `check_torch_gpu.py` / `check_models.py` print results without it):
  ```python
  results = []
  def check(name, ok, detail=""):
      results.append(bool(ok))
      print(f"{name:<48}{'OK' if ok else 'FAILED':<8}{detail}")
  ...
  print("ALL ... PASSED" if all(results) else "SOME CHECKS FAILED")
  ```
- Sections printed as `print("=" * 80)` + a numbered title.
- Experiment settings belong in `configs/*.yaml`, never hard-coded, so every thesis number is
  traceable to a config file.
- Entropy is always computed as `-(x.softmax(1) * x.log_softmax(1)).sum(1)` (TENT's exact form,
  numerically stable).
- Do not edit anything under `third_party/`.
- Git: data, weights, `.venv`, logs and `third_party` are gitignored; code, configs, `results/`
  and `docs/` are committed.

---

## 9. Current status and immediate next step

### Completed ✅
Setup Work Package 1 in full: environment, GPU stack, libraries, repository, all four datasets
(checksum-verified), both pre-trained models, reference code cloned, and five passing check
scripts whose outputs are archived in `docs/verification/`. Proposal and Setup Report written and
**approved by the supervisor** ("everything is fine").

**WP2 core** (taught and verified with the user, one step at a time):
- Step 1 — `src/datasets/cifar_c.py` + `scripts/check_stream.py`: all checks passed
  (`docs/verification/6_stream.txt`, archived together with the TENT commit).
- Step 2 — `src/utils/{metrics,seed}.py`, `src/methods/source.py`, `configs/source_cifar{10,100}.yaml`,
  `scripts/run_tta.py`: Source-only gives **43.52% / 46.44%** vs published 43.5% / 46.4% (§6).

**WP3 step 1 — TENT:** `src/methods/{bn,tent}.py`, `src/losses/entropy.py`,
`src/utils/forgetting.py`, `configs/tent_cifar{10,100}.yaml`; `run_tta.py` gained forgetting,
live log, progress/ETA, `--max-batches`, expandable segments; `scripts/check_memory.py`.
TENT gives **21.08% / 60.86%** vs 20.7% / 60.9% (§6).

**Decision (user, WP3):** forgetting is logged in two variants after every corruption —
**A "as deployed"** (adapted model, BN uses the clean batch's statistics; matches EATA's
definition) is **the RQ2 number**; **B** (learned γ/β with source running stats restored) is a
diagnostic of parameter drift. Reference = clean accuracy before adaptation on all 10,000 images.

**WP3 step 2 — SAR:** `src/methods/{sam,sar}.py`, `configs/sar_cifar{10,100}.yaml`; `run_tta.py`
gained per-batch CSV (`.stats`), reset logging, `derived` values. SAR gives **20.12% / 32.37%**
vs published 20.3% / 31.9% (§6).

**Decisions (user, WP3 SAR) — apply to AACE-TTA too:** adapt **all BN layers** (no last-stage
exclusion; that is an optional ablation); SAR lr **0.00025** (literal from SAR's code; AACE-TTA
uses the same); reset threshold **scaled**: e_m = 0.2·ln C/ln 1000. Reset restores model and
optimizer (as SAR's code).

**WP4 — AACE loss:** `src/losses/aace.py` + `scripts/check_aace_loss.py`, all checks passed,
exact match to the reference (§6).

**WP5 — AACE-TTA:** `src/methods/aace_tta.py` (subclass of SAR), SAR refactored with a
`perturbation_loss()` hook and `use_filter`/`use_reset` switches, `SAM.cosine`, configs.
Toy cross-checks: refactored SAR still 0.0 from `third_party/SAR`; AACE-TTA ≤ 3e-11 from
`check_end_to_end.py`'s longhand step; both perturbations lower p(ŷ) and raise entropy. Results (§6).

**Decisions (user, WP5):** AACE-TTA core **keeps SAR's filter and recovery reset** (switchable,
`filter:`/`reset:` in configs; off = WP7 ablation); the AACE perturbation uses the **reliable
samples only**.

**WP6 preparation:** seeded shuffle in `continual_stream(shuffle_seed=)` (+ `check_stream.py`
section 5, passed), `normalize:` / `corruptions:` / `shuffle:` / `forgetting:` config keys,
`scripts/run_queue.py`, 48 held-out tuning runs (§6).

**Decisions (user, WP6):**
- **Run-to-run randomness = shuffle images within each corruption by `seed`** (private
  `torch.Generator`, identical stream for every method; corruption order never changes).
- **Both perturbation forms in the main table**: normalized (ρ 0.05) and unnormalized with
  **matched-length ρ** (SAR 0.1 / 0.02, AACE 0.01 / 0.01 for C10 / C100), chosen on the held-out
  corruptions only.
- **Add a full-stream ρ = 0 control** (SAM off; one config per dataset, since ρ = 0 is the same
  algorithm for SAR and AACE-TTA — proven bit-identical) to separate "AACE helps" from "SAR's
  SAM hurts".

**WP6 main runs:** `configs/main/` (36 configs: SAR / AACE-TTA × normalized / matched-length
unnormalized, ρ = 0 control, TENT; × 2 datasets × seeds 0–2), all run (~9 h). Results and the
seven conclusions are in §6. The SAR runs now log the perturbation cosine.

**WP7 D — figures:** `scripts/make_figures.py`, six figures in `docs/figures/` (§5.1).

**Decision (user, after WP6): the experimental work stops here.** WP7 ablations A–C are **not**
run; only D (figures) was done. Next is the report built from the results so far: claims 1–6 of
the problem statement are supported; "SAM adds a benefit of its own" is *not* shown (ρ = 0
matches AACE-TTA) and the small-batch claim (H3 vs SAR) is untested — both go into
limitations / future work, never into the claims.

### Not started ⬜
WP7 A–C (deliberately dropped, future work), WP8 report/thesis.

### ⭐ Immediate next step — the report (WP8): DRAFT WRITTEN (`report/`), awaiting the student's Overleaf compile and page check (limit 10–12 pages from the Introduction)

Written first person as the student, no timelines, every number from §6 / `results/`, figures
from `docs/figures/`. Structure agreed in conversation: introduction & problem statement;
background; method (incl. the AACE-descent correction); setup (protocol, seeds, held-out ρ
tuning, ρ = 0 control); baseline reproduction; results; mechanism (figs 4–5); discussion &
limitations; future work (candidates A–C below).

Future-work candidates (not run; each would be on the full stream, paired seeds):

| Candidate | Question it answers |
|---|---|
| **A. What prevents collapse** — ρ = 0 with filter off; with reset off; TENT with SGD lr 0.00025 | WP6 conclusion 5: stability is not from SAM, so from what? Also removes the TENT-vs-SAR lr confound. |
| **B. Batch size** {16, 32, 64} (and 4/8 if feasible) for SAR, AACE-TTA, ρ = 0 | RQ4, H3: SAR claims SAM matters most at small batches — where AACE's consistent direction might help. |
| **C. Full-stream ρ sweep** (larger ρ) | Does a bigger AACE perturbation ever beat no SAM, or does SAM only hurt here? |
| ~~D. Analysis figures~~ | ✅ done (`scripts/make_figures.py`). |

Caveats: reset counts are confounded with ρ; the canonical-order runs in
`results/{sar,aace_tta}_cifar*.csv` stay as the published-protocol reference.

Then WP7 (analysis/ablations) → WP8 (extensions + thesis). Full detail in `PROJECT_HANDOVER.md` §11.

---

## 10. Key references

| # | Work | Venue | Role here |
|---|---|---|---|
| 1 | Ratchatorn & Tanaka, *Adaptive Adversarial Cross-Entropy Loss for Sharpness-Aware Minimization* | ICIP 2024 | **The loss.** Code: `github.com/T-Ratchatorn/AACE` |
| 2 | Ratchatorn & Tanaka, *Improving SAM Using Label Smoothing and AACE* | IEEE Access 2025 | Extended version |
| 3 | Niu et al., *Towards Stable Test-Time Adaptation in Dynamic Wild World* (**SAR**) | ICLR 2023 Oral | **Primary baseline / closest work.** `arxiv.org/abs/2302.12400` |
| 4 | Wang et al., *Tent: Fully Test-Time Adaptation by Entropy Minimization* | ICLR 2021 | Baseline, and the BN-configuration template |
| 5 | Wang et al., *Continual Test-Time Domain Adaptation* (**CoTTA**) | CVPR 2022 | Source of the continual protocol **and of the acceptance numbers in §6** |
| 6 | Niu et al., *Efficient Test-Time Model Adaptation without Forgetting* (**EATA**) | ICML 2022 | Optional baseline; code is inside `third_party/SAR/eata.py` |
| 7 | Foret et al., *Sharpness-Aware Minimization…* (**SAM**) | ICLR 2021 | The optimizer family |
| 8 | Hendrycks & Dietterich, *Benchmarking Neural Network Robustness…* | ICLR 2019 | CIFAR-10-C / CIFAR-100-C (CC BY 4.0) |
| 9 | Croce et al., *RobustBench* | NeurIPS 2021 D&B | Model zoo + CIFAR-C loaders |
| 10 | Ratchatorn & Tanaka, *FlatFace* | Electronic Imaging 2026 | Related follow-up; **not** the right code source (the proposal originally cited it by mistake) |

Project page for AACE/FlatFace/EMASAM: <https://www.vip.sc.eng.isct.ac.jp/proj/AACE/>

---

## 11. Deliverables already produced

| Artefact | Location |
|---|---|
| **Setup Report** (live document, 16 sections) | <https://claude.ai/code/artifact/f2c6cb44-c3b4-4a3b-b128-15e87c26f4bc> |
| **Proposal PDF** (6 pages, A4) | `AACE-TTA_BTP_Proposal.pdf` — delivered to the user; not known to be in the repo |
| Corruption figure | `docs/figures/cifar10c_samples_severity5.png` |
| **BTP-I report** (LaTeX, self-contained `report` class — the template's `Thesis.cls` was missing on Overleaf; not compiled locally) | `report/main.tex`, `report/Bibliography.bib`, `report/Pictures/` (figs 1–5); upload bundle `report/AACE-TTA_report_overleaf.zip`. Title: *AACE-TTA: An Adaptive Adversarial Cross-Entropy Perturbation for Sharpness-Aware Continual Test-Time Adaptation*; student Thatisetti Sai Vivek (23EC39046), supervisor Prof. Prabir Kumar Biswas, E&ECE, Autumn 2026-27 |
| Verification logs | `docs/verification/1_gpu.txt` … `5_end_to_end.txt` |

The proposal PDF contains: Introduction, Background (with the entropy/AACE equations and a
gradient-comparison figure), Problem Statement & Research Gap, Objective & RQs, Methodology
(update rule + algorithm + pipeline figure), Experimental Design (datasets + statistical
protocol), References. Sections on feasibility, expected outcomes and refinements were removed at
the user's request, as were the abstract and sub-sections 6.2–6.4.
