# PROJECT_HANDOVER.md — AACE-TTA (BTP)

Companion to `CLAUDE.md`. That file holds the operating instructions and the condensed context;
**this file holds the history, the reasoning, the experiment records, the debugging log and the
detailed roadmap.** Read `CLAUDE.md` first.

### Provenance and reliability of this document

| Source of information | Reliability |
|---|---|
| Command outputs the user pasted into the conversation | **High** — quoted verbatim |
| Reference-repo code (AACE, tent, SAR) | **High** — the documenting session cloned all three and read the files directly |
| Published numbers | **High** — fetched from the CoTTA paper PDF on 2026-11-02 |
| Script contents | **Medium** — authored in conversation and confirmed to run, but the on-disk files were never inspected by the documenting session |
| Anything about files not shown in the conversation | **Unverified** — flagged inline |

**The documenting session had no filesystem access to the user's Windows machine.** Nothing below
was read off the project disk.

---

## 1. Origin and motivation

The student brought a PDF, *BTP Research Problem Identification*, proposing to improve
Test-Time Adaptation (TTA) using the AACE loss. The original proposal contained:

- **Problem**: TTA methods such as TENT become unstable and suffer catastrophic forgetting; the
  cause was attributed to the entropy/cross-entropy gradient shrinking towards zero.
- **Objective**: replace that loss with AACE and test whether adaptation becomes more stable.
- **Model**: "ResNet-50 or Wide ResNet", backbone frozen, only BN γ/β updated.
- **Datasets**: CIFAR-10-C, CIFAR-100-C (required); ImageNet-C (optional).
- **Baselines**: Source-only, TENT, FATA.
- **Metrics**: per-corruption accuracy + forgetting rate.
- **Hardware**: a single consumer GPU or Colab.
- **Reference code**: the FlatFace repository.

### What the review of the source material changed

Before accepting the proposal, the AACE project page, the ICIP paper's code repository
(`T-Ratchatorn/AACE`), the FlatFace repository and the SAR paper were all read. This produced
**nine refinements**, recorded as §4 of the Setup Report and as §9 of the original proposal PDF
(that section was later removed from the PDF at the user's request, but the refinements remain in
the Setup Report).

| # | Original proposal | Problem found | Refinement |
|---|---|---|---|
| 1 | `θ_BN ← θ_BN − η∇L_AACE` | **Critical.** AACE's target gives the label class zero probability; descending it unlearns the model's own predictions | AACE only for SAM's perturbation; entropy for the weight update |
| 2 | "Prior TTA work has not addressed the foundational optimization flaw by modifying the loss surface itself" | SAR (ICLR 2023) already applies SAM to TTA for stability | Gap restated: replace SAR's **entropy-based** perturbation with an **AACE-based** one |
| 3 | Baselines: Source-only, TENT, FATA | Omits the closest method (SAR) and the standard continual-setting methods | Add SAR, EATA, CoTTA; FATA optional |
| 4 | "without requiring additional computational overhead" | Every SAM step needs two forward–backward passes | ≈ 2× TENT, to be measured (later verified: 2.01×) |
| 5 | Batch-size ablation 1 → 64 on BN models | BN statistics from a single image are meaningless; SAR shows BN is itself an instability source | BN models from batch 4; batch 1 only with GroupNorm/LayerNorm |
| 6 | Code source: FlatFace | FlatFace is the face-recognition follow-up; the ICIP code is in `T-Ratchatorn/AACE` | Use the AACE repo; FlatFace is MIT, the AACE repo has **no licence** → write our own implementation and cite the paper |
| 7 | "ResNet-50 or Wide ResNet" | Unspecified; an arbitrary checkpoint makes results incomparable | RobustBench `Standard` (CIFAR-10) and `Hendrycks2020AugMix_ResNeXt` (CIFAR-100) |
| 8 | "TENT computes standard cross-entropy on the pseudo-labels" | TENT minimizes prediction **entropy**; no pseudo-label cross-entropy is involved | Terminology corrected; pseudo-labels are needed only to build the AACE target |
| 9 | AACE will "mathematically force the gradients to remain stable" and "mathematically mitigate catastrophic forgetting" | Stated as established results before any evidence | Reframed as RQ1–RQ3, tested empirically |

The supervisor reviewed the refined proposal and Setup Report and approved them
("my prof told everything is fine"). He did not separately comment on the baseline question, so
the report's own proposal stands: **TENT and SAR required; EATA, CoTTA, ImageNet-C optional.**

---

## 2. What the reference code actually contains

All three repositories were cloned and read by the documenting session. This is primary evidence,
not inference.

### 2.1 `third_party/AACE/` — 18 files, **no LICENSE file**

```
README.md  adversarial_cross_entropy.py  sam.py  train.py  test.py
data_cifar10/  data_cifar100/  data_fashionmnist/  data_food101/
model/{wide_res_net.py, PyramidNet.py, smooth_cross_entropy.py}
utility/{bypass_bn.py, cutout.py, initialize.py, loading_bar.py, log.py, step_lr.py}
```

`adversarial_cross_entropy.py` in full (the authoritative definition):

```python
def cross_entropy(pred, target_prob):
    log_prob = F.log_softmax(pred, dim=1)
    return F.kl_div(input=log_prob, target=target_prob, reduction='none').sum(-1)

class AdaptiveAdversrialCrossEntropy(nn.Module):          # note: author's spelling
    def __init__(self, th=0, mode='ada'):                 # modes: 'ada', 'rand', 'const'
        ...
    def forward(self, pred, target):
        with torch.no_grad():
            onehot = F.one_hot(target, num_classes=pred.shape[1])
            pred_prob = self.softmax(pred.detach())
            pp = (pred_prob * onehot).sum(dim=1, keepdim=True)   # prob of label class
            np = pred_prob * (1 - onehot)                        # probs of the others
            dp = F.relu(pp - self.th)
            pp_adv = pp - dp                                     # with th=0 -> 0
            if self.mode == 'ada':   ad = np
            elif self.mode == 'rand':ad = (1 - torch.rand(...)) * (1 - onehot)
            elif self.mode == 'const':ad = (1 - onehot)
            np_adv = ad / ad.sum(dim=1, keepdim=True)
            target_prob = pp_adv * onehot + np_adv
        return cross_entropy(pred, target_prob)
```

Key facts extracted:
- With the default `th=0`, `pp_adv = 0`: **the label class gets exactly zero target probability**.
- `mode='ada'` (default) spreads the remaining mass over the non-label classes **in proportion to
  the model's own predictions**; `rand` uses random weights; `const` uses uniform.
- The target is built inside `torch.no_grad()` and from `pred.detach()` → it is a **constant**.
- The loss is `KL(target ‖ p)` summed over classes, returned **per sample** (`reduction='none'`).

`train.py` shows how it is used — this is the evidence for refinement #1:

```python
ce_loss = smooth_crossentropy(predictions, targets)   # "not used, just calculate it for observation"
loss_function = AdaptiveAdversrialCrossEntropy()
perturb_loss = loss_function(predictions, targets)
perturb_loss.mean().backward()
grad_norm, ew_norm = optimizer.first_step(use_grad_norm=use_grad_norm, zero_grad=True)
disable_running_stats(model)
loss = smooth_crossentropy(model(inputs), targets)    # <-- the ACTUAL update objective
loss.mean().backward()
optimizer.second_step(zero_grad=True)
```

`sam.py` (their variant) — note `use_grad_norm` is a **flag**, default `False`, i.e. by default
the perturbation is **unnormalized** (`scale = rho`), not divided by ‖g‖:

```python
def first_step(self, use_grad_norm, zero_grad=False):
    grad_norm = self._grad_norm()
    scale = group["rho"] / (grad_norm + 1e-12) if use_grad_norm else torch.tensor(group["rho"])
    ...
    e_w = (torch.pow(p,2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
    p.sub_(e_w)    # descend to "w - e(w)"   <-- SUBTRACT
```

Defaults from `train.py`'s argparse: `--rho 0.2`, `--use_grad_norm False`, SGD lr 0.1,
momentum 0.9, weight decay 5e-4, WideResNet-28-10, batch 256, 200 epochs, seed 42.

`utility/bypass_bn.py` sets BN momentum to 0 during the second pass so running statistics are not
updated twice. **Not needed for TTA**, where running statistics are disabled entirely.

### 2.2 `third_party/tent/` — 11 files, **MIT licence**

```
tent.py  norm.py  cifar10c.py  conf.py  cfgs/{source,norm,tent}.yaml  requirements.txt
```

`tent.py` contains the whole method in a few lines:

```python
@torch.jit.script
def softmax_entropy(x):  return -(x.softmax(1) * x.log_softmax(1)).sum(1)

@torch.enable_grad()
def forward_and_adapt(x, model, optimizer):
    outputs = model(x)
    loss = softmax_entropy(outputs).mean(0)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return outputs            # predictions from BEFORE the update
```

`configure_model()` is the BN-only recipe that `check_end_to_end.py` reproduces:
`model.train()` → `model.requires_grad_(False)` → for each `nn.BatchNorm2d`:
`requires_grad_(True)`, `track_running_stats = False`, `running_mean = running_var = None`.
`collect_params()` gathers `weight` and `bias` from every `BatchNorm2d`.

`cfgs/tent.yaml` gives the official hyperparameters: **batch 200, Adam, lr 1e-3, β₁ 0.9, wd 0,
1 step**, and the canonical 15-corruption order.

⚠️ **`cifar10c.py` calls `model.reset()` before every (corruption, severity) pair.** TENT's own
published numbers are therefore **episodic**, not continual. This is why the acceptance target for
WP3 must be the **CoTTA paper's** TENT-continual figure (20.7% / 60.9%), not TENT's own paper.
Mixing protocols is a common and serious error in this literature.

`norm.py` implements "BN-Stats Adapt": recompute BN statistics from the test batch, **no gradient
step at all**. It is nearly free and recovers most of the gain (20.4% vs Source 43.5%), so it is
worth including as an extra baseline — it shows how much of any method's benefit is really coming
from the optimizer rather than from BN statistics.

### 2.3 `third_party/SAR/` — 40 files, **BSD-3-Clause**

```
sar.py  sam.py  tent.py  eata.py  main.py
models/Res.py  utils/{cli_utils,utils,third_party}.py
dataset/selectedRotateImageFolder.py  dataset/*.npy (25 index files, ImageNet label-shift exps)
figures/wild_settings.png
```

`sar.py`'s `forward_and_adapt_sar` — the structure AACE-TTA mirrors:

```python
optimizer.zero_grad()
outputs = model(x)
entropys = softmax_entropy(outputs)
filter_ids_1 = torch.where(entropys < margin)       # (1) drop unreliable samples
entropys = entropys[filter_ids_1]
loss = entropys.mean(0)
loss.backward()
optimizer.first_step(zero_grad=True)                # (2) SAM perturbation from ENTROPY grad
entropys2 = softmax_entropy(model(x))[filter_ids_1] # (3) forward at theta+eps
filter_ids_2 = torch.where(entropys2 < margin)      #     filter again
loss_second = entropys2[filter_ids_2].mean(0)
if not np.isnan(loss_second.item()):
    ema = update_ema(ema, loss_second.item())       # (4) EMA of the loss
loss_second.backward()
optimizer.second_step(zero_grad=True)
reset_flag = ema is not None and ema < 0.2          # (5) model recovery on collapse
```

`sam.py` is the standard `davda54/sam` implementation; `first_step` uses **`p.add_(e_w)`** with
`scale = rho / (grad_norm + 1e-12)` — i.e. **ascend entropy, always normalized**, default
`rho=0.05`.

Hyperparameters in `sar.py` / `main.py`: `margin_e0 = 0.4 * math.log(1000)`,
`reset_constant_em = 0.2`, EMA factor 0.9, test batch 64, SGD momentum 0.9.

⚠️ **Two traps when porting SAR to CIFAR:**
1. `margin_e0 = 0.4·ln(1000)` is tied to ImageNet's 1000 classes. For CIFAR-10 it must be
   `0.4·ln(10) ≈ 0.921`; for CIFAR-100, `0.4·ln(100) ≈ 1.842`. Copying the ImageNet value would
   make the filter accept essentially every sample, silently disabling a core SAR component.
2. `collect_params()` **skips** `layer4` (ResNets) and `blocks.9/10/11` (ViT) — it deliberately
   does not adapt the top of the network. For a WideResNet-28-10 these names do not exist, so a
   literal port would adapt all BN layers. **Decide and document explicitly** whether AACE-TTA
   and the SAR baseline adapt all BN layers or exclude the last block; whichever is chosen, both
   methods must use the same rule or the comparison is unfair. **This is an open question (§13).**

`eata.py` is a complete EATA implementation (`e_margin`, `d_margin=0.05`, Fisher regularizer with
`fisher_alpha=2000`) — EATA needs no separate clone.

---

## 3. Technical architecture

### 3.1 The AACE-TTA pipeline

```mermaid
flowchart LR
  A["Corrupted test stream<br/>15 corruptions, severity 5<br/>no labels used to adapt"] --> B
  B["1 · Forward pass with θ<br/>predictions → online error<br/>pseudo-labels ŷ = argmax"] --> C
  C["2 · AACE perturbation<br/>ε = −ρ·∇L_AACE(f_θ(x), ŷ)<br/>weights moved to θ+ε"] --> D
  D["3 · Entropy update<br/>entropy gradient at θ+ε<br/>restore θ, update BN γ,β"] --> E
  E["Adapted model<br/>only BN γ,β change<br/>conv / FC weights frozen"] --> F
  E -- "next batch, no reset" --> B
  F["Forgetting check<br/>after each corruption:<br/>clean test-set accuracy<br/>(on a COPY of the model)"]
```

Step 2 is the only part that differs from SAR. Labels are used in exactly two places, both purely
for measurement: computing the online error after the prediction is made, and the clean-set
forgetting check (performed on a copy so it never perturbs the stream).

### 3.2 Target module layout (WP2 onward — none of this exists yet)

```mermaid
flowchart TD
  CFG["configs/*.yaml"] --> RUN["scripts/run_tta.py<br/>(entry point)"]
  RUN --> DS["src/datasets/cifar_c.py<br/>continual corruption stream"]
  RUN --> M["src/methods/{source,tent,sar,aace_tta}.py<br/>shared interface"]
  RUN --> U["src/utils/{metrics,logging,seed}.py"]
  M --> L["src/losses/{entropy,aace}.py"]
  M --> SAM["src/methods/sam.py<br/>perturb / restore"]
  RUN --> OUT1["logs/*.csv  (per batch)"]
  RUN --> OUT2["results/*.csv + figures"]
  CKPT["checkpoints/*.pt<br/>RobustBench weights"] --> RUN
  DATA["data/CIFAR-10-C, CIFAR-100-C"] --> DS
```

**Design requirement:** every method must expose the same interface (something like
`adapt(model, x) -> logits`) so `run_tta.py` is identical across methods. This is what makes the
comparison fair, and it is the reason for re-implementing rather than importing (decision 9).

### 3.3 Data layout that the loader must handle

Each `<corruption>.npy` in `data/CIFAR-10-C/` holds **50,000** images of shape (32, 32, 3),
`uint8` — the same 10,000 test images at five severities, concatenated in order:

| Index range | Severity |
|---|---|
| 0 – 9,999 | 1 (mildest) |
| 10,000 – 19,999 | 2 |
| 20,000 – 29,999 | 3 |
| 30,000 – 39,999 | 4 |
| **40,000 – 49,999** | **5 ← the one this project uses** |

`labels.npy` holds 50,000 labels; the first 10,000 equal the clean test labels (verified ✓).
RobustBench's `load_cifar10c` already performs the severity slicing and returns float tensors in
[0, 1] with shape (N, 3, 32, 32).

**The 19 corruption files = 15 standard + 4 held-out.** The held-out four
(`speckle_noise`, `gaussian_blur`, `spatter`, `saturate`) exist precisely so hyperparameters can
be tuned without touching the reported benchmark — avoiding test-set leakage. Use them for any
tuning (§7.5 of the Setup Report).

Canonical order of the 15 (must be preserved exactly — the continual result depends on it):
`gaussian_noise, shot_noise, impulse_noise, defocus_blur, glass_blur, motion_blur, zoom_blur,
snow, frost, fog, brightness, contrast, elastic_transform, pixelate, jpeg_compression`.

---

## 4. Implementation history, chronologically

### Phase A — analysis and documents
Read the problem PDF, the AACE project page, both AACE repos, FlatFace, and SAR. Produced the
nine refinements (§1). Wrote the **Setup Report** as a live document (16 sections) and the
**6-page proposal PDF**. On request, the PDF was trimmed: the abstract and sections 7, 8, 9 were
removed, then sub-sections 6.2–6.4 (Baselines, Evaluation metrics, Ablations), leaving
Introduction → Background → Problem/Gap → Objective/RQs → Methodology → Experimental Design
(6.1 Datasets, 6.2 Statistical protocol) → References. The Setup Report was rewritten into the
**first person** so it reads as the student's own work.

### Phase B — environment, Stages 1–6
1. **System inspection** — hardware recorded (`CLAUDE.md` §6).
2. **Base tools** — Python 3.11.9 and Git 2.55.0 already present; VS Code *not* installed, but the
   user already had **Google Antigravity 2.5.5** (a VS Code OSS 1.107.0 fork), so VS Code was
   skipped. Extensions installed from Open VSX: `ms-python.python`, `ms-toolsai.jupyter`.
   Pylance is Microsoft-only and unavailable on Open VSX — not required.
3. **Virtual environment** — `python -m venv .venv`; `Set-ExecutionPolicy RemoteSigned -Scope
   CurrentUser`; pip/setuptools/wheel upgraded (pip 24.0 → 26.2.1).
4. **PyTorch** — `torch==2.14.0 torchvision==0.29.0` from `--index-url .../whl/cu130`. The 2 GB
   wheel downloaded at 21.8 MB/s in 1 min 21 s.
5. **Libraries** — matplotlib, pandas, scipy, tqdm, pyyaml, ipykernel, then RobustBench from
   GitHub (which pulled autoattack, timm, gdown, geotorch, torchdiffeq, huggingface_hub…).
6. **Repository** — 13 folders created, `__init__.py`/`.gitkeep` placeholders, `.gitignore`,
   `requirements.txt` (via `pip freeze`, ASCII-encoded so Git sees text not UTF-16),
   `constraints.txt`, `README.md`, then `git init -b main` and the first commit.

### Phase C — the project move
The user moved the project from `C:\Users\Vivek\btp\aace-tta` to
`C:\E drive\Anti Gravity\BTP\aace-tta` (note: "E drive" is a **folder on C:**, not a real E:
drive — confirmed with the user; there is no E: partition). The user was warned that spaces in
the path can break tools and **chose to keep them**; all commands quote the path.

A venv stores absolute paths internally, so `.venv` was deleted and rebuilt at the new location
from `requirements.txt`. This doubled as a **reproducibility test of the recorded versions, which
passed.** Then the interpreter was re-selected in the IDE and all checks re-run.

### Phase D — data, models, reference code (Stages 7–8)
- Clean CIFAR-10/100 via `scripts/download_clean_cifar.py` (torchvision verifies MD5 itself).
  CIFAR-100's 169 MB took **53 minutes at ~53 kB/s**, which is why the big archives went through
  the browser instead.
- CIFAR-10-C.tar and CIFAR-100-C.tar downloaded in Chrome from Zenodo, moved into `data\`,
  MD5-verified, extracted with Windows' built-in `tar`.
- `scripts/download_corruptions.py` was written as a resumable Python alternative (HTTP `Range`
  header + MD5 check) but **was never used** — it is committed, untested.
- RobustBench checkpoints fetched automatically on first `load_model` call (292 MB from Google
  Drive at ~679 kB/s, 7 min 10 s; 27.7 MB at ~708 kB/s).
- Three reference repos cloned with `--depth 1` into `third_party/`.

### Phase E — end-to-end test (Stage 9)
`scripts/check_end_to_end.py` written and run; all six sections passed. Outputs of all five
checks were then archived with
`python scripts\check_X.py 2>$null | Out-File -Encoding utf8 docs\verification\N_x.txt`
(`2>$null` drops the harmless `pkg_resources` deprecation warning so the files hold only results).

### Git history (hashes the user pasted)

| Commit | Message | Contents |
|---|---|---|
| `bd1675e` | Initial project structure and verified environment setup | 16 files: `.gitignore`, `.vscode/settings.json`, `README.md`, `constraints.txt`, `requirements.txt`, 4 × `.gitkeep`, `check_libraries.py`, `check_torch_gpu.py`, 5 × `__init__.py` |
| `3e69d43` | Add dataset verification script and sample figure | 4 files, 170 insertions: the figure, `check_datasets.py`, `download_clean_cifar.py`, `download_corruptions.py` |
| `091c41a` | Add pre-trained model check (mini-batched, weights in checkpoints/) | 1 file: `check_models.py` (committed **before** the end-to-end test) |
| `baee2a9` | Add end-to-end AACE-TTA smoke test | 1 file, 152 insertions |
| `232cfb1` | Update README rebuild steps; save verification outputs | `README.md` + 5 files in `docs/verification/` |
| `f9aaf9c` | Add Source-only evaluation; reproduces published CIFAR-10-C/100-C errors (WP2) | `CLAUDE.md`, `PROJECT_HANDOVER.md` (first commit of both), Source configs + CSVs, `run_tta.py`, `src/datasets/cifar_c.py`, `src/methods/source.py`, `src/utils/{metrics,seed}.py` |
| `798f66c` | Add TENT and forgetting measurement; reproduces TENT-continual; fix GPU memory spill (WP3) | TENT files + `check_stream.py`, `check_memory.py`, `docs/verification/{6_stream,7_memory}.txt` |
| `6c2fdff` | Add SAM helper and SAR with per-batch stats; matches published SAR (WP3 complete) | `src/methods/{sam,sar}.py`, SAR configs/results |
| `93f19cd` | Add AACE loss module; matches reference exactly (WP4) | `src/losses/aace.py`, `check_aace_loss.py` |
| `2a60020` | Add AACE-TTA (SAR subclass, AACE perturbation); first results vs SAR (WP5) | `src/methods/aace_tta.py`, configs/results |
| `d385d91` | Add seeded shuffle, run queue and held-out rho tuning; choose matched-length rho (WP6 prep) | seeded shuffle, `run_queue.py`, `configs/tune/`, `results/tune_*` |
| *(next)* | WP6 main runs commit | `configs/main/`, `results/main_*`, docs |

Hashes verified with `git log`. **The separate WP2-step-1 commit never happened**:
`cifar_c.py` went in with `f9aaf9c`, while `check_stream.py` stayed untracked and
`6_stream.txt` was never written — both added in the TENT commit.

### Phase F — WP2: evaluation framework and Source-only (WP2 session)
The handover documents were checked against the disk first; they were accurate apart from
small items (git order above, the archived matmul numbers, the `check()` convention being used by
only some scripts, `docs/.gitkeep` not listed) — all corrected in `CLAUDE.md`.

1. **Continual stream** (`src/datasets/cifar_c.py`). Own loader instead of calling RobustBench's
   directly, because RobustBench reads all 50,000 images of a file to keep 10,000; ours
   memory-maps and slices `[40000:50000]`, and loads one corruption at a time (~123 MB instead of
   ~1.8 GB). `TensorDataset` + `DataLoader(shuffle=False)`; generator yields
   `(corruption, x, y)`. `scripts/check_stream.py` proved it **bit-identical** to
   `load_cifar10c` / `load_cifar100c` for all 15 corruptions on both datasets.
   Pitfalls found: RobustBench's default `CORRUPTIONS` tuple is in a **different order**
   (starts with `shot_noise`) — always pass our `CORRUPTIONS`; RobustBench takes labels `[:10000]`
   while we take `[40000:50000]` — identical only because labels repeat per severity.
2. **Source-only** (`src/methods/source.py`, `src/utils/{metrics,seed}.py`, `scripts/run_tta.py`,
   `configs/source_cifar{10,100}.yaml`). Methods are `nn.Module` wrappers called once per batch
   that return the logits used for that batch's prediction (online error, scored before any
   update). Result: **43.52% / 46.44%** vs published 43.5% / 46.4%, every corruption matching
   after rounding — the framework is confirmed (experiment E6, §6).

### Phase G — WP3 step 1: TENT, forgetting, and the memory-spill bug
1. **Forgetting definition decided with the student** (open question 5): log both variants,
   report **A "as deployed"** for RQ2 (adapted model in `eval()`; because TENT's setup sets BN
   running stats to `None`, BN still uses the clean batch's statistics — EATA's definition);
   **B** restores the saved source running stats as a drift diagnostic. Always measured on a
   `deepcopy` so the stream is never disturbed.
2. **TENT** (`src/methods/tent.py`) with the shared `configure_bn()` (`src/methods/bn.py`) and
   `entropy()` (`src/losses/entropy.py`); Adam as in TENT's official config; no reset. Results:
   21.08% / 60.86% (E7).
3. **Bug: CIFAR-100 TENT took 292.5 min** (CIFAR-10: 11.6 min). Instrumented `run_tta.py`
   (live log file, progress with ms/batch + ETA + allocated/reserved memory, `--max-batches`)
   and wrote `scripts/check_memory.py`. Diagnosis in §7 problem 13. Fix: expandable segments.
   I had predicted CIFAR-100 would be *faster* by extrapolating from WRN timing without measuring
   — the lesson recorded in `CLAUDE.md` §7: quick-test every new long run.

### Phase H — WP3 step 2: SAR
1. Decisions settled with the student (open questions 1, 2 and the reset): all BN layers;
   lr 0.00025 literal; e_m scaled by ln C/ln 1000 (by analogy with E₀); reset restores model and
   optimizer, EMA cleared.
2. `src/methods/sam.py` — perturb/restore helper with a `sign` switch so SAR (+1) and AACE-TTA (−1)
   share one SAM implementation. `src/methods/sar.py` — exposes `.stats` (‖g‖, reliable counts,
   loss, EMA, reset) and `.derived` (E₀, e_m); `run_tta.py` writes `results/<name>_batches.csv`.
3. Published reference found: PSMT (Tian & Lyu, ACCV 2024) reports SAR continual 20.3% / 31.9%
   with the same models (settings not stated). CoTTA has no SAR row.
4. Toy CPU cross-check vs `third_party/SAR` (1,000 classes so constants coincide): identical
   parameters in every path. First attempt was vacuous (no sample passed the filter) — caught and
   redone with sharpened logits.
5. Results (E9): 20.12% / 32.37%, no collapse, forgetting < 1 point, 3 false-alarm resets.

### Phase I — WP4: the AACE loss
`src/losses/aace.py` written from the paper's definition (the AACE repo has no licence; it is
read only by `scripts/check_aace_loss.py`). Only threshold 0 is implemented: with th > 0 the
reference's target sums to 1 + pp_adv, a quirk not worth replicating. Result (E10): exact match.

### Phase J — WP5: AACE-TTA
1. Open question 4 settled with the student: the core keeps SAR's filter and recovery reset
   (switchable for a WP7 ablation); AACE is computed on the reliable samples only. Rationale:
   AACE-TTA vs SAR must differ in exactly one thing.
2. Implementation by inheritance: `SAR.perturbation_loss()` hook + `sam_sign` class attribute;
   `AACETTA(SAR)` overrides only those two. `SAM` gained the consecutive-direction cosine.
3. Toy cross-checks (scratch script, not committed): refactored SAR identical (0.0) to
   `third_party/SAR` in all paths; AACE-TTA with filter/reset off ≤ 3e-11 from the WP1 longhand
   step; both perturbations move to a worse point (p(ŷ) down, entropy up); empty filter finite.
4. Quick tests and full runs (E11). The student initially pasted the CIFAR-100 *quick test* in
   place of the full run (the two commands differ only in `--max-batches`); caught by checking
   `results/` on disk.
5. **Finding: the pipeline is fully deterministic** — two CIFAR-10 runs identical to every
   decimal; `seed` changes nothing because no step uses randomness. WP6's "3 seeds" needs a real
   source of variation first.

### Phase K — WP6 preparation: randomness, run queue, held-out tuning
1. **Randomness** (student's choice): shuffle images *within* each corruption by seed, using a
   private `torch.Generator` so a method's own RNG use cannot change the stream; corruption order
   never changes. Rejected: varying the corruption order (changes the benchmark itself).
   `check_stream.py` section 5 verifies reproducibility, independence from the global RNG, and
   that it is a permutation with labels attached — passed.
2. **Normalized vs unnormalized** (student's choice): both forms in the main table, unnormalized
   ρ chosen on the 4 held-out corruptions. New config keys `normalize`, `corruptions`, `shuffle`,
   `forgetting` (off for tuning, saves ~1/3 of run time).
3. **`scripts/run_queue.py`**: one subprocess per config (crash isolation, GPU memory released),
   own wildcard expansion, skip-if-done for resumability, `logs/queue.log`, summary table.
4. **Tuning round 1** (32 runs: 7 unnormalized ρ + normalized 0.05, per method × dataset): C10
   flat within 0.13; C100 best at the smallest ρ; 3 of 4 argmins at a grid edge → no choice
   possible (E12).
5. **Tuning round 2** (16 runs, student approved): ρ = 0 control + normalized × seeds 0/1/2. ρ = 0
   SAR ≡ AACE-TTA bit-for-bit (correctness test); seed SD 0.10 (C10) / 0.04 (C100); AACE < SAR on
   every C100 seed (E12).
6. **Decision** (student approved): matched-length unnormalized ρ (0.05 / mean held-out ‖g‖) —
   SAR 0.1 / 0.02, AACE 0.01 / 0.01 (C10 / C100) — and a full-stream ρ = 0 control in WP6.
7. Bug fixed: the queue's smoke-test summary showed old full-run errors read from disk (§7 #15).

### Phase L — WP6 main runs
1. `configs/main/`: 36 configs named `main_seed{s}_{dataset}_{setting}` so the queue (which sorts)
   finishes a complete seed before starting the next. No new Source runs: Source does not adapt,
   so image order cannot change its per-corruption error.
2. Smoke test (36/36, blank error column — §7 #15 fix confirmed, peak reserved ≤ 5.49 GB), then
   seed 0 (175 min) checked before committing to seeds 1–2 (350 min). Seed 0 already showed the
   pattern: SAR worse than ρ = 0 on all 15 C100 corruptions.
3. Results and conclusions: experiment E13. Headline — AACE-TTA beats SAR (C100 −0.22, 44/45
   pairs) only because SAR's entropy-based perturbation hurts (+0.19 vs no SAM); AACE-TTA ≈ no
   SAM. The AACE perturbation is far more consistent (RQ3/H1 supported), without an accuracy gain.

### Phase M — scope decision and figures
1. The student asked how far the project is from completion and whether the current results
   support the problem statement. Assessment given: claims 1–6 supported (TENT instability, the
   vanishing entropy gradient, SAR's weak/harmful perturbation, AACE fixing it, lower error than
   TENT and SAR, less forgetting than TENT); not shown: SAM adding a benefit of its own; untested:
   small-batch advantage. **Student's decision: stop experiments; do WP7 D (figures) only.**
2. `scripts/make_figures.py` → six PNGs in `docs/figures/` from existing results. Palette checked
   with a colour-vision validator (blue / orange / aqua pass; aqua below 3:1 contrast, so every
   line is named in a legend). Each figure was rendered and inspected; label collisions, wide titles
   and a percentage computed on smoothed instead of raw values were fixed.
3. BTP-I report drafted in `report/` with the student's IIT KGP `Thesis`-class template, structured like a
   classmate's approved report (Introduction, Background, Methodology, Results, Discussion/Conclusion/
   Limitations/Future Work (BTP-II), Bibliography). No local LaTeX install: checked only by script
   (environments, braces, citations, refs, images). Fig 6 left out to fit the page limit.

---

## 5. Script-by-script reference

> All five check scripts have been **run successfully by the user**. The code below is as
> authored; the on-disk versions were never inspected and may differ.

### `scripts/check_torch_gpu.py`
Prints PyTorch/torchvision/CUDA/cuDNN versions; asserts `torch.cuda.is_available()`; prints GPU
name, VRAM, compute capability and `torch.cuda.get_arch_list()`, and checks `sm_120` is in it
(**the decisive Blackwell test**); times a 4096² matmul on CPU vs GPU and compares results; runs a
small `Conv2d → BatchNorm2d → ReLU → pool → Linear` stack forward and backward on the GPU and
reports the BN weight-gradient norm; prints peak memory. Exits non-zero if CUDA is unavailable.

*Why the Conv+BN+backward part:* those are precisely the operations TTA performs, so it is a
miniature of the real workload rather than a generic smoke test.

### `scripts/check_libraries.py`
Imports `torch, torchvision, numpy, scipy, pandas, matplotlib, tqdm, yaml, timm, robustbench` in a
loop (note: the package `pyyaml` imports as `yaml`), prints each version, then **re-confirms
`'+cu130' in torch.__version__` and `torch.cuda.is_available()`** — i.e. it checks that none of
the later installs silently replaced the GPU build. `robustbench` has no `__version__`, so it
prints `(no version attr)`, which is expected.

### `scripts/check_datasets.py`
Four blocks: (1) loads both clean test sets with `download=False` and checks 10,000 images each;
(2) for each of CIFAR-10-C/100-C, loads `labels.npy`, checks shape (50000,), checks the first
10,000 match the clean labels, and memory-maps (`mmap_mode="r"`) all 15 corruption files to check
shape and dtype **without reading 2.9 GB into RAM**; (3) calls `load_cifar10c(n_examples=1000,
severity=5, ...)` and checks the output shape and [0,1] range; (4) writes the 4×4 figure
`docs/figures/cifar10c_samples_severity5.png` showing test image index 7 clean plus all 15
corruptions at severity 5 (index `4*10000 + 7`). Uses the `Agg` matplotlib backend so it works
headless.

### `scripts/check_models.py`
Loads both RobustBench models with **named** arguments and `model_dir="checkpoints"`, evaluates
2,000 clean test images in **mini-batches of 200**, prints accuracy and peak GPU memory.

### `scripts/check_end_to_end.py` — the most important script
Six sections. It contains working reference implementations to copy for WP4/WP5:

```python
def entropy(logits):                      # TENT's exact formula
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)

def aace(logits, target):                 # AACE, adaptive mode, th=0
    with torch.no_grad():
        p = logits.softmax(1)
        onehot = F.one_hot(target, logits.shape[1]).float()
        rest = p * (1 - onehot)                                # delete label class
        t = rest / rest.sum(1, keepdim=True).clamp_min(1e-12)  # renormalise
    return F.kl_div(logits.log_softmax(1), t, reduction="none").sum(1)

def aace_tta_step(xb):
    logits = model(xb)
    yhat = logits.argmax(1).detach()
    opt.zero_grad()
    aace(logits, yhat).mean().backward()
    g = torch.norm(torch.stack([p.grad.norm() for p in params]))
    saved = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p in params:
            p.sub_(RHO * p.grad / (g + 1e-12))     # theta + eps  (descend AACE)
    opt.zero_grad()
    ent = entropy(model(xb)).mean()
    ent.backward()
    with torch.no_grad():
        for p, s in zip(params, saved):
            p.copy_(s)                             # restore theta
    opt.step()                                     # update with the perturbed-point gradient
    return g.item(), ent.item()
```

Notes carried forward to WP5:
- The perturbation here is **normalized** (`/ (g + 1e-12)`), matching SAR; the AACE authors'
  default is unnormalized. Both are planned ablations.
- ρ = 0.05 here (SAR's default), not the AACE paper's 0.2.
- Save/restore is done longhand rather than through a `SAM` optimizer class, deliberately, so
  every step is visible. WP5 should wrap it properly.
- `yhat` is `.detach()`-ed, and the AACE target is built under `no_grad` — both essential.

### `scripts/download_clean_cifar.py`
Two-line loop over `torchvision.datasets.CIFAR10/CIFAR100` with `train=False, download=True`
into `data/`. torchvision verifies the archive MD5 automatically.

### `scripts/download_corruptions.py` — ⚠️ untested
Resumable downloader: sends an HTTP `Range: bytes=N-` header based on the existing file size,
appends on HTTP 206, verifies MD5 afterwards, exits 1 on mismatch with the delete-and-retry
command printed. Written when the user asked for a script alternative to the browser, then
superseded. **Never executed. Do not claim it works.**

---

## 6. Experiments conducted

Only **environment-verification experiments** have been run. **No TTA experiment, no baseline
reproduction, no comparison, and no thesis result exists.** All numbers are in `CLAUDE.md` §6;
the scientific interpretation follows.

### Experiment E1 — gradient behaviour near convergence
*Objective:* test the project's central premise directly.
*Setup:* synthetic logits `[top, 0,…,0]` over 10 classes, `top ∈ {1.0, 8.0}` → p_ŷ ∈ {0.23, 0.997};
gradient norm w.r.t. the logits.

| Loss | p_ŷ = 0.23 | p_ŷ = 0.997 | Behaviour |
|---|---|---|---|
| Cross-entropy | 0.8096 | **0.0032** | vanishes |
| Entropy | 0.1878 | **0.0253** | vanishes |
| **AACE** | 0.2445 | **1.0509** | **grows** |

*Conclusion:* **premise confirmed.** At high confidence AACE's gradient is ~330× cross-entropy's
and ~42× entropy's. This is the mechanism by which AACE-TTA is expected to keep a meaningful SAM
perturbation where SAR's becomes noise. *Caveat:* this is the gradient w.r.t. **logits** on
synthetic inputs, not w.r.t. BN parameters on real data. RQ3's stability metrics on the real
stream are what will actually test the claim.

### Experiment E2 — magnitude of the distribution shift
`Standard` model, `gaussian_noise` severity 5, 200 images, `model.eval()` (no adaptation):
**24.5%** accuracy vs **94.25%** clean. Confirms a severe shift and gives Source-only a sanity
anchor consistent with the published 43.5% mean over all 15 corruptions.

### Experiment E3 — BN-only configuration
After TENT's `configure_model` recipe: **17,952 of 36,479,194** parameters trainable (0.05%), all
BN `weight`/`bias`. A sampled `Conv2d` weight tensor was byte-identical before and after an
update ✓ — the freeze really holds.

### Experiment E4 — one AACE-TTA update and a 5-batch stream
‖g‖ = 5.2112 (finite, non-zero ✓); BN parameters moved 8.66e-04 in total; conv weights unchanged;
batch entropy 0.2201 → 0.2194. Five consecutive updates with no reset: all values finite.
*Observation:* the entropy drop per step is tiny (−0.0007). Expected at lr 1e-3 with 0.05% of
parameters, and it says nothing about accuracy — **do not read anything into it.**

### Experiment E5 — computational cost
Batch of 200, 5 timed repetitions after warm-up, with `torch.cuda.synchronize()` around the
timing (GPU calls are asynchronous; without this the measurement is meaningless):
TENT **1215 ms**, AACE-TTA **2442 ms** → **2.01×**. Peak memory 3,824 MB of 8,151 MB.
*Conclusion:* matches the theoretical 2× from two forward–backward passes; refinement #4 is
empirically confirmed; 8 GB is sufficient with room to spare.

### Experiment E6 — Source-only reproduction (WP2 acceptance test) ✅
*Objective:* prove the evaluation framework reproduces a published number before any method is
built on it. *Setup:* `run_tta.py` with `configs/source_cifar{10,100}.yaml` — batch 200,
severity 5, canonical order, `eval()` + `no_grad()`.

| Corruption | C10 ours | C10 CoTTA | C100 ours | C100 CoTTA |
|---|---|---|---|---|
| gaussian_noise | 72.32 | 72.3 | 72.98 | 73.0 |
| shot_noise | 65.72 | 65.7 | 67.99 | 68.0 |
| impulse_noise | 72.92 | 72.9 | 39.37 | 39.4 |
| defocus_blur | 46.95 | 46.9 | 29.33 | 29.3 |
| glass_blur | 54.32 | 54.3 | 54.12 | 54.1 |
| motion_blur | 34.75 | 34.8 | 30.80 | 30.8 |
| zoom_blur | 42.02 | 42.0 | 28.76 | 28.8 |
| snow | 25.09 | 25.1 | 39.47 | 39.5 |
| frost | 41.32 | 41.3 | 45.80 | 45.8 |
| fog | 26.00 | 26.0 | 50.28 | 50.3 |
| brightness | 9.31 | 9.3 | 29.51 | 29.5 |
| contrast | 46.72 | 46.7 | 55.05 | 55.1 |
| elastic_transform | 26.58 | 26.6 | 37.21 | 37.2 |
| pixelate | 58.45 | 58.5 | 74.69 | 74.7 |
| jpeg_compression | 30.30 | 30.3 | 41.22 | 41.2 |
| **Mean** | **43.52** | **43.5** | **46.44** | **46.4** |

Published rows: CoTTA Tables 2 and 4, checked 2026-11-02. Wall time 3.0 / 2.0 min; peak GPU
memory 691 / 1,155 MB. Borderline roundings (46.95→46.9, 34.75→34.8) are consistent with
unrounded values a hair either side of .x5. *Conclusion:* data, model loading and metric match
the published setup; differences between methods from here on can only come from the
adaptation rule.

### Experiment E7 — TENT-continual reproduction (WP3 acceptance) ✅
*Setup:* `configs/tent_cifar{10,100}.yaml` — Adam lr 0.001 β₁ 0.9 wd 0, 1 step, batch 200,
seed 0, no reset. Full per-corruption rows vs CoTTA's in `CLAUDE.md` §6.

| | CIFAR-10-C | CIFAR-100-C |
|---|---|---|
| Mean error, ours / CoTTA | 21.08 / 20.7 | **60.86 / 60.9** |
| Clean acc. before → after, A | 94.77 → 84.64 | 78.89 → **7.66** |
| Clean acc. after, B | 37.14 | 1.26 |

*Interpretation:* CIFAR-100 matches at every corruption and **reproduces the collapse** (error
37% → 93%; clean accuracy destroyed). CIFAR-10's first four corruptions match to 0.1, so the
implementation is identical; the ±4-point drift later is accumulated numerical divergence over
750 updates (to be sized with 3 seeds in WP6). Variant B collapsing far below A shows γ/β drift
far from anything compatible with the source statistics. Even on CIFAR-10, TENT's gain nearly
vanishes by the last corruption (jpeg 29.1% vs Source 30.3%).

### Experiment E8 — GPU memory diagnosis
VRAM free at start 6.90 of 7.96 GB. TENT CIFAR-100 step: allocated 5.30 GB; default allocator
reserved 7.29 GB (spill → 5–15 s/batch; clean eval 10.1 min); expandable segments reserved
5.48 GB (≈ 360 ms/batch after warm-up; clean eval 0.3 min). First-corruption values identical
(37.18 / 74.49 / 66.18) → numerics unchanged. `check_memory.py --expandable` measured 1,838 ms
for the same step — slower than `run_tta`'s 360 ms; cause not investigated (fewer warm-up steps
and laptop clock state are plausible). The full 292.5-min CIFAR-100 result remains valid: the
spill changes speed, not arithmetic.

### Experiment E9 — SAR continual (WP3 sanity) ✅
Configs `sar_cifar{10,100}.yaml`. Mean error **20.12% / 32.37%** vs PSMT's 20.3% / 31.9%;
CIFAR-10 per-corruption all within 0.7 of PSMT. Clean accuracy (A) drops only 0.77 / 0.23 points
(TENT: 10.13 / 71.23). CIFAR-100 error stays in 24–41% — **SAR does not collapse where TENT does**.
CIFAR-10 had 3 consecutive resets at batches 520–522 (`brightness`): false alarms on an easy,
confidently-predicted corruption; with the literal ImageNet e_m = 0.2 there would likely have been
many more. The per-batch ‖g‖ series (`results/sar_cifar*_batches.csv`) is the RQ3 baseline curve
AACE-TTA's will be compared with.
*Caveat for the thesis:* TENT (Adam 0.001) vs SAR (SGD 0.00025) differ in step size as well as in
SAM, so their gap is not attributable to SAM alone; a "TENT with SAR's optimizer" control is a
candidate WP7 ablation. AACE-TTA vs SAR has no such confound.

### Experiment E10 — AACE loss verification (WP4) ✅
`scripts/check_aace_loss.py` → `docs/verification/8_aace_loss.txt`. Max |diff| to the reference
**0.0** for loss and gradient (C = 10/100, scales 0.5–10, pseudo/random labels) and for the
`const`/`rand` modes; GPU vs CPU 4.3e-07. Gradient = p − t; label-logit gradient equals p_ŷ
exactly (0.100 → 0.9996) while cross-entropy falls 0.900 → 0.0004 and entropy peaks (~0.50 at
p_ŷ ≈ 0.45–0.86) then falls to 0.0041. Full table in `CLAUDE.md` §6. Saturated logits: reference
NaN, ours 0.0. *Still synthetic and w.r.t. logits* — the real-stream test of the premise is RQ3.

### Experiment E11 — AACE-TTA vs SAR, first results (WP5) 🔬
Configs `aace_tta_cifar{10,100}.yaml` (identical to SAR's except `method`). Mean error
**20.08 vs 20.12 (C10)** and **32.18 vs 32.37 (C100)**; AACE-TTA lower on 11/15 (C10, 3 ties,
1 worse by 0.02) and **15/15 (C100)** corruptions; C100 batch-level 306 better / 163 worse /
281 equal. Forgetting (A) 0.77 vs 0.77 (C10), 0.39 vs 0.23 (C100 — AACE slightly worse). Resets
1 vs 3 (C10). Same cost as SAR. Full tables in `CLAUDE.md` §6.
*Mechanism:* AACE's perturbation-gradient norm is 6–9× (C10) / 2.5–3.8× (C100) SAR's, largest on
the most confident corruptions; on C100 SAR's ‖g‖ declines 28% over the stream vs 11% for AACE
(partial support for H1); on C10 neither declines with position. AACE's consecutive-direction
cosine is low (0.08–0.36).
*Interpretation:* with a **normalized** perturbation the magnitude advantage cannot act — only
the direction changes — consistent with the small gains. Single deterministic runs: no
significance claim possible yet.

### Experiment E12 — held-out ρ tuning, ρ = 0 control and noise floor (WP6 preparation) 🎛️
48 configs in `configs/tune/`, 4 held-out corruptions, forgetting off. Full tables in
`CLAUDE.md` §6.
*Result:* C10 error is flat in ρ (15.86–15.99) and the seed range (0.20) exceeds it. C100 error
rises with ρ for both methods; ρ = 0 gives 29.41, SAR normalized 29.56, AACE normalized 29.39.
Seeds (normalized): SD 0.10 / 0.09 (C10), 0.05 / 0.03 (C100); paired AACE − SAR on C100
−0.20 / −0.16 / −0.15.
*Correctness:* at ρ = 0 SAR and AACE-TTA are bit-identical on both datasets.
*Interpretation:* on a short stream SAM does not help and SAR's entropy perturbation slightly
hurts; AACE's is neutral. The consistent C100 advantage of AACE-TTA may therefore be avoidance of
harm rather than added benefit — the full-stream ρ = 0 control decides. Reset counts depend on
ρ (perturbed-point entropy feeds the reset EMA): C10 ρ = 0 → 8 resets.
*Decision:* matched-length unnormalized ρ, see Phase K.

### Experiment E13 — WP6 main runs, 3 seeds ✅
36 runs (`configs/main/`), full stream, image order shuffled by seed, forgetting on. Full tables
in `CLAUDE.md` §6. Mean error ± SD (C10 / C100): TENT 20.47 ± 0.51 / 64.65 ± 1.51;
SAR norm 20.12 ± 0.02 / 32.48 ± 0.05; AACE-TTA norm 20.09 ± 0.03 / 32.26 ± 0.03; ρ = 0
20.12 ± 0.04 / 32.29 ± 0.01; unnormalized forms within 0.02 of their normalized counterparts.
*Paired:* AACE − SAR −0.03 (C10) / −0.22 (C100, 44/45 pairs); SAR − ρ0 +0.00 / +0.19 (41/45
worse); AACE − ρ0 −0.03 / −0.03.
*Mechanism:* AACE ‖g‖ declines 11–14% over the stream vs SAR 24–28%; consecutive-direction
cosine 0.12–0.29 vs 0.03–0.09.
*Interpretation:* SAR's entropy perturbation is harmful in this setting (CIFAR, BN-only, batch
200, ρ 0.05); swapping it for AACE removes the harm and gives a far more consistent direction,
but no SAM variant beats plain filtered entropy minimization by more than a few hundredths.
Collapse prevention comes from something other than SAM (ρ = 0 is stable; TENT is not).
Hypotheses: H1 supported for the perturbation itself; H2 holds (≤ SAR, < TENT) but via harm
removal; H3 holds vs TENT, untested vs SAR at small batches.

### Proposed, NOT executed
Analysis figures, all WP7 ablations (what prevents collapse: filter / reset / TENT with SGD;
batch size,
ρ sweep on the full stream, η, with/without SAR's filter/reset, AACE target mode, TENT with SAR's
optimizer as a control), EATA/CoTTA, ImageNet-C.

---

## 7. Debugging history

Keep this; several of these will recur.

| # | Problem | Root cause | Fix | Status |
|---|---|---|---|---|
| 1 | `code --version` not recognised | VS Code never installed; user had Antigravity instead | Skipped VS Code; used Antigravity's GUI extension panel (Open VSX) | ✅ |
| 2 | New IDE terminals showed `PS`, not `(.venv)`; `sys.executable` pointed at system Python | Antigravity's Open VSX Python extension did not auto-activate | `.vscode/settings.json` defines a **terminal profile** `"PowerShell (venv)"` with `args: ["-NoExit","-Command","& .\\.venv\\Scripts\\Activate.ps1"]` and makes it the default, with `python.terminal.activateEnvironment: false` | ✅ |
| 3 | Edits appeared to have no effect | `settings.json` was **unsaved** (tab showed ●) | Save with `Ctrl+S`, then `Developer: Reload Window`, then open a **new** terminal | ✅ |
| 4 | `import pandas` → "DLL load failed … **An Application Control policy has blocked this file**" | **Windows Smart App Control** (confirmed On: `VerifiedAndReputablePolicyState = 1`) blocked pandas 3.0.6's unsigned `groupby` `.pyd` | Installed **pandas 2.3.3** (more download reputation). Smart App Control left **enabled** — turning it off is often irreversible without reinstalling Windows | ✅ |
| 5 | `import robustbench` → `No module named 'pkg_resources'` | setuptools 84 **removed** `pkg_resources`; `robustbench/loaders.py` still imports it | Pinned `setuptools<81` (80.10.2) in `constraints.txt`. A `UserWarning` about `pkg_resources` still prints and is harmless | ✅ |
| 6 | After the move: `pip install -r requirements.txt -c constraints.txt` → `ResolutionImpossible` | `requirements.txt` pins `torch==2.14.0+cu130`; `constraints.txt` pins `torch==2.14.0`; pip treats the local version tag as a conflict | **Install PyTorch first** from the cu130 index, then `pip install -r requirements.txt` with **no** `-c`. README updated | ✅ |
| 7 | Model weights saved to an untracked `models/` folder (292 MB), nearly committed | RobustBench's default `model_dir` is `./models`, which `.gitignore` does not cover | Moved to `checkpoints/`; **always pass `model_dir="checkpoints"`** | ✅ |
| 8 | `CUDACachingAllocator … OOM … 6572474368 bytes` while evaluating 2,000 images at once | cuDNN chose a convolution algorithm needing ~6.6 GB of workspace | Evaluate in **mini-batches of 200**. Peak fell to 1,155 MB; accuracy unchanged. *(Note: the result was still correct — cuDNN fell back automatically — but do not rely on that)* | ✅ |
| 9 | `check_end_to_end.py` → `load_model() got multiple values for argument 'model_dir'` | `load_model("Standard", "cifar10", model_dir="checkpoints", ...)` — RobustBench's second **positional** parameter *is* `model_dir`, so `"cifar10"` filled it and the keyword collided | Name every argument: `load_model(model_name=..., dataset=..., model_dir=..., threat_model=...)` | ✅ |
| 10 | Very slow downloads (clean CIFAR-100 at ~53 kB/s, 53 min for 169 MB) | Network throughput from Python on this connection | Downloaded the two 2.9 GB archives in **Chrome** instead (much faster), then MD5-verified | ✅ |
| 11 | Zenodo links "not working" | Ambiguous; likely clicking a chat link rather than pasting into a browser. Zenodo itself was verified reachable, with only a short scheduled maintenance notice | Supplied record pages, DOI fallbacks and direct `?download=1` URLs; the browser download then succeeded | ✅ |
| 12 | `CIFAR-100-C` had **21** files, not 20 | That mirror includes a `README.txt` | Nothing to fix — all 15 standard corruptions, the 4 held-out ones and `labels.npy` verified present | ✅ |
| 13 | TENT on CIFAR-100-C took **292.5 min** (5–15 s/batch; even no-grad clean eval ~75× slower than Source-only) — no error raised | ResNeXt-29 backward needs 5.3 GB of activations; the default caching allocator **reserved 7.29 GB** but only **6.90 GB** of VRAM is free → the Windows NVIDIA driver's *sysmem fallback* silently moved memory to system RAM | `os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")` at the top of `run_tta.py` before `import torch` → reserved 5.48 GB, ~360 ms/batch, identical numbers. Rejected: smaller batch, fp16, micro-batching (all change the method) | ✅ |
| 14 | `lr: 1e-3` in YAML would be a string | PyYAML (YAML 1.1) needs a dot for floats in exponent form | Write `0.001`; commented in configs | ✅ (caught before use) |
| 15 | `run_queue.py --max-batches 5` summary showed full-run mean errors | The summary reads `results/<name>.csv`; a smoke test saves nothing, so it showed the earlier full run's numbers | Error column left blank in smoke-test mode | ✅ (fix compiled; not yet re-run) |
| 16 | Pasted queue summary had many repeated rows | Terminal scrollback/copy artefact, not the queue (each config ran once; 32 CSVs on disk) | Read results from the CSVs, not from pasted terminal text | ✅ |

**Unsuccessful/abandoned approaches worth not repeating:** relying on the Python extension's own
`python.terminal.activateEnvironment` in Antigravity (problem 2); `python -m pip install` for
multi-GB dataset archives on this connection (problem 10); passing `-c constraints.txt` to the
requirements install (problem 6).

---

## 8. Environment reference

Versions as installed (from `pip freeze` / check output). Core:

| Package | Version |
|---|---|
| torch / torchvision | 2.14.0+cu130 / 0.29.0+cu130 |
| numpy / scipy / pandas | 2.4.6 / 1.17.1 / **2.3.3** |
| matplotlib / tqdm / PyYAML | 3.11.2 / 4.70.1 / 6.0.3 |
| robustbench | 1.1 (git `78fcc9e48a07a861268f295a777b975f25155964`) |
| autoattack | 0.1 (git `a39220048b3c9f2cca9a4d3a54604793c68eca7e`) |
| timm / gdown / huggingface_hub | 1.0.30 / 5.1.0 / 2.1.1 |
| geotorch / torchdiffeq / safetensors | 0.4.0 / 0.2.5 / 0.8.0 |
| ipykernel / ipython | 7.4.0 / 9.17.1 |
| pip / **setuptools** / wheel | 26.2.1 / **80.10.2** / 0.48.0 |

Also present: filelock 3.32.3, fsspec 2026.7.0, jinja2 3.1.6, MarkupSafe 3.0.3, mpmath 1.3.0,
networkx 3.6.1, sympy 1.14.0, pillow 12.3.0, typing-extensions 4.16.0, requests 2.34.2,
urllib3 2.8.0, certifi 2026.7.22, charset-normalizer 3.5.2, idna 3.20, PySocks 1.7.1,
beautifulsoup4 4.15.0, soupsieve 2.10, truststore 0.10.4, h11 0.16.0, httpcore2 2.13.1,
httpx2 2.13.1, hf-xet 1.7.0, click 8.5.0, anyio 4.15.1, tzdata 2026.5, pytz 2026.5,
colorama 0.4.6, comm 0.2.3, debugpy 1.8.22, nest-asyncio2 1.7.3, traitlets 5.16.1,
tornado 6.5.10, pyzmq 27.2.0, jupyter_client 8.10.0, jupyter_core 5.9.1, platformdirs 4.12.3,
psutil 7.2.2, prompt_toolkit 3.0.53, wcwidth 0.9.2, jedi 0.20.0, parso 0.8.7, pure_eval 0.2.4,
stack-data 0.6.3, asttokens 3.0.2, executing 2.2.1, matplotlib-inline 0.2.2,
ipython_pygments_lexers 1.1.1, Pygments 2.21.0, contourpy 1.3.3, cycler 0.12.1,
fonttools 4.66.1, kiwisolver 1.5.1, pyparsing 3.3.3, python-dateutil 2.9.0.post0, six 1.17.0.

`constraints.txt`:
```
torch==2.14.0
torchvision==0.29.0
setuptools<81
```

Dataset sources (CC BY 4.0, Hendrycks & Dietterich):
CIFAR-10-C <https://zenodo.org/records/2535967> (MD5 `56bf5dcef84df0e2308c6dcbcbbd8499`) —
**do not download the 18.3 GB `CIFAR-10-P.tar` on that page**; it is a different benchmark.
CIFAR-100-C <https://zenodo.org/records/3555552> (MD5 `11f0ed0f1191edbf9fa23466ae6021d3`).

---

## 9. Current status

**Completed (verified by execution):** environment, GPU stack, libraries, repository and Git;
all four datasets downloaded, checksum-verified and structurally validated; both source models
downloaded with clean accuracy confirmed; three reference repos cloned; five check scripts
passing with outputs archived; proposal PDF and Setup Report written and supervisor-approved.

**Also completed (WP2 core):** continual stream (bit-identical to RobustBench), online error
metric, seeding, Source-only method, `run_tta.py` + configs; Source-only reproduces CoTTA's
43.5% / 46.4% (E6).

**Also completed (WP3 step 1):** TENT reproduces 20.7% / 60.9% (E7); forgetting variants A/B;
run monitoring and quick-test flags; memory-spill bug fixed (E8, §7 #13).

**Also completed (WP3 step 2):** SAR matches PSMT's published row (E9); per-batch statistics
logging; WP3 complete.

**Also completed (WP4):** AACE loss module, exact match to the reference (E10).

**Also completed (WP5):** AACE-TTA implemented, cross-checked, first full runs (E11).

**Also completed (WP6 preparation):** seeded shuffle, run queue, new config keys, 48 held-out
tuning runs, ρ decision (Phase K, E12).

**Also completed (WP6):** 36 main runs over 3 seeds (Phase L, E13).

**Also completed (WP7 D):** six report figures (Phase M).

**In progress:** nothing. Next: the report (`CLAUDE.md` §9). WP7 A–C deliberately not run
(student's decision) — future work.

**Pending:** WP8 report / thesis.

**Known issues / limitations:**
- `scripts/download_corruptions.py` is committed but untested.
- The proposal PDF's title block has only "Vivek" — no full name, roll number, department or
  supervisor name (the user was asked and has not supplied them).
- SAR's `collect_params` layer-exclusion question is unresolved (§13).
- Two Git commit hashes are unverified (§4).
- A `pkg_resources` deprecation warning prints on every RobustBench import (cosmetic).

---

## 10. Technical reasoning, assumptions and open questions

### Why these choices (beyond the locked decisions in `CLAUDE.md` §4)

- **Reproduce baselines before building the method.** If our TENT does not match published TENT,
  any AACE-TTA comparison is meaningless — the difference could be our framework, not the method.
  This is why WP2/WP3 come before WP5 and have hard numeric acceptance criteria.
- **Severity 5 only.** The hardest setting, where TTA matters most and where all the comparison
  numbers exist. Lower severities would multiply runtime fivefold for little scientific gain.
- **3 seeds minimum, mean ± std.** TTA results are noisy; a single-seed difference of a few tenths
  of a percent is not evidence.
- **Config files over hard-coded settings.** Every thesis number must be traceable to an exact
  configuration.
- **Memory-mapping the `.npy` files** (`mmap_mode="r"`) in the dataset check — reads headers only,
  so validation is instant instead of loading 2.9 GB.

### Assumptions currently in force
1. TENT and SAR are required baselines; EATA, CoTTA, FATA and ImageNet-C are optional
   (supervisor approved without singling this out).
2. The AACE repository has no licence → we implement from the published formula and cite the
   paper, rather than copying their file.
3. The CoTTA paper's continual numbers are the right acceptance targets, because our protocol
   matches theirs (same models, batch 200, severity 5, 15 corruptions, no reset).
4. ρ = 0.05 (SAR's default) is used for the normalized form of both methods, not the AACE
   paper's 0.2, because the rest of the method follows SAR. Unnormalized ρ is matched-length
   (E12). A full-stream ρ sweep remains a WP7 ablation.

### Open questions to resolve during WP2–WP5
1. **Which BN layers to adapt.** SAR excludes the network's top block (`layer4` / `blocks.9-11`),
   but those names don't exist in WideResNet-28-10. Decide one rule, apply it to **both** SAR and
   AACE-TTA, and document it. Getting this wrong invalidates the headline comparison.
2. **Optimizer for AACE-TTA.** TENT's official config uses **Adam** (lr 1e-3); SAR uses **SGD**
   (momentum 0.9); the smoke test used SGD. Since AACE-TTA is "SAR with a different perturbation",
   SGD+momentum is the consistent choice — but each baseline should keep its own paper's optimizer
   while AACE-TTA matches SAR's. Confirm and document.
3. ~~Normalized vs unnormalized perturbation.~~ **Resolved in WP6 preparation:** both forms in
   the main table; unnormalized with matched-length ρ (E12).
4. **SAR's reliable-sample filter and model-recovery reset** — are they part of the AACE-TTA
   "core" or only of the "+filter" variant? Current plan: core = perturbation swap only;
   "+filter" = with SAR's filter. The reset behaviour must be identical in both SAR and AACE-TTA
   or the collapse comparison is confounded.
5. ~~Forgetting measurement cadence.~~ **Resolved in WP3:** after each corruption, on a
   `deepcopy`, all 10,000 clean images; variant A (as deployed) reported, variant B logged.
6. Full name / roll number / department / supervisor name for the proposal's title block.

### Ideas noted for later
- Add **BN-Stats Adapt** (`third_party/tent/norm.py`) as a cheap extra baseline: it isolates how
  much of any method's benefit comes from BN statistics rather than from the optimizer.
- A learning-notes document collecting the ML concepts as they are taught (offered, not yet
  created).
- A concept quiz for the student (offered, not yet created).
- GroupNorm/LayerNorm backbone to enable the batch-size-1 ablation.

---

## 11. Continuation roadmap

Ordered work packages. No dates — the user has explicitly forbidden timelines.

| WP | Task | Files involved | Depends on | Expected outcome | How to verify |
|---|---|---|---|---|---|
| **2** | **Evaluation framework + Source-only.** Continual stream over the 15 corruptions at severity 5, batch 200, no reset; per-corruption and mean error; forgetting hook; seeding; YAML configs; `run_tta.py` entry point | `src/datasets/cifar_c.py`, `src/utils/{metrics,logging,seed}.py`, `src/methods/source.py`, `scripts/run_tta.py`, `configs/source_cifar10.yaml` | WP1 ✅ | A reusable, method-agnostic test bench | **Mean Source error ≈ 43.5% (CIFAR-10-C) and ≈ 46.4% (CIFAR-100-C)** |
| **3** | **TENT and SAR** in the same framework. Port SAR carefully: fix `margin_e0` to `0.4·ln(C)`, resolve the layer-exclusion question | `src/methods/{tent,sar}.py`, `src/methods/sam.py`, configs | WP2 | Trustworthy baselines | TENT-continual ≈ **20.7%** (CIFAR-10-C) and ≈ **60.9%** (CIFAR-100-C); SAR close to its official code's behaviour |
| **4** | **AACE loss as a tested module.** Unit-test against `third_party/AACE/adversarial_cross_entropy.py` on fixed inputs; re-test the growing-gradient property | `src/losses/{entropy,aace}.py`, `tests/` or `scripts/check_aace_loss.py` | WP2 | A verified loss | Values match the reference implementation bit-for-bit on identical inputs |
| **5** | **AACE-TTA** (core + "+filter" + normalized/unnormalized), wrapping perturb/restore in a proper SAM-style class | `src/methods/aace_tta.py`, `src/methods/sam.py` | WP3, WP4 | The method runs the full stream and logs every RQ3 metric | Completes CIFAR-10-C without NaN; all metrics logged |
| **6** | **Main experiments**: {SAR, AACE-TTA} × {normalized ρ 0.05, unnormalized matched-length ρ} + ρ = 0 control, × {CIFAR-10-C, CIFAR-100-C} × 3 seeds (shuffle within corruptions); Source + TENT references | configs, `logs/`, `results/`, `scripts/run_queue.py` | WP5, preparation ✅ | Error and forgetting tables, mean ± SD, paired differences | ~37 runs complete; results reproducible from configs |
| **7** | **Analysis and ablations**: gradient norm, perturbation cosine consistency, collapse indicator over the stream; batch size {4,8,16,32,64}, ρ, η, target mode | `notebooks/`, `results/`, `docs/figures/` | WP6 | The figures that explain *why* | Plots show (or refute) H1; ablation tables complete |
| **8** | **Extensions + thesis**: EATA/CoTTA/ImageNet-C if compute allows; write up | `src/methods/{eata,cotta}.py`, thesis | WP7 | Thesis draft | Every number traceable to a logged run and a config |

**WP2:** ✅. **WP3:** TENT ✅, SAR ✅. **WP4:** AACE loss ✅. **WP5:** AACE-TTA ✅ (first results).
**WP6:** ✅ (Phase K, L; E12, E13). **WP7:** D ✅ (figures); A–C dropped by the student (future work).

### ⭐ Start here
**The report.** Build it from `CLAUDE.md` §6 and `docs/figures/` (structure in `CLAUDE.md` §9),
first person as the student, no timelines. Report the AACE-vs-SAR gain together with the ρ = 0
result — never alone. Do not read reset counts as a stability measure (they depend on ρ, E12).
Do not start new experiments unless the student asks.

---

## 12. Teaching material already delivered

The student asked to learn as the project proceeds; these explanations have already been given
and need not be repeated from scratch (build on them instead):

- **Ten core concepts:** tensors/GPU, model-as-parameterised-function, logits/softmax/argmax,
  loss functions (cross-entropy needs labels, entropy does not), gradients/backprop/optimizer/
  learning rate, distribution shift, **Batch Normalization and why it is the key to TTA**, why
  entropy minimization can collapse, sharp vs flat minima and SAM, and the AACE premise.
- **Research habits:** reproducibility, verifying inputs by checksum, testing small before running
  big, reporting only measured numbers, reproducing baselines first.
- **Repository layout:** the four groups (inputs / code / outputs / tooling) and the
  "should this go in Git?" rule of thumb.
- **What `third_party/` is for:** the student was confused and thought those repos had been
  executed. They have **not** — clarified explicitly: `third_party/` is *documentation you can
  execute*, read as reference and used to cross-check our own implementations; nothing in
  `scripts/` imports from it.
- **A full line-by-line walkthrough of `check_end_to_end.py`**, including provenance of each part
  (TENT's entropy formula, AACE's loss, the BN recipe, the perturb/restore structure), plus
  `requires_grad_`, `.backward()`, `.item()`, `.detach()`, `.clone()`, `zero_grad()` accumulation,
  `eval()` vs `train()`, `no_grad()`, in-place `sub_`, and `torch.cuda.synchronize()` for timing.
- **WP2:** memory-mapping and severity slicing, NHWC→NCHW and /255, `Dataset` vs `DataLoader`,
  `shuffle=False` for a fixed stream, generators, `sys.path` for `src` imports; BN in `eval()`
  vs `train()` (and why BN-Stats Adapt alone recovers so much), `no_grad()`, the method-as-module
  interface, online error, mean of per-corruption errors, configs for traceability, why a
  baseline is reproduced before anything is built on it.
- **WP3 (TENT):** one shared `configure_bn()`, the backward/step/`zero_grad` cycle and gradient
  accumulation, `@torch.enable_grad()`, returning pre-update logits, why each baseline keeps its
  own paper's optimizer, why the reset is removed, BN with `None` running stats uses batch stats
  even in `eval()`, forgetting variants A/B, the YAML `1e-3` pitfall; GPU memory: activations
  kept for backward, allocated vs reserved, Windows sysmem fallback, allocator config before
  `import torch`, why smaller batch / fp16 / micro-batching are not acceptable fixes; how and
  when to use `run_tta.py` (config → quick test → full run → commit config + CSV together).
- **WP3 (SAR):** SAM's five steps and the `sign` switch, reliable-sample filtering, the EMA and
  model recovery, why ImageNet entropy constants must be rescaled to ln C, false-alarm resets,
  cross-checking a port against the reference on a toy model (and making sure the test is not
  vacuous), the step-size confound between TENT and SAR; why "use all the memory" does not make
  a fixed computation faster and how exceeding free VRAM makes it far slower.
- **WP4–5 (AACE, AACE-TTA):** the adversarial target and why it is built under `no_grad`,
  gradient = p − t, the entropy gradient's zero at the uniform prediction, testing against a
  reference without copying unlicensed code, inheritance to guarantee "only one thing differs",
  checking the SAM sign by measuring p(ŷ) at θ+ε, why a normalized perturbation hides a
  gradient-magnitude advantage, determinism vs seeds, why batches in a continual stream are not
  independent samples, and how to tell a quick-test output from a full run.
