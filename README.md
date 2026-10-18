# AACE-TTA: Stabilizing Unsupervised Test-Time Adaptation via Adaptive Adversarial Cross-Entropy

Bachelor Thesis Project (BTP).

## Environment
- Windows 11, Python 3.11.9, NVIDIA RTX 5050 Laptop GPU (8 GB)
- PyTorch 2.14.0 + CUDA 13.0 (`cu130` build, required for the Blackwell / sm_120 GPU)

## Setup (from scratch)
Run in PowerShell from the project folder. Quote the path if it contains spaces.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel "setuptools<81"
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```
Install PyTorch **first**: its `+cu130` build exists only on PyTorch's own index.
Do not pass `-c constraints.txt` to the `requirements.txt` install (pip reports a false conflict).

## Data
1. Clean CIFAR-10 / CIFAR-100 test sets:
```powershell
   python scripts\download_clean_cifar.py
```
2. Download in a browser into `data\`, then extract:
   - CIFAR-10-C.tar  (MD5 `56bf5dcef84df0e2308c6dcbcbbd8499`): https://zenodo.org/records/2535967
   - CIFAR-100-C.tar (MD5 `11f0ed0f1191edbf9fa23466ae6021d3`): https://zenodo.org/records/3555552
```powershell
   tar -xf data\CIFAR-10-C.tar -C data
   tar -xf data\CIFAR-100-C.tar -C data
```

## Pre-trained models
Downloaded automatically into `checkpoints\` by RobustBench on first use
(always pass `model_dir="checkpoints"` to `load_model`).

## Reference code
```powershell
git clone --depth 1 https://github.com/T-Ratchatorn/AACE.git third_party\AACE
git clone --depth 1 https://github.com/DequanWang/tent.git third_party\tent
git clone --depth 1 https://github.com/mr-eggplant/SAR.git third_party\SAR
```

## Verify the environment
```powershell
python scripts\check_torch_gpu.py
python scripts\check_libraries.py
python scripts\check_datasets.py
python scripts\check_models.py
python scripts\check_end_to_end.py
```
Saved outputs: `docs\verification\`.

## Known setup issues
- Windows Smart App Control blocked pandas 3.0.6 → pinned pandas 2.3.3.
- setuptools ≥ 81 removed `pkg_resources` (needed by RobustBench) → pinned setuptools < 81.
- `pip install -r requirements.txt -c constraints.txt` fails (`torch==2.14.0+cu130` vs `torch==2.14.0`) → install PyTorch first, then requirements without constraints.
- RobustBench saves weights to `models\` by default (not git-ignored) → use `model_dir="checkpoints"`.
- Evaluating thousands of images in one batch triggers a CUDA out-of-memory warning → use mini-batches of 200.