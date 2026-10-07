# AACE-TTA: Stabilizing Unsupervised Test-Time Adaptation via Adaptive Adversarial Cross-Entropy

Bachelor Thesis Project (BTP).

## Environment
- Windows 11, Python 3.11.9, NVIDIA RTX 5050 Laptop GPU (8 GB)
- PyTorch 2.14.0 + CUDA 13.0 (`cu130` build, required for the Blackwell / sm_120 GPU)

## Setup (from scratch)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt -c constraints.txt
```

## Verify the environment
```powershell
python scripts\check_torch_gpu.py
python scripts\check_libraries.py
```

## Known setup issues
- Windows Smart App Control blocked pandas 3.0.6 → pinned pandas 2.3.3.
- setuptools ≥ 81 removed `pkg_resources` (needed by RobustBench) → pinned setuptools < 81.