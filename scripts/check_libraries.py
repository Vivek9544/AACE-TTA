"""
Environment check 2: supporting libraries.
Confirms every required library imports correctly, prints its version,
and confirms the GPU PyTorch build was not altered by later installs.
"""
import importlib

packages = [
    "torch", "torchvision", "numpy", "scipy", "pandas",
    "matplotlib", "tqdm", "yaml", "timm", "robustbench",
]

print("=" * 50)
print(f"{'Library':<15}{'Version':<20}Status")
print("-" * 50)
all_ok = True
for name in packages:
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "(no version attr)")
        print(f"{name:<15}{version:<20}OK")
    except Exception as e:
        all_ok = False
        print(f"{name:<15}{'-':<20}FAILED: {e}")

import torch
print("-" * 50)
print(f"torch still GPU build : {'+cu130' in torch.__version__}")
print(f"CUDA available        : {torch.cuda.is_available()}")
print("=" * 50)
print("ALL LIBRARIES OK" if all_ok and torch.cuda.is_available() else "SOME CHECKS FAILED")