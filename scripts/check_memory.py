"""
Environment check 7: GPU memory headroom for test-time adaptation.
Measures how much VRAM is free, then times TENT steps (forward + backward,
batch 200) on both source models and reports their peak memory. If a step
needs more memory than is free, the Windows driver silently moves part of it
to system RAM ("sysmem fallback") and everything becomes many times slower.

Usage:  python scripts\\check_memory.py
        python scripts\\check_memory.py --expandable   (PyTorch's expandable-segments allocator)
"""
import argparse
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--expandable", action="store_true",
                    help="set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True for this run")
args = parser.parse_args()
if args.expandable:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # must be set before importing torch

import torch
from robustbench.utils import load_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # project root, so "src" imports
from src.datasets.cifar_c import load_corruption
from src.methods.tent import Tent

GB = 1024**3
results = []

def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{name:<48}{'OK' if ok else 'FAILED':<8}{detail}")

print("=" * 80)
print("1. VRAM before any model is loaded")
free_start, total = torch.cuda.mem_get_info()
print(f"   total {total / GB:.2f} GB, free {free_start / GB:.2f} GB "
      f"({(total - free_start) / GB:.2f} GB used by other programs + this CUDA context)")
print(f"   allocator: {os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'default')}")

MODELS = [("Standard", "cifar10"), ("Hendrycks2020AugMix_ResNeXt", "cifar100")]
for n, (name, dataset) in enumerate(MODELS, start=2):
    print("=" * 80)
    print(f"{n}. TENT steps on {name} ({dataset}), batch 200")
    model = load_model(model_name=name, dataset=dataset, model_dir="checkpoints",
                       threat_model="corruptions").cuda()
    x, _ = load_corruption(dataset, "gaussian_noise", n_examples=200)
    x = x.cuda()
    tent = Tent(model)
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(6):
        torch.cuda.synchronize(); t = time.perf_counter()
        tent(x)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
    ms = 1000 * sum(times[1:]) / 5                                # step 1 is warm-up
    peak = torch.cuda.max_memory_allocated() / GB
    reserved = torch.cuda.max_memory_reserved() / GB
    free_now = torch.cuda.mem_get_info()[0] / GB
    print(f"   step time {ms:.0f} ms (warm-up step {1000 * times[0]:.0f} ms)")
    print(f"   peak allocated {peak:.2f} GB, peak reserved {reserved:.2f} GB, free VRAM now {free_now:.2f} GB")
    check(f"{dataset}: reserved memory fits in free VRAM", reserved < free_start / GB - 0.25,
          f"{reserved:.2f} GB needed, {free_start / GB:.2f} GB free at start")
    del tent, model, x
    torch.cuda.empty_cache()

print("=" * 80)
print("ALL MEMORY CHECKS PASSED" if all(results) else "SOME CHECKS FAILED")
