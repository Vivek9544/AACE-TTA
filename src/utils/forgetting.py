"""
Forgetting measurement: clean test accuracy of a COPY of the adapted model, so
the evaluation never changes the model that continues along the stream.

Two variants are logged:
  as deployed  - BN statistics exactly as the method uses them (for adapting
                 methods: the clean batch's own statistics). Reported for RQ2.
  source stats - learned BN scale/shift, but the ORIGINAL source running
                 statistics put back. Diagnostic: isolates parameter drift.
"""
import copy
import torch
import torch.nn as nn


def bn_source_stats(model):
    """Copies the source running mean/var of every BatchNorm2d (call BEFORE adapting)."""
    return {name: (m.running_mean.clone(), m.running_var.clone())
            for name, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)}


@torch.no_grad()
def clean_accuracy(model, x, y, batch_size=200, source_stats=None, device="cuda"):
    """Accuracy in % of a copy of `model`; with source_stats, BN uses them instead."""
    m = copy.deepcopy(model).eval()
    if source_stats is not None:
        for name, bn in m.named_modules():
            if name in source_stats:
                bn.running_mean, bn.running_var = (t.clone() for t in source_stats[name])
                bn.track_running_stats = True
    correct = 0
    for i in range(0, len(x), batch_size):
        xb, yb = x[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
        correct += (m(xb).argmax(1) == yb).sum().item()
    return 100 * correct / len(x)
