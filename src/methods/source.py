"""
Source-only baseline: the pre-trained model, never adapted.

Defines the interface every method in src/methods/ follows: a module wrapping
the model, called once per test batch, that returns the logits used for the
prediction on that batch (and, for adapting methods, updates itself).
"""
import torch
import torch.nn as nn


class Source(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model.eval()      # BN uses the source (training) statistics

    @torch.no_grad()                   # nothing is learned, so no gradients are needed
    def forward(self, x):
        return self.model(x)
