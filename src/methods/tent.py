"""
TENT (Wang et al., ICLR 2021): one entropy-minimisation step on the BN affine
parameters per test batch. Re-implemented after third_party/tent/tent.py (MIT),
without its reset: in the continual protocol the model is never restored.
"""
import torch
import torch.nn as nn
from src.losses.entropy import entropy
from src.methods.bn import configure_bn


class Tent(nn.Module):
    def __init__(self, model, lr=1e-3, beta=0.9, weight_decay=0.0):
        super().__init__()
        self.model = model
        params = configure_bn(model)
        self.optimizer = torch.optim.Adam(params, lr=lr, betas=(beta, 0.999),
                                          weight_decay=weight_decay)

    @torch.enable_grad()
    def forward(self, x):
        logits = self.model(x)                 # prediction made BEFORE the update (online error)
        entropy(logits).mean().backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return logits.detach()
