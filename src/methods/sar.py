"""
SAR (Niu et al., ICLR 2023): sharpness-aware, reliable entropy minimisation with
model recovery. Re-implemented after third_party/SAR/sar.py (BSD-3-Clause).

Differences from the reference, all decided for the CIFAR port:
  - all BN layers are adapted (same parameters as TENT); SAR skips ResNet-50's layer4,
    which has no counterpart in WRN-28-10 / ResNeXt-29
  - the ImageNet entropy constants are rescaled to C classes:
      margin  E_0 = 0.4 * ln C                (SAR: 0.4 * ln 1000)
      reset   e_m = 0.2 * ln C / ln 1000      (SAR: 0.2)
"""
import copy
import math
import torch
import torch.nn as nn
from src.losses.entropy import entropy
from src.methods.bn import configure_bn
from src.methods.sam import SAM


class SAR(nn.Module):
    def __init__(self, model, num_classes, lr=0.00025, momentum=0.9, rho=0.05,
                 margin_factor=0.4, reset_em=0.2, ema_factor=0.9):
        super().__init__()
        self.model = model
        params = configure_bn(model)
        self.optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum)
        self.sam = SAM(params, rho=rho, sign=+1, normalize=True)      # ascend entropy
        self.margin = margin_factor * math.log(num_classes)
        self.reset_em = reset_em * math.log(num_classes) / math.log(1000)
        self.ema_factor = ema_factor
        self.ema = None
        self.derived = {"margin E_0": self.margin, "reset threshold e_m": self.reset_em}
        # state to return to on model recovery (taken after configure_bn, as in SAR)
        self.model_state = copy.deepcopy(model.state_dict())
        self.optimizer_state = copy.deepcopy(self.optimizer.state_dict())

    def reset(self):
        self.model.load_state_dict(self.model_state, strict=True)
        self.optimizer.load_state_dict(copy.deepcopy(self.optimizer_state))
        self.ema = None

    @torch.enable_grad()
    def forward(self, x):
        self.optimizer.zero_grad()
        logits = self.model(x)                         # prediction made BEFORE the update
        ent = entropy(logits)
        reliable = ent < self.margin                   # (1) keep only low-entropy samples
        ent[reliable].mean().backward()                #     (empty -> NaN loss, zero gradients, as in SAR)
        grad_norm = self.sam.perturb()                 # (2) theta + eps, eps along the entropy gradient
        self.optimizer.zero_grad()

        ent2 = entropy(self.model(x))[reliable]        # (3) entropy at theta + eps
        reliable2 = ent2 < self.margin                 #     filter again at the perturbed point
        loss2 = ent2[reliable2].mean()
        if not torch.isnan(loss2):
            value = loss2.item()
            self.ema = value if self.ema is None else self.ema_factor * self.ema + (1 - self.ema_factor) * value
        loss2.backward()
        self.sam.restore()                             # back to theta, keep the perturbed-point gradient
        self.optimizer.step()
        self.optimizer.zero_grad()

        ema = self.ema
        reset = ema is not None and ema < self.reset_em   # (4) model recovery
        if reset:
            self.reset()
        self.stats = {"grad_norm": grad_norm, "reliable": int(reliable.sum()),
                      "reliable2": int(reliable2.sum()), "loss2": loss2.item(),
                      "ema": ema, "reset": int(reset)}
        return logits.detach()
