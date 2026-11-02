"""
SAR (Niu et al., ICLR 2023): sharpness-aware, reliable entropy minimisation with
model recovery. Re-implemented after third_party/SAR/sar.py (BSD-3-Clause).

Differences from the reference, all decided for the CIFAR port:
  - all BN layers are adapted (same parameters as TENT); SAR skips ResNet-50's layer4,
    which has no counterpart in WRN-28-10 / ResNeXt-29
  - the ImageNet entropy constants are rescaled to C classes:
      margin  E_0 = 0.4 * ln C                (SAR: 0.4 * ln 1000)
      reset   e_m = 0.2 * ln C / ln 1000      (SAR: 0.2)
  - the reliable-sample filter and the model recovery can be switched off (ablation only)
  - the perturbation can be unnormalized, eps = rho * g instead of rho * g / ||g||
    (the AACE authors' default; SAR always normalizes)

AACE-TTA (src/methods/aace_tta.py) subclasses this class and overrides only
perturbation_loss() and the SAM direction, so everything else is shared code.
"""
import copy
import math
import torch
import torch.nn as nn
from src.losses.entropy import entropy
from src.methods.bn import configure_bn
from src.methods.sam import SAM


class SAR(nn.Module):
    sam_sign = +1                                      # ascend the perturbation loss (entropy)

    def __init__(self, model, num_classes, lr=0.00025, momentum=0.9, rho=0.05,
                 margin_factor=0.4, reset_em=0.2, ema_factor=0.9, use_filter=True, use_reset=True,
                 normalize=True):
        super().__init__()
        self.model = model
        params = configure_bn(model)
        self.optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum)
        self.sam = SAM(params, rho=rho, sign=self.sam_sign, normalize=normalize)
        self.margin = margin_factor * math.log(num_classes)
        self.reset_em = reset_em * math.log(num_classes) / math.log(1000)
        self.ema_factor = ema_factor
        self.use_filter, self.use_reset = use_filter, use_reset
        self.ema = None
        self.derived = {"margin E_0": self.margin, "reset threshold e_m": self.reset_em}
        # state to return to on model recovery (taken after configure_bn, as in SAR)
        self.model_state = copy.deepcopy(model.state_dict())
        self.optimizer_state = copy.deepcopy(self.optimizer.state_dict())

    def reset(self):
        self.model.load_state_dict(self.model_state, strict=True)
        self.optimizer.load_state_dict(copy.deepcopy(self.optimizer_state))
        self.ema = None

    def perturbation_loss(self, logits, ent, reliable):
        """The loss whose gradient chooses SAM's perturbation. SAR: entropy of the reliable samples."""
        return ent[reliable].mean()

    def keep(self, ent):
        """Reliable-sample mask (all True when the filter is switched off)."""
        return ent < self.margin if self.use_filter else torch.ones_like(ent, dtype=torch.bool)

    @torch.enable_grad()
    def forward(self, x):
        self.optimizer.zero_grad()
        logits = self.model(x)                         # prediction made BEFORE the update
        ent = entropy(logits)
        reliable = self.keep(ent)                      # (1) keep only low-entropy samples
        self.perturbation_loss(logits, ent, reliable).backward()   # (empty -> NaN loss, zero grads, as in SAR)
        grad_norm = self.sam.perturb()                 # (2) theta + eps
        self.optimizer.zero_grad()

        ent2 = entropy(self.model(x))[reliable]        # (3) entropy at theta + eps
        reliable2 = self.keep(ent2)                    #     filter again at the perturbed point
        loss2 = ent2[reliable2].mean()
        if not torch.isnan(loss2):
            value = loss2.item()
            self.ema = value if self.ema is None else self.ema_factor * self.ema + (1 - self.ema_factor) * value
        loss2.backward()
        self.sam.restore()                             # back to theta, keep the perturbed-point gradient
        self.optimizer.step()
        self.optimizer.zero_grad()

        ema = self.ema
        reset = self.use_reset and ema is not None and ema < self.reset_em   # (4) model recovery
        if reset:
            self.reset()
        self.stats = {"grad_norm": grad_norm, "cosine": self.sam.cosine, "reliable": int(reliable.sum()),
                      "reliable2": int(reliable2.sum()), "loss2": loss2.item(),
                      "ema": ema, "reset": int(reset)}
        return logits.detach()
