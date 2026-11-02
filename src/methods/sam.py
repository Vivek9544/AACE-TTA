"""
Sharpness-Aware Minimization (Foret et al., ICLR 2021) as a perturb / restore
helper around an ordinary optimizer, shared by SAR and AACE-TTA.

One SAM update:
  1. loss_1.backward()      gradient g that chooses the perturbation direction
  2. sam.perturb()          theta -> theta + eps,  eps = sign * rho * g / ||g||
  3. loss_2.backward()      gradient at the perturbed point theta + eps
  4. sam.restore()          back to theta (keeping the gradients from step 3)
  5. optimizer.step()       update theta with the perturbed-point gradient

sign = +1 ascends loss_1 (SAR: p.add_, third_party/SAR/sam.py);
sign = -1 descends loss_1 (AACE: p.sub_, third_party/AACE/sam.py).

perturb() also records `cosine`: the cosine similarity between this step's
perturbation direction and the previous step's (RQ3: direction consistency;
NaN on the first step or when a gradient is zero).
"""
import torch


class SAM:
    def __init__(self, params, rho=0.05, sign=+1, normalize=True):
        assert sign in (+1, -1) and rho >= 0
        self.params = list(params)
        self.rho, self.sign, self.normalize = rho, sign, normalize
        self.saved = None
        self.previous = None                       # previous flattened gradient, for the cosine
        self.cosine = float("nan")

    @torch.no_grad()
    def perturb(self):
        """Moves every parameter by eps using its current .grad; returns ||g||."""
        grad_norm = torch.norm(torch.stack([p.grad.norm() for p in self.params if p.grad is not None]))
        flat = torch.cat([p.grad.flatten() for p in self.params if p.grad is not None])
        self.cosine = float("nan")
        if self.previous is not None and grad_norm > 0 and self.previous.norm() > 0:
            self.cosine = torch.nn.functional.cosine_similarity(flat, self.previous, dim=0).item()
        self.previous = flat
        scale = self.rho / (grad_norm + 1e-12) if self.normalize else self.rho
        self.saved = [p.detach().clone() for p in self.params]
        for p in self.params:
            if p.grad is not None:
                p.add_(self.sign * scale * p.grad)
        return grad_norm.item()

    @torch.no_grad()
    def restore(self):
        """Puts back the parameters saved by perturb(); gradients are left untouched."""
        for p, saved in zip(self.params, self.saved):
            p.copy_(saved)
        self.saved = None
