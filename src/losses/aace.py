"""
Adaptive Adversarial Cross-Entropy (AACE; Ratchatorn & Tanaka, ICIP 2024).

Implemented from the paper's definition. The authors' code
(third_party/AACE/adversarial_cross_entropy.py, no licence) is never imported
here; scripts/check_aace_loss.py only compares against it.

For logits z, p = softmax(z) and (pseudo-)label y, the target t is built
without gradient:
    t_y = 0                                   the label class gets nothing
    t_j = w_j / sum_{k != y} w_k   (j != y)   the rest is shared by the other classes
with weights w_j = p_j ("ada", the default), uniform random ("rand") or 1 ("const").
The loss is KL(t || p) per sample. Its gradient w.r.t. z is p - t, so on the
label logit it is p_y: it GROWS as the model becomes confident, whereas the
cross-entropy and entropy gradients vanish. AACE is adversarial: descending it
moves the model AWAY from y, so it is used only to choose SAM's perturbation.
"""
import torch
import torch.nn.functional as F

MODES = ("ada", "rand", "const")


def aace_target(logits, target, mode="ada"):
    """The adversarial target distribution t (no gradient), shape (N, C)."""
    assert mode in MODES, f"mode must be one of {MODES}"
    with torch.no_grad():
        p = logits.softmax(1)
        others = 1 - F.one_hot(target, logits.shape[1]).to(p.dtype)    # 0 on the label class
        if mode == "ada":
            weights = p * others
        elif mode == "rand":
            weights = (1 - torch.rand_like(p)) * others
        else:
            weights = others
        return weights / weights.sum(1, keepdim=True).clamp_min(1e-12)


def aace(logits, target, mode="ada"):
    """Per-sample AACE loss KL(t || softmax(logits)), shape (N,)."""
    t = aace_target(logits, target, mode)
    return F.kl_div(logits.log_softmax(1), t, reduction="none").sum(1)
