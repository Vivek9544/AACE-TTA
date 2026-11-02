"""
Pipeline check 8: the AACE loss module (WP4).
Verifies src/losses/aace.py against the authors' reference implementation
(third_party/AACE/adversarial_cross_entropy.py; read here only, never imported
by src/) on fixed inputs - loss values AND gradients - then checks the
properties the project relies on: zero target on the label, gradient = p - t,
and a label-logit gradient that grows with confidence.
"""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                                     # project root, so "src" imports
sys.path.insert(0, str(ROOT / "third_party" / "AACE"))            # the reference, for comparison only
from adversarial_cross_entropy import AdaptiveAdversrialCrossEntropy   # (authors' spelling)
from src.losses.aace import aace, aace_target
from src.losses.entropy import entropy

RTOL, ATOL = 1e-5, 1e-6
results = []

def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{name:<48}{'OK' if ok else 'FAILED':<8}{detail}")

def loss_and_grad(fn, logits, target):
    z = logits.clone().requires_grad_(True)
    loss = fn(z, target)
    loss.sum().backward()
    return loss.detach(), z.grad

torch.manual_seed(0)

print("=" * 80)
print("1. Same values and gradients as the reference (mode 'ada', threshold 0)")
reference = AdaptiveAdversrialCrossEntropy()
for C in (10, 100):
    all_close, worst_loss, worst_grad = True, 0.0, 0.0
    for scale in (0.5, 2.0, 5.0, 10.0):                           # from unsure to very confident
        logits = torch.randn(256, C) * scale
        for target in (logits.argmax(1), torch.randint(0, C, (256,))):   # pseudo-labels, random labels
            l_ours, g_ours = loss_and_grad(aace, logits, target)
            l_ref, g_ref = loss_and_grad(reference, logits, target)
            all_close &= torch.allclose(l_ours, l_ref, RTOL, ATOL) and torch.allclose(g_ours, g_ref, RTOL, ATOL)
            worst_loss = max(worst_loss, (l_ours - l_ref).abs().max().item())
            worst_grad = max(worst_grad, (g_ours - g_ref).abs().max().item())
    check(f"C={C}: loss + gradient match (8 cases)", all_close,
          f"max |diff| loss {worst_loss:.1e}, grad {worst_grad:.1e}")

print("=" * 80)
print("2. Other target modes (ablation axis)")
logits, target = torch.randn(256, 10) * 3, torch.randint(0, 10, (256,))
for mode in ("const", "rand"):
    torch.manual_seed(1); l_ours = aace(logits, target, mode=mode)          # same random draws
    torch.manual_seed(1); l_ref = AdaptiveAdversrialCrossEntropy(mode=mode)(logits, target)
    check(f"mode '{mode}' matches the reference", torch.allclose(l_ours, l_ref, RTOL, ATOL),
          f"max |diff| {(l_ours - l_ref).abs().max().item():.1e}")

print("=" * 80)
print("3. Properties of the target and the gradient")
logits = torch.randn(256, 10) * 3
target = logits.argmax(1)
t = aace_target(logits, target)
check("target is 0 on the (pseudo-)label class", (t.gather(1, target[:, None]) == 0).all())
check("target sums to 1", torch.allclose(t.sum(1), torch.ones(256)))
check("target carries no gradient", not t.requires_grad)
_, g = loss_and_grad(aace, logits, target)
check("gradient w.r.t. logits = p - t", torch.allclose(g, logits.softmax(1) - t, RTOL, ATOL))

print("=" * 80)
print("4. Gradient on the label logit as confidence grows (10 classes)")
y0 = torch.tensor([0])
fns = {"cross-entropy": lambda z, y: F.cross_entropy(z, y, reduction="none"),
       "entropy": lambda z, y: entropy(z), "AACE": aace}
print(f"   {'p_y':>6} " + "".join(f"{n:>15}" for n in fns))
curves = {n: [] for n in fns}
p_values = []
for top in (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0):
    z = torch.zeros(1, 10); z[0, 0] = top
    p_values.append(z.softmax(1)[0, 0].item())
    for n, fn in fns.items():
        curves[n].append(abs(loss_and_grad(fn, z, y0)[1][0, 0].item()))
    print(f"   {p_values[-1]:6.3f} " + "".join(f"{curves[n][-1]:15.4f}" for n in fns))
rising = lambda v: all(a < b for a, b in zip(v, v[1:]))
check("AACE label gradient = p_y at every point", all(abs(a - p) < 1e-6 for a, p in zip(curves["AACE"], p_values)))
check("AACE label gradient grows with confidence", rising(curves["AACE"]))
check("cross-entropy label gradient shrinks", rising(curves["cross-entropy"][::-1]))
check("entropy label gradient small when confident", curves["entropy"][-1] < 0.01,
      f"{curves['entropy'][-1]:.4f} at p_y = {p_values[-1]:.3f}")

print("=" * 80)
print("5. Saturated prediction (other classes underflow to 0 in float32)")
z = torch.zeros(1, 10); z[0, 0] = 120.0
print(f"   reference loss: {reference(z, y0).item()}   ours: {aace(z, y0).item()}")
check("ours stays finite where the target is undefined", torch.isfinite(aace(z, y0)).all())

print("=" * 80)
print("6. GPU result equals the CPU reference")
logits, target = torch.randn(200, 100) * 5, torch.randint(0, 100, (200,))
l_gpu = aace(logits.cuda(), target.cuda()).cpu()
check("cuda loss matches the CPU reference", torch.allclose(l_gpu, reference(logits, target), 1e-4, 1e-5),
      f"max |diff| {(l_gpu - reference(logits, target)).abs().max().item():.1e}")

print("=" * 80)
print("ALL AACE LOSS CHECKS PASSED" if all(results) else "SOME CHECKS FAILED")
