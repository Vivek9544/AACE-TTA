"""
Environment check 5: end-to-end smoke test.
Runs AACE-TTA style updates (AACE perturbation + entropy update on BN
parameters) on a real CIFAR-10-C batch with the real source model, checking
that every part of the future pipeline works together.
This is a setup test, not an experiment: its numbers are not results.
"""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from robustbench.utils import load_model
from robustbench.data import load_cifar10c

torch.manual_seed(0)
device = "cuda"
results = []

def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{name:<48}{'OK' if ok else 'FAILED':<8}{detail}")

def entropy(logits):
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)

def aace(logits, target):
    """AACE loss as in the authors' reference code (adaptive mode, threshold 0)."""
    with torch.no_grad():
        p = logits.softmax(1)
        onehot = F.one_hot(target, logits.shape[1]).float()
        rest = p * (1 - onehot)                                   # remove the label class
        t = rest / rest.sum(1, keepdim=True).clamp_min(1e-12)     # renormalise
    return F.kl_div(logits.log_softmax(1), t, reduction="none").sum(1)

print("=" * 90)
print("1. Loss behaviour near convergence (gradient w.r.t. logits, 10 classes)")
y0 = torch.tensor([0], device=device)
losses = {"cross-entropy": lambda z: F.cross_entropy(z, y0, reduction="none"),
          "entropy": entropy,
          "AACE": lambda z: aace(z, y0)}
grads = {}
for name, fn in losses.items():
    norms = []
    for top in (1.0, 8.0):                                       # low vs high confidence
        z = torch.zeros(1, 10, device=device); z[0, 0] = top
        z.requires_grad_(True)
        fn(z).sum().backward()
        norms.append((z.grad.norm().item(), z.softmax(1)[0, 0].item()))
    grads[name] = norms
    print(f"   {name:<14} p={norms[0][1]:.2f}: {norms[0][0]:.4f}    p={norms[1][1]:.3f}: {norms[1][0]:.4f}")
check("AACE gradient grows with confidence", grads["AACE"][1][0] > grads["AACE"][0][0])
check("entropy and CE gradients vanish near p=1",
      grads["entropy"][1][0] < grads["entropy"][0][0] and grads["cross-entropy"][1][0] < 0.01)

print("=" * 90)
print("2. Source model on a real corrupted batch")
model = load_model(model_name="Standard", dataset="cifar10", model_dir="checkpoints",
                   threat_model="corruptions").to(device)
x, y = load_cifar10c(n_examples=1000, severity=5, data_dir="data", shuffle=False,
                     corruptions=["gaussian_noise"])
x, y = x.to(device), y.to(device)
xb, yb = x[:200], y[:200]
model.eval()
with torch.no_grad():
    src_acc = (model(xb).argmax(1) == yb).float().mean().item() * 100
check("source accuracy drops under corruption", src_acc < 70,
      f"{src_acc:.1f}% on gaussian noise sev 5 (clean was 94.25%)")

print("=" * 90)
print("3. BN-only adaptation setup (as in TENT / SAR)")
model.train()                                     # BN uses test-batch statistics
model.requires_grad_(False)                       # freeze everything ...
params = []
for m in model.modules():
    if isinstance(m, nn.BatchNorm2d):             # ... except BN scale and shift
        m.requires_grad_(True)
        m.track_running_stats = False
        m.running_mean, m.running_var = None, None
        params += [m.weight, m.bias]
n_adapt = sum(p.numel() for p in params)
n_total = sum(p.numel() for p in model.parameters())
check("only BN affine parameters trainable", 0 < n_adapt < n_total,
      f"{n_adapt:,} of {n_total:,} ({100 * n_adapt / n_total:.2f}%)")
conv = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
conv_before = conv.weight.detach().clone()

opt = torch.optim.SGD(params, lr=1e-3, momentum=0.9)
RHO = 0.05

def aace_tta_step(xb):
    logits = model(xb)
    yhat = logits.argmax(1).detach()                         # pseudo-labels
    opt.zero_grad()
    aace(logits, yhat).mean().backward()                     # step 1: AACE gradient
    g = torch.norm(torch.stack([p.grad.norm() for p in params]))
    saved = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p in params:
            p.sub_(RHO * p.grad / (g + 1e-12))              # move to theta + eps
    opt.zero_grad()
    ent = entropy(model(xb)).mean()                          # step 2: entropy at theta + eps
    ent.backward()
    with torch.no_grad():
        for p, s in zip(params, saved):
            p.copy_(s)                                       # restore theta
    opt.step()                                               # update theta
    return g.item(), ent.item()

def tent_step(xb):
    opt.zero_grad()
    entropy(model(xb)).mean().backward()
    opt.step()

print("=" * 90)
print("4. One AACE-TTA update")
before = [p.detach().clone() for p in params]
with torch.no_grad():
    ent_before = entropy(model(xb)).mean().item()
g_norm, _ = aace_tta_step(xb)
moved = torch.norm(torch.stack([(p - b).norm() for p, b in zip(params, before)])).item()
with torch.no_grad():
    ent_after = entropy(model(xb)).mean().item()
check("AACE perturbation gradient finite, non-zero", g_norm > 0 and g_norm == g_norm, f"||g|| = {g_norm:.4f}")
check("BN parameters updated", moved > 0, f"total change {moved:.2e}")
check("frozen conv weights unchanged", torch.equal(conv.weight, conv_before))
print(f"   mean prediction entropy on the batch: {ent_before:.4f} -> {ent_after:.4f}")

print("=" * 90)
print("5. Short online stream (5 batches of 200, no reset)")
finite = True
for i in range(5):
    g, e = aace_tta_step(x[i * 200:(i + 1) * 200])
    finite &= all(v == v and abs(v) != float("inf") for v in (g, e))
check("5 consecutive updates stay finite", finite)

print("=" * 90)
print("6. Cost per batch of 200 (averaged over 5 runs, after warm-up)")
def timed(fn):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(5):
        fn(xb)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / 5
torch.cuda.reset_peak_memory_stats()
t_tent, t_aace = timed(tent_step), timed(aace_tta_step)
print(f"   TENT step: {t_tent * 1000:.0f} ms   AACE-TTA step: {t_aace * 1000:.0f} ms   "
      f"ratio: {t_aace / t_tent:.2f}x")
print(f"   peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB of 8151 MB")
check("AACE-TTA fits in GPU memory", torch.cuda.max_memory_allocated() < 7.5 * 1024**3)

print("=" * 90)
print("ALL END-TO-END CHECKS PASSED" if all(results) else "SOME CHECKS FAILED")