"""
Environment check 1: PyTorch + CUDA + GPU.
Verifies that PyTorch is installed with CUDA support and can run
computations (including convolution + BatchNorm + backward pass) on the GPU.
"""
import time
import torch
import torchvision

print("=" * 60)
print("PyTorch / CUDA environment check")
print("=" * 60)

# 1. Versions
print(f"PyTorch version       : {torch.__version__}")
print(f"torchvision version   : {torchvision.__version__}")
print(f"CUDA (PyTorch build)  : {torch.version.cuda}")
print(f"cuDNN version         : {torch.backends.cudnn.version()}")

# 2. Is the GPU visible?
cuda_ok = torch.cuda.is_available()
print(f"CUDA available        : {cuda_ok}")
if not cuda_ok:
    raise SystemExit("ERROR: PyTorch cannot see the GPU. Stop and report this output.")

# 3. GPU details
props = torch.cuda.get_device_properties(0)
major, minor = torch.cuda.get_device_capability(0)
print(f"GPU name              : {props.name}")
print(f"GPU memory (VRAM)     : {props.total_memory / 1024**3:.2f} GB")
print(f"Compute capability    : {major}.{minor}  (sm_{major}{minor})")
arch_list = torch.cuda.get_arch_list()
print(f"Architectures in build: {arch_list}")
print(f"This GPU supported    : {f'sm_{major}{minor}' in arch_list}")

# 4. Matrix multiplication: CPU vs GPU
size = 4096
a_cpu = torch.randn(size, size)
b_cpu = torch.randn(size, size)
t0 = time.perf_counter(); c_cpu = a_cpu @ b_cpu; t_cpu = time.perf_counter() - t0

a_gpu, b_gpu = a_cpu.cuda(), b_cpu.cuda()
_ = a_gpu @ b_gpu; torch.cuda.synchronize()          # warm-up run
t0 = time.perf_counter(); c_gpu = a_gpu @ b_gpu; torch.cuda.synchronize()
t_gpu = time.perf_counter() - t0
max_diff = (c_cpu - c_gpu.cpu()).abs().max().item()
print(f"Matmul {size}x{size}  CPU: {t_cpu:.3f}s | GPU: {t_gpu:.4f}s | speed-up: {t_cpu / t_gpu:.1f}x")
print(f"CPU vs GPU max difference: {max_diff:.4e}  (small value = results agree)")

# 5. Conv + BatchNorm + backward pass (the operations TTA uses)
model = torch.nn.Sequential(
    torch.nn.Conv2d(3, 16, kernel_size=3, padding=1),
    torch.nn.BatchNorm2d(16),
    torch.nn.ReLU(),
    torch.nn.AdaptiveAvgPool2d(1),
    torch.nn.Flatten(),
    torch.nn.Linear(16, 10),
).cuda()
x = torch.randn(32, 3, 32, 32, device="cuda")          # a fake batch of 32 CIFAR-sized images
loss = model(x).logsumexp(dim=1).mean()
loss.backward()
bn_grad = model[1].weight.grad
print(f"Conv+BN forward/backward on GPU: OK (BN weight grad norm = {bn_grad.norm().item():.4f})")
print(f"Peak GPU memory used  : {torch.cuda.max_memory_allocated() / 1024**2:.1f} MB")
print("=" * 60)
print("ALL CHECKS PASSED")