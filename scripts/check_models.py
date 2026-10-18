"""
Environment check 4: pre-trained source models.
Loads the RobustBench source models from checkpoints/ (downloads them there on
first run) and reports their clean test accuracy, evaluated in mini-batches.
"""
import torch
from robustbench.utils import load_model
from robustbench.data import load_cifar10, load_cifar100

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

MODELS = [
    ("Standard",                    "cifar10",  load_cifar10),
    ("Hendrycks2020AugMix_ResNeXt", "cifar100", load_cifar100),
]
BATCH = 200

for name, dataset, load_data in MODELS:
    print(f"\nLoading {name}  ({dataset}) ...")
    model = load_model(model_name=name, dataset=dataset, model_dir="checkpoints",
                       threat_model="corruptions").to(device).eval()
    x, y = load_data(n_examples=2000, data_dir="data")
    correct = 0
    with torch.no_grad():
        for i in range(0, len(x), BATCH):
            xb, yb = x[i:i + BATCH].to(device), y[i:i + BATCH].to(device)
            correct += (model(xb).argmax(1) == yb).sum().item()
    print(f"  clean accuracy on {len(x)} test images: {100 * correct / len(x):.2f}%")
    print(f"  peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")

print("\nModels loaded and verified.")