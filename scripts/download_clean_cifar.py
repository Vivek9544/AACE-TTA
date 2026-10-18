"""
Downloads the clean CIFAR-10 and CIFAR-100 datasets into data/.
torchvision verifies each archive's MD5 checksum automatically.
"""
import torchvision

for dataset_class in (torchvision.datasets.CIFAR10, torchvision.datasets.CIFAR100):
    test_set = dataset_class(root="data", train=False, download=True)
    print(f"{dataset_class.__name__}: {len(test_set)} test images ready")