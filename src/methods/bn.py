"""
BN-only adaptation setup shared by TENT, SAR and AACE-TTA (TENT's configure_model).
Using one function for every method guarantees they adapt exactly the same parameters.
"""
import torch.nn as nn


def configure_bn(model):
    """Freezes everything except BN scale/shift and forces BN to use batch statistics.

    Returns the list of trainable parameters (every BatchNorm2d weight and bias).
    """
    model.train()
    model.requires_grad_(False)
    params = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            m.track_running_stats = False          # normalise with the test batch's statistics,
            m.running_mean, m.running_var = None, None   # in train and eval mode alike
            params += [m.weight, m.bias]
    return params
