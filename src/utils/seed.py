"""
Seeds every random number generator the experiments use, so a run repeated
with the same config and seed starts from the same random state.
"""
import random
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)            # also seeds every CUDA device
