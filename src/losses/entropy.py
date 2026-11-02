"""
Prediction entropy, the unsupervised objective of TENT, SAR and AACE-TTA.
"""


def entropy(logits):
    """Per-sample Shannon entropy of softmax(logits), in TENT's numerically stable form."""
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)
