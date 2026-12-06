import numpy as np


def perturb(x, training, scale, directions):
    """Move each feature by at most scale training SDs and honor observed ranges.

    For an input already outside the training range, allow movement toward that
    range without jumping to the boundary or moving farther outside.
    """
    low = np.minimum(training.min(axis=0), x)
    high = np.maximum(training.max(axis=0), x)
    active = np.ptp(training, axis=0) > 0
    return np.clip(x + scale * directions * active, low, high)
