import numpy as np
import pandas as pd


def manual_instance(trained, values):
    frame = pd.DataFrame([values], columns=trained.dataset.features.columns, dtype=float)
    if not np.isfinite(frame.to_numpy()).all() or (frame.abs() > 1e12).any().any():
        raise ValueError("Manual inputs must be finite and within ±1 trillion.")
    return trained.pipeline[:-1].transform(frame)[0]


def original_units(trained, values):
    return trained.pipeline.named_steps["scale"].inverse_transform(np.atleast_2d(values))
