from time import perf_counter

import numpy as np
from scipy.stats import spearmanr

from core.metrics.common import metric


def evaluate(ctx):
    started = perf_counter()
    count = ctx.x.size
    masked = np.tile(ctx.x, (count, 1))
    masked[np.arange(count), np.arange(count)] = np.median(ctx.training, axis=0)
    changes = np.abs(ctx.trained.predict(masked)[:, ctx.target] - ctx.probability)
    importance = np.abs(ctx.original)
    params = {"reference": "training medians", "baseline_orders": 32, "seed": ctx.config.seed}
    diagnostics = dict(zip(ctx.explanation.features, map(float, changes)))
    if np.ptp(changes) <= 1e-12 or np.ptp(importance) <= 1e-12:
        return metric(started, None, None, 0, params, {"mask_deltas": diagnostics},
                      ["Spearman correlation is undefined for constant attributions or masking effects."])
    rho = float(spearmanr(importance, changes).statistic)
    rng = ctx.rng(1)
    baseline = [spearmanr(rng.permutation(importance), changes).statistic for _ in range(32)]
    return metric(started, rho, (rho + 1) / 2, count, params,
                  {"mask_deltas": diagnostics, "random_order_mean_rho": float(np.mean(baseline)),
                   "lime_surrogate_r2": ctx.explanation.local_r2},
                  ["Median replacement can break feature dependencies."])
