from time import perf_counter

import numpy as np

from core.metrics.common import average, metric, observe
from core.perturbations import perturb


def evaluate(ctx):
    started = perf_counter()
    cfg = ctx.config
    directions = ctx.rng(3).uniform(-1, 1, (cfg.robustness_trials, ctx.x.size))
    curve = []
    for scale in cfg.robustness_scales:
        rows = observe(ctx, "robustness", perturb(ctx.x, ctx.training, scale, directions))
        score, count = average(rows)
        same = [row for row in rows if not row["changed_class"]]
        same_score, same_count = average(same)
        curve.append(dict(scale=scale, similarity=score, valid=count, same_class_similarity=same_score,
                          same_class_valid=same_count, class_changes=len(rows) - len(same),
                          mean_probability_delta=float(np.mean([row["delta"] for row in rows]))))
    complete = all(row["valid"] for row in curve)
    score = float(np.mean([row["similarity"] for row in curve])) if complete else None
    count = sum(row["valid"] for row in curve)
    warnings = ["The main curve includes trials where the model changed its prediction."]
    if not complete:
        warnings.append("At least one noise level has no valid attribution comparisons.")
    return metric(started, score, score, count,
                  {"levels_sd": cfg.robustness_scales, "trials_per_level": cfg.robustness_trials},
                  {"curve": curve}, warnings)
