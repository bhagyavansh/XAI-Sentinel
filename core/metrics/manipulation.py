from time import perf_counter

import numpy as np

from core.metrics.common import metric, observe
from core.perturbations import perturb


def evaluate(ctx):
    started = perf_counter()
    cfg = ctx.config
    directions = ctx.rng(4).uniform(-1, 1, (cfg.manipulation_trials, ctx.x.size))
    candidates = perturb(ctx.x, ctx.training, cfg.manipulation_scale, directions)
    rows = observe(ctx, "manipulation", candidates)
    eligible = []
    for i, row in enumerate(rows):
        row["eligible"] = row["changed_input"] and not row["changed_class"] and row["delta"] <= cfg.probability_tolerance
        row["suspicious"] = (row["similarity"] < cfg.similarity_threshold
                             if row["eligible"] and row["similarity"] is not None else None)
        if row["suspicious"] is not None:
            eligible.append(i)
    count = len(eligible)
    suspicious = sum(bool(rows[i]["suspicious"]) for i in eligible)
    rate = suspicious / count if count else None
    example = {}
    if count:
        i = min(eligible, key=lambda index: rows[index]["similarity"])
        example = {"values": candidates[i].tolist(), "attributions": ctx.vector("manipulation", candidates[i]).tolist(),
                   **rows[i]}
    warnings = ["Results apply to the sampled perturbations and configured bounds."]
    if count < 3:
        warnings.append(f"Only {count} eligible measurements. At least 3 are required for a score.")
    return metric(started, rate, 1 - rate if count >= 3 else None, count,
                  {"scale_sd": cfg.manipulation_scale, "trials": cfg.manipulation_trials,
                   "probability_tolerance": cfg.probability_tolerance, "similarity_threshold": cfg.similarity_threshold,
                   "min_valid": 3}, {"suspicious": suspicious, "trials": rows, "example": example,
                                     "eligible_before_attribution_filter": sum(r["eligible"] for r in rows)}, warnings)
