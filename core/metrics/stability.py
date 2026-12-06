from time import perf_counter

from core.metrics.common import average, metric, observe
from core.perturbations import perturb


def evaluate(ctx):
    started = perf_counter()
    scale, trials = ctx.config.stability_scale, ctx.config.stability_trials
    directions = ctx.rng(2).uniform(-1, 1, (trials, ctx.x.size))
    rows = observe(ctx, "stability", perturb(ctx.x, ctx.training, scale, directions))
    score, count = average(rows)
    warnings = ([] if count == trials else [f"{trials - count} unchanged inputs or undefined comparisons."])
    return metric(started, score, score, count, {"scale_sd": scale, "trials": trials},
                  {"trials": rows, "class_changes": sum(row["changed_class"] for row in rows)}, warnings)
