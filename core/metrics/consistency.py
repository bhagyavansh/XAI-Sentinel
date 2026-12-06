from time import perf_counter

import numpy as np

from core.metrics.common import average, metric, observe


def evaluate(ctx):
    started = perf_counter()
    cfg = ctx.config
    probabilities = ctx.training_probabilities
    distances = np.linalg.norm(ctx.training - ctx.x, axis=1) / np.sqrt(ctx.x.size)
    eligible = ((probabilities.argmax(axis=1) == ctx.predicted)
                & (np.abs(probabilities[:, ctx.target] - ctx.probability) <= cfg.neighbor_tolerance)
                & (distances <= cfg.neighbor_max_distance) & (distances > 1e-12))
    indexes = np.flatnonzero(eligible)
    nearest = indexes[np.argsort(distances[indexes], kind="stable")[:cfg.neighbors]]
    rows = observe(ctx, "consistency", ctx.training[nearest]) if nearest.size else []
    for row, index in zip(rows, nearest):
        row.update(distance=float(distances[index]), training_row=int(ctx.trained.rows["train"][index]))
    score, count = average(rows)
    params = dict(max_neighbors=cfg.neighbors, min_valid=2, max_rms_distance=cfg.neighbor_max_distance,
                  probability_tolerance=cfg.neighbor_tolerance, same_predicted_class=True, pool="training")
    warnings = [] if count == cfg.neighbors else [f"Found {count} of {cfg.neighbors} requested comparable neighbors."]
    return metric(started, score, score if count >= 2 else None, count, params,
                  {"eligible": int(eligible.sum()), "neighbors": rows}, warnings)
