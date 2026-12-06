from dataclasses import dataclass, field
from time import perf_counter

import numpy as np


@dataclass
class Metric:
    raw: float | None
    score: float | None
    valid_trials: int
    seconds: float
    parameters: dict
    diagnostics: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def metric(started, raw, score, count, parameters, diagnostics=None, warnings=()):
    return Metric(raw, score, count, perf_counter() - started, parameters, diagnostics or {}, list(warnings))


def similarity(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    norm_a, norm_b = np.abs(a).sum(), np.abs(b).sum()
    if min(norm_a, norm_b) <= 1e-12:
        return None
    return float(np.clip(1 - np.abs(a / norm_a - b / norm_b).sum() / 2, 0, 1))


def observe(ctx, name, candidates):
    probabilities = ctx.trained.predict(candidates)
    observations = []
    for row, prediction in zip(candidates, probabilities):
        unchanged_input = np.array_equal(row, ctx.x)
        attribution = ctx.vector(name, row) if not unchanged_input else None
        observations.append(dict(
            similarity=similarity(ctx.original, attribution) if attribution is not None else None,
            probability=float(prediction[ctx.target]),
            delta=float(abs(prediction[ctx.target] - ctx.probability)),
            predicted_class=int(prediction.argmax()),
            changed_class=int(prediction.argmax()) != ctx.predicted,
            changed_input=not unchanged_input,
        ))
    return observations


def average(rows):
    scores = [row["similarity"] for row in rows if row["similarity"] is not None]
    return (float(np.mean(scores)) if scores else None), len(scores)
