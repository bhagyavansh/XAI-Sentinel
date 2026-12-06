from math import isclose, isfinite

from config.settings import COMPONENTS

DEFAULT_WEIGHTS = (0.2,) * len(COMPONENTS)
DEFAULT_THRESHOLDS = (60.0, 80.0)


def classify(score, thresholds=DEFAULT_THRESHOLDS):
    verify, trust = thresholds
    if not 0 <= verify < trust <= 100:
        raise ValueError("Thresholds must satisfy 0 ≤ VERIFY < TRUST ≤ 100.")
    if score is None:
        return "INCOMPLETE"
    if not 0 <= score <= 100:
        raise ValueError("EIS must be between 0 and 100.")
    if score >= trust:
        return "TRUST"
    if score >= verify:
        return "VERIFY"
    return "UNRELIABLE"


def aggregate(scores, weights=DEFAULT_WEIGHTS, thresholds=DEFAULT_THRESHOLDS):
    if len(weights) != len(COMPONENTS) or any(not isfinite(w) or w < 0 for w in weights):
        raise ValueError("Use five finite, nonnegative weights.")
    if not isclose(sum(weights), 1, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Weights must sum to 1.00.")
    if set(scores) != set(COMPONENTS):
        raise ValueError("Provide all five component keys.")
    if any(score is not None and not 0 <= score <= 1 for score in scores.values()):
        raise ValueError("Component scores must be between 0 and 1.")
    overall = None
    if all(score is not None for score in scores.values()):
        overall = min(100.0, 100 * sum(w * scores[name] for w, name in zip(weights, COMPONENTS)))
    return overall, classify(overall, thresholds)
