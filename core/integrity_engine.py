import hashlib
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from config.settings import COMPONENTS, PROTOCOL_VERSION, SEED
from core.metrics import consistency, fidelity, manipulation, robustness, stability
from core.scoring import DEFAULT_THRESHOLDS, DEFAULT_WEIGHTS, aggregate


@dataclass(frozen=True)
class Protocol:
    seed: int = SEED
    stability_scale: float = .03
    stability_trials: int = 5
    neighbors: int = 4
    neighbor_tolerance: float = .12
    neighbor_max_distance: float = 1.25
    robustness_scales: tuple = (.06, .15, .30)
    robustness_trials: int = 4
    manipulation_scale: float = .25
    manipulation_trials: int = 16
    probability_tolerance: float = .03
    similarity_threshold: float = .75

    def __post_init__(self):
        if not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be a nonnegative 32-bit integer.")
        if not 0 < self.stability_scale <= .10 or not self.stability_scale < self.manipulation_scale <= 2:
            raise ValueError("Use a stability scale in (0, 0.10] and a larger manipulation scale up to 2.")
        levels = tuple(self.robustness_scales)
        if not 2 <= len(levels) <= 6 or not all(
            self.stability_scale < level <= 2 for level in levels
        ) or list(levels) != sorted(set(levels)):
            raise ValueError("Provide 2 to 6 increasing robustness levels above the stability scale and at most 2.")
        for name, start, end in (("stability_trials", 2, 32), ("neighbors", 2, 12),
                                 ("robustness_trials", 2, 32), ("manipulation_trials", 3, 128)):
            value = getattr(self, name)
            if not isinstance(value, int) or not start <= value <= end:
                raise ValueError(f"{name} must be a whole number between {start} and {end}.")
        if not all(0 <= value <= 1 for value in (self.neighbor_tolerance, self.probability_tolerance,
                                                 self.similarity_threshold)):
            raise ValueError("Tolerances and similarity threshold must be between 0 and 1.")
        if not 0 < self.neighbor_max_distance <= 10:
            raise ValueError("Neighbor distance must be in (0, 10].")


class Evaluation:
    def __init__(self, explainers, x, target, method, config, sample_id, control=False):
        self.config = config
        self.explainers = explainers
        self.trained = explainers.trained
        self.training = explainers.training
        self.training_probabilities = self.trained.predict(self.training)
        self.x = np.asarray(x, dtype=float)
        self.target = target
        probabilities = self.trained.predict(self.x)[0]
        self.predicted = int(probabilities.argmax())
        self.probability = float(probabilities[target])
        self.method = method
        self.control = control
        self.explanation = explainers.explain(self.x, target, method, sample_id)
        self.original = self._control(self.x, self.explanation.attribution)

    def rng(self, stream):
        return np.random.default_rng(np.random.SeedSequence([self.config.seed, stream]))

    def _control(self, row, attribution):
        vector = np.asarray(attribution)
        if self.control:
            data = np.asarray(row, dtype="<f8").tobytes()
            key = int.from_bytes(hashlib.sha256(data).digest()[:8], "little")
            vector = np.random.default_rng(np.random.SeedSequence([self.config.seed, key])).permutation(vector)
        return vector

    def vector(self, _metric_name, row):
        if np.array_equal(row, self.x):
            return self.original
        return self._control(row, self.explainers.explain(row, self.target, self.method).attribution)


def evaluate(explainers, x, method, *, sample_id="", target=None, config=Protocol(),
             weights=DEFAULT_WEIGHTS, thresholds=DEFAULT_THRESHOLDS, control=False, partition="test"):
    aggregate(dict.fromkeys(COMPONENTS), weights, thresholds)
    started = perf_counter()
    trained = explainers.trained
    if target is None:
        target = int(trained.predict(x)[0].argmax())
    ctx = Evaluation(explainers, x, target, method, config, sample_id, control)
    metrics = {name: asdict(module.evaluate(ctx)) for name, module in zip(
        COMPONENTS, (fidelity, stability, consistency, robustness, manipulation))}
    scores = {name: result["score"] for name, result in metrics.items()}
    eis, category = aggregate(scores, weights, thresholds)
    explanation = asdict(ctx.explanation)
    if control:
        # The synthetic overlay invalidates interpretation of surrogate-quality metadata.
        explanation.update(attribution=ctx.original.tolist(), local_r2=None, local_prediction=None)
        metrics["Fidelity"]["diagnostics"]["lime_surrogate_r2"] = None
    return dict(
        protocol_version=PROTOCOL_VERSION, dataset=trained.dataset.name,
        fingerprint=trained.dataset.fingerprint, model=trained.model, model_id=trained.id,
        parameters=trained.parameters, split=trained.protocol, partition=partition,
        accuracy=trained.metrics["accuracy"], method=method, sample=ctx.explanation.sample_id,
        target=ctx.explanation.target_class, prediction=trained.dataset.classes[ctx.predicted],
        probability=ctx.probability, confidence=float(trained.predict(x)[0].max()), input=ctx.x.tolist(),
        control="shuffled attributions" if control else "genuine", explanation=explanation,
        protocol=asdict(config), weights=list(weights), thresholds=list(thresholds), metrics=metrics,
        eis=eis, category=category, seconds=perf_counter() - started,
        warnings=[f"{name}: {w}" for name, result in metrics.items() for w in result["warnings"]],
    )
