import hashlib
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np

from config.settings import METHODS, SEED
from core.lime_explainer import lime_attributions
from core.shap_explainer import shap_attributions


@dataclass(frozen=True)
class Explanation:
    sample_id: str
    model_id: str
    method: str
    target_class: str
    features: tuple
    attribution: tuple
    output_space: str
    baseline: float
    settings: dict
    seconds: float
    local_r2: float | None = None
    local_prediction: float | None = None


class Explainers:
    def __init__(self, trained, *, seed=SEED, background_size=16, permutations=3, lime_samples=512):
        if not 2 <= background_size <= 64 or not 1 <= permutations <= 20 or not 256 <= lime_samples <= 5000:
            raise ValueError("Explainer settings exceed supported computational bounds.")
        self.trained = trained
        self.features = tuple(trained.dataset.features)
        self.seed = seed
        self.permutations = permutations
        self.lime_samples = lime_samples
        self.training = trained.matrix("train")
        ids = np.random.default_rng(seed).choice(
            len(self.training), min(background_size, len(self.training)), replace=False)
        self.background = self.training[ids]
        self._cached = lru_cache(maxsize=512)(self._compute)

    def explain(self, x, target, method, sample_id=""):
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.shape != (len(self.features),) or not np.isfinite(x).all():
            raise ValueError("Expected one finite, preprocessed sample in model feature order.")
        if method not in METHODS or not 0 <= target < len(self.trained.dataset.classes):
            raise ValueError("Select a supported method and model class.")
        values = self._cached(x.tobytes(), int(target), method)
        return Explanation(sample_id or hashlib.sha256(x.tobytes()).hexdigest()[:12], self.trained.id,
                           method, self.trained.dataset.classes[target], self.features, *values)

    def _compute(self, encoded, target, method):
        x = np.frombuffer(encoded, dtype=np.float64)
        started = perf_counter()
        if method == "SHAP":
            vector, baseline = shap_attributions(self.trained.predict, self.background, x, target,
                                                 self.seed, self.permutations)
            settings = dict(seed=self.seed, background_size=len(self.background), permutations=self.permutations)
            output_space = "Class probability (additive contributions)"
            r2 = local = None
        else:
            vector, baseline, r2, local = lime_attributions(
                self.trained.predict, self.training, self.features, self.trained.dataset.classes,
                x, target, self.seed, self.lime_samples)
            settings = dict(seed=self.seed, samples=self.lime_samples, discretize=False,
                            feature_selection="none", sample_around_instance=True)
            output_space = "Class-probability surrogate (standardized slopes)"
        if vector.shape != x.shape or not np.isfinite(vector).all() or not np.isfinite(baseline):
            raise ValueError("The explainer returned invalid attributions.")
        return tuple(map(float, vector)), output_space, baseline, settings, perf_counter() - started, r2, local
