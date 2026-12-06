from threading import Lock

import numpy as np

_SHAP_RANDOM_LOCK = Lock()


def shap_attributions(predict, background, x, target, seed, permutations):
    import shap

    # SHAP 0.54.1 uses NumPy's global legacy generator for permutation ordering.
    # Scope and serialize its use across Streamlit sessions.
    with _SHAP_RANDOM_LOCK:
        state = np.random.get_state()
        try:
            explainer = shap.PermutationExplainer(
                lambda rows: predict(rows)[:, target], shap.maskers.Independent(background), seed=seed)
            result = explainer(x[None, :], max_evals=permutations * (2 * x.size + 1), silent=True)
        finally:
            np.random.set_state(state)
    return result.values[0], float(result.base_values[0])
