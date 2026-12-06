from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import COMPONENTS, METHODS
from core.explanations import Explainers
from utils.storage import history, save
from utils.visualization import gauge, radar, signed


def header(title, description):
    st.title(title)
    st.caption(description)


def workspace_directory():
    workspace = st.session_state.get("cloud_workspace")
    return Path(workspace.name) if workspace is not None else None


def workspace_history():
    directory = workspace_directory()
    return history(directory / "history.sqlite3" if directory is not None else None)


def save_workspace_results(results):
    directory = workspace_directory()
    save(results, directory / "history.sqlite3" if directory is not None else None)


def active_model():
    return st.session_state.models.get(st.session_state.get("model_id"))


def choose_model(key):
    models = st.session_state.models
    if not models:
        st.info("Train a model on this dataset in Model Training.")
        return None
    options = list(models)
    current = st.session_state.get("model_id")
    default = options.index(current) if current in models else 0
    return models[st.selectbox("Trained model", options, index=default, key=key,
                              format_func=lambda key: f"{models[key].model} · {key[:8]}")]


def explainer(trained, **settings):
    engines = st.session_state.engines
    key = (trained.id, tuple(sorted(settings.items())))
    if key not in engines:
        if len(engines) >= 4:
            engines.pop(next(iter(engines)))
        engines[key] = Explainers(trained, **settings)
    return engines[key]


def show_explanation(explanation):
    st.plotly_chart(signed(explanation.features, explanation.attribution, explanation.output_space),
                    key=f"signed_{explanation.method}_{explanation.sample_id}")
    st.caption(f"Generation time {1000 * explanation.seconds:.1f} ms")
    if explanation.method == METHODS[0]:
        st.write(f"Expected class probability **{explanation.baseline:.4f}**")
    else:
        st.write(f"Surrogate weighted R² **{explanation.local_r2:.3f}** · intercept **{explanation.baseline:.4f}**")
        st.caption("The signed coefficients describe the local surrogate in its standardized feature space.")
    with st.expander("All signed attributions and settings"):
        st.dataframe(pd.DataFrame({"Feature": explanation.features, "Attribution": explanation.attribution}),
                     hide_index=True)
        st.json(explanation.settings)


def report(result, key):
    category = result["category"]
    st.subheader(f"{result['method']} · {result['target']}")
    statuses = {
        "TRUST": (st.success, "TRUST · reached the upper threshold for this protocol."),
        "VERIFY": (st.warning, "VERIFY · reached the lower threshold for this protocol."),
        "UNRELIABLE": (st.error, "UNRELIABLE · below the lower threshold for this protocol."),
        "INCOMPLETE": (st.info, "INCOMPLETE · at least one required component is undefined."),
    }
    notify, message = statuses[category]
    notify(message)
    left, right = st.columns(2)
    with left:
        if result["eis"] is not None:
            st.plotly_chart(gauge(result["eis"], result["thresholds"]), key=f"gauge_{key}")
        else:
            st.caption("The EIS is unavailable for this assessment.")
        st.caption(f"{result['control'].capitalize()} · evaluation {result['seconds']:.2f} s")
    with right:
        st.plotly_chart(radar(result["metrics"]), key=f"radar_{key}")
    definitions = (
        "Rank agreement between absolute attributions and single-feature masking effects.",
        "Signed similarity under small local perturbations.",
        "Signed similarity to nearby training rows meeting prediction and probability criteria.",
        "Average signed similarity across increasing noise levels.",
        "One minus the suspicious-change rate among eligible trials.",
    )
    for name, definition in zip(COMPONENTS, definitions):
        metric = result["metrics"][name]
        with st.expander(name):
            st.caption(definition)
            if metric["score"] is not None:
                st.progress(metric["score"], text=f"Normalized score  {metric['score']:.3f}")
            else:
                st.write("Normalized score unavailable")
            raw = "Undefined" if metric["raw"] is None else f"{metric['raw']:.4f}"
            st.write(f"Raw {raw} · Valid comparisons {metric['valid_trials']} · {metric['seconds']:.3f} s")
            st.json({"parameters": metric["parameters"], "diagnostics": metric["diagnostics"]}, expanded=False)
    for warning in result["warnings"]:
        st.caption(warning)
