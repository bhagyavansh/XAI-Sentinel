import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import METHODS, SEED
from core.prediction import manual_instance
from utils.visualization import CYAN, style, waterfall
from views.shared import choose_model, explainer, header, show_explanation


def render():
    header("Explainability Studio", "Inspect the same model output with SHAP and LIME.")
    trained = choose_model("studio_model")
    if not trained:
        return
    dataset = trained.dataset
    source = st.radio("Input source", ["Held-out test row", "Manual entry"], horizontal=True)
    test_ids = list(trained.rows["test"])
    if source == "Held-out test row":
        selected = st.selectbox("Test row ID", test_ids, key=f"row_{trained.id}")
    else:
        selected = None
    with st.form("explanations_form"):
        manually_entered = []
        if selected is None:
            with st.expander("Feature values", expanded=True):
                medians = dataset.features.iloc[trained.rows["train"]].median()
                fields = st.columns(2)
                for index, (name, median) in enumerate(medians.items()):
                    manually_entered.append(fields[index % 2].number_input(
                        name, value=float(median), format="%.8g", key=f"manual_{trained.id}_{index}"))
        class_labels = ["Predicted class", *[f"Class · {label}" for label in dataset.classes]]
        chosen_class = st.selectbox("Explain target class", range(len(class_labels)),
                                    format_func=class_labels.__getitem__)
        with st.expander("Explainer settings"):
            seed = st.number_input("Explainer seed", 0, 2**31 - 1, SEED)
            samples = st.select_slider("LIME neighborhood size", [256, 512, 1024, 2048], value=512)
            passes = st.slider("SHAP permutation passes", 1, 12, 3)
            background = st.select_slider("SHAP background rows", [8, 16, 32, 64], value=16)
        submitted = st.form_submit_button("Generate SHAP and LIME", type="primary")
    if submitted:
        try:
            with st.spinner("Generating class-aligned SHAP and LIME explanations…"):
                settings = dict(seed=seed, background_size=background, permutations=passes, lime_samples=samples)
                engine = explainer(trained, **settings)
                x = trained.matrix("test")[test_ids.index(selected)] if selected is not None else manual_instance(
                    trained, manually_entered)
                probabilities = trained.predict(x)[0]
                prediction = int(probabilities.argmax())
                target = prediction if chosen_class == 0 else chosen_class - 1
                explanations = [engine.explain(x, target, method, str(selected) if selected is not None else "")
                                for method in METHODS]
        except (ValueError, ImportError, RuntimeError) as error:
            st.error(f"Explanation failed. {error}")
        else:
            st.session_state.studio = dict(model_id=trained.id, x=x, target=target, confidence=float(probabilities.max()),
                                           probabilities=probabilities, explanations=explanations, settings=settings,
                                           partition="test" if selected is not None else "manual")
            st.session_state.pop("assessment", None)
            st.session_state.pop("lab_results", None)
    state = st.session_state.get("studio")
    if not state or state["model_id"] != trained.id:
        st.info("Generate explanations to inspect the model output and feature attributions.")
        return
    shap, lime = state["explanations"]
    st.subheader(f"Sample {shap.sample_id} · target {shap.target_class}")
    probabilities = state["probabilities"]
    a, b, c = st.columns(3)
    a.metric("Predicted class", dataset.classes[int(probabilities.argmax())])
    b.metric("Predicted-class probability", f"{state['confidence']:.2%}")
    c.metric("Target-class probability", f"{probabilities[state['target']]:.2%}")
    st.dataframe(pd.DataFrame({"Class": dataset.classes, "Probability": probabilities}), hide_index=True)
    left, right = st.columns(2)
    with left:
        st.subheader("SHAP")
        show_explanation(shap)
    with right:
        st.subheader("LIME")
        show_explanation(lime)
    st.subheader("SHAP waterfall")
    st.plotly_chart(waterfall(shap))
    with st.expander("Global SHAP summary"):
        limit = st.slider("Held-out samples", 2, min(30, len(test_ids)), min(8, len(test_ids)))
        if st.button("Compute SHAP summary"):
            with st.spinner("Computing mean absolute SHAP attribution for the selected target…"):
                engine = explainer(trained, **state["settings"])
                rng = np.random.default_rng(state["settings"]["seed"])
                chosen = rng.choice(len(test_ids), limit, replace=False)
                matrix = trained.matrix("test")
                values = [engine.explain(matrix[i], state["target"], "SHAP").attribution for i in chosen]
                average = np.mean(np.abs(values), axis=0)
                st.session_state.shap_summary = (trained.id, state["target"], state["settings"], limit, average)
        summary = st.session_state.get("shap_summary")
        if summary and summary[:4] == (trained.id, state["target"], state["settings"], limit):
            frame = pd.DataFrame({"Feature": dataset.features.columns, "Mean absolute SHAP": summary[4]})
            st.caption(f"Fixed target {shap.target_class} · {limit} seeded test rows")
            st.plotly_chart(style(px.bar(frame.nlargest(12, "Mean absolute SHAP").sort_values("Mean absolute SHAP"),
                                        x="Mean absolute SHAP", y="Feature", orientation="h",
                                        color_discrete_sequence=[CYAN])))
