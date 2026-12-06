import plotly.graph_objects as go
import streamlit as st

from config.settings import MODELS, SEED
from core.model_trainer import persist, train
from utils.visualization import style
from views.shared import active_model, header, workspace_directory


def render():
    header("Model Training", "Fit on training rows and measure prediction performance on the held-out test split.")
    dataset = st.session_state.dataset
    model = st.selectbox("Classifier", MODELS)
    with st.form("training_form"):
        a, b, c = st.columns(3)
        test = a.slider("Test share", .10, .40, .20, .05)
        calibration = b.slider("Calibration share", .10, .30, .20, .05)
        seed = c.number_input("Split seed", 0, 2**31 - 1, SEED)
        if model == MODELS[0]:
            params = {"C": st.number_input("Inverse regularization (C)", .001, 100.0, 1.0)}
        else:
            params = {"n_estimators": st.slider("Trees", 20, 250, 100, 10),
                      "max_depth": st.slider("Maximum depth", 1, 15, 6 if model == MODELS[1] else 3)}
            if model == MODELS[2]:
                params["learning_rate"] = st.slider("Learning rate", .01, .50, .10, .01)
        submitted = st.form_submit_button("Train model", type="primary")
    if submitted:
        try:
            with st.spinner("Fitting preprocessing and classifier on training rows…"):
                trained = train(dataset, model, parameters=params, test_size=test, calibration_size=calibration, seed=seed)
                directory = workspace_directory()
                path = persist(trained, directory) if directory is not None else persist(trained)
        except (ValueError, OSError) as error:
            st.error(f"Training could not finish. {error}")
        else:
            st.session_state.models[trained.id] = trained
            st.session_state.model_id = trained.id
            location = "this session's workspace" if directory is not None else "artifacts"
            st.success(f"Saved {path.name} in {location}.")
    models = st.session_state.models
    if not models:
        return
    options = list(models)
    active = active_model()
    if st.session_state.get("training_model_result") not in options or submitted:
        st.session_state.training_model_result = active.id
    selected = st.selectbox("Training result", options, key="training_model_result",
                            format_func=lambda i: f"{models[i].model} · {i[:8]}")
    st.session_state.model_id = selected
    trained = models[selected]
    metrics = trained.metrics
    for col, label, field in zip(st.columns(5), ("Accuracy", "Macro precision", "Macro recall", "Macro F1", "ROC-AUC"),
                                 ("accuracy", "precision", "recall", "f1", "roc_auc")):
        col.metric(label, f"{metrics[field]:.3f}")
    sizes = ", ".join(f"{partition} {len(rows)}" for partition, rows in trained.rows.items())
    st.caption(f"Rows · {sizes}  |  Fit {metrics['training_seconds']:.3f} s  |  Test prediction {metrics['prediction_seconds']:.3f} s")
    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        classes = list(trained.dataset.classes)
        heat = go.Figure(go.Heatmap(z=metrics["confusion"], x=classes, y=classes,
                                  text=metrics["confusion"], texttemplate="%{text}", colorscale="Teal"))
        heat.update_xaxes(title="Predicted")
        heat.update_yaxes(title="Actual", autorange="reversed")
        st.plotly_chart(style(heat))
    with right:
        st.subheader("ROC curves")
        roc = go.Figure()
        for label, curve in metrics["roc"].items():
            roc.add_scatter(x=curve["fpr"], y=curve["tpr"], name=label, mode="lines")
        roc.add_scatter(x=[0, 1], y=[0, 1], name="Chance", line={"dash": "dot", "color": "#94A3B8"})
        roc.update_xaxes(title="False positive rate")
        roc.update_yaxes(title="True positive rate")
        st.plotly_chart(style(roc))
