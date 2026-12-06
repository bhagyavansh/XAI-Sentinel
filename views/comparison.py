import plotly.express as px
import streamlit as st

from config.settings import COMPONENTS, METHODS, SEED
from core.integrity_engine import evaluate
from utils.comparison import study_key, summary, variants
from utils.visualization import STATUS, style
from views.shared import explainer, header, save_workspace_results, workspace_history


def render():
    header("Model and Explainer Comparison", "Compare evaluations with matched datasets, protocols, samples, and target classes.")
    models = st.session_state.models
    with st.expander("Run a matched comparison", expanded=bool(models)):
        if not models:
            st.caption("Train one or more models to run a new comparison.")
        else:
            with st.form("paired_comparison"):
                selected = st.multiselect("Models", list(models), default=list(models)[-min(3, len(models)):],
                                          format_func=lambda i: f"{models[i].model} · {i[:8]}")
                count = st.slider("Shared test samples", 2, 8, 3)
                started = st.form_submit_button("Evaluate matching rows")
            if started:
                if not selected or any(models[i].protocol != models[selected[0]].protocol for i in selected):
                    st.error("Select models with the same test and calibration shares and split seed.")
                else:
                    progress = st.progress(0, text="Evaluating matching test rows")
                    records = []
                    try:
                        for index, model_id in enumerate(selected):
                            trained = models[model_id]
                            engine = explainer(trained, seed=SEED)
                            matrix = trained.matrix("test")
                            for row_id, row in zip(trained.rows["test"][:count], matrix[:count]):
                                for method in METHODS:
                                    records.append(evaluate(engine, row, method, sample_id=str(row_id),
                                                            target=int(trained.dataset.labels[row_id])))
                            progress.progress((index + 1) / len(selected), text=f"Evaluated {trained.model}")
                        save_workspace_results(records)
                        st.success(f"Saved {len(records)} matching evaluations with observed labels as targets.")
                    except (ValueError, RuntimeError, OSError) as error:
                        st.error(str(error))
                    finally:
                        progress.empty()
    groups = {}
    for record in workspace_history():
        if record["partition"] == "test" and record["control"] == "genuine":
            groups.setdefault(study_key(record), []).append(record)
    if not groups:
        st.info("Run an integrity assessment or a matched comparison to see results.")
        return
    chosen = st.selectbox("Compatible study protocol", list(groups), format_func=lambda k: (
        f"{groups[k][0]['dataset']} · {k} · {len(groups[k])} records"))
    records = groups[chosen]
    with st.expander("Protocol details"):
        exemplar = records[0]
        st.json({key: exemplar[key] for key in ("split", "protocol", "weights", "thresholds")}, expanded=False)
    by_variant = variants(records)
    first = {key: next(iter(value.values())) for key, value in by_variant.items()}
    st.caption("Each method's settings are shown in the variant selector. Means include available scores only.")
    options = list(by_variant)
    keys = st.multiselect("Comparison variants", options, default=options[:min(6, len(options))],
                          format_func=lambda k: f"{first[k]['model']} / {k[1]} / {k[0][:6]} / {k[2]}")
    scores, categories, paired = summary(by_variant, keys)
    if not paired:
        st.info("Select variants that share evaluated inputs and target classes.")
        return
    st.metric("Matched sample and target pairs", paired)
    st.dataframe(scores, hide_index=True)
    a, b = st.columns(2)
    with a:
        st.plotly_chart(style(px.scatter(scores, x="Accuracy %", y="Mean EIS", color="Variant",
                                         range_y=[0, 100], hover_data=["Complete EIS", "Explainer ms"])))
    with b:
        st.plotly_chart(style(px.bar(categories, x="Variant", y="Count", color="Category", color_discrete_map=STATUS)))
    component_rows = scores.melt(id_vars=["Variant"], value_vars=COMPONENTS,
                                 var_name="Component", value_name="Mean normalized score")
    st.plotly_chart(style(px.bar(component_rows, x="Component", y="Mean normalized score", color="Variant",
                                 barmode="group", range_y=[0, 1])))
