import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import COMPONENTS, SEED
from core.integrity_engine import Protocol, evaluate
from utils.visualization import style
from views.shared import explainer, header, report, save_workspace_results


def render():
    header("Integrity Analysis", "Review five component measurements and their weighted Explanation Integrity Score.")
    studio = st.session_state.get("studio")
    if not studio:
        st.info("Generate a sample explanation in Explainability Studio.")
        return
    trained = st.session_state.models[studio["model_id"]]
    sample = studio["explanations"][0]
    st.caption(f"{trained.model} · Sample {sample.sample_id} · Target {sample.target_class}")
    st.caption("Default category thresholds are provisional. The EIS summarizes this protocol's measured evidence.")
    with st.form("integrity_form"):
        columns = st.columns(5)
        weights = [column.number_input(name, min_value=0.0, max_value=1.0, value=.2, step=.05)
                   for column, name in zip(columns, COMPONENTS)]
        a, b, c = st.columns(3)
        verify = a.number_input("VERIFY minimum", 0.0, 100.0, 60.0)
        trust = b.number_input("TRUST minimum", 0.0, 100.0, 80.0)
        seed = c.number_input("Evaluation seed", 0, 2**31 - 1, SEED)
        methods = st.multiselect("Methods", ["SHAP", "LIME"], default=["SHAP", "LIME"])
        submitted = st.form_submit_button("Evaluate integrity", type="primary")
    if submitted:
        if not methods:
            st.error("Select at least one explanation method.")
        else:
            progress = st.progress(0, text="Preparing integrity evaluation")
            try:
                engine = explainer(trained, **studio["settings"])
                records = []
                for index, method in enumerate(methods):
                    progress.progress(index / len(methods), text=f"Running five checks for {method}")
                    records.append(evaluate(
                        engine, studio["x"], method, sample_id=sample.sample_id, target=studio["target"],
                        config=Protocol(seed=seed), weights=weights, thresholds=(verify, trust),
                        partition=studio["partition"]))
                save_workspace_results(records)
                st.session_state.assessment = records
                st.success("Saved the assessment to Experiment History.")
            except (ValueError, RuntimeError, OSError) as error:
                st.error(str(error))
            finally:
                progress.empty()
    results = st.session_state.get("assessment", [])
    if results:
        for tab, result in zip(st.tabs([r["method"] for r in results]), results):
            with tab:
                report(result, f"integrity_{result['method']}")
                curve = pd.DataFrame(result["metrics"]["Robustness"]["diagnostics"]["curve"])
                st.subheader("Perturbation response")
                st.plotly_chart(style(px.line(curve, x="scale", y=["similarity", "same_class_similarity"],
                                              markers=True, range_y=[0, 1], labels={"scale": "Noise bound (training SD)",
                                                                                      "value": "Signed similarity"})),
                                key=f"response_{result['method']}")
