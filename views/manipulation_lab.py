import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import METHODS, SEED
from core.integrity_engine import Protocol, evaluate
from core.prediction import original_units
from utils.visualization import signed, style
from views.shared import explainer, header, report, save_workspace_results


def render():
    header("Manipulation Lab", "Measure attribution changes during bounded tests on models trained in this workspace.")
    studio = st.session_state.get("studio")
    if not studio:
        st.info("Generate a sample explanation in Explainability Studio.")
        return
    trained = st.session_state.models[studio["model_id"]]
    sample = studio["explanations"][0]
    with st.form("lab_form"):
        a, b, c = st.columns(3)
        method = a.selectbox("Explainer", METHODS)
        scale = b.slider("Noise bound (training SD)", .05, 2.0, .25, .05)
        trials = c.slider("Trial budget", 4, 128, 16, 4)
        a, b, c = st.columns(3)
        tolerance = a.slider("Maximum probability change", 0.0, .30, .03, .01)
        threshold = b.slider("Suspicious below similarity", 0.0, 1.0, .75, .05)
        seed = c.number_input("Perturbation seed", 0, 2**31 - 1, SEED)
        shuffle = st.checkbox("Include a synthetic attribution-shuffle control", value=True)
        submitted = st.form_submit_button("Run controlled experiment", type="primary")
    if submitted:
        try:
            config = Protocol(seed=seed, manipulation_scale=scale, manipulation_trials=trials,
                              probability_tolerance=tolerance, similarity_threshold=threshold)
            with st.spinner("Evaluating bounded perturbations and selected controls…"):
                engine = explainer(trained, **studio["settings"])
                options = dict(sample_id=sample.sample_id, target=studio["target"], config=config,
                               partition=studio["partition"])
                records = [evaluate(engine, studio["x"], method, **options)]
                if shuffle:
                    records.append(evaluate(engine, studio["x"], method, control=True, **options))
                save_workspace_results(records)
                st.session_state.lab_results = records
        except (ValueError, RuntimeError, OSError) as error:
            st.error(str(error))
    records = st.session_state.get("lab_results", [])
    if not records:
        return
    with st.container(border=True):
        st.subheader(f"Sample {sample.sample_id} · {records[0]['method']}")
        st.caption("The synthetic control permutes feature attributions while the input and model are held fixed. "
                   "The bounded trial estimates resistance only for the sampled perturbations.")
    for tab, result in zip(st.tabs([r["control"].capitalize() for r in records]), records):
        with tab:
            manipulation = result["metrics"]["Manipulation Resistance"]
            evidence = manipulation["diagnostics"]
            a, b, c = st.columns(3)
            a.metric("Suspicious trials", evidence["suspicious"])
            b.metric("Valid eligible trials", manipulation["valid_trials"])
            rate = manipulation["raw"]
            c.metric("Suspicious-change rate", f"{rate:.1%}" if rate is not None else "—")
            trials = pd.DataFrame(evidence["trials"])
            trials["status"] = [
                "Suspicious" if row["suspicious"] is True else
                "Eligible" if row["suspicious"] is False else "Excluded"
                for row in evidence["trials"]
            ]
            points = trials.dropna(subset=["similarity"])
            if not points.empty:
                st.plotly_chart(style(px.scatter(points, x="delta", y="similarity", color="status",
                                                 labels={"delta": "Absolute probability change",
                                                         "similarity": "Signed attribution similarity"})),
                                key=f"lab_scatter_{result['control']}")
            with st.expander("All perturbation trials"):
                st.dataframe(trials)
            example = evidence["example"]
            base = result["explanation"]
            key = result["control"]
            if key != "genuine":
                st.write(f"Unchanged input · prediction **{result['prediction']}** · target probability "
                         f"**{result['probability']:.4f}**")
                st.dataframe(pd.DataFrame({
                    "Feature": base["features"], "Genuine": records[0]["explanation"]["attribution"],
                    "Shuffled": base["attribution"],
                }), hide_index=True)
            if example:
                st.subheader("Lowest-similarity eligible perturbation")
                st.write(f"Predicted class **{result['prediction']} → {trained.dataset.classes[example['predicted_class']]}**")
                st.write(f"Target probability **{result['probability']:.4f} → {example['probability']:.4f}**")
                values = original_units(trained, [result["input"], example["values"]])
                st.dataframe(pd.DataFrame({
                    "Feature": base["features"], "Original input": values[0], "Perturbed input": values[1],
                    "Original attribution": base["attribution"], "Perturbed attribution": example["attributions"],
                }), hide_index=True)
                left, right = st.columns(2)
                left.plotly_chart(signed(base["features"], base["attribution"], "Original attribution"),
                                  key=f"lab_original_{key}")
                right.plotly_chart(signed(base["features"], example["attributions"], "Perturbed attribution"),
                                   key=f"lab_delta_{key}")
            else:
                st.info("No eligible perturbation with a defined attribution similarity was found.")
            report(result, f"lab_{key}")
