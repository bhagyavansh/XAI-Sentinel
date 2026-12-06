import streamlit as st

from config.settings import COMPONENTS
from utils.storage import history
from utils.visualization import category_chart, gauge
from views.shared import active_model, header


def render():
    header("Explanation reliability", "XAI-Sentinel evaluates how feature attributions behave under controlled tests.")
    data = st.session_state.dataset
    trained = active_model()
    rows = [row for row in history() if row["fingerprint"] == data.fingerprint
            and row["control"] == "genuine" and row["partition"] in ("test", "manual")
            and (trained is None or row["model_id"] == trained.id)]
    recent = rows[0] if rows else None
    st.subheader("Current workspace")
    cards = st.columns(3)
    cards[0].metric("Dataset", data.name)
    cards[1].metric("Model", trained.model if trained else "Awaiting training")
    cards[2].metric("Held-out accuracy", f"{trained.metrics['accuracy']:.1%}" if trained else "—")
    counters = st.columns(4)
    selection = st.session_state.get("studio")
    prediction = selection["confidence"] if selection and trained and selection["model_id"] == trained.id else (
        recent["confidence"] if recent else None)
    counters[0].metric("Predicted-class probability", f"{prediction:.2%}" if prediction is not None else "—")
    score = recent["eis"] if recent else None
    counters[1].metric("Latest EIS", f"{score:.1f} / 100" if score is not None else "—")
    counters[2].metric("Integrity category", recent["category"] if recent else "—")
    counters[3].metric("Recorded evaluations", len(rows))
    st.divider()
    st.subheader("Integrity evidence")
    if recent:
        st.caption(f"Latest record · {recent['model']} · {recent['method']} · sample {recent['sample']}")
    counts = st.columns(5)
    for card, name in zip(counts, COMPONENTS):
        component = recent["metrics"][name]["score"] if recent else None
        card.metric(name, f"{component:.3f}" if component is not None else "—")
    if recent:
        left, right = st.columns(2)
        with left:
            if score is not None:
                st.plotly_chart(gauge(score, recent["thresholds"]))
            else:
                st.info("The latest evaluation has an undefined component.")
        with right:
            st.plotly_chart(category_chart(rows))
    else:
        st.info("Train a model, explain a sample, then run an integrity assessment to populate this workspace.")
    st.subheader("Workflow")
    st.write("Select a dataset → Train and test → Generate SHAP and LIME → Evaluate integrity → Compare and export")
