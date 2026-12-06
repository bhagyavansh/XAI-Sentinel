import streamlit as st

from config.settings import DATASETS, PROTOCOL_VERSION
from core.data_loader import benchmark, prepare_dataset
from views import comparison, dataset, explanations, history, integrity, manipulation_lab, methodology, overview, training


def main():
    st.set_page_config(page_title="XAI-Sentinel", page_icon="🛡️", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown("""
    <style>
    .block-container {padding-top: 2.7rem; padding-bottom: 4rem; max-width: 1460px;}
    [data-testid="stMetric"] {background: #101A2C; border: 1px solid #253247;
        border-radius: 12px; padding: .8rem 1rem;}
    [data-testid="stMetricValue"] {font-size: clamp(1.1rem, 2.2vw, 1.65rem);}
    [data-testid="stSidebar"] {border-right: 1px solid #253247;}
    </style>
    """, unsafe_allow_html=True)

    if "dataset" not in st.session_state:
        frame = benchmark(DATASETS[0])
        st.session_state.dataset = prepare_dataset(DATASETS[0], frame, "target", list(frame.columns[:-1]))
        st.session_state.models = {}
        st.session_state.engines = {}

    pages = {
        "Overview": overview.render, "Dataset Explorer": dataset.render, "Model Training": training.render,
        "Explainability Studio": explanations.render, "Integrity Analysis": integrity.render,
        "Manipulation Lab": manipulation_lab.render, "Model and Explainer Comparison": comparison.render,
        "Experiment History": history.render, "Research and Methodology": methodology.render,
    }
    with st.sidebar:
        st.markdown("## :material/shield: XAI-Sentinel")
        page = st.radio("Navigation", list(pages), label_visibility="collapsed")
        st.divider()
        st.caption("ACTIVE DATASET")
        st.write(st.session_state.dataset.name)
        workspace = "Session workspace" if "cloud_workspace" in st.session_state else "Local workspace"
        st.caption(f"{workspace} · Protocol {PROTOCOL_VERSION}")
    pages[page]()


if __name__ == "__main__":
    main()
