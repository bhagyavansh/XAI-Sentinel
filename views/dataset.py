import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import DATASETS
from core.data_loader import benchmark, prepare_dataset, read_csv
from utils.visualization import CYAN, style
from views.shared import header


@st.cache_data(max_entries=4)
def loaded(name):
    return benchmark(name)


def render():
    header("Dataset Explorer", "Inspect features, labels, and data quality before training.")
    source = st.selectbox("Dataset source", [*DATASETS, "Upload CSV"])
    name, contents = source, None
    if source == "Upload CSV":
        file = st.file_uploader("Upload a UTF-8 CSV", type=["csv"])
        if file is None:
            return
        name, contents = file.name, file.getvalue()
    try:
        if contents is None:
            frame = loaded(source)
        else:
            uploaded = st.session_state.get("uploaded_frame")
            if uploaded is None or uploaded[0] != contents:
                uploaded = (contents, read_csv(contents))
                st.session_state.uploaded_frame = uploaded
            frame = uploaded[1]
    except (ValueError, UnicodeError, pd.errors.ParserError) as error:
        st.error(str(error))
        return
    if len(frame.columns) < 3 or frame.empty:
        st.error("The dataset needs rows, a target, and at least two features.")
        return
    st.caption("Wisconsin Breast Cancer is a research benchmark. It is unsuitable for clinical diagnosis."
               if source == DATASETS[0] else "The workflow supports numerical predictors and discrete class labels.")
    target = st.selectbox("Target column", list(frame.columns),
                          index=list(frame.columns).index("target") if "target" in frame else len(frame.columns) - 1)
    possible = [col for col in frame.columns if col != target]
    features = st.multiselect("Feature columns", possible,
                              default=[col for col in possible if pd.api.types.is_numeric_dtype(frame[col])][:40])
    if st.button("Use this dataset", type="primary"):
        try:
            dataset = prepare_dataset(name, frame, target, features)
        except ValueError as error:
            st.error(str(error))
        else:
            if dataset.fingerprint != st.session_state.dataset.fingerprint:
                st.session_state.models = {}
                st.session_state.engines = {}
                for key in ("studio", "assessment", "lab_results", "model_id"):
                    st.session_state.pop(key, None)
            st.session_state.dataset = dataset
            st.success(f"{dataset.name} selected. Removed {dataset.duplicates_removed} duplicate modeled rows.")
    for card, label, value in zip(st.columns(4), ("Rows", "Columns", "Missing cells", "Exact duplicate rows"),
                                  (len(frame), frame.shape[1], int(frame.isna().sum().sum()), int(frame.duplicated().sum()))):
        card.metric(label, value)
    records, stats = st.tabs(["Sample records", "Feature statistics"])
    with records:
        st.dataframe(frame.head(100), hide_index=True)
    with stats:
        st.dataframe(frame.describe(include="all").T.join(frame.isna().sum().rename("Missing")))
    left, right = st.columns(2)
    with left:
        st.subheader("Class balance")
        counts = frame[target].value_counts(dropna=False).head(20).rename_axis("Class").reset_index(name="Count")
        counts["Class"] = counts["Class"].astype(str)
        st.plotly_chart(style(px.bar(counts, x="Class", y="Count", color_discrete_sequence=[CYAN])))
    with right:
        numeric = list(frame.select_dtypes("number").columns)
        if numeric:
            feature = st.selectbox("Distribution feature", numeric)
            st.plotly_chart(style(px.histogram(frame, x=feature, color_discrete_sequence=[CYAN])))
