import pandas as pd
import streamlit as st

from utils.export import csv_export, json_export
from utils.storage import history
from views.shared import header, report


def render():
    header("Experiment History", "Filter, inspect, and export evaluations saved in local SQLite.")
    rows = history()
    if not rows:
        st.info("Completed assessments and lab experiments will appear here.")
        return
    for column, field in zip(st.columns(5), ("dataset", "model", "method", "category", "control")):
        options = sorted({row[field] for row in rows})
        selected = column.multiselect(field.capitalize(), options, key=f"history_{field}")
        if selected:
            rows = [row for row in rows if row[field] in selected]
    if not rows:
        st.info("No results match the filters.")
        return
    fields = ("id", "timestamp", "dataset", "model", "method", "sample", "target", "control", "eis", "category")
    st.caption(f"{len(rows)} records · timestamps in UTC")
    st.dataframe(pd.DataFrame([{field: row[field] for field in fields} for row in rows]), hide_index=True)
    a, b = st.columns(2)
    a.download_button("Download CSV", data=csv_export(rows), file_name="xai-sentinel.csv", mime="text/csv")
    b.download_button("Download JSON", data=json_export(rows), file_name="xai-sentinel.json", mime="application/json")
    by_id = {row["id"]: row for row in rows}
    selected = st.selectbox("Inspect record", list(by_id), format_func=lambda i: (
        f"#{i} · {by_id[i]['model']} · {by_id[i]['method']} · sample {by_id[i]['sample']}"))
    report(by_id[selected], f"history_{selected}")
