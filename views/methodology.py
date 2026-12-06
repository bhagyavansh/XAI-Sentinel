import streamlit as st

from config.settings import ROOT
from views.shared import header


def render():
    header("Research and Methodology", "Experimental assumptions, metric definitions, architecture, and references.")
    names = {"Methods and references": "methodology.md", "Architecture": "architecture.md",
             "Limitations and future work": "limitations.md", "Viva guide": "viva_guide.md"}
    for tab, file in zip(st.tabs(list(names)), names.values()):
        with tab:
            st.markdown((ROOT / "docs" / file).read_text(encoding="utf-8"))
