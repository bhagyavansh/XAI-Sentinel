"""Streamlit Community Cloud entry point with a temporary workspace per session."""

from tempfile import TemporaryDirectory

import streamlit as st

from app import main

if "cloud_workspace" not in st.session_state:
    st.session_state.cloud_workspace = TemporaryDirectory(prefix="xai-sentinel-")

main()
