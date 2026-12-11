"""Streamlit dashboard.  Run:  streamlit run ui/app.py"""

import os

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="AML Investigation", layout="wide")
st.title("AML Investigation Workbench")

try:
    status = httpx.get(f"{API}/health/db", timeout=5).json()
    st.success(f"Connected. {status.get('transactions', 0):,} transactions loaded.")
except httpx.HTTPError:
    st.error(f"Cannot reach the API at {API}. Is it running?")
    st.stop()

account = st.text_input("Account id (format: <bank>_<account>)")
if account:
    r = httpx.get(f"{API}/accounts/{account}/transactions", timeout=10)
    if r.status_code == 404:
        st.warning("Account not found.")
    else:
        st.subheader("Recent transactions (dataset records)")
        st.dataframe(r.json(), use_container_width=True)

# Later phases add: alert queue, risk scores + SHAP reasons, network graph, assistant chat, reports
