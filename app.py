"""Myth vs. Fact — Multi-Tool Fact-Checking Agent (Streamlit UI)."""

import os
import streamlit as st

from src.config import AVAILABLE_GROQ_MODELS, DEFAULT_GROQ_MODEL, resolve_api_key
from src.fact_check.ui import render_fact_check_ui

st.set_page_config(
    page_title="Myth vs. Fact — Fact-Check Agent",
    page_icon="🔍",
    layout="wide",
)

with st.sidebar:
    st.title("Configuration")
    st.caption("API keys entered here stay in your browser session and are never saved to disk.")

    env_groq = os.getenv("GROQ_API_KEY", "").strip()
    env_tavily = os.getenv("TAVILY_API_KEY", "").strip()

    ui_groq_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="Loaded from .env" if env_groq else "gsk_...",
        help="Required for LLM routing and verdict synthesis. Overrides .env if provided.",
    )
    ui_tavily_key = st.text_input(
        "Tavily API Key",
        type="password",
        placeholder="Loaded from .env" if env_tavily else "tvly-...",
        help="Required for web/news search and fact-check site lookups.",
    )

    groq_api_key = resolve_api_key(ui_groq_key, "GROQ_API_KEY")
    tavily_api_key = resolve_api_key(ui_tavily_key, "TAVILY_API_KEY")

    col_k1, col_k2 = st.columns(2)
    col_k1.markdown(f"**Groq:** {'✅' if groq_api_key else '❌'}")
    col_k2.markdown(f"**Tavily:** {'✅' if tavily_api_key else '⚠️'}")

    st.divider()
    model_index = (
        AVAILABLE_GROQ_MODELS.index(DEFAULT_GROQ_MODEL)
        if DEFAULT_GROQ_MODEL in AVAILABLE_GROQ_MODELS
        else 0
    )
    model_name = st.selectbox(
        "Groq Model",
        options=AVAILABLE_GROQ_MODELS,
        index=model_index,
    )

st.title("🔍 Myth vs. Fact — Fact-Check Agent")
render_fact_check_ui(
    groq_api_key=groq_api_key,
    tavily_api_key=tavily_api_key,
    model_name=model_name,
)
