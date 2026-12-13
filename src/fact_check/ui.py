"""Streamlit UI panel for the Myth vs. Fact agent."""

import streamlit as st

from src.fact_check.agent import check_claim


def render_fact_check_ui(groq_api_key: str, tavily_api_key: str, model_name: str) -> None:
    """Render the Myth vs. Fact verification interface."""
    if "fact_check_result" not in st.session_state:
        st.session_state["fact_check_result"] = None

    st.subheader(":material/fact_check: Myth vs. Fact verification")
    st.caption(
        "Routes claims to Python math/logic, Wikipedia/Wikidata, Semantic Scholar/PubMed, "
        "fact-checkers, or Tavily web search with 4-tier domain scoring and lateral reading."
    )

    with st.form("fact_check_form"):
        claim_input = st.text_area(
            "Enter a claim, statistic, or rumor to verify",
            height=110,
            placeholder="e.g., Is 2+2=5? | Does drinking bleach cure infections? | Did Napoleon lose at Waterloo in 1815?",
        )
        submitted = st.form_submit_button(
            "Verify claim",
            type="primary",
            icon=":material/search:",
            disabled=not groq_api_key,
        )

    if not groq_api_key:
        st.info("Enter your **Groq API Key** in the sidebar (or `.env`) to run the fact-check agent.")

    if submitted:
        if not claim_input.strip():
            st.warning("Please enter a claim to verify.")
        else:
            with st.spinner("Routing claim, querying specialized sources, and scoring domains..."):
                try:
                    st.session_state["fact_check_result"] = check_claim(
                        claim=claim_input.strip(),
                        groq_api_key=groq_api_key,
                        tavily_api_key=tavily_api_key,
                        model_name=model_name,
                    )
                except Exception as exc:
                    st.error(f"Fact-check failed: {exc}")

    res = st.session_state.get("fact_check_result")
    if not res:
        return

    for err in res.get("errors", []):
        st.warning(err)

    verdict = res.get("verdict", "Unverified")
    confidence = int(round(float(res.get("confidence_score", 0.0)) * 100))
    route = res.get("route", "general_claim")

    badge_color = {
        "True": "green",
        "False": "red",
        "Misleading / Mixed": "orange",
        "Unverified": "gray",
    }.get(verdict, "gray")

    with st.container(border=True):
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.markdown("**Verdict**")
            st.badge(verdict, color=badge_color)
        with col2:
            st.metric("Confidence", f"{confidence}%")
        with col3:
            st.metric("Route", route)

        st.markdown(res.get("myth_vs_fact_summary", ""))
        if res.get("tier_rule_applied"):
            st.caption(f"Domain Scoring Rule: {res['tier_rule_applied']}")

    if res.get("key_evidence"):
        with st.container(border=True):
            st.markdown("**Key evidence**")
            for item in res["key_evidence"]:
                st.markdown(f"- {item}")

    if res.get("lateral_reading_summary"):
        with st.container(border=True):
            st.markdown("**Lateral reading & source reputation**")
            st.markdown(res["lateral_reading_summary"])

    evidence = res.get("evidence", [])
    if evidence:
        with st.expander(f"Retrieved sources ({len(evidence)})", expanded=False):
            tier_counts = res.get("tier_counts", {})
            st.caption(
                f"Tier 1: {tier_counts.get(1, 0)} | Tier 2: {tier_counts.get(2, 0)} | "
                f"Tier 3: {tier_counts.get(3, 0)} | Tier 4: {tier_counts.get(4, 0)}"
            )
            for src in evidence:
                st.markdown(
                    f"- **[{src.get('tier_label')}]** [{src.get('title')}]({src.get('url')}) "
                    f"(`{src.get('source_tool')}`)\n  - {src.get('snippet')}\n  - *{src.get('reputation_note')}*"
                )
