"""LangGraph Myth vs. Fact agent with specialized tool routing, lateral reading, and domain scoring."""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from src.config import get_fact_check_llm, resolve_api_key
from src.fact_check.domain_scorer import (
    compute_tier_counts,
    evaluate_credibility_gate,
    lateral_read_domain,
    score_domain,
)
from src.fact_check.schemas import ClaimRoute, FactCheckState, VerdictOutput
from src.fact_check.tools import (
    search_fact_checks,
    search_pubmed,
    search_semantic_scholar,
    search_web_scored,
    search_wikipedia_wikidata,
    verify_math_logic,
)

ROUTER_SYSTEM_PROMPT = """You are the Router for a Myth vs. Fact verification system.
Classify the user's claim into the single best verification route:
- "math_logic": Arithmetic, algebra, percentages, statistics, or formal logic assertions (e.g., "Is 2+2=5?", "15% of 200 is 30"). Provide a clean Python/SymPy expression in `math_expression`.
- "science_medical": Scientific, biological, physics, climate, or medical/health claims.
- "history_general": Historical events, geography, biographies, or well-established general knowledge.
- "breaking_news": Recent events, current politics, or time-sensitive news.
- "general_claim": Viral rumors, quotes, website reliability checks, or mixed/unclear claims.

Generate 1-3 concise, neutral search queries (do not bias the query toward assuming the claim is true or false).
If the claim cites a specific website or domain, extract it into `source_domain_to_audit`."""

VERDICT_SYSTEM_PROMPT = """You are the Final Verdict Judge for a Myth vs. Fact verification system.
You MUST strictly follow the Domain Scoring Rule and Lateral Reading principles:

1. Trust Tiers:
   - Tier 1 (High Trust): Government (.gov), Universities (.edu), Major Encyclopedias (Wikipedia/Wikidata), PubMed/NIH, WHO, NASA.
   - Tier 2 (Medium Trust): Established News (Reuters, AP, BBC, etc.), Fact-Checkers (PolitiFact, Full Fact, Snopes), Peer-Reviewed Journals (Semantic Scholar, Nature, Lancet, etc.).
   - Tier 3 (Low Trust): Blogs, Forums, Social Media, SEO Farms, Unverified domains.
   - Tier 4 (No Trust): Satire, Conspiracy sites, Disinformation domains.

2. Verdict Rules:
   - "True": ONLY if supported by Tier 1 or Tier 2 sources (or verified True by deterministic Python math/logic).
   - "False": If Tier 1/2 sources refute it, OR Python math/logic evaluates to False, OR no credible Tier 1/2 sources exist and the claim only appears on Tier 3/4 sites.
   - "Misleading / Mixed": If Tier 1/2 sources show the claim is partially true, exaggerated, or missing critical context.
   - "Unverified": If there is genuinely insufficient Tier 1/2 evidence to confirm or refute (e.g., brand-new breaking claim) and no Tier 3/4-only red flags.

3. Always provide a calibrated `confidence_score` between 0.0 and 1.0, cite the strongest Tier 1/2 sources (or Python result), and explain any lateral reading findings."""


def router_node(state: FactCheckState) -> dict:
    """Route the claim to the appropriate specialized verification pipeline."""
    claim = state["claim"].strip()
    llm = get_fact_check_llm(
        groq_api_key=state.get("groq_api_key"),
        model_name=state.get("model_name"),
        temperature=0,
    )
    structured_llm = llm.with_structured_output(ClaimRoute)
    decision: ClaimRoute = structured_llm.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=f"Claim to verify:\n{claim}"),
        ]
    )
    queries = [q.strip() for q in decision.search_queries if q.strip()][:3] or [claim]
    return {
        "route": decision.route,
        "routing_reason": decision.reasoning,
        "search_queries": queries,
        "math_expression": decision.math_expression.strip(),
        "source_domain_to_audit": decision.source_domain_to_audit.strip(),
    }


def investigate_node(state: FactCheckState) -> dict:
    """Execute specialized tools, score domains, and perform lateral reading."""
    route = state.get("route", "general_claim")
    queries = state.get("search_queries") or [state["claim"]]
    tavily_key = resolve_api_key(state.get("tavily_api_key"), "TAVILY_API_KEY")

    evidence_items = []
    math_result: dict = {}
    lateral_notes: list[str] = []
    errors = list(state.get("errors", []))

    # Optional explicit domain audit via Lateral Reading
    audit_domain = state.get("source_domain_to_audit", "")
    if audit_domain:
        tier, tier_label, reason = score_domain(audit_domain)
        rep = lateral_read_domain(audit_domain, tavily_api_key=tavily_key or None)
        lateral_notes.append(
            f"Audited source `{audit_domain}` -> {tier_label} ({reason}). Lateral reading: {rep['reputation_note']}"
        )

    if route == "math_logic":
        math_expr = state.get("math_expression", "")
        math_result = verify_math_logic(math_expr)
        if not math_result.get("evaluated"):
            # Fallback to Wikipedia + Web search if expression couldn't be parsed
            evidence_items.extend(search_wikipedia_wikidata(queries))
            if tavily_key:
                try:
                    evidence_items.extend(search_web_scored(queries, tavily_api_key=tavily_key))
                except Exception as exc:
                    errors.append(f"Web search error: {exc}")

    elif route == "science_medical":
        evidence_items.extend(search_semantic_scholar(queries))
        evidence_items.extend(search_pubmed(queries))
        evidence_items.extend(search_wikipedia_wikidata(queries))
        if tavily_key:
            try:
                evidence_items.extend(search_fact_checks(queries, tavily_api_key=tavily_key))
            except Exception as exc:
                errors.append(f"Fact-check search error: {exc}")

    elif route == "history_general":
        evidence_items.extend(search_wikipedia_wikidata(queries))
        if tavily_key:
            try:
                evidence_items.extend(search_fact_checks(queries, tavily_api_key=tavily_key))
            except Exception as exc:
                errors.append(f"Fact-check search error: {exc}")

    elif route == "breaking_news":
        if tavily_key:
            try:
                evidence_items.extend(
                    search_web_scored(queries, tavily_api_key=tavily_key, topic="news", max_results=5)
                )
                evidence_items.extend(search_fact_checks(queries, tavily_api_key=tavily_key))
            except Exception as exc:
                errors.append(f"News search error: {exc}")
        else:
            errors.append("TAVILY_API_KEY is missing; breaking news web search was skipped.")
            evidence_items.extend(search_wikipedia_wikidata(queries))

    else:  # general_claim
        evidence_items.extend(search_wikipedia_wikidata(queries))
        if tavily_key:
            try:
                evidence_items.extend(search_fact_checks(queries, tavily_api_key=tavily_key))
                evidence_items.extend(
                    search_web_scored(queries, tavily_api_key=tavily_key, topic="general", max_results=4)
                )
            except Exception as exc:
                errors.append(f"Web search error: {exc}")
        else:
            errors.append("TAVILY_API_KEY is missing; general web search was skipped.")

    serialized = [item.model_dump() for item in evidence_items]
    tier_counts = compute_tier_counts(serialized)

    # Lateral cross-source check: if zero Tier 1/2 sources were found for non-math claims
    if route != "math_logic" and (tier_counts[1] + tier_counts[2]) == 0 and serialized:
        lateral_notes.append(
            "Cross-source check: Zero Tier 1 or Tier 2 sources corroborated this claim; "
            "it appears only on Tier 3/4 or unverified domains."
        )

    return {
        "evidence": serialized,
        "math_result": math_result,
        "lateral_reading_notes": lateral_notes,
        "tier_counts": tier_counts,
        "errors": errors,
    }


def verdict_node(state: FactCheckState) -> dict:
    """Synthesize the final Myth vs. Fact verdict and enforce the Domain Scoring Rule."""
    claim = state["claim"]
    route = state.get("route", "general_claim")
    evidence = state.get("evidence", [])
    math_result = state.get("math_result", {})
    lateral_notes = state.get("lateral_reading_notes", [])
    gate = evaluate_credibility_gate(evidence, math_result=math_result)

    evidence_lines: list[str] = []
    if math_result:
        evidence_lines.append(f"[Python Math/Logic Evaluator] {math_result}")
    for idx, item in enumerate(evidence, start=1):
        evidence_lines.append(
            f"{idx}. [{item.get('tier_label')}] ({item.get('source_tool')}) "
            f"{item.get('title')} — {item.get('url')}\n"
            f"   Snippet: {item.get('snippet')}\n"
            f"   Reputation: {item.get('reputation_note')}"
        )
    if not evidence_lines:
        evidence_lines.append("No external evidence was retrieved.")

    lateral_block = "\n".join(f"- {n}" for n in lateral_notes) if lateral_notes else "None."

    llm = get_fact_check_llm(
        groq_api_key=state.get("groq_api_key"),
        model_name=state.get("model_name"),
        temperature=0,
    )
    structured_llm = llm.with_structured_output(VerdictOutput)
    output: VerdictOutput = structured_llm.invoke(
        [
            SystemMessage(content=VERDICT_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Claim: {claim}\n"
                    f"Route: {route}\n"
                    f"Credibility Gate Assessment: {gate['rule_note']}\n\n"
                    f"Lateral Reading Notes:\n{lateral_block}\n\n"
                    f"Retrieved Evidence:\n" + "\n".join(evidence_lines)
                )
            ),
        ]
    )

    verdict = output.verdict
    confidence = float(output.confidence_score)
    summary = output.myth_vs_fact_summary
    rule_applied = gate["rule_note"]

    # Deterministic Python enforcement of the Domain Scoring Rule
    if math_result.get("evaluated") and math_result.get("is_boolean"):
        expected = "True" if math_result["result"] else "False"
        verdict = expected
        confidence = max(confidence, 0.98)
        rule_applied = f"Deterministic Python evaluation confirmed claim is {expected}."
    elif verdict == "True" and not gate["has_credible_support"]:
        verdict = "False" if gate.get("obscure_only") else "Unverified"
        confidence = min(confidence, 0.45)
        rule_applied = (
            "Domain Scoring Rule override: Claim cannot be marked True without Tier 1 or Tier 2 support."
        )
        summary = f"{summary}\n\n[Rule Enforcement] {rule_applied}"

    return {
        "verdict": verdict,
        "confidence_score": round(confidence, 2),
        "myth_vs_fact_summary": summary,
        "key_evidence": output.key_evidence,
        "lateral_reading_summary": output.lateral_reading_summary or " ".join(lateral_notes),
        "tier_rule_applied": rule_applied,
    }


def build_fact_check_graph():
    """Compile and return the Myth vs. Fact LangGraph workflow."""
    workflow = StateGraph(FactCheckState)
    workflow.add_node("router", router_node)
    workflow.add_node("investigate", investigate_node)
    workflow.add_node("verdict", verdict_node)

    workflow.set_entry_point("router")
    workflow.add_edge("router", "investigate")
    workflow.add_edge("investigate", "verdict")
    workflow.add_edge("verdict", END)

    return workflow.compile()


def check_claim(
    claim: str,
    groq_api_key: str | None = None,
    tavily_api_key: str | None = None,
    model_name: str | None = None,
) -> dict:
    """Verify a claim end-to-end and return the complete FactCheckState dictionary."""
    graph = build_fact_check_graph()
    initial_state: FactCheckState = {
        "claim": claim,
        "groq_api_key": groq_api_key or "",
        "tavily_api_key": tavily_api_key or "",
        "model_name": model_name or "",
        "errors": [],
    }
    return graph.invoke(initial_state)
