"""Pydantic schemas and LangGraph state for the Myth vs. Fact agent."""

from typing import Literal, TypedDict
from pydantic import BaseModel, Field

ClaimRouteType = Literal[
    "math_logic",
    "science_medical",
    "history_general",
    "breaking_news",
    "general_claim",
]

TrustTier = Literal[1, 2, 3, 4]

VerdictType = Literal["True", "False", "Misleading / Mixed", "Unverified"]


class ClaimRoute(BaseModel):
    """Structured routing decision for a claim."""

    route: ClaimRouteType = Field(
        description=(
            "Best verification pipeline: 'math_logic' for arithmetic/algebra/logic/data, "
            "'science_medical' for biology/physics/medicine/studies, "
            "'history_general' for historical events/geography/established facts, "
            "'breaking_news' for recent/current events, "
            "'general_claim' for viral claims, websites, quotes, or mixed claims."
        )
    )
    reasoning: str = Field(description="Why this route was selected.")
    search_queries: list[str] = Field(
        default_factory=list,
        description="1-3 concise, neutral search queries to verify the claim.",
    )
    math_expression: str = Field(
        default="",
        description="If route is 'math_logic', a clean Python/SymPy boolean or arithmetic expression representing the claim (e.g., '2 + 2 == 5').",
    )
    source_domain_to_audit: str = Field(
        default="",
        description="If the claim mentions or links a specific website/source, its domain (e.g., 'example.com') for lateral reading.",
    )


class EvidenceItem(BaseModel):
    """A single piece of scored evidence from a specialized tool or web search."""

    source_tool: str
    title: str
    url: str = ""
    domain: str = ""
    tier: TrustTier = 3
    tier_label: str = "Tier 3 (Low Trust)"
    snippet: str = ""
    reputation_note: str = ""


class VerdictOutput(BaseModel):
    """Structured final Myth vs. Fact verdict."""

    verdict: VerdictType = Field(
        description="Final verdict: 'True', 'False', 'Misleading / Mixed', or 'Unverified'."
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0.",
    )
    myth_vs_fact_summary: str = Field(
        description="Clear, concise Myth vs. Fact explanation grounded in the retrieved evidence."
    )
    key_evidence: list[str] = Field(
        default_factory=list,
        description="Bullet points citing the strongest Tier 1/2 evidence (or deterministic Python result).",
    )
    lateral_reading_summary: str = Field(
        default="",
        description="Summary of source reputation checks and cross-source corroboration.",
    )


class FactCheckState(TypedDict, total=False):
    """Shared state passed across the Fact-Check LangGraph nodes."""

    # Inputs
    claim: str
    groq_api_key: str
    tavily_api_key: str
    model_name: str

    # Router outputs
    route: ClaimRouteType
    routing_reason: str
    search_queries: list[str]
    math_expression: str
    source_domain_to_audit: str

    # Investigation outputs
    evidence: list[dict]
    math_result: dict
    lateral_reading_notes: list[str]
    tier_counts: dict[int, int]

    # Final verdict outputs
    verdict: VerdictType
    confidence_score: float
    myth_vs_fact_summary: str
    key_evidence: list[str]
    lateral_reading_summary: str
    tier_rule_applied: str
    errors: list[str]
