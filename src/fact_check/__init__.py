"""Myth vs. Fact multi-tool fact-checking agent package."""

from src.fact_check.agent import build_fact_check_graph, check_claim

__all__ = ["build_fact_check_graph", "check_claim"]
