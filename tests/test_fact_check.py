"""Unit tests for the Myth vs. Fact agent, domain scorer, and config helpers."""

import os
import unittest
from unittest.mock import MagicMock, patch

from src.config import get_fact_check_llm, get_tavily_client
from src.fact_check.agent import verdict_node
from src.fact_check.domain_scorer import (
    compute_tier_counts,
    evaluate_credibility_gate,
    extract_domain,
    score_domain,
)
from src.fact_check.schemas import VerdictOutput
from src.fact_check.tools import verify_math_logic


class TestConfig(unittest.TestCase):
    def test_missing_groq_key_raises(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            with self.assertRaises(RuntimeError) as ctx:
                get_fact_check_llm("")
            self.assertIn("GROQ_API_KEY", str(ctx.exception))

    def test_missing_tavily_key_raises(self):
        with patch.dict(os.environ, {"TAVILY_API_KEY": ""}, clear=False):
            with self.assertRaises(RuntimeError) as ctx:
                get_tavily_client("")
            self.assertIn("TAVILY_API_KEY", str(ctx.exception))

    def test_fact_check_llm_uses_groq_openai_endpoint(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_123"}, clear=False):
            llm = get_fact_check_llm()
            self.assertEqual(llm.model_name, "openai/gpt-oss-120b")
            self.assertEqual(str(llm.openai_api_base), "https://api.groq.com/openai/v1")
            self.assertEqual(llm.temperature, 0)


class TestDomainScorer(unittest.TestCase):
    def test_extract_domain(self):
        self.assertEqual(extract_domain("https://www.NASA.gov/mission"), "nasa.gov")
        self.assertEqual(extract_domain("en.wikipedia.org/wiki/Moon"), "en.wikipedia.org")

    def test_tier_scoring(self):
        self.assertEqual(score_domain("https://www.cdc.gov/flu")[0], 1)
        self.assertEqual(score_domain("https://web.mit.edu/research")[0], 1)
        self.assertEqual(score_domain("https://en.wikipedia.org/wiki/Earth")[0], 1)
        self.assertEqual(score_domain("https://www.reuters.com/world")[0], 2)
        self.assertEqual(score_domain("https://www.nature.com/articles/123")[0], 2)
        self.assertEqual(score_domain("https://www.politifact.com/factchecks/1")[0], 2)
        self.assertEqual(score_domain("https://www.reddit.com/r/science")[0], 3)
        self.assertEqual(score_domain("https://random-obscure-blog.xyz/post")[0], 3)
        self.assertEqual(score_domain("https://www.theonion.com/news")[0], 4)
        self.assertEqual(score_domain("https://www.infowars.com/story")[0], 4)

    def test_credibility_gate_rejects_obscure_only(self):
        evidence = [
            {"domain": "random-blog.xyz", "tier": 3},
            {"domain": "theonion.com", "tier": 4},
        ]
        counts = compute_tier_counts(evidence)
        self.assertEqual(counts, {1: 0, 2: 0, 3: 1, 4: 1})
        gate = evaluate_credibility_gate(evidence)
        self.assertFalse(gate["has_credible_support"])
        self.assertTrue(gate["obscure_only"])


class TestMathLogicTool(unittest.TestCase):
    def test_false_equation(self):
        res = verify_math_logic("2 + 2 = 5")
        self.assertTrue(res["evaluated"])
        self.assertTrue(res["is_boolean"])
        self.assertFalse(res["result"])

    def test_true_equation(self):
        res = verify_math_logic("sqrt(144) == 12")
        self.assertTrue(res["evaluated"])
        self.assertTrue(res["result"])

    def test_unsafe_code_blocked(self):
        res = verify_math_logic("__import__('os').system('echo pwned')")
        self.assertFalse(res["evaluated"])


class TestVerdictGuardrails(unittest.TestCase):
    @patch("src.fact_check.agent.get_fact_check_llm")
    def test_verdict_node_blocks_true_without_tier1_or_2(self, mock_get_llm):
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = VerdictOutput(
            verdict="True",
            confidence_score=0.90,
            myth_vs_fact_summary="A blog claimed it is true.",
            key_evidence=["random-blog.xyz"],
            lateral_reading_summary="Only one blog found.",
        )
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm

        state = {
            "claim": "Moon is made of green cheese",
            "route": "general_claim",
            "evidence": [
                {
                    "source_tool": "tavily_web_search",
                    "title": "Cheese Moon",
                    "url": "https://random-blog.xyz/cheese",
                    "domain": "random-blog.xyz",
                    "tier": 3,
                    "tier_label": "Tier 3 (Low Trust)",
                    "snippet": "Moon is cheese.",
                    "reputation_note": "Unverified domain.",
                }
            ],
            "math_result": {},
            "lateral_reading_notes": [],
        }
        out = verdict_node(state)
        self.assertEqual(out["verdict"], "False")
        self.assertLessEqual(out["confidence_score"], 0.45)
        self.assertIn("Domain Scoring Rule override", out["tier_rule_applied"])

    @patch("src.fact_check.agent.get_fact_check_llm")
    def test_verdict_node_enforces_deterministic_math(self, mock_get_llm):
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = VerdictOutput(
            verdict="False",
            confidence_score=0.80,
            myth_vs_fact_summary="2 + 2 equals 4, not 5.",
            key_evidence=["Python evaluated 2 + 2 == 5 -> False"],
            lateral_reading_summary="",
        )
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm

        state = {
            "claim": "Is 2+2=5?",
            "route": "math_logic",
            "evidence": [],
            "math_result": {"evaluated": True, "is_boolean": True, "result": False},
            "lateral_reading_notes": [],
        }
        out = verdict_node(state)
        self.assertEqual(out["verdict"], "False")
        self.assertGreaterEqual(out["confidence_score"], 0.98)


if __name__ == "__main__":
    unittest.main()
