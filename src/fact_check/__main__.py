"""CLI entrypoint for the Myth vs. Fact agent."""

import argparse
import json
import sys

from src.fact_check.agent import check_claim


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Myth vs. Fact multi-tool fact-checking agent."
    )
    parser.add_argument("claim", help="The claim or statement to fact-check.")
    parser.add_argument(
        "--model",
        default=None,
        help="Optional Groq model override (defaults to HORIZON_LLM_MODEL or openai/gpt-oss-120b).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full structured result as JSON.",
    )
    args = parser.parse_args()

    result = check_claim(args.claim, model_name=args.model)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print(f"\n=== Myth vs. Fact Verdict ===")
    print(f"Claim      : {result.get('claim')}")
    print(f"Route      : {result.get('route')} ({result.get('routing_reason')})")
    print(f"Verdict    : {result.get('verdict')}")
    print(f"Confidence : {int(result.get('confidence_score', 0) * 100)}%")
    print(f"Rule       : {result.get('tier_rule_applied')}")
    print(f"\nSummary:\n{result.get('myth_vs_fact_summary')}")

    if result.get("key_evidence"):
        print("\nKey Evidence:")
        for line in result["key_evidence"]:
            print(f"  - {line}")

    if result.get("lateral_reading_summary"):
        print(f"\nLateral Reading:\n{result['lateral_reading_summary']}")

    if result.get("evidence"):
        print("\nScored Sources:")
        for src in result["evidence"]:
            print(f"  - [{src.get('tier_label')}] {src.get('title')} ({src.get('url')})")

    if result.get("errors"):
        print("\nWarnings:")
        for err in result["errors"]:
            print(f"  ! {err}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
