"""Specialized verification tools for the Myth vs. Fact agent."""

import ast
import math
import operator
import re
import requests

from src.config import get_tavily_client
from src.fact_check.domain_scorer import (
    TIER_LABELS,
    extract_domain,
    lateral_read_domain,
    score_domain,
)
from src.fact_check.schemas import EvidenceItem

_HTTP_HEADERS = {
    "User-Agent": "MythVsFactAgent/1.0 (https://github.com/mas-25552/correcting_documents_multi-agent)"
}

_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_SAFE_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": math.factorial,
}

_SAFE_CONSTS = {
    "pi": math.pi,
    "e": math.e,
    "True": True,
    "False": False,
}


def _eval_ast_node(node: ast.AST):
    """Recursively evaluate an allowlisted Python AST node."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise ValueError(f"Unknown identifier: {node.id}")
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return _SAFE_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return _SAFE_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BoolOp):
        vals = [_eval_ast_node(v) for v in node.values]
        if isinstance(node.op, ast.And):
            return all(vals)
        if isinstance(node.op, ast.Or):
            return any(vals)
    if isinstance(node, ast.Compare):
        left = _eval_ast_node(node.left)
        for op, comp in zip(node.ops, node.comparators):
            if type(op) not in _SAFE_CMP_OPS:
                raise ValueError(f"Unsupported comparison: {type(op).__name__}")
            right = _eval_ast_node(comp)
            if isinstance(left, float) or isinstance(right, float):
                if type(op) is ast.Eq and math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9):
                    left = right
                    continue
            if not _SAFE_CMP_OPS[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id not in _SAFE_FUNCS or node.keywords:
            raise ValueError(f"Disallowed function call: {node.func.id}")
        args = [_eval_ast_node(arg) for arg in node.args]
        return _SAFE_FUNCS[node.func.id](*args)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_ast_node(elt) for elt in node.elts]
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def verify_math_logic(expression: str) -> dict:
    """Safely evaluate a math or logic expression using an allowlisted AST evaluator."""
    expr = (expression or "").strip()
    if not expr:
        return {"evaluated": False, "expression": "", "error": "Empty expression."}

    # Normalize single '=' to '==' when not part of <=, >=, !=, ==
    normalized = re.sub(r"(?<![<>!=])=(?!=)", "==", expr)
    normalized = normalized.replace("^", "**")

    try:
        tree = ast.parse(normalized, mode="eval")
        result = _eval_ast_node(tree)
        return {
            "evaluated": True,
            "expression": normalized,
            "result": result,
            "is_boolean": isinstance(result, bool),
            "summary": f"Python evaluated `{normalized}` -> `{result}`.",
        }
    except Exception as exc:
        return {
            "evaluated": False,
            "expression": normalized,
            "error": str(exc),
        }


def search_wikipedia_wikidata(queries: list[str]) -> list[EvidenceItem]:
    """Query Wikipedia and Wikidata APIs for baseline general/historical facts (Tier 1)."""
    items: list[EvidenceItem] = []
    seen_urls: set[str] = set()

    for query in queries[:2]:
        if not query.strip():
            continue
        # Wikipedia search + intro extract
        try:
            resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "srlimit": 2,
                },
                headers=_HTTP_HEADERS,
                timeout=8,
            )
            if resp.ok:
                for hit in resp.json().get("query", {}).get("search", []):
                    title = hit.get("title", "")
                    page_id = hit.get("pageid")
                    url = f"https://en.wikipedia.org/?curid={page_id}" if page_id else "https://en.wikipedia.org"
                    if url in seen_urls:
                        continue
                    seen_urls.add(url)

                    extract = ""
                    if page_id:
                        ext_resp = requests.get(
                            "https://en.wikipedia.org/w/api.php",
                            params={
                                "action": "query",
                                "prop": "extracts",
                                "exintro": 1,
                                "explaintext": 1,
                                "pageids": page_id,
                                "format": "json",
                            },
                            headers=_HTTP_HEADERS,
                            timeout=8,
                        )
                        if ext_resp.ok:
                            pages = ext_resp.json().get("query", {}).get("pages", {})
                            extract = pages.get(str(page_id), {}).get("extract", "")

                    snippet = (extract or hit.get("snippet", "")).replace('<span class="searchmatch">', "").replace("</span>", "")
                    tier, tier_label, note = score_domain(url)
                    items.append(
                        EvidenceItem(
                            source_tool="wikipedia_api",
                            title=f"Wikipedia: {title}",
                            url=url,
                            domain="en.wikipedia.org",
                            tier=tier,
                            tier_label=tier_label,
                            snippet=snippet[:700],
                            reputation_note=note,
                        )
                    )
        except Exception:
            pass

        # Wikidata entity search
        try:
            wd_resp = requests.get(
                "https://www.wikidata.org/w/api.php",
                params={
                    "action": "wbsearchentities",
                    "search": query,
                    "language": "en",
                    "format": "json",
                    "limit": 2,
                },
                headers=_HTTP_HEADERS,
                timeout=8,
            )
            if wd_resp.ok:
                for ent in wd_resp.json().get("search", []):
                    url = f"https:{ent.get('url', '')}" if ent.get("url", "").startswith("//") else ent.get("concepturi", "")
                    if not url or url in seen_urls:
                        continue
                    seen_urls.add(url)
                    label = ent.get("label", "")
                    desc = ent.get("description", "")
                    if desc:
                        items.append(
                            EvidenceItem(
                                source_tool="wikidata_api",
                                title=f"Wikidata: {label}",
                                url=url,
                                domain="wikidata.org",
                                tier=1,
                                tier_label=TIER_LABELS[1],
                                snippet=desc,
                                reputation_note="Structured human-curated Wikidata knowledge base.",
                            )
                        )
        except Exception:
            pass

    return items


def search_semantic_scholar(queries: list[str]) -> list[EvidenceItem]:
    """Query Semantic Scholar Graph API for peer-reviewed scientific literature."""
    items: list[EvidenceItem] = []
    seen_urls: set[str] = set()

    for query in queries[:2]:
        if not query.strip():
            continue
        try:
            resp = requests.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                params={
                    "query": query,
                    "limit": 3,
                    "fields": "title,abstract,year,venue,citationCount,url",
                },
                headers=_HTTP_HEADERS,
                timeout=10,
            )
            if not resp.ok:
                continue
            for paper in resp.json().get("data", []):
                url = paper.get("url") or "https://www.semanticscholar.org"
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                title = paper.get("title", "Untitled Paper")
                year = paper.get("year", "n.d.")
                venue = paper.get("venue") or "Peer-reviewed / Academic"
                cites = paper.get("citationCount", 0)
                abstract = (paper.get("abstract") or "No abstract available.")[:550]
                items.append(
                    EvidenceItem(
                        source_tool="semantic_scholar_api",
                        title=f"{title} ({year})",
                        url=url,
                        domain=extract_domain(url),
                        tier=2,
                        tier_label=TIER_LABELS[2],
                        snippet=f"[{venue} | Citations: {cites}] {abstract}",
                        reputation_note="Indexed by Semantic Scholar academic literature API.",
                    )
                )
        except Exception:
            pass

    return items


def search_pubmed(queries: list[str]) -> list[EvidenceItem]:
    """Query NCBI PubMed E-utilities for biomedical and health claims (Tier 1)."""
    items: list[EvidenceItem] = []
    for query in queries[:1]:
        if not query.strip():
            continue
        try:
            esearch = requests.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={"db": "pubmed", "term": query, "retmax": 3, "retmode": "json"},
                headers=_HTTP_HEADERS,
                timeout=8,
            )
            if not esearch.ok:
                continue
            ids = esearch.json().get("esearchresult", {}).get("idlist", [])
            if not ids:
                continue
            esummary = requests.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                params={"db": "pubmed", "id": ",".join(ids), "retmode": "json"},
                headers=_HTTP_HEADERS,
                timeout=8,
            )
            if not esummary.ok:
                continue
            result_map = esummary.json().get("result", {})
            for pmid in ids:
                meta = result_map.get(pmid, {})
                title = meta.get("title", f"PubMed Article {pmid}")
                source = meta.get("fulljournalname") or meta.get("source") or "PubMed"
                pubdate = meta.get("pubdate", "")
                url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                items.append(
                    EvidenceItem(
                        source_tool="pubmed_api",
                        title=title,
                        url=url,
                        domain="pubmed.ncbi.nlm.nih.gov",
                        tier=1,
                        tier_label=TIER_LABELS[1],
                        snippet=f"Published in {source} ({pubdate}). PMID: {pmid}.",
                        reputation_note="NIH / NCBI PubMed biomedical literature database (Tier 1).",
                    )
                )
        except Exception:
            pass
    return items


def search_fact_checks(queries: list[str], tavily_api_key: str | None = None) -> list[EvidenceItem]:
    """Search established fact-checking organizations via Tavily."""
    client = get_tavily_client(tavily_api_key)
    items: list[EvidenceItem] = []
    seen_urls: set[str] = set()
    fact_check_domains = [
        "politifact.com",
        "fullfact.org",
        "snopes.com",
        "factcheck.org",
        "reuters.com",
        "apnews.com",
    ]

    for query in queries[:2]:
        if not query.strip():
            continue
        resp = client.search(
            query=query,
            max_results=3,
            search_depth="basic",
            include_domains=fact_check_domains,
        )
        for res in resp.get("results", []):
            url = res.get("url", "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            domain = extract_domain(url)
            tier, tier_label, note = score_domain(url)
            items.append(
                EvidenceItem(
                    source_tool="fact_check_search",
                    title=res.get("title", domain),
                    url=url,
                    domain=domain,
                    tier=tier,
                    tier_label=tier_label,
                    snippet=(res.get("content") or "")[:600],
                    reputation_note=note,
                )
            )
    return items


def search_web_scored(
    queries: list[str],
    tavily_api_key: str | None = None,
    topic: str = "general",
    max_results: int = 4,
    run_lateral_on_unknown: bool = True,
) -> list[EvidenceItem]:
    """Run Tavily web/news search and score every result by domain trust tier."""
    client = get_tavily_client(tavily_api_key)
    items: list[EvidenceItem] = []
    seen_urls: set[str] = set()
    lateral_checked: set[str] = set()

    for query in queries[:2]:
        if not query.strip():
            continue
        resp = client.search(
            query=query,
            max_results=max_results,
            search_depth="basic",
            topic=topic,
        )
        for res in resp.get("results", []):
            url = res.get("url", "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            domain = extract_domain(url)
            tier, tier_label, note = score_domain(url)

            if run_lateral_on_unknown and tier == 3 and domain and domain not in lateral_checked:
                lateral_checked.add(domain)
                rep = lateral_read_domain(domain, tavily_api_key=tavily_api_key)
                if rep.get("downgrade_to_tier4"):
                    tier = 4
                    tier_label = TIER_LABELS[4]
                elif rep.get("elevate_to_tier2"):
                    tier = 2
                    tier_label = TIER_LABELS[2]
                note = f"{note} Lateral reading: {rep.get('reputation_note', '')}"

            items.append(
                EvidenceItem(
                    source_tool="tavily_news_search" if topic == "news" else "tavily_web_search",
                    title=res.get("title", domain),
                    url=url,
                    domain=domain,
                    tier=tier,
                    tier_label=tier_label,
                    snippet=(res.get("content") or "")[:600],
                    reputation_note=note,
                )
            )
    return items
