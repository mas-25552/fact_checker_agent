"""Domain trust scoring (Tier 1-4) and Lateral Reading reputation checks."""

from urllib.parse import urlparse
import requests

from src.config import get_tavily_client
from src.fact_check.schemas import TrustTier

TIER_LABELS: dict[TrustTier, str] = {
    1: "Tier 1 (High Trust)",
    2: "Tier 2 (Medium Trust)",
    3: "Tier 3 (Low Trust)",
    4: "Tier 4 (No Trust)",
}

TIER_1_DOMAINS: set[str] = {
    "wikipedia.org",
    "wikidata.org",
    "britannica.com",
    "who.int",
    "un.org",
    "unesco.org",
    "europa.eu",
    "nasa.gov",
    "nih.gov",
    "cdc.gov",
    "noaa.gov",
    "semanticscholar.org",
    "ncbi.nlm.nih.gov",
    "pubmed.ncbi.nlm.nih.gov",
    "scholar.google.com",
    "loc.gov",
    "archives.gov",
    "worldbank.org",
    "imf.org",
    "oecd.org",
}

TIER_1_TLD_SUFFIXES: tuple[str, ...] = (
    ".gov",
    ".edu",
    ".mil",
    ".gouv.fr",
    ".gov.uk",
    ".gov.au",
    ".gov.ca",
    ".ac.uk",
    ".edu.au",
)

TIER_2_DOMAINS: set[str] = {
    # Fact-checkers
    "snopes.com",
    "politifact.com",
    "fullfact.org",
    "factcheck.org",
    # Wire services & established news
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "npr.org",
    "pbs.org",
    "nytimes.com",
    "washingtonpost.com",
    "theguardian.com",
    "economist.com",
    "ft.com",
    "wsj.com",
    "bloomberg.com",
    "lemonde.fr",
    "france24.com",
    "dw.com",
    "aljazeera.com",
    "cbc.ca",
    "abcnews.go.com",
    "cbsnews.com",
    "nbcnews.com",
    # Scientific journals & publishers
    "nature.com",
    "science.org",
    "thelancet.com",
    "nejm.org",
    "bmj.com",
    "jamanetwork.com",
    "cell.com",
    "pnas.org",
    "ieee.org",
    "acm.org",
    "springer.com",
    "sciencedirect.com",
    "wiley.com",
    "arxiv.org",
    "plos.org",
    "oup.com",
    "cambridge.org",
    "mayoclinic.org",
    "clevelandclinic.org",
}

TIER_3_DOMAINS: set[str] = {
    "reddit.com",
    "quora.com",
    "medium.com",
    "substack.com",
    "wordpress.com",
    "blogspot.com",
    "tumblr.com",
    "wikihow.com",
    "yahoo.com",
    "answers.com",
    "facebook.com",
    "x.com",
    "twitter.com",
    "tiktok.com",
    "instagram.com",
    "youtube.com",
    "pinterest.com",
    "linkedin.com",
}

TIER_4_DOMAINS: set[str] = {
    # Satire
    "theonion.com",
    "babylonbee.com",
    "clickhole.com",
    "waterfordwhispersnews.com",
    "duffelblog.com",
    "reductress.com",
    # Known conspiracy / pseudoscience / disinformation
    "infowars.com",
    "naturalnews.com",
    "beforeitsnews.com",
    "worldtruth.tv",
    "newspunch.com",
    "yournewswire.com",
    "collective-evolution.com",
    "globalresearch.ca",
    "thegatewaypundit.com",
}

_HTTP_HEADERS = {"User-Agent": "MythVsFactAgent/1.0 (https://github.com/mas-25552/correcting_documents_multi-agent)"}


def extract_domain(url_or_domain: str) -> str:
    """Extract and normalize the hostname from a URL or bare domain."""
    raw = (url_or_domain or "").strip().lower()
    if not raw:
        return ""
    if "://" not in raw:
        raw = f"https://{raw}"
    parsed = urlparse(raw)
    host = parsed.netloc or parsed.path.split("/")[0]
    host = host.split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    return host


def _matches_domain_set(host: str, domain_set: set[str]) -> bool:
    """Return True if host equals or is a subdomain of any domain in domain_set."""
    return any(host == d or host.endswith(f".{d}") for d in domain_set)


def score_domain(url_or_domain: str) -> tuple[TrustTier, str, str]:
    """Score a URL or domain according to the 4-tier Trust Rule."""
    host = extract_domain(url_or_domain)
    if not host:
        return 4, TIER_LABELS[4], "Missing or invalid domain."

    if _matches_domain_set(host, TIER_4_DOMAINS):
        return 4, TIER_LABELS[4], f"{host} is a known satire or disinformation domain."

    if _matches_domain_set(host, TIER_1_DOMAINS) or any(
        host.endswith(suffix) for suffix in TIER_1_TLD_SUFFIXES
    ):
        return 1, TIER_LABELS[1], f"{host} is a government, academic, or major encyclopedia source."

    if _matches_domain_set(host, TIER_2_DOMAINS):
        return 2, TIER_LABELS[2], f"{host} is an established news, fact-check, or peer-reviewed journal source."

    if _matches_domain_set(host, TIER_3_DOMAINS):
        return 3, TIER_LABELS[3], f"{host} is a blog, forum, or social media platform."

    return 3, TIER_LABELS[3], f"{host} is an unverified/general web domain (defaults to Tier 3 until laterally verified)."


def lateral_read_domain(domain: str, tavily_api_key: str | None = None) -> dict:
    """Perform lateral reading on a domain via Wikipedia and optional Tavily reputation search."""
    host = extract_domain(domain)
    if not host:
        return {
            "domain": "",
            "reputation_note": "No domain provided for lateral reading.",
            "downgrade_to_tier4": False,
            "elevate_to_tier2": False,
        }

    base_tier, _, _ = score_domain(host)
    if base_tier in (1, 2):
        return {
            "domain": host,
            "reputation_note": f"{host} is already a recognized Tier {base_tier} source.",
            "downgrade_to_tier4": False,
            "elevate_to_tier2": False,
        }

    notes: list[str] = []
    downgrade = False
    elevate = False

    # 1. Check Wikipedia for the site's reputation
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": host,
                "format": "json",
                "srlimit": 2,
            },
            headers=_HTTP_HEADERS,
            timeout=6,
        )
        if resp.ok:
            hits = resp.json().get("query", {}).get("search", [])
            for hit in hits:
                snippet = (hit.get("snippet") or "").replace('<span class="searchmatch">', "").replace("</span>", "")
                title = hit.get("title", "")
                notes.append(f"Wikipedia ({title}): {snippet}")
                lowered = f"{title} {snippet}".lower()
                if any(k in lowered for k in ("satire", "satirical", "conspiracy", "fake news", "hoax", "disinformation", "pseudoscience")):
                    downgrade = True
                elif any(k in lowered for k in ("peer-reviewed", "newspaper of record", "news agency", "academic journal")):
                    elevate = True
    except Exception as exc:
        notes.append(f"Wikipedia reputation lookup skipped ({exc}).")

    # 2. Optional Tavily lateral search if key is available
    try:
        client = get_tavily_client(tavily_api_key)
        res = client.search(
            query=f'"{host}" reliability credibility OR satire OR "fact check"',
            max_results=2,
            search_depth="basic",
        )
        for item in res.get("results", []):
            item_domain = extract_domain(item.get("url", ""))
            item_tier, _, _ = score_domain(item_domain)
            if item_tier in (1, 2):
                content = (item.get("content") or "")[:240]
                notes.append(f"Lateral ({item_domain}, Tier {item_tier}): {content}")
                lowered = content.lower()
                if any(k in lowered for k in ("satire", "conspiracy", "unreliable", "pseudoscience", "falsehood", "fabricated")):
                    downgrade = True
    except RuntimeError:
        pass
    except Exception as exc:
        notes.append(f"Tavily lateral lookup skipped ({exc}).")

    if not notes:
        notes.append(f"No established Wikipedia or Tier 1/2 reputation profile found for {host}.")

    return {
        "domain": host,
        "reputation_note": " | ".join(notes),
        "downgrade_to_tier4": downgrade,
        "elevate_to_tier2": elevate and not downgrade,
    }


def compute_tier_counts(evidence: list[dict]) -> dict[int, int]:
    """Count evidence items per trust tier (1-4)."""
    counts: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0}
    for item in evidence:
        tier = int(item.get("tier", 3))
        if tier in counts:
            counts[tier] += 1
    return counts


def evaluate_credibility_gate(evidence: list[dict], math_result: dict | None = None) -> dict:
    """Summarize Tier 1/2 availability and single-obscure-source warnings."""
    if math_result and math_result.get("evaluated"):
        return {
            "has_credible_support": True,
            "credible_count": 1,
            "obscure_only": False,
            "rule_note": "Deterministic Python math/logic verification succeeded.",
        }

    counts = compute_tier_counts(evidence)
    credible_count = counts[1] + counts[2]
    low_count = counts[3] + counts[4]
    unique_domains = {item.get("domain", "") for item in evidence if item.get("domain")}

    obscure_only = credible_count == 0 and low_count > 0
    single_source_warning = len(unique_domains) <= 1 and credible_count == 0 and len(evidence) > 0

    if credible_count > 0:
        rule_note = (
            f"Found {counts[1]} Tier 1 and {counts[2]} Tier 2 source(s). "
            "Verdict may be True only if these credible sources support the claim."
        )
    elif obscure_only:
        rule_note = (
            "Zero Tier 1/2 sources found; claim only appears on Tier 3/4 or unverified sites. "
            "Per Domain Scoring Rule, treat as False or Unverified (never True)."
        )
    else:
        rule_note = "No sources retrieved."

    return {
        "has_credible_support": credible_count > 0,
        "credible_count": credible_count,
        "obscure_only": obscure_only,
        "single_source_warning": single_source_warning,
        "rule_note": rule_note,
    }
