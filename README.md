# Myth vs. Fact — Fact-Check Agent

A robust multi-tool **Myth vs. Fact** verification agent built with **LangGraph**, **Groq (`ChatOpenAI` OpenAI-compatible API)**, **Tavily**, **Wikipedia/Wikidata**, **Semantic Scholar**, **PubMed**, and a **safe Python AST math/logic evaluator**.

## Why It Works

Web search finds text, not truth. A single bad blog post can make a myth look like a fact. This agent evaluates **source credibility**, **lateral reputation**, and **specialized knowledge bases** before issuing a verdict with a calibrated confidence score.

```text
Claim
  │
  ▼
[Router Node (LLM)]
  ├── math_logic      ──► Safe Python AST Math & Logic Evaluator
  ├── science_medical ──► Semantic Scholar API + PubMed API + Wikipedia
  ├── history_general ──► Wikipedia & Wikidata APIs + Fact-Check Sites
  ├── breaking_news   ──► Tavily News Search + Domain Scoring
  └── general_claim   ──► Fact-Check Sites + Wikipedia + Tavily Web Search
  │
  ▼
[Lateral Reading & 4-Tier Domain Scoring]
  ├── Tier 1 (High Trust):   .gov, .edu, Wikipedia/Wikidata, PubMed, WHO, NASA
  ├── Tier 2 (Medium Trust): Reuters, AP, BBC, Nature, Lancet, Snopes, PolitiFact, Full Fact
  ├── Tier 3 (Low Trust):    Blogs, forums, social media, unverified domains
  └── Tier 4 (No Trust):     Satire (The Onion, Babylon Bee), known conspiracy/hoax sites
  │
  ▼
[Final Verdict Judge + Deterministic Gate]
  └── Outputs Verdict (True / False / Misleading / Mixed / Unverified) + Confidence Score (0-100%)
```

### Domain Scoring Rule
- A claim is **True** only if supported by **Tier 1 or Tier 2** sources (or verified `True` by Python math/logic).
- A claim is **False** if Tier 1/2 sources refute it, Python evaluates it as `False`, or no credible Tier 1/2 sources exist for a claim appearing only on Tier 3/4 sites.

## Quickstart

1. **Create a virtual environment & install dependencies**:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Configure `.env`**:
   ```bash
   cp .env.example .env
   ```
   Set `GROQ_API_KEY` and `TAVILY_API_KEY` (or enter them in the Streamlit sidebar). Optionally set `HORIZON_LLM_MODEL` (defaults to `openai/gpt-oss-120b`).

3. **Run the Streamlit UI**:
   ```bash
   streamlit run app.py
   ```

4. **Or run via CLI**:
   ```bash
   python -m src.fact_check "Is 2+2=5?"
   python -m src.fact_check "Vaccines cause autism" --json
   ```

## Running Tests

```bash
python -m unittest discover -s tests -v
```
