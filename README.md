# Ask Your Portfolio 🏦

> **BYLD Wealth — AI/ML Engineer Intern Take-Home Assignment**  
> Variant C — Multi-Step Agent  
> Candidate: [Your Name]

A Python CLI RAG system where an HNI client asks natural-language questions about their holdings and recent market news, and gets back grounded, cited answers. Variant C implements a full 4-step agentic pipeline for news-impact analysis.

---

## Quick Start (Reviewer Instructions)

```bash
# 1. Clone and enter the repo
git clone <your-repo-url>
cd portfolio-ask

# 2. Copy .env and configure your Ollama model
cp .env.example .env
# Edit .env to match your local model (default: OLLAMA_MODEL=qwen3:8b)

# 3. One-command setup (installs deps + builds FAISS index)
make setup

# 4. Run a query
make run QUERY="what news is most likely to affect my portfolio this week?"

# 5. Run the eval harness
make eval
```

**Expected setup time:** 5–8 minutes on a clean environment (MiniLM model download ~80MB).  
**API cost:** $0.00 — Fully local execution via Ollama.

---

## Architecture

```
User Query
    │
    ▼
Orchestrator (keyword-based routing, zero LLM cost for routing)
    │
    ├── ALLOCATION → compute_sector_allocation() [pure Python, FAISS portfolio chunks]
    │                 → AllocationBreakdown (typed Pydantic)
    │
    ├── P&L       → compute_pnl() [pure Python arithmetic]
    │                 → PnLReport (typed Pydantic)
    │
    ├── NEWS/AGENT → Multi-Step Agent (Variant C)
    │                 Step 1: RETRIEVE  — FAISS top-15 news chunks
    │                 Step 2: CROSS-REF — intersect with portfolio tickers
    │                 Step 3: RANK      — Ollama LLM scores impact + sentiment
    │                 Step 4: RETURN    — NewsImpactReport (typed Pydantic)
    │
    ├── GLOSSARY  → RAG + Ollama LLM free-text with glossary priority
    │                 → PortfolioAnswer with sources
    │
    └── GENERAL   → RAG + Ollama LLM free-text
                     → PortfolioAnswer with sources
```

### Key Design Decisions

1. **No LLM arithmetic** — all numbers (P&L, weights, portfolio values) come from Python computations on `portfolio.json`. The LLM only narrates. This eliminates a whole category of hallucination.

2. **Retrieval = FAISS + MiniLM-L6-v2** — 384-dim cosine similarity, ~50 chunks, IndexFlatIP (brute-force). No HNSW because brute-force is exact and faster for N < 1000.

3. **Routing is keyword-based, not LLM-based** — routing costs zero API tokens. Regex patterns are fast, deterministic, and explicit. The tradeoff: ambiguous queries may be misclassified (see "Where the system breaks").

4. **Robust JSON mode** — We instruct the local Ollama model to output strict JSON and enforce robust parsing (stripping code fences, extracting nested objects) rather than relying on regex scraping. This accommodates the idiosyncrasies of smaller local models.

5. **Variant C weighted_risk_score** — the LLM provides `impact_score` (0-1) and we provide `exposure_weight_pct` from Python. We then **recompute** `weighted_risk_score = impact_score × (weight/100)` in Python — never trusting the LLM's arithmetic.

---

## Tech Stack

| Component | Choice | Reason |
|-----------|--------|--------|
| LLM | Local Ollama (`qwen3:8b` or `llama3`) | Free, private, fully local execution |
| Embeddings | `all-MiniLM-L6-v2` (80MB) | CPU-fast, zero cost, offline-capable |
| Vector DB | FAISS (in-process) | No server, no config, exact search |
| Structured output | Pydantic v2 + strict JSON prompting | No regex scraping |
| Dependency management | `requirements.txt` + pip | Universal, zero config |
| CLI display | `rich` | Beautiful terminal tables with no extra dependencies |

---

## Data

**`data/portfolio.json`** — 15 holdings for HNI client "Arjun Mehta":
- Large-cap equity: RELIANCE, HDFCBANK, INFY, TCS, WIPRO, SBIN, ONGC, BHARTIARTL
- Mid-cap equity: TATAPOWER, IRFC, ZOMATO, TATAMOTOR (only loss-making holding — intentional edge case)
- ETF: NIFTYBEES (Nifty 50 index)
- Mutual fund: MIARAE_LC (Mirae Asset Large Cap)
- Bond: SGB_2028 (Sovereign Gold Bond — tests tax-exempt LTCG case)

**`data/news/`** — 23 articles spanning Oct 2024–Apr 2025:
- Portfolio tickers covered: RELIANCE (×2), INFY (×2 — contrasting articles!), ZOMATO (×2 — contrasting), TCS, WIPRO, HDFCBANK, SBIN, BHARTIARTL, TATAPOWER, IRFC, ONGC, TATAMOTOR, SGB_2028, NIFTYBEES
- Non-portfolio tickers: BAJFINANCE, ADANIPORTS (for retrieval discrimination testing)
- Macro news: RBI rate hold, Budget 2025, FII outflows, US tariff threat

**`data/glossary.md`** — 18 wealth-tech terms: STT, LTCG, STCG, NFO, SIP, XIRR, AUM, SEBI, PMS, AIF, TER, NAV, IDCW, Demat, T+1, SGB, ELSS, Lock-in Period

---

## Structured Outputs (Pydantic)

Two query types return typed Pydantic models, not free text:

### 1. `AllocationBreakdown`
```
make run QUERY="what is my sector allocation?"
```
Returns: `{total_portfolio_value_inr, breakdown: [{sector, weight_pct, holdings, market_value_inr}], sources}`

### 2. `NewsImpactReport` (Variant C)
```
make run QUERY="what news is most likely to affect my portfolio this week?"
```
Returns: `{ranked_items: [{ticker, sentiment, impact_score, exposure_weight_pct, weighted_risk_score, rationale, source_article}], reasoning_trace, non_portfolio_news_filtered, sources}`

---

## Variant C — Multi-Step Agent Details

The 4-step pipeline for news-impact queries:

```
STEP 1 [RETRIEVE]  : Embed query → FAISS → top-15 news chunks
STEP 2 [CROSS-REF] : Intersect news tickers with portfolio tickers
                     Track non-portfolio tickers (filtered out)
STEP 3 [RANK]      : Ollama LLM scores impact_score + sentiment per article
                     Python recomputes weighted_risk_score (no LLM arithmetic)
STEP 4 [RETURN]    : Pydantic validation → NewsImpactReport
                     Sort by weighted_risk_score descending
```

The reasoning trace is logged at each step and:
- Displayed in the CLI output
- Saved to `evals/traces/<case_id>_trace.yaml` during eval runs

---

## Eval Harness

```bash
make eval
```

5 test cases in `evals/cases.yaml`:

| ID | Name | Route | What it tests |
|----|------|-------|---------------|
| tc01 | Tech sector exposure | allocation | Structured AllocationBreakdown; IT weight > 15% |
| tc02 | News impact agent | news_impact | Variant C; all 4 STEP labels in trace; tickers in report |
| tc03 | RELIANCE P&L | pnl | Correct numeric values from portfolio.json |
| tc04 | XIRR definition | glossary | Glossary retrieval; glossary.md cited |
| tc05 | SGB tax benefit | general | SGB-specific retrieval; LTCG exemption mentioned |

Failures are printed with which expected facts are missing. Exit code 1 on failure, 0 on all-pass.

Reasoning traces for tc02 are saved to `evals/traces/tc02_trace.yaml`.

---

## Where the System Breaks (Trade-off Articulation)

1. **Keyword router is fragile** — "What is my Reliance exposure to news?" would route to `news_impact` not `pnl` because "news" matches first. A production system would use an LLM classifier (with caching) for this.

2. **MiniLM embeddings miss semantic synonyms** — "return on investment" doesn't retrieve "P&L" chunks well. An LLM-based embedding (like `text-embedding-004`) would handle this better at the cost of API calls.

3. **23 chunks is tiny** — the retrieval is good but the test set is small. With real HNI data (10,000+ documents), we'd need IVF or HNSW partitioning, re-ranking (cross-encoder), and hybrid search (BM25 + dense).

4. **No conversation memory** — follow-up questions like "and what about the bond?" after an allocation query lose context. A real system needs a session store.

5. **Smaller local models can struggle with strict JSON formats** — we handle this with forgiving JSON parsing (extracting dicts from raw text and handling missing arrays), but a production system might prefer OpenAI/Claude's strict structured outputs.
6. **Static portfolio prices** — `current_price` in `portfolio.json` is a snapshot. A live system would fetch real-time prices from NSE/BSE API or a market data provider.

---

## What I'd Do With 2 More Days

1. **Hybrid retrieval** — combine FAISS dense retrieval with BM25 (sparse) using Reciprocal Rank Fusion. This would dramatically improve recall for ticker-specific queries where the embedding miss synonyms.

2. **Cross-encoder re-ranking** — add a `cross-encoder/ms-marco-MiniLM-L-6-v2` re-ranker as a second pass after FAISS retrieval. Significant quality improvement for the top-3 results.

3. **Conversation state** — add a Redis/SQLite session store so the CLI maintains context across follow-up questions within a session.

4. **Live price integration** — integrate `yfinance` or the NSE India API for real-time price fetching so P&L numbers are always current.

5. **Sharper eval harness** — add LLM-as-judge evaluation (using an LLM call to rate answer quality 1-5) in addition to the current string-match checks. String matching catches missing facts but can't measure answer quality.

---

## Project Structure

```
portfolio-ask/
├── data/
│   ├── portfolio.json          # 15 HNI holdings
│   ├── news/                   # 23 market news articles
│   └── glossary.md             # 18 wealth-tech terms
├── portfolio_ask/
│   ├── __main__.py             # CLI entrypoint
│   ├── agents/
│   │   ├── orchestrator.py     # Query routing
│   │   ├── multi_step.py       # Variant C: 4-step agent
│   │   └── portfolio_tools.py  # Pure Python computations
│   ├── rag/
│   │   ├── chunker.py          # Text splitting + metadata
│   │   ├── embedder.py         # MiniLM sentence-transformers
│   │   └── store.py            # FAISS index management
│   ├── llm/
│   │   └── ollama_client.py    # Local Ollama REST client
│   ├── models/
│   │   ├── portfolio.py        # Portfolio Pydantic models
│   │   └── responses.py        # Typed response models
│   └── utils/
│       └── display.py          # Rich CLI rendering
├── evals/
│   ├── cases.yaml              # 5 test cases
│   ├── runner.py               # Eval harness
│   └── traces/                 # Auto-generated reasoning traces (git-ignored)
├── .env.example                # API key template
├── .gitignore
├── Makefile
├── requirements.txt
├── README.md
└── AI_LOG.md
```

---

## Dependencies Explained

Every dependency is here because it's necessary:

- `sentence-transformers` — MiniLM-L6-v2 for embeddings (CPU-fast, no API cost)
- `faiss-cpu` — vector similarity search (in-process, no server)
- `pydantic` — typed structured output validation
- `python-dotenv` — .env file loading for API key
- `rich` — beautiful CLI tables and panels
- `PyYAML` — reading `evals/cases.yaml`
- `numpy` — FAISS vector operations

No LangChain, no LlamaIndex — every retrieval step is visible in `portfolio_ask/rag/`.
