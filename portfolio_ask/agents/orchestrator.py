"""
Orchestrator — routes queries to the right agent/tool.

Query classification is done by keyword heuristics first (cheap, zero LLM cost),
with a fallback to LLM classification for ambiguous queries.

Route map:
  allocation / exposure / weight / sector    → compute_sector_allocation() [typed]
  p&l / profit / loss / gain / return        → compute_pnl() [typed]
  news / affect / impact / risk / this week  → run_news_impact_agent() [typed + multi-step]
  glossary / define / explain / what is      → glossary_answer() [RAG + free text]
  everything else                            → general_rag_answer() [RAG + free text]
"""
from __future__ import annotations
import re
from portfolio_ask.rag.store import VectorStore
from portfolio_ask.agents.portfolio_tools import (
    compute_sector_allocation,
    compute_pnl,
    get_portfolio_summary_text,
    load_portfolio,
)
from portfolio_ask.agents.multi_step import run_news_impact_agent
from portfolio_ask.models.responses import (
    AllocationBreakdown,
    PnLReport,
    NewsImpactReport,
    PortfolioAnswer,
)
from portfolio_ask.llm.ollama_client import generate_text, generate_json

_store: VectorStore | None = None


def _get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


# ─── Query classifier ─────────────────────────────────────────────────────────

_ALLOCATION_RE = re.compile(
    r"\b(allocation|sector|exposure|weight|breakdown|diversif|composition|holdings?)\b", re.I
)
_PNL_RE = re.compile(
    r"\b(p&l|pnl|profit|loss|gain|return|performance|earn|xirr|up|down|unrealized)\b", re.I
)
_NEWS_RE = re.compile(
    r"\b(news|affect|impact|risk|this week|recent|market|sentiment|latest)\b", re.I
)
_GLOSSARY_RE = re.compile(
    r"\b(define|explain|what is|what are|meaning|glossary|term|stcg|ltcg|stt|sip|nav|xirr|ier|aum|sebi|pms|aif|ter|idcw|elss|sgb|nfo|demat)\b",
    re.I,
)


def _classify_query(query: str) -> str:
    """Returns one of: 'allocation', 'pnl', 'news_impact', 'glossary', 'general'"""
    if _NEWS_RE.search(query):
        return "news_impact"
    if _ALLOCATION_RE.search(query):
        return "allocation"
    if _PNL_RE.search(query):
        return "pnl"
    if _GLOSSARY_RE.search(query):
        return "glossary"
    return "general"


# ─── Answer generators ────────────────────────────────────────────────────────

def _general_rag_answer(query: str, store: VectorStore) -> PortfolioAnswer:
    """RAG + free-text answer for general questions."""
    results = store.retrieve(query, top_k=6)
    context = "\n\n---\n".join(
        f"SOURCE: {chunk.source}\n{chunk.text[:600]}"
        for chunk, _ in results
    )
    portfolio_summary = get_portfolio_summary_text()

    system_prompt = """You are a knowledgeable wealth management assistant for an HNI client.
Answer the question based ONLY on the provided context and portfolio data.
Be concise (max 150 words). Do not make up any numbers not in the context.
If the context doesn't contain enough information, say so explicitly."""

    user_prompt = f"""Portfolio overview:
{portfolio_summary}

Relevant context:
{context}

Question: {query}

Answer:"""

    answer = generate_text(system_prompt, user_prompt, max_tokens=512)
    sources = list(dict.fromkeys(chunk.source for chunk, _ in results))

    return PortfolioAnswer(
        answer=answer.strip(),
        sources=sources,
        confidence="medium",
    )


def _glossary_rag_answer(query: str, store: VectorStore) -> PortfolioAnswer:
    """RAG answer prioritizing glossary chunks."""
    # First try glossary-only retrieval
    gloss_results = store.retrieve(query, top_k=3, chunk_type_filter="glossary")
    general_results = store.retrieve(query, top_k=3)

    # Merge, deduplicate by source
    seen = set()
    merged = []
    for chunk, score in gloss_results + general_results:
        if chunk.source not in seen:
            merged.append((chunk, score))
            seen.add(chunk.source)

    context = "\n\n---\n".join(
        f"SOURCE: {chunk.source}\n{chunk.text[:700]}"
        for chunk, _ in merged[:5]
    )

    system_prompt = """You are a wealth management expert. Explain the term or concept clearly and concisely.
Use only information from the provided glossary/context. 
Include any India-specific regulatory nuances that are relevant.
Max 200 words."""

    user_prompt = f"""Context:
{context}

Question: {query}

Explanation:"""

    answer = generate_text(system_prompt, user_prompt, max_tokens=512)
    sources = [chunk.source for chunk, _ in merged[:5]]

    return PortfolioAnswer(
        answer=answer.strip(),
        sources=sources,
        confidence="high" if gloss_results else "medium",
    )


def _pnl_answer(query: str, store: VectorStore) -> PnLReport | PortfolioAnswer:
    """
    Extracts ticker from query if present, then uses portfolio tool.
    The LLM only narrates; arithmetic is always done in Python.
    """
    portfolio = load_portfolio()
    # Try to find a ticker mention in the query
    query_upper = query.upper()
    matched_ticker = None
    for h in portfolio.holdings:
        if h.ticker.upper() in query_upper or h.name.upper().split()[0] in query_upper:
            matched_ticker = h.ticker
            break

    pnl_report = compute_pnl(matched_ticker)

    # If the user asked for a single ticker, also get some news context
    if matched_ticker:
        news_results = store.retrieve(
            f"news about {matched_ticker}", top_k=3, chunk_type_filter="news"
        )
        news_context = "\n\n".join(
            f"SOURCE: {c.source}\n{c.text[:400]}" for c, _ in news_results
        )
        system_prompt = """You are a wealth analyst. Summarize the P&L for this holding and relate it to recent news.
Keep it under 100 words. Stick to the numbers provided."""
        user_prompt = f"""P&L data:
{pnl_report.model_dump_json(indent=2)}

Recent news:
{news_context}

Brief analysis:"""
        narrative = generate_text(system_prompt, user_prompt, max_tokens=256)
        # Return the typed PnLReport (the primary structured output)
        return pnl_report

    return pnl_report


# ─── Main orchestrator ────────────────────────────────────────────────────────

class Orchestrator:
    def __init__(self):
        self._store = _get_store()

    def answer(
        self,
        query: str,
        structured_mode: str | None = None,
    ) -> AllocationBreakdown | PnLReport | NewsImpactReport | PortfolioAnswer:
        """
        Route query to appropriate agent and return typed response.

        structured_mode can force: 'allocation' or 'news_impact'
        """
        route = structured_mode or _classify_query(query)

        if route == "allocation":
            return compute_sector_allocation()

        elif route == "pnl":
            return _pnl_answer(query, self._store)

        elif route == "news_impact":
            return run_news_impact_agent(query, self._store)

        elif route == "glossary":
            return _glossary_rag_answer(query, self._store)

        else:
            return _general_rag_answer(query, self._store)
