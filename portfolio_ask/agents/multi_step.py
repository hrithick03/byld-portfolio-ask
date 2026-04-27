"""
Variant C — Multi-Step Agent Pipeline

Question: "what news is most likely to affect my portfolio this week?"

The agent executes 4 explicit steps with a logged reasoning trace:

  STEP 1: RETRIEVE  — embed query → top-15 news chunks from FAISS
  STEP 2: CROSS-REF — intersect news tickers with portfolio tickers
  STEP 3: RANK      — LLM scores each relevant news item (impact_score, sentiment)
                       weighted by portfolio exposure → weighted_risk_score
  STEP 4: RETURN    — typed NewsImpactReport with per-item rationale

Design decisions:
- Steps 1 and 2 are pure Python (no LLM cost). LLM is only called in Step 3.
- We explicitly log the reasoning trace at each step for auditability.
- The LLM is given a strict JSON schema to fill in; no free-form narrative.
- Non-portfolio tickers found in news are tracked and reported transparently.
"""
from __future__ import annotations
import json
from datetime import date

from portfolio_ask.rag.store import VectorStore
from portfolio_ask.rag.chunker import Chunk
from portfolio_ask.agents.portfolio_tools import (
    get_portfolio_tickers,
    load_portfolio,
)
from portfolio_ask.models.responses import NewsImpactItem, NewsImpactReport
from portfolio_ask.llm.ollama_client import generate_json


def run_news_impact_agent(
    query: str,
    store: VectorStore,
    top_news_k: int = 15,
) -> NewsImpactReport:
    """
    Runs the 4-step multi-step agent for news impact analysis.
    Returns a fully-typed NewsImpactReport with reasoning trace.
    """
    trace: list[str] = []

    # ─── STEP 1: RETRIEVE ────────────────────────────────────────────────────
    trace.append(f"STEP 1 [RETRIEVE]: Embedding query and retrieving top-{top_news_k} news chunks from FAISS")
    news_results: list[tuple[Chunk, float]] = store.retrieve_news_only(query, top_k=top_news_k)
    trace.append(f"  → Retrieved {len(news_results)} news chunks")
    for chunk, score in news_results[:5]:
        trace.append(f"    • {chunk.source} (score={score:.3f}, tickers={chunk.tickers})")

    # ─── STEP 2: CROSS-REFERENCE ─────────────────────────────────────────────
    trace.append("STEP 2 [CROSS-REF]: Intersecting news tickers with portfolio holdings")
    portfolio_tickers = get_portfolio_tickers()
    portfolio = load_portfolio()

    # Map ticker → (holding name, portfolio weight)
    total_mv = portfolio.total_market_value
    ticker_to_holding = {}
    for h in portfolio.holdings:
        ticker_to_holding[h.ticker.upper()] = {
            "name": h.name,
            "sector": h.sector,
            "weight_pct": round((h.market_value / total_mv) * 100, 2),
        }

    # Find which news chunks reference portfolio tickers
    relevant_chunks: list[tuple[Chunk, float, list[str]]] = []
    non_portfolio_tickers: set[str] = set()

    for chunk, score in news_results:
        portfolio_tickers_in_chunk = [t for t in chunk.tickers if t.upper() in portfolio_tickers]
        other_tickers = [t for t in chunk.tickers if t.upper() not in portfolio_tickers]
        non_portfolio_tickers.update(other_tickers)

        if portfolio_tickers_in_chunk:
            relevant_chunks.append((chunk, score, portfolio_tickers_in_chunk))
        # Also include high-scoring macro news (macro articles may have no tickers
        # but still affect the portfolio)
        elif score > 0.55 and len(chunk.tickers) == 0:
            relevant_chunks.append((chunk, score, []))

    trace.append(f"  → {len(relevant_chunks)} news chunks reference portfolio tickers")
    trace.append(f"  → Portfolio tickers found in news: "
                 f"{sorted(set(t for _, _, ts in relevant_chunks for t in ts))}")
    trace.append(f"  → Non-portfolio tickers filtered out: {sorted(non_portfolio_tickers)}")

    if not relevant_chunks:
        trace.append("  → No portfolio-relevant news found; returning empty report")
        return NewsImpactReport(
            query_date=str(date.today()),
            ranked_items=[],
            non_portfolio_news_filtered=sorted(non_portfolio_tickers),
            reasoning_trace=trace,
            sources=[c.source for c, _, _ in news_results[:3]],
        )

    # ─── STEP 3: RANK via LLM ────────────────────────────────────────────────
    trace.append("STEP 3 [RANK]: Asking LLM to score impact and sentiment per news item")

    # Build the context for the LLM — only relevant chunks
    news_context = "\n\n---\n".join(
        f"SOURCE: {chunk.source}\nTICKERS: {', '.join(portfolio_tickers_in_chunk) or 'macro'}\n\n{chunk.text[:800]}"
        for chunk, _, portfolio_tickers_in_chunk in relevant_chunks[:8]
    )

    portfolio_context = "\n".join(
        f"  {ticker}: {info['name']} | Sector: {info['sector']} | Portfolio weight: {info['weight_pct']:.2f}%"
        for ticker, info in ticker_to_holding.items()
    )

    system_prompt = """You are a senior wealth analyst for an HNI portfolio management service.
You are given a set of recent news articles and a portfolio of holdings.
Your task is to evaluate each news article's potential impact on the portfolio.

For each relevant news article, output a JSON object. You MUST return a single JSON object with a key "items" containing an array of these objects.
Each object in the "items" array must have EXACTLY these fields:
- ticker: string (the primary portfolio ticker affected, uppercase)
- holding_name: string (full company name)
- headline: string (one-sentence summary of the news, max 15 words)
- sentiment: one of "positive", "negative", "neutral", "mixed"
- impact_score: float 0.0-1.0 (0=no impact, 1=very high impact)
- exposure_weight_pct: float (portfolio weight % for this ticker, from context)
- weighted_risk_score: float (impact_score × exposure_weight_pct / 100)
- rationale: string (1-2 sentences explaining the impact)
- source_article: string (exact filename from SOURCE: field)

Rules:
1. Only include tickers that are in the portfolio holdings list.
2. One object per news article (if an article covers multiple portfolio tickers, pick the primary one).
3. Sort by weighted_risk_score descending.
4. weighted_risk_score MUST equal impact_score × (exposure_weight_pct / 100).
5. Return ONLY the JSON object {"items": [...]}, no other text."""

    user_prompt = f"""Portfolio holdings:
{portfolio_context}

News articles to evaluate:
{news_context}

Return a JSON object with an "items" array containing the impact assessments."""

    try:
        raw_items = generate_json(system_prompt, user_prompt, max_tokens=2048)
        # Handle both direct array and {"items": [...]} wrapping
        if isinstance(raw_items, dict):
            if "items" in raw_items:
                raw_items = raw_items["items"]
            elif "ranked_items" in raw_items:
                raw_items = raw_items["ranked_items"]
            elif "ticker" in raw_items and "impact_score" in raw_items:
                # Local LLM failed to output array, just outputted one item
                raw_items = [raw_items]
            else:
                raw_items = []
        
        # Ensure it's a list
        if not isinstance(raw_items, list):
            raw_items = [raw_items] if isinstance(raw_items, dict) else []
            
        trace.append(f"  → LLM returned {len(raw_items)} scored items")
    except Exception as e:
        trace.append(f"  → LLM scoring failed: {e}")
        raw_items = []

    # ─── STEP 4: VALIDATE & RETURN ───────────────────────────────────────────
    trace.append("STEP 4 [RETURN]: Validating Pydantic types and building NewsImpactReport")

    ranked_items: list[NewsImpactItem] = []
    for item in raw_items:
        try:
            # Recompute weighted_risk_score from source data to prevent LLM arithmetic errors
            exposure = float(item.get("exposure_weight_pct", 0.0))
            impact = float(item.get("impact_score", 0.0))
            computed_weighted = round(impact * (exposure / 100.0), 4)

            ranked_item = NewsImpactItem(
                ticker=str(item.get("ticker", "UNKNOWN")).upper(),
                holding_name=str(item.get("holding_name", "")),
                headline=str(item.get("headline", "")),
                sentiment=item.get("sentiment", "neutral"),
                impact_score=round(impact, 3),
                exposure_weight_pct=round(exposure, 2),
                weighted_risk_score=computed_weighted,  # Use recomputed value
                rationale=str(item.get("rationale", "")),
                source_article=str(item.get("source_article", "")),
            )
            ranked_items.append(ranked_item)
        except Exception as e:
            trace.append(f"  → Validation error on item {item.get('ticker', '?')}: {e}")

    # Final sort by weighted_risk_score
    ranked_items.sort(key=lambda x: x.weighted_risk_score, reverse=True)
    trace.append(f"  → Final report has {len(ranked_items)} validated items")

    sources = list(dict.fromkeys(  # preserve order, deduplicate
        item.source_article for item in ranked_items if item.source_article
    ))

    return NewsImpactReport(
        query_date=str(date.today()),
        ranked_items=ranked_items,
        non_portfolio_news_filtered=sorted(non_portfolio_tickers),
        reasoning_trace=trace,
        sources=sources,
    )
