"""
Typed Pydantic response models for structured LLM outputs.
All structured outputs use these — no free-text prose models here.
"""
from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Literal


# ─── Generic answer (free-text with citations) ───────────────────────────────

class PortfolioAnswer(BaseModel):
    """Generic grounded answer with sources. Used for free-text Q&A."""
    answer: str
    sources: list[str] = Field(description="List of source chunk filenames used")
    confidence: Literal["high", "medium", "low"] = "medium"


# ─── Structured output type 1: Sector allocation breakdown ───────────────────

class SectorWeight(BaseModel):
    sector: str
    weight_pct: float = Field(description="Percentage of total portfolio value, 0-100")
    holdings: list[str] = Field(description="Tickers in this sector")
    market_value_inr: float


class AllocationBreakdown(BaseModel):
    """
    Typed structured output for sector/asset allocation queries.
    Returned when user asks about allocation, exposure, diversification.
    """
    total_portfolio_value_inr: float
    breakdown: list[SectorWeight]
    sources: list[str]
    note: str | None = None


# ─── Structured output type 2: News impact report (Variant C) ────────────────

class NewsImpactItem(BaseModel):
    ticker: str
    holding_name: str
    headline: str = Field(description="One-sentence summary of the news item")
    sentiment: Literal["positive", "negative", "neutral", "mixed"]
    impact_score: float = Field(
        description="0.0 (no impact) to 1.0 (very high impact)", ge=0.0, le=1.0
    )
    exposure_weight_pct: float = Field(
        description="This holding's weight in the portfolio", ge=0.0, le=100.0
    )
    weighted_risk_score: float = Field(
        description="impact_score × (exposure_weight_pct / 100), measures portfolio-level risk",
        ge=0.0,
        le=1.0,
    )
    rationale: str = Field(description="1-2 sentence reasoning for the impact assessment")
    source_article: str = Field(description="Filename of the news article used")


class NewsImpactReport(BaseModel):
    """
    Typed structured output for Variant C: multi-step agent query.
    Returns ranked list of news items most likely to affect the portfolio.
    """
    query_date: str
    ranked_items: list[NewsImpactItem]
    non_portfolio_news_filtered: list[str] = Field(
        description="Tickers from news that are NOT in portfolio (filtered out)"
    )
    reasoning_trace: list[str] = Field(
        description="Step-by-step trace of the agent's reasoning process"
    )
    sources: list[str]


# ─── Holding-level P&L response ──────────────────────────────────────────────

class HoldingPnL(BaseModel):
    ticker: str
    name: str
    quantity: float
    avg_cost: float
    current_price: float
    market_value_inr: float
    cost_basis_inr: float
    unrealized_pnl_inr: float
    unrealized_pnl_pct: float
    holding_period_note: str | None = None


class PnLReport(BaseModel):
    """P&L report for one or more holdings."""
    holdings: list[HoldingPnL]
    total_unrealized_pnl_inr: float
    total_pnl_pct: float
    sources: list[str]
