"""
Portfolio tool agent — pure Python computations on portfolio data.
These are NEVER delegated to the LLM because the LLM cannot do arithmetic
reliably. All numeric facts come from here; LLM only narrates.

Design principle: if a number appears in an answer, it either came from
this module or from a verbatim chunk — never from LLM generation.
"""
from __future__ import annotations
import json
from pathlib import Path
from portfolio_ask.models.portfolio import Portfolio, Holding
from portfolio_ask.models.responses import (
    AllocationBreakdown,
    SectorWeight,
    HoldingPnL,
    PnLReport,
)

DATA_DIR = Path(__file__).parent.parent.parent / "data"
_portfolio_cache: Portfolio | None = None


def load_portfolio() -> Portfolio:
    global _portfolio_cache
    if _portfolio_cache is None:
        raw = json.loads((DATA_DIR / "portfolio.json").read_text(encoding="utf-8"))
        _portfolio_cache = Portfolio(**raw)
    return _portfolio_cache


def compute_sector_allocation() -> AllocationBreakdown:
    """
    Computes sector-level allocation breakdown from portfolio data.
    Returns a typed AllocationBreakdown — no LLM involved.
    """
    port = load_portfolio()
    total = port.total_market_value
    sector_map: dict[str, list[Holding]] = {}
    for h in port.holdings:
        sector_map.setdefault(h.sector, []).append(h)

    breakdown = []
    for sector, holdings in sorted(sector_map.items()):
        sector_mv = sum(h.market_value for h in holdings)
        breakdown.append(SectorWeight(
            sector=sector,
            weight_pct=round((sector_mv / total) * 100, 2),
            holdings=[h.ticker for h in holdings],
            market_value_inr=round(sector_mv, 2),
        ))

    # Sort by weight descending
    breakdown.sort(key=lambda x: x.weight_pct, reverse=True)

    return AllocationBreakdown(
        total_portfolio_value_inr=round(total, 2),
        breakdown=breakdown,
        sources=["portfolio.json"],
        note="Weights computed from current market prices, not cost basis.",
    )


def compute_pnl(ticker: str | None = None) -> PnLReport:
    """
    Computes unrealized P&L. If ticker is None, returns all holdings.
    All arithmetic done in Python — never delegated to LLM.
    """
    port = load_portfolio()
    if ticker:
        h = port.holding_by_ticker(ticker)
        holdings_to_report = [h] if h else []
    else:
        holdings_to_report = port.holdings

    pnl_items = []
    for h in holdings_to_report:
        pnl_items.append(HoldingPnL(
            ticker=h.ticker,
            name=h.name,
            quantity=h.quantity,
            avg_cost=h.avg_cost,
            current_price=h.current_price,
            market_value_inr=round(h.market_value, 2),
            cost_basis_inr=round(h.cost_basis, 2),
            unrealized_pnl_inr=round(h.unrealized_pnl, 2),
            unrealized_pnl_pct=round(h.unrealized_pnl_pct, 2),
        ))

    total_pnl = sum(i.unrealized_pnl_inr for i in pnl_items)
    total_cost = sum(i.cost_basis_inr for i in pnl_items)
    total_pct = (total_pnl / total_cost * 100) if total_cost else 0.0

    return PnLReport(
        holdings=pnl_items,
        total_unrealized_pnl_inr=round(total_pnl, 2),
        total_pnl_pct=round(total_pct, 2),
        sources=["portfolio.json"],
    )


def get_portfolio_tickers() -> set[str]:
    return {h.ticker.upper() for h in load_portfolio().holdings}


def get_portfolio_summary_text() -> str:
    port = load_portfolio()
    lines = [
        f"Client: {port.client['name']}",
        f"Total market value: ₹{port.total_market_value:,.2f}",
        f"Total unrealized P&L: ₹{port.total_unrealized_pnl:,.2f} "
        f"({(port.total_unrealized_pnl / port.total_cost_basis)*100:+.1f}%)",
        "",
        "Holdings:",
    ]
    for h in port.holdings:
        lines.append(
            f"  {h.ticker} ({h.name}) — {h.sector} — "
            f"₹{h.market_value:,.0f} market value ({h.unrealized_pnl_pct:+.1f}% P&L)"
        )
    return "\n".join(lines)
