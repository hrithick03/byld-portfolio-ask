"""
Pydantic models for portfolio holdings and portfolio-level computations.
These are the source-of-truth typed representations loaded from data/portfolio.json.
"""
from __future__ import annotations
from pydantic import BaseModel, field_validator
from typing import Literal


class Holding(BaseModel):
    ticker: str
    exchange: str
    name: str
    asset_class: Literal["equity", "etf", "mutual_fund", "bond"]
    sector: str
    quantity: float
    avg_cost: float
    current_price: float
    currency: str
    note: str | None = None

    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price

    @property
    def cost_basis(self) -> float:
        return self.quantity * self.avg_cost

    @property
    def unrealized_pnl(self) -> float:
        return self.market_value - self.cost_basis

    @property
    def unrealized_pnl_pct(self) -> float:
        if self.cost_basis == 0:
            return 0.0
        return (self.unrealized_pnl / self.cost_basis) * 100


class Portfolio(BaseModel):
    client: dict
    holdings: list[Holding]

    @property
    def total_market_value(self) -> float:
        return sum(h.market_value for h in self.holdings)

    @property
    def total_cost_basis(self) -> float:
        return sum(h.cost_basis for h in self.holdings)

    @property
    def total_unrealized_pnl(self) -> float:
        return self.total_market_value - self.total_cost_basis

    def holding_by_ticker(self, ticker: str) -> Holding | None:
        ticker_upper = ticker.upper()
        for h in self.holdings:
            if h.ticker.upper() == ticker_upper:
                return h
        return None

    def sector_weights(self) -> dict[str, float]:
        total = self.total_market_value
        sector_values: dict[str, float] = {}
        for h in self.holdings:
            sector_values[h.sector] = sector_values.get(h.sector, 0.0) + h.market_value
        return {s: (v / total) * 100 for s, v in sector_values.items()}
