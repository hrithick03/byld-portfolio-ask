"""
RAG chunker — splits portfolio, news, and glossary into retrievable chunks.
Each chunk carries source metadata for citations.
"""
from __future__ import annotations
import json
import re
from pathlib import Path
from dataclasses import dataclass, field


DATA_DIR = Path(__file__).parent.parent.parent / "data"


@dataclass
class Chunk:
    text: str
    source: str  # relative file path from data/
    chunk_type: str  # "portfolio", "news", "glossary"
    tickers: list[str] = field(default_factory=list)  # tickers mentioned


def _extract_tickers(text: str) -> list[str]:
    """
    Naive ticker extractor: looks for known NSE/BSE tickers in text.
    Returns uppercase matches found.
    """
    known_tickers = {
        "RELIANCE", "HDFCBANK", "INFY", "TCS", "WIPRO",
        "TATAPOWER", "IRFC", "ZOMATO", "SBIN", "ONGC",
        "BHARTIARTL", "NIFTYBEES", "MIARAE_LC", "SGB_2028", "TATAMOTOR",
        "BAJFINANCE", "ADANIPORTS",  # non-portfolio, for discrimination testing
    }
    found = []
    text_upper = text.upper()
    for ticker in known_tickers:
        # Avoid matching partial words, e.g., INFOSYS matching INFY inside it
        pattern = r"\b" + re.escape(ticker) + r"\b"
        if re.search(pattern, text_upper):
            found.append(ticker)
    return found


def load_portfolio_chunks() -> list[Chunk]:
    """One chunk per holding, plus one summary chunk for the whole portfolio."""
    portfolio_path = DATA_DIR / "portfolio.json"
    data = json.loads(portfolio_path.read_text(encoding="utf-8"))
    chunks = []

    # Individual holding chunks
    for h in data["holdings"]:
        mv = h["quantity"] * h["current_price"]
        cost = h["quantity"] * h["avg_cost"]
        pnl = mv - cost
        pnl_pct = (pnl / cost) * 100 if cost else 0
        text = (
            f"Holding: {h['name']} ({h['ticker']}, {h['exchange']})\n"
            f"Asset class: {h['asset_class']} | Sector: {h['sector']}\n"
            f"Quantity: {h['quantity']} | Avg cost: ₹{h['avg_cost']:.2f} | Current price: ₹{h['current_price']:.2f}\n"
            f"Market value: ₹{mv:,.2f} | Cost basis: ₹{cost:,.2f}\n"
            f"Unrealized P&L: ₹{pnl:,.2f} ({pnl_pct:+.1f}%)\n"
            f"Currency: {h['currency']}"
        )
        if h.get("note"):
            text += f"\nNote: {h['note']}"
        chunks.append(Chunk(
            text=text,
            source="portfolio.json",
            chunk_type="portfolio",
            tickers=[h["ticker"]],
        ))

    # Portfolio summary chunk
    total_mv = sum(h["quantity"] * h["current_price"] for h in data["holdings"])
    total_cost = sum(h["quantity"] * h["avg_cost"] for h in data["holdings"])
    summary = (
        f"Portfolio summary for client: {data['client']['name']} (ID: {data['client']['client_id']})\n"
        f"Risk profile: {data['client']['risk_profile']}\n"
        f"Total holdings: {len(data['holdings'])}\n"
        f"Total market value: ₹{total_mv:,.2f}\n"
        f"Total cost basis: ₹{total_cost:,.2f}\n"
        f"Total unrealized P&L: ₹{total_mv - total_cost:,.2f} "
        f"({((total_mv - total_cost)/total_cost)*100:+.1f}%)\n"
        f"Tickers: {', '.join(h['ticker'] for h in data['holdings'])}"
    )
    chunks.append(Chunk(
        text=summary,
        source="portfolio.json",
        chunk_type="portfolio",
        tickers=[h["ticker"] for h in data["holdings"]],
    ))

    return chunks


def load_news_chunks() -> list[Chunk]:
    """One chunk per news article markdown file."""
    news_dir = DATA_DIR / "news"
    chunks = []
    for md_file in sorted(news_dir.glob("*.md")):
        text = md_file.read_text(encoding="utf-8")
        chunks.append(Chunk(
            text=text,
            source=f"news/{md_file.name}",
            chunk_type="news",
            tickers=_extract_tickers(text),
        ))
    return chunks


def load_glossary_chunks() -> list[Chunk]:
    """One chunk per glossary term (split on ## headings)."""
    glossary_path = DATA_DIR / "glossary.md"
    text = glossary_path.read_text(encoding="utf-8")
    chunks = []
    # Split on level-2 headings (## N. Term)
    sections = re.split(r"\n(?=## \d+\. )", text)
    for section in sections:
        section = section.strip()
        if len(section) < 50:
            continue
        chunks.append(Chunk(
            text=section,
            source="glossary.md",
            chunk_type="glossary",
            tickers=_extract_tickers(section),
        ))
    return chunks


def load_all_chunks() -> list[Chunk]:
    return load_portfolio_chunks() + load_news_chunks() + load_glossary_chunks()
