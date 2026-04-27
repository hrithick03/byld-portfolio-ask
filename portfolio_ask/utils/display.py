"""
Rich-based display utilities for CLI output.
Each response type has its own render function for clear, readable output.
"""
from __future__ import annotations
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box

from portfolio_ask.models.responses import (
    AllocationBreakdown,
    NewsImpactReport,
    PortfolioAnswer,
    PnLReport,
)


def render_response(console: Console, response) -> None:
    """Dispatch to the correct renderer based on response type."""
    if isinstance(response, AllocationBreakdown):
        _render_allocation(console, response)
    elif isinstance(response, NewsImpactReport):
        _render_news_impact(console, response)
    elif isinstance(response, PnLReport):
        _render_pnl(console, response)
    elif isinstance(response, PortfolioAnswer):
        _render_generic(console, response)
    else:
        console.print(str(response))


def _render_allocation(console: Console, r: AllocationBreakdown) -> None:
    console.print()
    console.print(Panel(
        f"[bold]Total Portfolio Value:[/bold] Rs.{r.total_portfolio_value_inr:,.2f}",
        title="[cyan]Sector Allocation Breakdown[/cyan]",
        border_style="cyan",
    ))

    table = Table(box=box.ROUNDED, show_header=True, header_style="bold magenta")
    table.add_column("Sector", style="cyan", min_width=30)
    table.add_column("Weight %", justify="right")
    table.add_column("Market Value (Rs.)", justify="right")
    table.add_column("Holdings", style="dim")

    for item in r.breakdown:
        bar = "█" * int(item.weight_pct / 2)
        table.add_row(
            item.sector,
            f"{item.weight_pct:.1f}%  {bar}",
            f"Rs.{item.market_value_inr:,.0f}",
            ", ".join(item.holdings),
        )

    console.print(table)
    if r.note:
        console.print(f"[dim]Note: {r.note}[/dim]")
    _render_sources(console, r.sources)


def _render_news_impact(console: Console, r: NewsImpactReport) -> None:
    console.print()
    console.print(Panel(
        f"[bold]Portfolio News Impact Analysis[/bold] — {r.query_date}",
        title="[yellow]Multi-Step Agent Report (Variant C)[/yellow]",
        border_style="yellow",
    ))

    # Reasoning trace
    console.print("\n[bold dim]Reasoning Trace:[/bold dim]")
    for step in r.reasoning_trace:
        safe_step = step.replace("→", "->")
        if safe_step.startswith("STEP"):
            console.print(f"  [bold green]{safe_step}[/bold green]")
        else:
            console.print(f"  [dim]{safe_step}[/dim]")

    if not r.ranked_items:
        console.print("[yellow]No portfolio-relevant news found.[/yellow]")
        return

    console.print()
    table = Table(box=box.ROUNDED, show_header=True, header_style="bold yellow")
    table.add_column("Rank", justify="center", width=5)
    table.add_column("Ticker", style="cyan", width=12)
    table.add_column("Sentiment", width=10)
    table.add_column("Impact", justify="right", width=8)
    table.add_column("Weight %", justify="right", width=9)
    table.add_column("Risk Score", justify="right", width=10)
    table.add_column("Headline", min_width=35)

    sentiment_styles = {
        "positive": "[green]",
        "negative": "[red]",
        "neutral": "[dim]",
        "mixed": "[yellow]",
    }

    for i, item in enumerate(r.ranked_items, 1):
        style = sentiment_styles.get(item.sentiment, "[white]")
        table.add_row(
            str(i),
            item.ticker,
            f"{style}{item.sentiment}[/]",
            f"{item.impact_score:.2f}",
            f"{item.exposure_weight_pct:.1f}%",
            f"{item.weighted_risk_score:.4f}",
            item.headline,
        )

    console.print(table)

    console.print("\n[bold]Rationale per item:[/bold]")
    for i, item in enumerate(r.ranked_items, 1):
        console.print(f"  {i}. [cyan]{item.ticker}[/cyan]: {item.rationale}")
        console.print(f"     [dim]Source: {item.source_article}[/dim]")

    if r.non_portfolio_news_filtered:
        console.print(
            f"\n[dim]Non-portfolio tickers filtered out: "
            f"{', '.join(r.non_portfolio_news_filtered)}[/dim]"
        )

    _render_sources(console, r.sources)


def _render_pnl(console: Console, r: PnLReport) -> None:
    console.print()
    pnl_color = "green" if r.total_unrealized_pnl_inr >= 0 else "red"
    console.print(Panel(
        f"[bold]Total Unrealized P&L:[/bold] "
        f"[{pnl_color}]Rs.{r.total_unrealized_pnl_inr:,.2f} ({r.total_pnl_pct:+.2f}%)[/{pnl_color}]",
        title="[magenta]P&L Report[/magenta]",
        border_style="magenta",
    ))

    table = Table(box=box.ROUNDED, show_header=True, header_style="bold magenta")
    table.add_column("Ticker", style="cyan")
    table.add_column("Name", min_width=25)
    table.add_column("Qty", justify="right")
    table.add_column("Avg Cost", justify="right")
    table.add_column("Curr Price", justify="right")
    table.add_column("Market Val (Rs.)", justify="right")
    table.add_column("P&L (Rs.)", justify="right")
    table.add_column("P&L %", justify="right")

    for h in r.holdings:
        pnl_style = "green" if h.unrealized_pnl_inr >= 0 else "red"
        table.add_row(
            h.ticker,
            h.name[:28],
            str(int(h.quantity)),
            f"Rs.{h.avg_cost:.2f}",
            f"Rs.{h.current_price:.2f}",
            f"Rs.{h.market_value_inr:,.0f}",
            f"[{pnl_style}]Rs.{h.unrealized_pnl_inr:,.0f}[/{pnl_style}]",
            f"[{pnl_style}]{h.unrealized_pnl_pct:+.1f}%[/{pnl_style}]",
        )

    console.print(table)
    _render_sources(console, r.sources)


def _render_generic(console: Console, r: PortfolioAnswer) -> None:
    console.print()
    confidence_style = {"high": "green", "medium": "yellow", "low": "red"}.get(r.confidence, "white")
    console.print(Panel(
        r.answer,
        title=f"[cyan]Answer[/cyan] [dim](confidence: [{confidence_style}]{r.confidence}[/{confidence_style}])[/dim]",
        border_style="cyan",
        padding=(1, 2),
    ))
    _render_sources(console, r.sources)


def _render_sources(console: Console, sources: list[str]) -> None:
    if sources:
        console.print(f"\n[dim]Sources: {' | '.join(sources)}[/dim]")
