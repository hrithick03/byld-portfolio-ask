"""
portfolio_ask — Ask Your Portfolio CLI
Entry point: python -m portfolio_ask "your question here"
"""
import sys
import argparse
from dotenv import load_dotenv

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

load_dotenv()


def main():
    parser = argparse.ArgumentParser(
        description="Ask Your Portfolio — Grounded HNI portfolio Q&A with citations",
        prog="python -m portfolio_ask",
    )
    parser.add_argument("query", nargs="?", help="Natural language question about your portfolio")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive REPL mode")
    parser.add_argument(
        "--structured",
        "-s",
        choices=["allocation", "news_impact"],
        help="Force structured output mode",
    )
    args = parser.parse_args()

    # Lazy import to keep startup fast for --help
    from portfolio_ask.agents.orchestrator import Orchestrator

    orchestrator = Orchestrator()

    if args.interactive or not args.query:
        _run_interactive(orchestrator)
    else:
        _run_single(orchestrator, args.query, args.structured)


def _run_single(orchestrator, query: str, structured_mode: str | None = None):
    from rich.console import Console
    from portfolio_ask.utils.display import render_response

    console = Console()
    with console.status("[bold green]Thinking...[/bold green]"):
        response = orchestrator.answer(query, structured_mode=structured_mode)
    render_response(console, response)


def _run_interactive(orchestrator):
    from rich.console import Console
    from rich.prompt import Prompt
    from portfolio_ask.utils.display import render_response

    console = Console()
    console.print("\n[bold cyan]Ask Your Portfolio[/bold cyan] — type 'exit' to quit\n")
    console.print(
        "Tips: try 'what news is most likely to affect my portfolio this week?' "
        "or 'what is my sector allocation?'"
    )

    while True:
        query = Prompt.ask("\n[bold]You[/bold]")
        if query.strip().lower() in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye.[/dim]")
            break
        with console.status("[bold green]Thinking...[/bold green]"):
            response = orchestrator.answer(query)
        render_response(console, response)


if __name__ == "__main__":
    main()
