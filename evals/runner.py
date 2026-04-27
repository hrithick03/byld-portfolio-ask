"""
Eval runner — reads evals/cases.yaml, runs each query, evaluates output.

Evaluation strategy:
  1. String-match expected_facts in the JSON representation of the response.
  2. For 'allocation' route: also check min_weight_pct for IT sector.
  3. For 'news_impact' route: check reasoning_trace contains all STEP labels
     and ranked_items contains expected tickers.
  4. Failures are REPORTED, never hidden (assignment requirement).

Reasoning traces for Variant C queries are saved to evals/traces/<id>.yaml.
"""
from __future__ import annotations
import json
import sys
import yaml
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

CASES_PATH = Path(__file__).parent / "cases.yaml"
TRACES_DIR = Path(__file__).parent / "traces"


def _check_facts(response_json: str, facts: list[str]) -> list[str]:
    """Returns list of facts NOT found in the response text."""
    missing = []
    text_lower = response_json.lower()
    for fact in facts:
        if str(fact).lower() not in text_lower:
            missing.append(fact)
    return missing


def _check_allocation(response, min_weight_pct: float) -> tuple[bool, str]:
    from portfolio_ask.models.responses import AllocationBreakdown
    if not isinstance(response, AllocationBreakdown):
        return False, f"Expected AllocationBreakdown, got {type(response).__name__}"
    it_items = [b for b in response.breakdown if "information technology" in b.sector.lower()]
    if not it_items:
        return False, "No Information Technology sector found in breakdown"
    it_weight = sum(b.weight_pct for b in it_items)
    if it_weight < min_weight_pct:
        return False, f"IT weight {it_weight:.1f}% < expected minimum {min_weight_pct}%"
    return True, f"IT weight: {it_weight:.1f}%"


def _check_news_impact(response, expected_tickers: list[str]) -> tuple[bool, str]:
    from portfolio_ask.models.responses import NewsImpactReport
    if not isinstance(response, NewsImpactReport):
        return False, f"Expected NewsImpactReport, got {type(response).__name__}"
    if not response.reasoning_trace:
        return False, "No reasoning trace found"
    trace_text = "\n".join(response.reasoning_trace)
    missing_steps = [s for s in ["STEP 1", "STEP 2", "STEP 3", "STEP 4"] if s not in trace_text]
    if missing_steps:
        return False, f"Missing steps in trace: {missing_steps}"
    report_tickers = {item.ticker.upper() for item in response.ranked_items}
    missing_tickers = [t for t in expected_tickers if t.upper() not in report_tickers]
    if missing_tickers:
        return False, f"Expected tickers not in report: {missing_tickers} (found: {sorted(report_tickers)})"
    return True, f"All steps present; tickers in report: {sorted(report_tickers)}"


def run_eval():
    from portfolio_ask.agents.orchestrator import Orchestrator

    cases_data = yaml.safe_load(CASES_PATH.read_text(encoding="utf-8"))
    cases = cases_data["cases"]

    TRACES_DIR.mkdir(exist_ok=True)
    orchestrator = Orchestrator()

    results = []
    total = len(cases)
    passed = 0

    print(f"\n{'='*70}")
    print(f"  Ask Your Portfolio — Eval Harness ({total} test cases)")
    print(f"  Run at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    for case in cases:
        case_id = case["id"]
        name = case["name"]
        query = case["query"]
        expected_facts = case.get("expected_facts", [])
        route_expected = case.get("route_expected", "")

        print(f"[{case_id}] {name}")
        print(f"  Query: '{query}'")

        try:
            response = orchestrator.answer(query)
            response_json = response.model_dump_json()

            # Base: check expected facts
            missing = _check_facts(response_json, expected_facts)

            # Extra checks by route
            extra_ok = True
            extra_msg = ""

            if route_expected == "allocation":
                min_w = case.get("min_weight_pct", 0)
                extra_ok, extra_msg = _check_allocation(response, min_w)
            elif route_expected == "news_impact":
                exp_tickers = case.get("expected_tickers_in_report", [])
                extra_ok, extra_msg = _check_news_impact(response, exp_tickers)

            # Determine pass/fail
            case_passed = (not missing) and extra_ok
            status = "PASS ✓" if case_passed else "FAIL ✗"
            if case_passed:
                passed += 1

            print(f"  Status: {status}")
            if missing:
                print(f"  Missing facts: {missing}")
            if extra_msg:
                print(f"  Extra check: {extra_msg}")

            # Save trace for news_impact (Variant C requirement)
            from portfolio_ask.models.responses import NewsImpactReport
            if isinstance(response, NewsImpactReport):
                trace_path = TRACES_DIR / f"{case_id}_trace.yaml"
                trace_data = {
                    "case_id": case_id,
                    "query": query,
                    "status": status,
                    "reasoning_trace": response.reasoning_trace,
                    "ranked_items": [item.model_dump() for item in response.ranked_items],
                }
                trace_path.write_text(
                    yaml.dump(trace_data, allow_unicode=True, default_flow_style=False),
                    encoding="utf-8",
                )
                print(f"  Trace saved to: {trace_path}")

            results.append({
                "id": case_id,
                "name": name,
                "status": status,
                "missing_facts": missing,
                "extra_msg": extra_msg,
            })

        except Exception as e:
            print(f"  Status: FAIL ✗ (exception: {e})")
            results.append({
                "id": case_id,
                "name": name,
                "status": "FAIL ✗",
                "error": str(e),
            })

        print()

    print(f"{'='*70}")
    print(f"  Results: {passed}/{total} passed")
    print(f"{'='*70}\n")

    if passed < total:
        print("FAILED cases:")
        for r in results:
            if "FAIL" in r["status"]:
                print(f"  [{r['id']}] {r['name']}: {r.get('missing_facts', r.get('error', ''))}")
        sys.exit(1)
    else:
        print("All eval cases passed.")


if __name__ == "__main__":
    run_eval()
