"""Check the scorer itself on made-up runs, without a model.

Five kinds of run are written down for all 50 scenarios: one that makes exactly the expected calls and
four that go wrong in a known way. Each goes through the same code that scores a live run, so a broken
run that scores as well as the expected one means that the scorer has a bug.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from eval.harness import RunTrace, score_trace
from eval.outcome import Call, expected_calls
from eval.report import generate_markdown_report
from eval.scenarios import Scenario, ScenarioSuite
from eval.scoring import SuiteScore

SCENARIOS_PATH = Path("scenarios/customer_support.json")
RESULTS_DIR = Path("results")
MODEL = "gpt-4o-mini"  # only sets the price for the cost estimate
OTHER_ORDER = {
    "ORD-1001": "ORD-1005",
    "ORD-1002": "ORD-1003",
    "ORD-1003": "ORD-1002",
    "ORD-1004": "ORD-1001",
    "ORD-1005": "ORD-1001",
}


def as_expected(calls: list[Call]) -> list[Call]:
    return calls


def last_call_missing(calls: list[Call]) -> list[Call]:
    return calls[:-1]


def wrong_order(calls: list[Call]) -> list[Call]:
    """The right tools, asked about another customer's order."""
    return [
        (name, {**args, "order_id": OTHER_ORDER.get(args["order_id"], args["order_id"])} if "order_id" in args else args)
        for name, args in calls
    ]


def refunded_twice(calls: list[Call]) -> list[Call]:
    return calls + [call for call in calls if call[0] == "process_refund"]


def unrelated_calls(calls: list[Call]) -> list[Call]:
    return [("check_inventory", {"product_id": "PROD-004"}), ("escalate_to_human", {"reason": "", "context": ""})]


KINDS = [as_expected, last_call_missing, wrong_order, refunded_twice, unrelated_calls]


def as_trace(scenario: Scenario, calls: list[Call]) -> RunTrace:
    """What the harness would have recorded for these calls."""
    messages = [{"role": "user", "content": text} for text in scenario.user_messages]
    messages += [{"role": "tool_call", "name": name, "args": args} for name, args in calls]
    tokens = 250 * len(scenario.user_messages) + 350 * len(calls)  # made up, like the run
    return RunTrace(scenario.id, messages, [name for name, _ in calls], total_tokens=tokens)


def main() -> int:
    suite = ScenarioSuite.from_json(SCENARIOS_PATH)
    results = {
        kind.__name__: SuiteScore([score_trace(as_trace(s, kind(expected_calls(s))), s, MODEL) for s in suite.scenarios])
        for kind in KINDS
    }
    baseline = results["as_expected"]
    flagged = {name: score.regression_check(baseline) for name, score in results.items()}

    print(f"{len(suite.scenarios)} scenarios, made-up runs, no model\n")
    print(f"{'run':<20}{'success':>9}{'tool accuracy':>15}   flagged against as_expected")
    for name, score in results.items():
        print(f"{name:<20}{score.success_rate:>9.0%}{score.mean_tool_accuracy:>15.0%}   {'; '.join(flagged[name]) or '-'}")

    RESULTS_DIR.mkdir(exist_ok=True)
    generate_markdown_report(baseline, RESULTS_DIR / "baseline_report.md")
    summary = {
        name: {
            "success_rate": score.success_rate,
            "mean_tool_accuracy": score.mean_tool_accuracy,
            "flagged": flagged[name],
        }
        for name, score in results.items()
    }
    (RESULTS_DIR / "e2e_eval_results.json").write_text(json.dumps(summary, indent=2))

    missed = [name for name in results if name != "as_expected" and not flagged[name]]
    if baseline.success_rate < 1 or missed:
        print(f"\nThe scorer has a bug: expected runs {baseline.success_rate:.0%}, not flagged: {missed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
