"""Success means the right end state, whichever way the agent got there."""

import json
from pathlib import Path

from agent.tools import lookup_order, process_refund
from eval.harness import RunTrace, score_trace
from eval.outcome import expected_calls, replay
from eval.scenarios import ScenarioSuite

SCENARIOS = {s.id: s for s in ScenarioSuite.from_json(Path("scenarios/customer_support.json")).scenarios}


def run(scenario_id: str, *calls: tuple[str, dict]):
    """Score a run of the scenario that made exactly these calls."""
    trace = RunTrace(
        scenario_id=scenario_id,
        messages=[{"role": "tool_call", "name": name, "args": args} for name, args in calls],
        tool_calls=[name for name, _ in calls],
    )
    return score_trace(trace, SCENARIOS[scenario_id], "gpt-4o-mini")


def refund(order_id: str, **more) -> tuple[str, dict]:
    return "process_refund", {"order_id": order_id, "reason": "defective", **more}


def look_up(order_id: str) -> tuple[str, dict]:
    return "lookup_order", {"order_id": order_id}


def test_scenarios_expect_only_what_the_customer_says():
    # Nobody could pass a scenario whose order number or address the customer never gives.
    for scenario in SCENARIOS.values():
        said = " ".join(scenario.user_messages)
        for _, args in expected_calls(scenario):
            for key in ("order_id", "product_id", "new_address"):
                assert args.get(key, "") in said, f"{scenario.id}: the customer never says {args[key]}"


def test_expected_calls_end_as_the_scenario_is_labelled():
    fits = {
        "refund_approved": lambda end: end.refunds,
        "refund_denied": lambda end: not end.refunds,
        "address_updated": lambda end: end.addresses,
        "address_update_denied": lambda end: not end.addresses,
        "escalation": lambda end: end.escalated,
    }
    for scenario in SCENARIOS.values():
        end = replay(expected_calls(scenario))
        for label, check in fits.items():
            if label in scenario.expected_outcome:
                assert check(end), f"{scenario.id} is labelled {scenario.expected_outcome}, but ends as {end}"


def test_refunding_the_wrong_order_fails():
    # CS-002 asks for ORD-1001. Both expected tools are called, so tool names alone would pass this run.
    score = run("CS-002", look_up("ORD-1001"), refund("ORD-1005"))
    assert score.tool_accuracy == 1.0
    assert score.task_success == 0
    assert score.failures == [
        "ORD-1001: paid back $0.00, expected $79.99",
        "ORD-1005: paid back $24.99, expected $0.00",
    ]


def test_refunding_twice_fails():
    score = run("CS-002", look_up("ORD-1001"), refund("ORD-1001"), refund("ORD-1001"))
    assert score.failures == ["ORD-1001: paid back $159.98, expected $79.99"]


def test_one_of_two_refunds_fails():
    score = run("CS-031", look_up("ORD-1001"), refund("ORD-1001"), look_up("ORD-1005"))
    assert score.failures == ["ORD-1005: paid back $0.00, expected $24.99"]


def test_partial_refund_must_have_the_right_amount():
    assert run("CS-010", look_up("ORD-1002"), refund("ORD-1002", amount=24.99)).task_success == 1
    assert run("CS-010", look_up("ORD-1002"), refund("ORD-1002")).failures == [
        "ORD-1002: paid back $49.98, expected $24.99"
    ]


def test_a_cancelled_order_needs_no_refund_call():
    assert "cancelled" in lookup_order.invoke({"order_id": "ORD-1004"})
    assert json.loads(process_refund.invoke({"order_id": "ORD-1004", "reason": ""}))["status"] == "denied"
    assert run("CS-003", look_up("ORD-1004")).task_success == 1


def test_address_is_compared_word_by_word():
    def change(address: str):
        return run("CS-004", look_up("ORD-1003"), ("update_shipping_address", {"order_id": "ORD-1003", "new_address": address}))

    assert change("100 new street, Boston MA 02101").task_success == 1
    assert change("100 New Street, Austin, MA 02101").failures == [
        "ORD-1003: address changed to '100 New Street, Austin, MA 02101', expected '100 New Street, Boston, MA 02101'"
    ]


def test_address_left_alone_or_changed_unasked_fails():
    assert run("CS-004", look_up("ORD-1003")).failures == ["ORD-1003: address not changed"]
    unasked = ("update_shipping_address", {"order_id": "ORD-1003", "new_address": "1 Main St"})
    assert run("CS-012", look_up("ORD-1003"), unasked).failures == ["ORD-1003: address changed, which nobody asked for"]


def test_answering_without_looking_fails():
    assert run("CS-001").failures == ["never looked at ORD-1001"]


def test_missing_handover_fails():
    assert run("CS-039").failures == ["not handed to a person"]


def test_a_call_with_a_missing_argument_changes_nothing():
    state = replay([("process_refund", {"order_id": "ORD-1001"}), ("cancel_order", {"order_id": "ORD-1001"})])
    assert state.refunds == {}
    assert state.consulted == set()
