"""Score a run by what it changed, not only by which tools it called.

An agent can call every expected tool and still refund the wrong order. It can also leave a tool out and
still be right: a cancelled order needs no refund call. So the expected calls and the agent's calls are
both replayed against the mock backend, and the two end states are compared.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from agent.schemas import RefundStatus
from agent.tools import ALL_TOOLS
from eval.scenarios import Scenario

Call = tuple[str, dict[str, Any]]

_TOOLS = {tool.name: tool for tool in ALL_TOOLS}
# A scenario leaves these open, but the backend needs them to run.
_LEFT_OPEN = {
    "process_refund": {"reason": ""},
    "update_shipping_address": {"new_address": ""},
    "escalate_to_human": {"reason": "", "context": ""},
}


@dataclass
class EndState:
    refunds: dict[str, float] = field(default_factory=dict)  # order id -> dollars paid back
    addresses: dict[str, str] = field(default_factory=dict)  # order id -> new address
    escalated: bool = False
    consulted: set[str] = field(default_factory=set)  # order and product ids the backend was asked about


def replay(calls: list[Call]) -> EndState:
    """Run the calls against the mock backend and collect what they changed."""
    state = EndState()
    for name, args in calls:
        if name not in _TOOLS:
            continue
        try:
            answer = _TOOLS[name].invoke(args)
        except ValidationError:  # an argument is missing, so nothing happened
            continue
        order_id = args.get("order_id")
        state.consulted.update(args[k] for k in ("order_id", "product_id") if args.get(k))
        if name == "escalate_to_human":
            state.escalated = True
        elif answer.startswith("Error"):
            continue
        elif name == "process_refund":
            refund = json.loads(answer)
            if refund["status"] == RefundStatus.APPROVED.value:
                # Added up, so that paying the same order back twice shows.
                state.refunds[order_id] = state.refunds.get(order_id, 0.0) + refund["refund_amount"]
        elif name == "update_shipping_address":
            state.addresses[order_id] = args["new_address"]
    return state


def expected_calls(scenario: Scenario) -> list[Call]:
    return [(tc.name, {**_LEFT_OPEN.get(tc.name, {}), **(tc.args or {})}) for tc in scenario.expected_tools]


def _words(address: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", address.lower())


def differences(actual: EndState, expected: EndState) -> list[str]:
    """Say in words where the run ended up in the wrong place. An empty list means success."""
    found = []
    for order in sorted(expected.refunds.keys() | actual.refunds.keys()):
        want, got = expected.refunds.get(order, 0.0), actual.refunds.get(order, 0.0)
        if abs(want - got) >= 0.01:
            found.append(f"{order}: paid back ${got:.2f}, expected ${want:.2f}")
    for order in sorted(expected.addresses.keys() | actual.addresses.keys()):
        want, got = expected.addresses.get(order), actual.addresses.get(order)
        if got is None:
            found.append(f"{order}: address not changed")
        elif want is None:
            found.append(f"{order}: address changed, which nobody asked for")
        elif _words(want) != _words(got):
            found.append(f"{order}: address changed to '{got}', expected '{want}'")
    if expected.escalated and not actual.escalated:
        found.append("not handed to a person")
    missed = sorted(expected.consulted - actual.consulted)
    if missed:
        found.append(f"never looked at {', '.join(missed)}")
    return found
