"""What the model gets on each request, checked with a scripted model in place of the LLM."""

import pytest
from langchain_core.messages import AIMessage

from agent import graph
from agent.config import AgentConfig
from eval.harness import run_scenario
from eval.scenarios import Scenario


class ScriptedModel:
    """Plays back fixed replies and keeps every request it gets."""

    def __init__(self, replies: list[AIMessage]):
        self.replies = iter(replies)
        self.requests: list[list[tuple[str, str]]] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.requests.append([(m.type, m.content) for m in messages])
        return next(self.replies)


def tool_call(name: str, call_id: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def converse(monkeypatch, replies: list[AIMessage], user_messages: list[str]):
    model = ScriptedModel(replies)
    monkeypatch.setattr(graph, "ChatOpenAI", lambda **kwargs: model)
    monkeypatch.setattr(graph, "_COMPILED_CACHE", {})
    scenario = Scenario(
        id="T-1",
        name="Refund",
        description="",
        user_messages=user_messages,
        expected_tools=[],
        expected_outcome="refund_approved",
    )
    return model, run_scenario(scenario, AgentConfig())


@pytest.fixture
def refund_run(monkeypatch):
    """One refund conversation with two customer messages: look up, answer, refund, answer."""
    replies = [
        tool_call("lookup_order", "c1", order_id="ORD-1001"),
        AIMessage(content="It was delivered. Shall I refund the full $79.99?"),
        tool_call("process_refund", "c2", order_id="ORD-1001", reason="defective"),
        AIMessage(content="Your refund is approved."),
    ]
    return converse(monkeypatch, replies, ["I need a refund for ORD-1001. It broke.", "Yes, refund it."])


def kinds(request: list[tuple[str, str]]) -> list[str]:
    return [kind for kind, _ in request]


def test_model_still_sees_the_request_after_a_tool_call(refund_run):
    model, _ = refund_run
    after_lookup = model.requests[1]
    assert kinds(after_lookup) == ["system", "human", "ai", "tool"]
    assert after_lookup[1][1] == "I need a refund for ORD-1001. It broke."


def test_second_customer_message_comes_with_the_first(refund_run):
    model, _ = refund_run
    second_turn = model.requests[2]
    assert kinds(second_turn) == ["system", "human", "ai", "tool", "ai", "human"]
    assert second_turn[1][1] == "I need a refund for ORD-1001. It broke."
    assert second_turn[-1][1] == "Yes, refund it."


def test_trace_has_every_step_once_and_in_order(refund_run):
    _, trace = refund_run
    assert trace.error is None
    assert trace.tool_calls == ["lookup_order", "process_refund"]
    assert [m["role"] for m in trace.messages] == [
        "user", "assistant", "tool_call", "tool", "assistant",
        "user", "assistant", "tool_call", "tool", "assistant",
    ]
    assert trace.messages[2]["args"] == {"order_id": "ORD-1001"}
    assert '"status":"approved"' in trace.messages[8]["content"]


def test_tokens_are_the_servers_count_over_all_requests(monkeypatch):
    replies = [tool_call("lookup_order", "c1", order_id="ORD-1001"), AIMessage(content="It was delivered.")]
    for reply, total in zip(replies, (520, 630)):
        reply.usage_metadata = {"input_tokens": total - 20, "output_tokens": 20, "total_tokens": total}
    _, trace = converse(monkeypatch, replies, ["Where is ORD-1001?"])
    assert trace.total_tokens == 1150
