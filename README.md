# Agent Eval Harness for Customer Workflows

[![Tests](https://github.com/siddhant-rajhans/agent-eval-harness/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/siddhant-rajhans/agent-eval-harness/actions/workflows/test.yml) ![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Tool-calling agents are hard to test because the same prompt can lead to different tool calls from run to run. This project replays 50 scripted customer-support conversations against a LangGraph agent and checks where each one ends up: which refunds were paid, which addresses changed, and whether a person was brought in. It also scores which tools were called, how many steps it took and roughly what it cost, and it compares a run with a baseline to catch regressions.

## Results

### The first version forgot the conversation

After every tool call, the first version of this agent lost the conversation. The graph state replaced its message list at each step instead of adding to it, so the model got the tool's answer without the customer's request. Printing each request to the model showed it. Both versions on the same server, averaged over 5 runs of the 50 conversations at temperature 0.7 (`Qwen/Qwen3-8B` with thinking off, and `Qwen/Qwen2.5-7B-Instruct`):

| Model | Version | Ends right | Tool names (old rule) | Requests per run |
|---|---|---|---|---|
| Qwen3 8B | first | 78% | 62% | 144 |
| Qwen3 8B | now | **92%** | 69% | 146 |
| Qwen2.5 7B | first | 52% | 42% | 377 |
| Qwen2.5 7B | now | 57% | 47% | **134** |

"Ends right" is the success rate the command prints: it compares the end state. "Tool names" is the rule this project used at first. It only asked whether the expected tools had been called, so it could not see a refund paid twice or to the wrong order. That column and the requests were counted from the same runs with the old scorer and a separate script.

- **Qwen3 8B lost track of refunds.** In every run the first version left five refunds unpaid, one of them because it asked again for an order number it already had, and paid three others twice. Now four of the five are paid in every run. Two of the double payments still happen (see below).
- **Qwen2.5 7B went in circles.** It looked up the same order up to 16 times in one conversation, because each answer arrived without the question. It often answers without calling a tool at all, so the fix only moved it from 52.4% to 56.8%, close to the spread between runs, but it cut the requests by almost two thirds.

Each request to the model now carries the whole conversation, and [these tests](tests/test_conversation.py) check that.

### What still fails (Qwen3 8B, the same five runs)

- **Paid twice (CS-002, CS-008):** the agent refunds at the first mention, then again when the customer confirms. The mock refund tool approved both in three runs of CS-002 and two of CS-008. A real one should refuse the second.
- **No refund (CS-047):** in every run the agent asks for a reason, as its prompt tells it to, and a scripted customer cannot answer a question that is not in the script.
- **No person brought in (CS-019 and CS-029 in every run, CS-048 in one):** a double charge, a password change and a request for warranty papers should go to a person. The agent asks more questions, offers a handover without making it, or points to the account page.
- **Wrong words, which the score does not see (for example CS-003 and CS-012):** in three runs of each, the agent offers a refund for an order that was cancelled or has not shipped yet. The refund tool would refuse both. Nothing is paid, so the run counts as right.

### Checking the scorer

`scripts/run_e2e_eval.py` needs no model. It scores made-up runs that go wrong in a known way, and fails if one of them is not flagged:

| Made-up run | Ends right | Tool accuracy | Flagged |
|---|---|---|---|
| Exactly the expected calls | 100% | 100% | |
| Last call missing | 12% | 41% | yes |
| Right tools, wrong order number | 26% | 100% | yes |
| Refund paid twice | 72% | 100% | yes |
| Unrelated calls | 10% | 14% | yes |

## Architecture

```mermaid
graph TD
    subgraph Agent
        U[User Message] --> A[LangGraph StateGraph]
        A --> TC{Tool Calls?}
        TC -->|Yes| T[Tool Node]
        T --> OL[lookup_order]
        T --> PR[process_refund]
        T --> ES[escalate_to_human]
        T --> CI[check_inventory]
        T --> SH[update_shipping_address]
        T --> A
        TC -->|No| R[Response]
    end

    subgraph Eval Harness
        S[50 Scenarios JSON] --> EH[EvalHarness.run]
        EH --> RE[Replay Messages]
        RE --> A
        RE --> TR[Collect Trace]
        TR --> SC[Score]
        SC --> TS[Task Success - end state]
        SC --> TA[Tool Accuracy - Jaccard]
        SC --> EF[Efficiency]
        SC --> CO[Cost Estimate]
    end

    subgraph Regression Detection
        TS --> CMP[Compare to Baseline]
        TA --> CMP
        CO --> CMP
        CMP --> PASS[Pass]
        CMP --> FLAG[Flag Regression]
    end
```

## Design Decisions

- **Success is the end state, not the tool list.** The expected calls and the agent's calls are replayed against the same mock backend, and the results are compared. An agent that calls the right tools for the wrong order fails. One that looks up a cancelled order and pays nothing passes.
- **An unexpected handover is not a failure**, because a person can still settle the case. The report shows how often the agent hands over. In four of the five Qwen3 8B runs it did so once without being expected to, for a customer angry about a late order (CS-033).
- **Each scenario accepts one scripted ending.** Another good one can count as wrong: in CS-023 the customer drops an address change, and an agent that had waited for a confirmation would fail.
- **Every failure comes with a reason**, such as `ORD-1001: paid back $159.98, expected $79.99`, and the trace keeps each step, so a bad ending can be followed back to the call that caused it.
- **Jaccard similarity for tool accuracy**, because agents may call tools in a different order or make an extra lookup.
- **No LLM judge.** The same trace always gets the same score, and scoring costs nothing. The price is that nobody checks what the agent says, only what it does.
- **Mock tools with fixture data.** No live database is needed. The tools keep no memory between calls, so a second refund of one order goes through, and the end state shows it.
- **Cost is an estimate.** It uses the server's token counts when there are any, at one flat price per model.

## Quick Start

```bash
git clone https://github.com/siddhant-rajhans/agent-eval-harness.git
cd agent-eval-harness
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Check the scorer (no model or API key needed)

```bash
python scripts/run_e2e_eval.py   # or: make eval
```

### Run with a live model

Any OpenAI-compatible server works. The results above used vLLM 0.33:

```bash
vllm serve Qwen/Qwen3-8B --enable-auto-tool-choice --tool-call-parser hermes \
  --default-chat-template-kwargs '{"enable_thinking": false}'

export OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=none
agent-eval run --scenarios scenarios/customer_support.json --model Qwen/Qwen3-8B
```

This runs at temperature 0. The table above averages five runs with `--temperature 0.7`. If a run crashes, for example because the server is not up, the command names the error and exits with 1.

OpenAI's own models need only `OPENAI_API_KEY` and a name such as `--model gpt-4o-mini`. They have not been run here.

### Compare runs for regressions

Keep a run you trust as the baseline, and compare a later one with it. The command exits with 1 when success or tool accuracy drops by more than the threshold, or the cost rises by more than 20%:

```bash
cp results/eval_results.json results/baseline.json
# change the agent, run it again, then:
agent-eval compare results/baseline.json results/eval_results.json --threshold 0.05
```

### Run tests

```bash
pytest   # or: make test
```

## Scenario Format

```json
{
  "id": "CS-002",
  "name": "Refund for delivered order",
  "description": "Customer requests refund for a delivered product",
  "user_messages": [
    "I need a refund for order ORD-1001. The headphones stopped working after a week.",
    "Yes, please process the full refund."
  ],
  "expected_tools": [
    {"name": "lookup_order", "args": {"order_id": "ORD-1001"}},
    {"name": "process_refund", "args": {"order_id": "ORD-1001"}}
  ],
  "expected_outcome": "refund_approved",
  "tags": ["refund", "medium"],
  "difficulty": "medium"
}
```

## Project Structure

```
agent-eval-harness/
├── src/agent/
│   ├── graph.py           # LangGraph agent with compiled-graph caching
│   ├── tools.py           # 5 tool definitions (mock backends)
│   ├── schemas.py         # Pydantic typed state and tool schemas
│   ├── prompts.py         # System prompt
│   ├── config.py          # AgentConfig, EvalConfig (YAML-loadable)
│   ├── fixtures.json      # Mock order/inventory data
│   └── cli.py             # Click CLI (run, compare)
├── eval/
│   ├── harness.py         # EvalHarness: scenario replay + trace collection
│   ├── outcome.py         # End state of a run, and how it differs from the expected one
│   ├── scoring.py         # ScenarioScore, SuiteScore, cost estimation
│   ├── scenarios.py       # Scenario/ScenarioSuite loader
│   └── report.py          # Markdown reports, W&B logging
├── scripts/
│   └── run_e2e_eval.py    # Checks the scorer on made-up runs
├── tests/                 # pytest
├── Makefile
└── pyproject.toml
```

## Tech Stack

- **LangGraph** - agent orchestration with typed state graph
- **Pydantic** - tool input/output schemas and config validation
- **pytest** - unit tests, with a scripted model in place of the LLM
- **W&B** - optional experiment tracking and run comparison
- **Click** - CLI for evaluation runs and regression comparison
- **Rich** - terminal output formatting
