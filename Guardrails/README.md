# Guardrails in LangChain v1: concepts

Read this alongside `guardrails.ipynb`.

## 1. What is a guardrail?

An LLM agent is **non-deterministic**. It can be manipulated by its input, it can leak data, and it can take actions you didn't intend. A **guardrail** is a check placed around the agent that can **block**, **modify**, or **pause** what flows through it.

Guardrails protect three things:

| What | Risk | Example guardrail |
|---|---|---|
| **Input** | Prompt injection, off-topic or abusive requests, PII sent to a third-party LLM | Keyword filter, PII redaction |
| **Actions** | The agent refunds, deletes, or sends something it shouldn't | Human-in-the-loop approval |
| **Output** | Policy violations, leaked data, harmful content | LLM-as-judge, PII redaction on output |

## 2. Two kinds of guardrails

| | Deterministic | Model-based |
|---|---|---|
| How | Regex, keyword lists, rules | Another LLM judges the text |
| Speed and cost | Instant and free | Slower, +1 LLM call |
| Strength | Predictable and auditable | Understands *meaning* ("buy it on that big orange website") |
| Weakness | Easy to get around with rephrasing (`h4ck`) | Can be wrong, and is itself attackable |

**Best practice:** layer both. Use cheap deterministic checks first, then model-based checks where meaning matters. This is called **defence in depth**.

## 3. Guardrails as middleware

In LangChain v1, `create_agent(..., middleware=[...])` lets you hook into the agent loop:

| Hook | Runs | Good for |
|---|---|---|
| `before_agent` | Once per `invoke`, at the start | Input filtering and auth checks. Can `jump_to: "end"` to skip everything |
| `before_model` | Before **every** LLM call | Scrubbing messages (PII), trimming context |
| `after_model` | After every LLM call | Inspecting tool calls (HITL), scrubbing output |
| `wrap_tool_call` | Around each tool execution | Per-tool rules (e.g. auto-approve small refunds) |
| `after_agent` | Once, at the end | Final output check (LLM judge) |

Two ways to write one:
- A **decorator**: `@before_agent`, `@after_agent` and similar. Use this for a single hook.
- A **class**: subclass `AgentMiddleware`. Use this for several hooks or for configuration.

**Ordering:** `before_*` hooks run in list order, and `after_*` hooks run in **reverse** list order. So put the cheapest filter first.

**Short-circuiting:** a hook declared with `can_jump_to=["end"]` can return `{"jump_to": "end"}` to stop the agent immediately.

**Replacing a message:** the `messages` state uses the `add_messages` reducer. Returning a message with the **same `id`** replaces the existing one instead of appending.

## 4. The four guardrails in the notebook

### PIIMiddleware (deterministic)
Detects `email`, `credit_card`, `ip`, `mac_address` and `url`, plus any custom type defined with a regex `detector`. It has four strategies:
- `redact`: `[REDACTED_EMAIL]`
- `mask`: `****1111`
- `hash`: `<email_hash:ab12…>`. The same input always gives the same hash, which is useful for analytics.
- `block`: raises `PIIDetectionError`

`apply_to_input`, `apply_to_output` and `apply_to_tool_results` choose which messages are scrubbed. The original value is **replaced in state**, so it never reaches the LLM, the checkpoints, or the logs.

### before_agent input filter (deterministic)
Checks the user message against a list of banned phrases. On a match it returns a refusal and `jump_to: "end"`, so the **model is never called**.

### after_agent output judge (model-based)
A small model with `with_structured_output(SafetyVerdict)` checks the final reply against a written policy. If the reply breaks the policy, it is replaced with a safe one before the user sees it.

### HumanInTheLoopMiddleware (human)
Pauses **before risky tools run**. It needs a **checkpointer** and a `thread_id`, because the paused state must be saved. The pause appears as `result["__interrupt__"]`. Resume with:

```python
agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
# or {"type": "edit", "edited_action": {"name": "issue_refund", "args": {...}}}
# or {"type": "reject", "message": "reason shown to the model"}
```

## 5. The end-to-end flow

```
USER
 │
 ├─[before_agent]  banned phrase? ──► canned refusal, END  (0 LLM calls)
 │
 ├─[PII before_model]  email/card/phone → redacted or masked; api key → BLOCK (exception)
 │
 ├─ MODEL decides ──► wants issue_refund? ──[HITL]──► PAUSE → human approve / edit / reject
 │
 ├─ TOOLS run ──[PII on tool results]──► scrubbed data goes back to the model
 │
 ├─[after_agent]  LLM judge: policy OK? ──no──► replace the reply with a safe one
 │
 ▼
USER sees only the safe, scrubbed answer
```

## 6. Limitations to keep in mind

- Regex PII detection misses anything you didn't write a pattern for, such as names and addresses. For those, use NER-based tools like Microsoft Presidio.
- Keyword filters are easy to get around, so pair them with a model-based check.
- An LLM judge adds latency and cost, and can produce false positives. Keep its policy short and specific.
- HITL doesn't scale to every call. Reserve it for **irreversible** or **high-value** actions.
- Guardrails reduce risk; they do not remove it. Also restrict what tools can do: least privilege.
