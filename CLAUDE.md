# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

All commands assume CWD = project root and use `./venv/bin/...` — never system Python (LangChain 1.x requires ≥3.10; this project uses **Python 3.13** from `/opt/anaconda3/bin/python3.13`).

```bash
# First-time setup
/opt/anaconda3/bin/python3.13 -m venv venv
./venv/bin/pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then fill in

# Run app
./venv/bin/streamlit run app.py

# Smoke test (no API calls, verifies imports + knowledge base build)
./venv/bin/python -c "from wq_knowledge import build_knowledge_documents; print(len(build_knowledge_documents()))"

# Syntax check all modules
./venv/bin/python -m py_compile app.py wq_knowledge.py brain_tool.py
```

Credentials live in `.streamlit/secrets.toml` (gitignored). A reference copy exists at `/Users/nuthdanai/Desktop/Alpha_AI_for_WQ/Improve_fundemental_alpha/.env` — copy `OPENAI_API_KEY`, `WQ_BRAIN_EMAIL`, `WQ_BRAIN_PASSWORD` from there.

## Architecture

### Three-file agent

- **`app.py`** — Streamlit UI, LangChain agent orchestration, streaming, message state, Submit-to-BRAIN handler. Theme is **QuantSeras Design System** (dark `#121212` + desaturated green `#69F0AE`) per the global `~/.claude/CLAUDE.md` — do NOT introduce other palettes.
- **`wq_knowledge.py`** — `WQ_SYSTEM_PROMPT` + `build_knowledge_documents()`. The system prompt is **load-bearing**: it dictates the exact 5-section reply format that `app.py` parses by regex. Changing section order or fence labels breaks the UI.
- **`brain_tool.py`** — Single function `run_simulation(email, password, expression, settings, status_callback)` wrapping `autobrain-sim.BrainClient`. Called directly from the Streamlit button handler — **not** exposed as a LangChain tool (simulations cost BRAIN quota; keep the human in the loop).

### The streaming → parse → submit contract

The assistant reply MUST contain two fenced code blocks for the Submit flow to work:

````
```fastexpr
rank(-ts_delta(close, 5))
```

```json
{"region": "USA", "universe": "TOP3000", "neutralization": "SUBINDUSTRY", "delay": 1, "decay": 15, "truncation": 0.08}
```
````

`app.py:parse_assistant_reply()` extracts these with `FASTEXPR_RE` and `SETTINGS_RE`. If either fails to parse, the Submit button never renders. When editing the system prompt, preserve the exact fence tokens (```fastexpr and ```json).

### RAG: one tool, one vector store

The agent has **one** tool — `lookup_fastexpr_operator(query)` — defined as a closure inside `build_agent()` so it captures the cached `InMemoryVectorStore`. The store indexes 77 docs: ~48 FastExpr operators + 8 alpha archetypes + 10 Alpha101 templates + universe/neutralization catalog. All seeded from `wq_knowledge.py` — no external data files.

### Message state shape

`st.session_state.messages` is a list of dicts, each with:

```python
{"role": "user" | "assistant", "content": str,
 "expression": str | None, "settings": dict | None,
 "sim_result": dict | None, "sim_error": str | None}
```

The `sim_result` field is populated in-place when the Submit button handler completes, then `st.rerun()` re-renders the message with metric cards and PnL chart. The button key is `f"submit_{msg_idx}"` — index is stable because messages are append-only.

### LLM routing

`MODEL_CATALOG` in `app.py` defines three OpenAI models. GPT-5.4 routes through `use_responses_api=True` with `reasoning_effort`; GPT-4.1 and GPT-4o use standard chat-completions with `temperature`. These two paths are mutually exclusive — see the sidebar logic. When adding a new model, set the `reasoning` flag in the catalog and the sidebar handles the rest.

### Streaming

`stream_agent_chunks()` uses `agent.stream(..., stream_mode="messages")` which yields `(AIMessageChunk, metadata)` tuples. It extracts text from both the Chat Completions content string and the Responses API content-block list (reasoning blocks are filtered). Feeds `st.write_stream()` which returns the concatenated final string — that string is then regex-parsed.

## Related projects (read-only references)

- `/Users/nuthdanai/Desktop/DJ_Agent/` — architectural parent. Same Streamlit + LangChain v1 + OpenAI pattern; copy UX patterns from here (sidebar structure, caching, suggestion chips). Do NOT copy the red/gold palette.
- `/Users/nuthdanai/Desktop/Wq/brain/brain_client.py` — source of the `BrainClient` API. `simulate()` returns a `SimulationResult` with `.wait()`, `.get_alpha()`, `.get_pnl()`, `.get_yearly()`. `is` stats dict has keys: `sharpe`, `fitness`, `turnover`, `returns`, `drawdown`, `margin`, `longCount`, `shortCount`.
- `/Users/nuthdanai/Desktop/Alpha_AI_for_WQ/Improve_fundemental_alpha/Operator.txt` — authoritative FastExpr operator catalog. When adding operators to `wq_knowledge.py`, check this file first.

## Editing guardrails

- **Don't break the parse contract.** If you change `WQ_SYSTEM_PROMPT`, keep the `fastexpr` and `json` fence labels exactly as they are.
- **Don't expose `run_simulation` as a LangChain tool.** Simulations cost BRAIN quota and must remain behind the user-clicked button.
- **Don't mix design systems.** QuantSeras only — no red/gold, no generic "modern gradient", no SaaS blue.
- **Fabricated operators are the #1 agent failure mode.** When adding archetypes or templates, verify every operator against `Operator.txt` — the agent's self-correction depends on the RAG corpus being accurate.
