# 🟢 WQ Alpha Agent

Streamlit chat UI that turns economic hypotheses into **WorldQuant BRAIN FastExpr alpha expressions**, streams the reasoning live, and submits to BRAIN simulation with one click.

Built with the same architecture as `DJ_Agent` — Streamlit + LangChain v1 + OpenAI + InMemoryVectorStore RAG — but wired to `autobrain-sim` for live BRAIN simulation.

## Features

- 💬 **Chat refine loop** — iterate on hypotheses in natural language (TH/EN)
- 🧠 **5-part structured output** — Economic Hypothesis → FastExpr → Viability analysis → Suggested settings → Next iteration hook
- 📚 **RAG over FastExpr operators + alpha archetypes** — the agent calls `lookup_fastexpr_operator` instead of hallucinating syntax
- 🚀 **Preview then Submit** — generated expression + settings are shown inline with a **Submit to BRAIN** button
- 📊 **Live simulation results** — Sharpe / Fitness / Turnover / Drawdown metrics, cumulative PnL chart, yearly breakdown

## Setup

```bash
cd /Users/nuthdanai/Desktop/WQ_Alpha_Agent
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Copy `secrets.toml.example` to `secrets.toml` and fill in:

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

```toml
OPENAI_API_KEY = "sk-..."
WQ_BRAIN_EMAIL = "you@example.com"
WQ_BRAIN_PASSWORD = "your-brain-password"
```

## Run

```bash
streamlit run app.py
```

Then open <http://localhost:8501>.

## Architecture

```
app.py                 # Streamlit chat UI + streaming + Submit handler
wq_knowledge.py        # System prompt + FastExpr operators + alpha archetypes (RAG corpus)
brain_tool.py          # Thin wrapper around autobrain-sim.BrainClient
.streamlit/
  config.toml          # QuantSeras dark theme
  secrets.toml         # API keys + BRAIN credentials (gitignored)
```

### Agent flow

1. User types a hypothesis into `st.chat_input`
2. LangChain agent streams response token-by-token via `agent.stream(stream_mode="messages")`
3. During generation, the agent may call `lookup_fastexpr_operator(query)` for RAG lookup
4. After stream completes, the reply is parsed for ` ```fastexpr ` and ` ```json ` fenced blocks
5. If both are found, a **Submit to BRAIN** button appears inside the assistant message
6. On click, `brain_tool.run_simulation()` authenticates, submits, waits, and returns metrics + PnL
7. Metrics render as `st.metric` cards, PnL as `st.line_chart`, yearly as `st.dataframe`

## Credentials

BRAIN credentials are read from (in order):

1. `.streamlit/secrets.toml` (preferred)
2. Sidebar text inputs (session-only, not persisted)

Never committed to git — `secrets.toml` and `.env` are in `.gitignore`.
