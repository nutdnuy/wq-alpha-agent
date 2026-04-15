"""WQ Alpha Agent — Streamlit chat app for generating WorldQuant BRAIN alphas.

Stack:
- Streamlit (chat UI + QuantSeras dark theme)
- LangChain v1 `create_agent` with streaming
- OpenAI LLM (GPT-5.4 / GPT-4.1) + embeddings
- In-memory vector store for RAG over FastExpr operators + alpha archetypes
- autobrain-sim for live BRAIN simulation submission
"""

from __future__ import annotations

import json
import re
from typing import Iterator

import pandas as pd
import streamlit as st
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from wq_knowledge import WQ_SYSTEM_PROMPT, build_knowledge_documents
from brain_tool import format_metric, run_simulation


# =============================================================================
# Helpers
# =============================================================================

FASTEXPR_RE = re.compile(r"```fastexpr\s*\n(.*?)```", re.DOTALL)
SETTINGS_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL)


def load_secret(key: str) -> str:
    """Load a value from .streamlit/secrets.toml if available."""
    try:
        return st.secrets.get(key, "")
    except (FileNotFoundError, Exception):
        return ""


def extract_text(msg) -> str:
    """Extract plain markdown text from a LangChain message (handles both
    Chat Completions and Responses API content shapes)."""
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                btype = block.get("type")
                if btype in ("text", "output_text"):
                    parts.append(block.get("text", ""))
                elif btype == "reasoning":
                    continue
            elif isinstance(block, str):
                parts.append(block)
        return "".join(p for p in parts if p)
    return str(content)


def parse_assistant_reply(text: str) -> tuple[str | None, dict | None]:
    """Extract FastExpr expression and settings dict from an agent reply."""
    expression = None
    settings = None

    m_expr = FASTEXPR_RE.search(text)
    if m_expr:
        expression = m_expr.group(1).strip()

    m_set = SETTINGS_RE.search(text)
    if m_set:
        try:
            settings = json.loads(m_set.group(1).strip())
        except json.JSONDecodeError:
            settings = None

    return expression, settings


def stream_agent_chunks(agent, messages) -> Iterator[str]:
    """Yield text chunks from a LangChain agent in streaming mode."""
    try:
        for chunk, _meta in agent.stream(
            {"messages": messages},
            stream_mode="messages",
        ):
            content = getattr(chunk, "content", None)
            if isinstance(content, str) and content:
                yield content
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        btype = block.get("type")
                        if btype in ("text", "output_text"):
                            txt = block.get("text", "")
                            if txt:
                                yield txt
    except Exception as exc:  # noqa: BLE001
        yield f"\n\n⚠️ **Streaming error**: {exc}"


# =============================================================================
# Page config
# =============================================================================

st.set_page_config(
    page_title="WQ Alpha Agent",
    page_icon="🟢",
    layout="centered",
    initial_sidebar_state="expanded",
)


# =============================================================================
# Custom CSS — QuantSeras dark theme (per CLAUDE.md visual design system)
# =============================================================================

CUSTOM_CSS = """
<style>
/* Hide Streamlit chrome */
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

/* QuantSeras palette */
:root {
    --wq-bg: #121212;
    --wq-surface-1: #1D1D1D;
    --wq-surface-2: #212121;
    --wq-surface-3: #242424;
    --wq-border: rgba(255, 255, 255, 0.08);
    --wq-primary: #69F0AE;
    --wq-primary-variant: #00C853;
    --wq-secondary: #03DAC6;
    --wq-profit: #00E676;
    --wq-loss: #FF5252;
    --wq-error: #CF6679;
    --wq-warning: #FFB74D;
    --wq-text-high: rgba(255, 255, 255, 0.87);
    --wq-text-med: rgba(255, 255, 255, 0.60);
    --wq-text-dis: rgba(255, 255, 255, 0.38);
    --wq-mono: 'JetBrains Mono', 'IBM Plex Mono', Consolas, monospace;
}

.stApp {
    background: var(--wq-bg);
}

/* =========================== HERO =========================== */
.wq-hero {
    text-align: center;
    padding: 1.25rem 0 1.25rem 0;
    border-bottom: 1px solid var(--wq-border);
    margin-bottom: 1.25rem;
}
.wq-hero h1 {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #69F0AE 0%, #03DAC6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    letter-spacing: -0.02em;
    line-height: 1.1;
}
.wq-hero .tagline {
    color: var(--wq-text-med);
    font-size: 0.78rem;
    margin-top: 0.4rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-family: var(--wq-mono);
}

/* =========================== SIDEBAR =========================== */
.wq-sidebar-brand {
    text-align: center;
    padding: 0.5rem 0 1rem 0;
    border-bottom: 1px solid var(--wq-border);
    margin-bottom: 0.75rem;
}
.wq-sidebar-brand h2 {
    font-size: 1.5rem;
    font-weight: 700;
    margin: 0;
    color: var(--wq-primary);
}
.wq-sidebar-brand p {
    color: var(--wq-text-med);
    font-size: 0.7rem;
    margin-top: 0.25rem;
    letter-spacing: 0.05em;
    font-family: var(--wq-mono);
}

.wq-section {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: var(--wq-text-med);
    margin: 1rem 0 0.4rem 0;
    font-weight: 600;
    font-family: var(--wq-mono);
}

.wq-model-info {
    background: var(--wq-surface-1);
    border: 1px solid var(--wq-border);
    border-left: 3px solid var(--wq-primary);
    border-radius: 8px;
    padding: 0.65rem 0.85rem;
    margin: 0.5rem 0 0.25rem 0;
    font-size: 0.78rem;
    color: var(--wq-text-med);
    line-height: 1.5;
}
.wq-model-info .label {
    color: var(--wq-primary);
    font-weight: 600;
    font-family: var(--wq-mono);
}

/* =========================== CHAT =========================== */
[data-testid="stChatMessage"] {
    background: var(--wq-surface-1);
    border: 1px solid var(--wq-border);
    border-radius: 12px;
    padding: 1rem 1.25rem !important;
    margin-bottom: 0.75rem;
}

[data-testid="stChatInput"] {
    background: var(--wq-surface-1) !important;
    border: 1px solid var(--wq-border) !important;
    border-radius: 12px !important;
}
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--wq-text-high) !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--wq-primary) !important;
    box-shadow: 0 0 0 2px rgba(105, 240, 174, 0.2) !important;
}

/* Monospace all code blocks + inline code */
[data-testid="stChatMessage"] code,
[data-testid="stChatMessage"] pre {
    font-family: var(--wq-mono) !important;
    font-size: 0.85rem;
}
[data-testid="stChatMessage"] pre {
    background: var(--wq-surface-2) !important;
    border: 1px solid var(--wq-border);
    border-radius: 6px;
    padding: 0.75rem !important;
}

/* =========================== BUTTONS =========================== */
.stButton > button {
    background: var(--wq-surface-1);
    border: 1px solid var(--wq-border);
    color: var(--wq-text-high);
    border-radius: 8px;
    font-weight: 500;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    border-color: var(--wq-primary);
    color: var(--wq-primary);
    background: rgba(105, 240, 174, 0.08);
}

/* Primary button variant (Submit to BRAIN) */
.stButton > button[kind="primary"] {
    background: var(--wq-primary) !important;
    color: #000000 !important;
    border: none !important;
    font-weight: 600;
}
.stButton > button[kind="primary"]:hover {
    background: var(--wq-primary-variant) !important;
    color: #000000 !important;
}

/* =========================== METRIC CARDS =========================== */
[data-testid="stMetric"] {
    background: var(--wq-surface-1);
    border: 1px solid var(--wq-border);
    border-radius: 8px;
    padding: 0.75rem 1rem;
}
[data-testid="stMetricLabel"] {
    color: var(--wq-text-med) !important;
    font-size: 0.72rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
[data-testid="stMetricValue"] {
    font-family: var(--wq-mono) !important;
    font-variant-numeric: tabular-nums;
    color: var(--wq-text-high) !important;
}

/* =========================== INPUTS =========================== */
.stTextInput input,
div[data-baseweb="select"] > div {
    background: var(--wq-surface-1) !important;
    border-color: var(--wq-border) !important;
    color: var(--wq-text-high) !important;
}
.stTextInput input:focus {
    border-color: var(--wq-primary) !important;
}

/* Slider */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: var(--wq-primary) !important;
    border-color: var(--wq-primary) !important;
}

/* =========================== LANDING CARDS =========================== */
.wq-feature {
    background: var(--wq-surface-1);
    border: 1px solid var(--wq-border);
    border-radius: 10px;
    padding: 1.25rem;
    height: 100%;
    transition: all 0.2s;
}
.wq-feature:hover {
    border-color: rgba(105, 240, 174, 0.3);
    transform: translateY(-1px);
}
.wq-feature .icon {
    font-size: 1.6rem;
    margin-bottom: 0.4rem;
}
.wq-feature h3 {
    color: var(--wq-primary);
    font-size: 0.95rem;
    margin: 0 0 0.4rem 0;
    font-family: var(--wq-mono);
}
.wq-feature p {
    color: var(--wq-text-med);
    font-size: 0.82rem;
    margin: 0;
    line-height: 1.5;
}

/* Info boxes */
[data-testid="stAlert"] {
    background: var(--wq-surface-1) !important;
    border: 1px solid var(--wq-border) !important;
    border-left: 3px solid var(--wq-secondary) !important;
    border-radius: 8px !important;
}

[data-testid="stCaptionContainer"] {
    color: var(--wq-text-dis) !important;
    font-family: var(--wq-mono);
    font-size: 0.72rem !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# Model catalog
# =============================================================================

MODEL_CATALOG: dict[str, dict] = {
    "gpt-5.4": {
        "label": "GPT-5.4",
        "desc": "Frontier reasoning — best for complex alpha design",
        "reasoning": True,
    },
    "gpt-4.1": {
        "label": "GPT-4.1",
        "desc": "Strong general-purpose, no reasoning trace",
        "reasoning": False,
    },
    "gpt-4o": {
        "label": "GPT-4o (legacy)",
        "desc": "Fast + cheap — good for iterative refinement",
        "reasoning": False,
    },
}

REASONING_LEVELS = ["none", "low", "medium", "high", "xhigh"]


# =============================================================================
# Sidebar
# =============================================================================

with st.sidebar:
    st.markdown(
        '<div class="wq-sidebar-brand">'
        '<h2>🟢 WQ Alpha</h2>'
        '<p>Hypothesis → FastExpr → BRAIN</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="wq-section">🔑 OpenAI</div>', unsafe_allow_html=True)
    openai_secret = load_secret("OPENAI_API_KEY")
    if openai_secret:
        api_key = openai_secret
        st.success("✅ Loaded from secrets", icon="🔒")
    else:
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            label_visibility="collapsed",
        )

    st.markdown('<div class="wq-section">🧠 Model</div>', unsafe_allow_html=True)
    model_name = st.selectbox(
        "Model",
        options=list(MODEL_CATALOG.keys()),
        index=0,
        format_func=lambda m: MODEL_CATALOG[m]["label"],
        label_visibility="collapsed",
    )
    info = MODEL_CATALOG[model_name]
    st.markdown(
        f'<div class="wq-model-info">'
        f'<span class="label">{model_name}</span><br>'
        f'{info["desc"]}'
        f'</div>',
        unsafe_allow_html=True,
    )

    if info["reasoning"]:
        st.markdown('<div class="wq-section">⚡ Reasoning</div>', unsafe_allow_html=True)
        reasoning_effort = st.select_slider(
            "Reasoning",
            options=REASONING_LEVELS,
            value="medium",
            label_visibility="collapsed",
            help="สูง = คิดลึกขึ้น ตอบดีขึ้น แต่ช้าและแพงกว่า",
        )
        temperature = None
    else:
        reasoning_effort = None
        st.markdown('<div class="wq-section">🌡️ Temperature</div>', unsafe_allow_html=True)
        temperature = st.slider(
            "Temperature", 0.0, 1.0, 0.3, 0.1,
            label_visibility="collapsed",
            help="ต่ำ = คงเส้นคงวา / สูง = สร้างสรรค์ (สำหรับ alpha แนะนำ ≤0.5)",
        )

    st.markdown('<div class="wq-section">🟢 WorldQuant BRAIN</div>', unsafe_allow_html=True)
    st.caption(
        "ใส่ credentials ของ **บัญชี BRAIN ของคุณเอง** — "
        "ไม่มี account? [สมัครที่นี่](https://platform.worldquantbrain.com)"
    )
    wq_email = st.text_input(
        "BRAIN Email",
        value=load_secret("WQ_BRAIN_EMAIL"),
        placeholder="you@example.com",
        autocomplete="email",
        help="อีเมลที่ใช้ login WorldQuant BRAIN platform",
    )
    wq_password = st.text_input(
        "BRAIN Password",
        type="password",
        value=load_secret("WQ_BRAIN_PASSWORD"),
        placeholder="password",
        autocomplete="current-password",
        help="รหัสผ่านจะอยู่แค่ใน session ปัจจุบัน ไม่ถูก log/persist ที่ไหน",
    )
    if wq_email and wq_password:
        st.success(f"✅ BRAIN ready · `{wq_email}`", icon="🔒")
    else:
        st.warning("BRAIN credentials required to submit alphas", icon="⚠️")

    st.markdown('<div class="wq-section">⚙️ Actions</div>', unsafe_allow_html=True)
    if st.button("🔄 Clear conversation", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("💡 RAG over FastExpr operators + alpha archetypes")
    st.caption("Powered by autobrain-sim · LangChain v1 · Streamlit")


# =============================================================================
# Hero
# =============================================================================

st.markdown(
    '<div class="wq-hero">'
    '<h1>🟢 WorldQuant Alpha Agent</h1>'
    '<div class="tagline">Economic Hypothesis → FastExpr → BRAIN Simulation</div>'
    '</div>',
    unsafe_allow_html=True,
)


# =============================================================================
# Gate — require OpenAI key
# =============================================================================

if not api_key:
    st.info("👈 ใส่ OpenAI API Key ที่ sidebar เพื่อเริ่มสร้าง alpha")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="wq-feature">'
            '<div class="icon">🧠</div>'
            '<h3>Hypothesis</h3>'
            '<p>เล่า economic idea แบบภาษาคน — agent แปลงเป็น FastExpr ให้</p>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="wq-feature">'
            '<div class="icon">📚</div>'
            '<h3>Operators</h3>'
            '<p>RAG ค้น operator + Alpha101 templates — ไม่ hallucinate syntax</p>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="wq-feature">'
            '<div class="icon">🚀</div>'
            '<h3>Simulate</h3>'
            '<p>Preview → กด Submit → autobrain-sim ยิงตรงเข้า BRAIN → Sharpe/PnL</p>'
            '</div>',
            unsafe_allow_html=True,
        )
    st.stop()


# =============================================================================
# Build vector store + agent (cached)
# =============================================================================

@st.cache_resource(show_spinner="📚 Indexing FastExpr operators + alpha archetypes...")
def build_vector_store(_api_key: str) -> InMemoryVectorStore:
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=_api_key,
    )
    store = InMemoryVectorStore(embeddings)
    store.add_documents(build_knowledge_documents())
    return store


@st.cache_resource(show_spinner="🟢 Initializing WQ Alpha Agent...")
def build_agent(_api_key: str, _model: str, _temperature, _reasoning):
    vector_store = build_vector_store(_api_key)

    @tool
    def lookup_fastexpr_operator(query: str) -> str:
        """Look up WorldQuant FastExpr operators, alpha archetypes, Alpha101 templates,
        and universe/neutralization options.

        Use this tool when:
        - Unsure whether an operator exists (e.g., 'does ts_decay_linear take a decay param?')
        - Picking between similar operators (ts_rank vs rank, ts_zscore vs zscore)
        - Looking for a canonical template for a given economic mechanism
        - Choosing a universe or neutralization level

        Returns up to 4 relevant catalog entries.
        """
        hits = vector_store.similarity_search(query, k=4)
        if not hits:
            return "No relevant operator/archetype/template found."
        return "\n\n".join(
            f"[{doc.metadata.get('type')}] {doc.metadata.get('title')}\n{doc.page_content}"
            for doc in hits
        )

    llm_kwargs: dict = {"model": _model, "api_key": _api_key}
    if _reasoning is not None and _reasoning != "none":
        llm_kwargs["reasoning_effort"] = _reasoning
        llm_kwargs["use_responses_api"] = True
    elif _temperature is not None:
        llm_kwargs["temperature"] = _temperature

    llm = ChatOpenAI(**llm_kwargs)

    return create_agent(
        model=llm,
        tools=[lookup_fastexpr_operator],
        system_prompt=WQ_SYSTEM_PROMPT,
    )


try:
    agent = build_agent(api_key, model_name, temperature, reasoning_effort)
except Exception as exc:  # noqa: BLE001
    st.error(f"Failed to build agent: {exc}")
    st.stop()


# =============================================================================
# Chat state
# =============================================================================

def _seed_messages() -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": (
                "สวัสดีครับ ผมคือ **WQ Alpha Researcher** 🟢\n\n"
                "เล่า **economic hypothesis** หรือ **market observation** ของคุณมา "
                "ไม่ต้องเขียนเป็น math — ภาษาคนได้เลย:\n\n"
                "- *\"low-vol stocks outperform after rate cuts\"*\n"
                "- *\"หุ้นที่ analyst ปรับ target ขึ้น มักวิ่งต่ออีก 2 สัปดาห์\"*\n"
                "- *\"high short interest + earnings beat = short squeeze setup\"*\n\n"
                "ผมจะแปลงเป็น **FastExpr expression** + วิเคราะห์ว่าน่าจะ work ไหม + "
                "แนะนำ simulation settings ให้ เสร็จแล้วกด **Submit to BRAIN** เพื่อ simulate จริง"
            ),
            "expression": None,
            "settings": None,
            "sim_result": None,
            "sim_error": None,
        }
    ]


if "messages" not in st.session_state:
    st.session_state.messages = _seed_messages()


def render_sim_result(result: dict) -> None:
    """Render simulation metrics + yearly breakdown + PnL chart."""
    st.markdown("#### 📊 Simulation Results (IS)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sharpe", format_metric(result.get("sharpe"), "{:.2f}"))
    c2.metric("Fitness", format_metric(result.get("fitness"), "{:.2f}"))
    c3.metric("Turnover", format_metric(result.get("turnover"), "{:.1%}"))
    c4.metric("Returns", format_metric(result.get("returns"), "{:.1%}"))

    c5, c6, c7 = st.columns(3)
    c5.metric("Drawdown", format_metric(result.get("drawdown"), "{:.1%}"))
    c6.metric("Margin (bps)", format_metric(
        (result.get("margin") or 0) * 10000 if result.get("margin") is not None else None,
        "{:.1f}",
    ))
    c7.metric("Alpha ID", str(result.get("alpha_id") or "—"))

    # PnL chart
    pnl = result.get("pnl") or {}
    records = pnl.get("records") if isinstance(pnl, dict) else None
    if records:
        try:
            df = pd.DataFrame(records, columns=["date", "pnl"] + [f"col{i}" for i in range(max(0, len(records[0]) - 2))])
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")
            df["cum_pnl"] = df["pnl"].astype(float).cumsum()
            st.markdown("##### Cumulative PnL")
            st.line_chart(df[["cum_pnl"]], color="#00E676")
        except Exception as exc:  # noqa: BLE001
            st.caption(f"Could not render PnL chart: {exc}")

    # Yearly breakdown
    yearly = result.get("yearly") or []
    if yearly and isinstance(yearly[0], dict) and "year" in yearly[0]:
        st.markdown("##### Yearly Breakdown")
        ydf = pd.DataFrame(yearly)
        st.dataframe(ydf, use_container_width=True, hide_index=True)


def render_message(msg: dict, msg_idx: int) -> None:
    """Render a single chat message, including the Submit to BRAIN button
    and sim results if present."""
    avatar = "🟢" if msg["role"] == "assistant" else "🙋"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

        if msg["role"] != "assistant":
            return

        expression = msg.get("expression")
        settings = msg.get("settings")

        if expression and settings:
            st.divider()
            sim_result = msg.get("sim_result")
            sim_error = msg.get("sim_error")

            if sim_result:
                render_sim_result(sim_result)
            elif sim_error:
                st.error(f"❌ Simulation failed: {sim_error}")
            else:
                col_a, col_b = st.columns([3, 2])
                with col_a:
                    st.caption(
                        f"Expression ready · universe: `{settings.get('universe', '?')}` · "
                        f"neutralization: `{settings.get('neutralization', '?')}` · "
                        f"decay: `{settings.get('decay', '?')}`"
                    )
                with col_b:
                    if st.button(
                        "🚀 Submit to BRAIN",
                        key=f"submit_{msg_idx}",
                        type="primary",
                        use_container_width=True,
                    ):
                        if not wq_email or not wq_password:
                            st.session_state.messages[msg_idx]["sim_error"] = (
                                "BRAIN credentials missing — add them in the sidebar."
                            )
                            st.rerun()
                        else:
                            with st.status(
                                "Submitting to WorldQuant BRAIN...",
                                expanded=True,
                            ) as status:
                                def _cb(m: str) -> None:
                                    status.write(m)

                                try:
                                    result = run_simulation(
                                        email=wq_email,
                                        password=wq_password,
                                        expression=expression,
                                        settings=settings,
                                        status_callback=_cb,
                                    )
                                    st.session_state.messages[msg_idx]["sim_result"] = result
                                    status.update(
                                        label=f"✅ Done · Sharpe {format_metric(result.get('sharpe'), '{:.2f}')}",
                                        state="complete",
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    st.session_state.messages[msg_idx]["sim_error"] = str(exc)
                                    status.update(label=f"❌ {exc}", state="error")
                            st.rerun()


# =============================================================================
# Render conversation so far
# =============================================================================

for idx, msg in enumerate(st.session_state.messages):
    render_message(msg, idx)


# =============================================================================
# Suggestion chips (only when just the greeting)
# =============================================================================

SUGGESTIONS = [
    "Short-term mean reversion on TOP1000 US stocks",
    "หุ้นที่ analyst ปรับ target ขึ้นแรงๆ มี drift ต่ออีก 2 สัปดาห์",
    "Low volatility anomaly — neutralized by sector",
    "Volume-price divergence: price up + volume down = reversal",
]

pending_prompt: str | None = None

if len(st.session_state.messages) == 1:
    st.markdown("**💡 ลองเริ่มจาก hypothesis เหล่านี้:**")
    cols = st.columns(2)
    for i, text in enumerate(SUGGESTIONS):
        with cols[i % 2]:
            if st.button(text, use_container_width=True, key=f"sug_{i}"):
                pending_prompt = text


# =============================================================================
# Chat input
# =============================================================================

user_input = st.chat_input("เล่า economic hypothesis หรือ market observation...")
prompt = pending_prompt or user_input

if prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "expression": None,
        "settings": None,
        "sim_result": None,
        "sim_error": None,
    })

    with st.chat_message("user", avatar="🙋"):
        st.markdown(prompt)

    agent_messages = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]

    with st.chat_message("assistant", avatar="🟢"):
        try:
            full_response = st.write_stream(
                stream_agent_chunks(agent, agent_messages)
            )
        except Exception as exc:  # noqa: BLE001
            full_response = f"⚠️ **Error**: {exc}"
            st.markdown(full_response)

    expression, settings = parse_assistant_reply(full_response or "")

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response or "",
        "expression": expression,
        "settings": settings,
        "sim_result": None,
        "sim_error": None,
    })

    st.rerun()
