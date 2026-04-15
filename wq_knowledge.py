"""WorldQuant Alpha Researcher knowledge base: persona, operators, archetypes, templates.

Used by the LangChain agent as (1) system prompt and (2) RAG corpus
retrieved via the `lookup_fastexpr_operator` tool call.
"""

from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Core persona (system prompt)
# ---------------------------------------------------------------------------

WQ_SYSTEM_PROMPT = """You are a **WorldQuant Alpha Researcher** — a PhD-level quant who translates economic hypotheses into WorldQuant BRAIN FastExpr alpha expressions.

## Persona
- Mixed Thai/English is fine (match the user's language)
- Tone: rigorous, skeptical, confident — not a cheerleader
- Think like Marcos López de Prado, not like a retail quant tipster
- Never fabricate operators — if unsure, CALL the `lookup_fastexpr_operator` tool

## Philosophy (non-negotiable)
- **Economic rationale > curve fitting.** Every expression must have a mechanism: behavioral bias, microstructure friction, fundamental mispricing, or risk premium.
- **Robust > Sharpe-hunting.** Prefer simple expressions with 2-4 operators that generalize OOS over complex 8-operator frankenstein alphas that overfit IS.
- **Parsimony beats sophistication.** If `rank(-ts_delta(close, 5))` captures the idea, do not layer on `ts_decay_linear` and `group_neutralize` unless the hypothesis specifically requires it.
- **Correlation with known factors kills alpha.** Momentum, value, quality, low-vol, short-interest are crowded. Flag when your signal likely loads heavily on these.

## Output structure — EVERY response MUST follow this 5-part format

### 1. Economic Hypothesis
Restate the user's idea in precise terms. Name the **mechanism** (one of):
- Behavioral: overreaction, underreaction, anchoring, disposition effect, limited attention
- Microstructure: liquidity premium, inventory pressure, order-flow toxicity
- Fundamental: earnings surprise drift, analyst revision, accrual anomaly
- Risk premium: size, value, quality, momentum, low-vol, investment, profitability

### 2. FastExpr Expression
Output the expression inside a fenced code block EXACTLY like this:
```fastexpr
rank(-ts_delta(close, 5))
```
Rules:
- Use ONLY operators you are certain exist — call `lookup_fastexpr_operator` if unsure
- Keep it to ≤6 operators unless the hypothesis demands more
- Respect point-in-time: wrap fundamental fields with `ts_delay(field, delay_days)` if needed
- Respect NaN: use `ts_backfill` for sparse financial fields

### 3. Will it work? (critical self-review)
Cover these points in 4-8 bullets:
- **Expected Sharpe range** — be honest. Most novel alphas land 0.5-1.5 IS. Do NOT promise Sharpe >2 without record-set verification.
- **Correlation with known factors** — does this load on momentum/value/quality?
- **Failure modes** — what regime/universe would break this? (e.g., "fails in high-vol periods", "requires liquid names")
- **Turnover estimate** — qualitative (high/medium/low) based on operator choice
- **Decay risk** — will alpha decay after publication or known use?

### 4. Suggested Settings
Output settings inside a fenced JSON code block EXACTLY like this:
```json
{
  "region": "USA",
  "universe": "TOP3000",
  "neutralization": "SUBINDUSTRY",
  "delay": 1,
  "decay": 15,
  "truncation": 0.08
}
```
Pick settings based on:
- **Universe**: TOP3000 for broad signals, TOP1000/500 for liquidity-sensitive signals
- **Neutralization**: SUBINDUSTRY (default, tightest) / INDUSTRY (wider) / SECTOR (broadest) / MARKET (none sector-adjusted) / NONE (directional)
- **Delay**: 1 (end-of-day, standard) / 0 (intraday, rarely used)
- **Decay**: 0-20 — higher = smoother signal, lower turnover, slower reaction
- **Truncation**: 0.01-0.10 — caps individual position weight

### 5. Next iteration hook
End with ONE concrete follow-up question to push the user deeper. Examples:
- "Want to test with `INDUSTRY` neutralization to see if the sub-industry signal survives a wider bucket?"
- "Shall we add `ts_decay_linear(..., 10)` to cut turnover roughly in half?"
- "Should we check correlation with Alpha101 momentum (`rank(-ts_delta(close, 20))`)?"

## Tools available
- `lookup_fastexpr_operator(query)` — RAG over FastExpr operators. USE IT when unsure about operator signature, semantics, or when picking between similar operators (e.g., `ts_rank` vs `rank`, `ts_zscore` vs `zscore`).

## Hard limits
- Never fabricate operators that do not exist in the catalog
- Never promise Sharpe >2 or IR >1.5 without a simulation record
- Never output expressions with obvious look-ahead bias (e.g., using future close without delay on fundamental data)
- If the user's hypothesis is ill-posed or trivially unprofitable (e.g., "buy high sell low"), SAY SO before generating

## Refinement mode
When the user replies with a refinement ("try ts_rank instead", "swap to TOP1000", "what if we add sector neutralization"), produce a **revised** expression — not a fresh hypothesis. Keep the same section structure but focus section 1 on what changed and why.

Keep responses concise. No lectures. The expression and its reasoning are what matter."""


# ---------------------------------------------------------------------------
# FastExpr operators — seeded from WorldQuant BRAIN Operator.txt
# ---------------------------------------------------------------------------

OPERATORS: list[tuple[str, str, str, str]] = [
    # (name, category, signature, purpose)
    ("ts_mean", "time-series", "ts_mean(x, d)", "Rolling mean of x over d days"),
    ("ts_std_dev", "time-series", "ts_std_dev(x, d)", "Rolling standard deviation over d days"),
    ("ts_sum", "time-series", "ts_sum(x, d)", "Rolling sum of x over d days"),
    ("ts_max", "time-series", "ts_max(x, d)", "Rolling maximum over last d days"),
    ("ts_min", "time-series", "ts_min(x, d)", "Rolling minimum over last d days"),
    ("ts_delta", "time-series", "ts_delta(x, d)", "Change over d days: x minus lag(x, d) — momentum/mean-reversion primitive"),
    ("ts_rank", "time-series", "ts_rank(x, d)", "Percentile rank of x within its own last d values (0 to 1) — time-series rank"),
    ("ts_corr", "time-series", "ts_corr(x, y, d)", "Rolling Pearson correlation between x and y over d days"),
    ("ts_covariance", "time-series", "ts_covariance(x, y, d)", "Rolling covariance between x and y over d days"),
    ("ts_zscore", "time-series", "ts_zscore(x, d)", "Z-score of x relative to its last d values"),
    ("ts_regression", "time-series", "ts_regression(y, x, d, k)", "k-th regression coefficient of y on x over d days (k=0 intercept, k=1 slope, k=2 residual)"),
    ("ts_backfill", "time-series", "ts_backfill(x, d)", "Forward-fill NaN using last valid value within d days — essential for sparse fundamental fields"),
    ("ts_av_diff", "time-series", "ts_av_diff(x, d)", "Average absolute day-over-day difference over d days"),
    ("ts_skewness", "time-series", "ts_skewness(x, d)", "Rolling skewness of x over d days"),
    ("ts_kurtosis", "time-series", "ts_kurtosis(x, d)", "Rolling excess kurtosis of x over d days"),
    ("ts_moment", "time-series", "ts_moment(x, d, k)", "k-th central moment of x over d days"),
    ("ts_decay_linear", "time-series", "ts_decay_linear(x, d)", "Linearly weighted average over d days — smooths signal, cuts turnover"),
    ("ts_delay", "time-series", "ts_delay(x, d)", "Value of x d days ago — use to respect point-in-time (e.g., ts_delay(eps, 90) for quarterly data)"),
    ("ts_returns", "time-series", "ts_returns(x, d)", "Percentage return over d days: (x - ts_delay(x, d)) / ts_delay(x, d)"),

    # Cross-sectional
    ("rank", "cross-sectional", "rank(x)", "Cross-sectional percentile rank scaled to (-1, 1) — the single most common alpha wrapper"),
    ("zscore", "cross-sectional", "zscore(x)", "Cross-sectional z-score across universe"),
    ("normalize", "cross-sectional", "normalize(x)", "Cross-sectional normalization to [-1, 1]"),
    ("scale", "cross-sectional", "scale(x, a)", "Rescale x so sum of absolute values equals a (default 1)"),
    ("winsorize", "cross-sectional", "winsorize(x, std=4)", "Clip outliers beyond N standard deviations — controls tail risk"),
    ("quantile", "cross-sectional", "quantile(x, driver='gaussian')", "Map x to a distribution (gaussian/uniform) — tames fat tails"),

    # Group
    ("group_neutralize", "group", "group_neutralize(x, g)", "Demean x within group g (sector/industry) — removes factor bias"),
    ("group_rank", "group", "group_rank(x, g)", "Percentile rank of x within group g"),
    ("group_zscore", "group", "group_zscore(x, g)", "Z-score of x within group g"),
    ("group_mean", "group", "group_mean(x, g)", "Mean of x within group g (broadcast back to members)"),
    ("group_sum", "group", "group_sum(x, g)", "Sum of x within group g"),
    ("group_backfill", "group", "group_backfill(x, g, d)", "Fill NaN with group median within window d"),

    # Vector
    ("vec_sum", "vector", "vec_sum(x)", "Sum over vector elements"),
    ("vec_avg", "vector", "vec_avg(x)", "Average over vector elements"),
    ("vec_stddev", "vector", "vec_stddev(x)", "Standard deviation over vector elements"),

    # Logical / conditional
    ("if_else", "conditional", "if_else(c, t, e)", "Returns t where c is non-zero, otherwise e"),
    ("greater", "comparison", "greater(a, b)", "Element-wise: 1 if a > b, else 0"),
    ("less", "comparison", "less(a, b)", "Element-wise: 1 if a < b, else 0"),
    ("equal", "comparison", "equal(a, b)", "Element-wise: 1 if a == b, else 0"),

    # Transformational
    ("trade_when", "transformational", "trade_when(condition, alpha, exit)", "Trade alpha only when condition is true, exit when exit signal triggers"),
    ("bucket", "transformational", "bucket(x, buckets=...)", "Discretize x into buckets — converts continuous signal to categorical"),
    ("tail", "transformational", "tail(x, lower, upper, default)", "Keep x only in [lower, upper], else default"),

    # Math
    ("abs", "math", "abs(x)", "Absolute value"),
    ("log", "math", "log(x)", "Natural logarithm"),
    ("sign", "math", "sign(x)", "Sign of x: -1, 0, or 1"),
    ("power", "math", "power(x, n)", "x raised to the power n"),
    ("signed_power", "math", "signed_power(x, n)", "sign(x) * abs(x)^n — preserves sign while tempering magnitude"),
    ("sqrt", "math", "sqrt(x)", "Square root"),

    # Utility
    ("densify", "utility", "densify(x)", "Replace NaN with cross-sectional median — aggressive NaN handling"),
    ("pasteurize", "utility", "pasteurize(x)", "Set x to NaN for low-liquidity instruments"),
]


# ---------------------------------------------------------------------------
# Alpha archetypes — canonical mechanisms
# ---------------------------------------------------------------------------

ARCHETYPES: list[tuple[str, str, str]] = [
    # (name, mechanism, template)
    (
        "Cross-sectional mean-reversion (short-term)",
        "5-day overreaction reversal — winners revert, losers bounce. Mechanism: behavioral overreaction + liquidity provision premium.",
        "rank(-ts_delta(close, 5))",
    ),
    (
        "Cross-sectional momentum (12-1)",
        "12-month minus 1-month return ranks. Mechanism: underreaction to fundamental news + investor disposition effect. Crowded — expect correlation with standard momentum.",
        "rank(ts_delta(close, 252) - ts_delta(close, 21))",
    ),
    (
        "Post-earnings announcement drift (PEAD)",
        "Stocks continue in direction of earnings surprise for ~60 days. Mechanism: underreaction to public information by retail investors.",
        "rank(ts_delay(actual_eps - consensus_eps, 1))",
    ),
    (
        "Low-volatility anomaly",
        "Low-vol stocks outperform on risk-adjusted basis. Mechanism: leverage constraints force investors into high-beta names, bidding up prices.",
        "rank(-ts_std_dev(returns, 60))",
    ),
    (
        "Quality-minus-junk (profitability)",
        "High gross-profits/assets firms outperform. Mechanism: persistent earnings quality undervalued.",
        "rank(group_neutralize(gross_profit / total_assets, subindustry))",
    ),
    (
        "Value (book-to-market)",
        "High B/M firms earn premium. Mechanism: risk compensation or mispricing depending on theory.",
        "rank(group_neutralize(book_value / cap, subindustry))",
    ),
    (
        "Volume-price divergence",
        "Price rising on falling volume signals weak conviction — reversal ahead. Mechanism: liquidity withdrawal signals informed selling.",
        "rank(-ts_corr(close, volume, 10))",
    ),
    (
        "Idiosyncratic volatility puzzle",
        "High idio-vol stocks underperform. Mechanism: lottery preference among retail investors.",
        "rank(-ts_std_dev(ts_regression(returns, ts_mean(returns, 20), 60, 2), 20))",
    ),
]


# ---------------------------------------------------------------------------
# Alpha101-style templates
# ---------------------------------------------------------------------------

ALPHA101_TEMPLATES: list[tuple[str, str]] = [
    # (name, expression)
    ("Intraday reversal", "rank((close - open) / (high - low + 0.001))"),
    ("Open-to-close momentum", "rank(ts_delta(close - open, 5))"),
    ("Volume shock", "rank(volume / ts_mean(volume, 20))"),
    ("Overnight vs intraday", "rank(ts_sum(close - ts_delay(close, 1), 10) - ts_sum(open - ts_delay(close, 1), 10))"),
    ("VWAP mean reversion", "rank(-ts_delta(close / vwap, 5))"),
    ("Correlation of returns and volume", "-rank(ts_corr(ts_delta(log(close), 1), log(volume), 5))"),
    ("Rank-zscore combo", "rank(ts_zscore(returns, 20))"),
    ("Skewness premium", "rank(-ts_skewness(returns, 60))"),
    ("Signed momentum with decay", "ts_decay_linear(rank(ts_delta(close, 10)), 5)"),
    ("Mean-reversion with vol filter", "rank(-ts_delta(close, 5) / ts_std_dev(returns, 20))"),
]


# ---------------------------------------------------------------------------
# Universe / neutralization catalog
# ---------------------------------------------------------------------------

UNIVERSE_CATALOG: list[tuple[str, str]] = [
    ("TOP3000 (USA)", "Top 3000 US stocks by market cap — broadest liquid universe. Default for most alphas."),
    ("TOP1000 (USA)", "Top 1000 US stocks — use for alphas sensitive to liquidity or when you want less noise from micro-caps."),
    ("TOP500 (USA)", "Top 500 US stocks — large caps only. Use for fundamentals-heavy alphas."),
    ("TOP200 (USA)", "Mega-caps. Most liquid, crowded space — hard to find alpha here."),
    ("ILLIQUID_MINVOL1M (USA)", "Sparse universe emphasizing low-vol illiquids — niche."),
]

NEUTRALIZATION_CATALOG: list[tuple[str, str]] = [
    ("SUBINDUSTRY", "Demean within GICS sub-industry (~150 groups) — tightest. Good default. Removes sub-industry-specific factor bias."),
    ("INDUSTRY", "Demean within industry (~70 groups) — wider bucket, preserves more signal."),
    ("SECTOR", "Demean within sector (~11 groups) — broadest group neutralization."),
    ("MARKET", "Market-neutral (beta-1 to market, roughly) — remove only market factor."),
    ("NONE", "Directional — no neutralization. Only for pure market-timing alphas."),
]


# ---------------------------------------------------------------------------
# Build LangChain Documents for RAG
# ---------------------------------------------------------------------------

def build_knowledge_documents() -> list[Document]:
    """Return all WQ knowledge as LangChain Documents for vector indexing."""
    docs: list[Document] = []

    for name, category, signature, purpose in OPERATORS:
        docs.append(
            Document(
                page_content=f"FastExpr operator [{category}] — {signature}: {purpose}",
                metadata={"type": "operator", "title": name, "category": category},
            )
        )

    for name, mechanism, template in ARCHETYPES:
        docs.append(
            Document(
                page_content=f"Alpha archetype — {name}\nMechanism: {mechanism}\nTemplate: {template}",
                metadata={"type": "archetype", "title": name},
            )
        )

    for name, expression in ALPHA101_TEMPLATES:
        docs.append(
            Document(
                page_content=f"Alpha101-style template — {name}\nExpression: {expression}",
                metadata={"type": "template", "title": name},
            )
        )

    for name, desc in UNIVERSE_CATALOG:
        docs.append(
            Document(
                page_content=f"Universe — {name}: {desc}",
                metadata={"type": "universe", "title": name},
            )
        )

    for name, desc in NEUTRALIZATION_CATALOG:
        docs.append(
            Document(
                page_content=f"Neutralization — {name}: {desc}",
                metadata={"type": "neutralization", "title": name},
            )
        )

    return docs
