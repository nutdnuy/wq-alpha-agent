"""Wrapper around autobrain-sim BrainClient for the Streamlit UI.

Exposes a single function `run_simulation(email, password, expression, settings)`
that authenticates, submits, waits, and returns a dict ready for display.
"""

from __future__ import annotations

from typing import Callable

from brain_client import BrainClient


def run_simulation(
    email: str,
    password: str,
    expression: str,
    settings: dict,
    status_callback: Callable[[str], None] | None = None,
) -> dict:
    """Submit an alpha to BRAIN and return IS metrics + PnL + yearly breakdown.

    Args:
        email: WorldQuant BRAIN email.
        password: WorldQuant BRAIN password.
        expression: FastExpr alpha expression.
        settings: Simulation settings dict (region, universe, neutralization, etc.).
        status_callback: Optional callable invoked with progress strings.

    Returns:
        Dict with keys:
          - alpha_id: str
          - sharpe, fitness, turnover, returns, drawdown, margin: float (from alpha.is)
          - pnl: list of [date, pnl] records
          - yearly: list of {year, pnl, sharpe, days}
          - raw: full alpha dict from API

    Raises:
        Exception: on any API / network / auth failure. Caller should catch.
    """

    def _step(msg: str) -> None:
        if status_callback:
            status_callback(msg)

    _step("Authenticating with WorldQuant BRAIN...")
    client = BrainClient(email=email, password=password)
    client.authenticate()

    _step(f"Submitting expression to BRAIN...\n\n`{expression}`")
    sim = client.simulate(expression=expression, settings=settings)

    _step("Simulation running on BRAIN servers (this typically takes 30-90 seconds)...")
    sim.wait(verbose=False)

    _step(f"Fetching alpha details (alpha_id: {sim.alpha_id})...")
    alpha = sim.get_alpha()

    _step("Fetching PnL records...")
    try:
        pnl = sim.get_pnl()
    except Exception as exc:  # noqa: BLE001
        pnl = {"records": [], "_error": str(exc)}

    _step("Aggregating yearly breakdown...")
    try:
        yearly = sim.get_yearly()
    except Exception as exc:  # noqa: BLE001
        yearly = [{"_error": str(exc)}]

    is_stats = alpha.get("is", {}) or {}

    _step("Done.")
    return {
        "alpha_id": sim.alpha_id,
        "sharpe": is_stats.get("sharpe"),
        "fitness": is_stats.get("fitness"),
        "turnover": is_stats.get("turnover"),
        "returns": is_stats.get("returns"),
        "drawdown": is_stats.get("drawdown"),
        "margin": is_stats.get("margin"),
        "longCount": is_stats.get("longCount"),
        "shortCount": is_stats.get("shortCount"),
        "pnl": pnl,
        "yearly": yearly,
        "raw": alpha,
    }


def format_metric(value, fmt: str = "{:.3f}") -> str:
    """Safely format a metric value for display, returning '—' for None/NaN."""
    if value is None:
        return "—"
    try:
        return fmt.format(float(value))
    except (TypeError, ValueError):
        return str(value)
