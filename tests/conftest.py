"""Synthetic data with known demand and supply shocks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from infl.build import finish_panel


def simulate_category(
    n: int, rng: np.random.Generator, rho: float = 0.3, noise: float = 0.05
) -> tuple[pd.DataFrame, np.ndarray]:
    """Price and quantity growth driven each quarter by one dominant shock.

    A demand shock moves price and quantity the same way; a supply shock moves
    them in opposite directions. Returns log changes and the true shock type.
    """
    kind = rng.choice(np.array(["demand", "supply"]), size=n)
    size = rng.normal(0, 1, size=n) * 0.01
    u_p = size + rng.normal(0, noise * 0.01, n)
    u_q = np.where(kind == "demand", size, -size) + rng.normal(0, noise * 0.01, n)
    dlp, dlq = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        dlp[t] = 0.005 + rho * dlp[t - 1] + u_p[t]
        dlq[t] = 0.007 + rho * dlq[t - 1] + u_q[t]
    return pd.DataFrame({"dlp": dlp, "dlq": dlq}), kind


@pytest.fixture
def synthetic_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A panel in the same shape `build_panel` returns, plus the true labels."""
    rng = np.random.default_rng(42)
    n = 160
    dates = pd.period_range("1985Q1", periods=n, freq="Q")
    frames, truth = [], []
    for i, cat in enumerate(["Food", "Rent", "Electricity", "Recreation", "Insurance"]):
        sim, kind = simulate_category(n, rng)
        price = 100 * np.exp(np.cumsum(sim["dlp"]))
        real = 1000 * (i + 1) * np.exp(np.cumsum(sim["dlq"]))
        frames.append(
            pd.DataFrame(
                {"date": dates, "category": cat, "nominal": price * real / 100, "real": real}
            )
        )
        truth.append(pd.DataFrame({"date": dates, "category": cat, "true": kind}))
    panel = finish_panel(pd.concat(frames, ignore_index=True), "1985Q1")
    return panel, pd.concat(truth, ignore_index=True)
