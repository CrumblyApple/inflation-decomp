"""Naive forecasts that later models must beat.

Both forecast next quarter's headline inflation, re-estimated each quarter
using only data up to that quarter, and are scored over the test period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg


def random_walk(y: pd.Series) -> pd.Series:
    """Forecast for t is the value at t-1."""
    return y.shift(1)


def ar_one_step(y: pd.Series, lags: int, test_start: pd.Period) -> pd.Series:
    """One-step-ahead AR(lags) forecasts for every quarter from test_start on."""
    y = y.dropna()
    preds = {}
    for t in y.index[y.index >= test_start]:
        history = y[y.index < t].to_numpy()
        fit = AutoReg(history, lags=lags, trend="c").fit()
        preds[t] = fit.predict(start=len(history), end=len(history))[0]
    return pd.Series(preds, name="ar")


def score(
    actual: pd.Series, forecasts: dict[str, pd.Series], test_start: pd.Period
) -> pd.DataFrame:
    rows = []
    for name, f in forecasts.items():
        err = (actual - f)[actual.index >= test_start].dropna()
        rows.append(
            {
                "model": name,
                "n": len(err),
                "mae": err.abs().mean(),
                "rmse": float(np.sqrt((err**2).mean())),
            }
        )
    return pd.DataFrame(rows).set_index("model")
