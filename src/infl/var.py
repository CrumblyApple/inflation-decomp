"""Rolling bivariate VAR for one category, estimated by least squares.

For each quarter t the model is fitted on the `window` quarters ending at t-1,
then used to forecast t. The surprise is the one-quarter-ahead forecast error,
scaled by its standard error, so every quarter is measured on the same scale
whether or not it is excluded from later fits. No label uses later quarters,
but the data are the latest ABS vintage, not the figures published at the time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def lag_matrix(dlp: np.ndarray, dlq: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Regressors [1, dlp lags, dlq lags] and targets [dlp, dlq], one row per t >= lags."""
    n = len(dlp)
    cols = [np.ones(n - lags)]
    for k in range(1, lags + 1):
        cols.append(dlp[lags - k : n - k])
    for k in range(1, lags + 1):
        cols.append(dlq[lags - k : n - k])
    x = np.column_stack(cols)
    y = np.column_stack([dlp[lags:], dlq[lags:]])
    return x, y


def rolling_residuals(
    df: pd.DataFrame,
    lags: int,
    window: int,
    exclude: pd.PeriodIndex | None = None,
) -> pd.DataFrame:
    """One-quarter-ahead forecast errors and their standard errors for one category.

    `df` has a quarterly `date` column and `dlp`, `dlq`, sorted by date with no gaps.
    `exclude` quarters (for example COVID) are dropped from each window's fit and
    standard deviation, both as outcomes and as lags, but still get a forecast error
    of their own.

    Returns columns date, eps_p, eps_q, sd_p, sd_q, z_p, z_q.
    """
    df = df.sort_values("date").reset_index(drop=True)
    x, y = lag_matrix(df["dlp"].to_numpy(float), df["dlq"].to_numpy(float), lags)
    dates = df["date"].iloc[lags:].reset_index(drop=True)
    bad = df["date"].isin(exclude).to_numpy() if exclude is not None else np.zeros(len(df), bool)
    # Row i has its outcome at i + lags and its lags at i .. i + lags - 1.
    keep = np.array([not bad[i : i + lags + 1].any() for i in range(len(y))], dtype=bool)
    k = x.shape[1]

    out = []
    for end in range(window, len(y)):
        rows = np.arange(end - window, end)
        fit_rows = rows[keep[rows]]
        if len(fit_rows) <= k + 2:
            continue
        beta, *_ = np.linalg.lstsq(x[fit_rows], y[fit_rows], rcond=None)
        resid_fit = y[fit_rows] - x[fit_rows] @ beta
        sd = np.sqrt((resid_fit**2).sum(axis=0) / (len(fit_rows) - k))
        eps = y[end] - x[end] @ beta
        # Forecast standard error: residual noise plus uncertainty in beta.
        leverage = x[end] @ np.linalg.pinv(x[fit_rows].T @ x[fit_rows]) @ x[end]
        se = sd * np.sqrt(1 + leverage)
        out.append((dates.iloc[end], eps[0], eps[1], se[0], se[1]))

    res = pd.DataFrame(out, columns=["date", "eps_p", "eps_q", "sd_p", "sd_q"])
    res["z_p"] = res["eps_p"] / res["sd_p"]
    res["z_q"] = res["eps_q"] / res["sd_q"]
    return res


def all_residuals(
    panel: pd.DataFrame, lags: int, window: int, exclude: pd.PeriodIndex | None = None
) -> pd.DataFrame:
    """Run `rolling_residuals` for every category in the panel."""
    parts = []
    for category, g in panel.groupby("category"):
        r = rolling_residuals(g[["date", "dlp", "dlq"]], lags, window, exclude)
        r["category"] = category
        parts.append(r)
    return pd.concat(parts, ignore_index=True)
