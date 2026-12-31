import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

from infl.var import rolling_residuals


def test_matches_statsmodels_on_one_window(synthetic_panel):
    panel, _ = synthetic_panel
    g = panel[panel["category"] == "Food"][["date", "dlp", "dlq"]].reset_index(drop=True)
    lags, window = 4, 48
    res = rolling_residuals(g, lags, window)

    # statsmodels VAR on the first window: rows 0 .. window+lags-1
    first = g.iloc[: window + lags]
    sm = VAR(first[["dlp", "dlq"]].to_numpy()).fit(lags, trend="c")
    np.testing.assert_allclose(res.loc[0, ["eps_p", "eps_q"]].to_numpy(), sm.resid[-1], atol=1e-10)


def test_excluded_quarters_still_get_residuals(synthetic_panel):
    panel, _ = synthetic_panel
    g = panel[panel["category"] == "Rent"][["date", "dlp", "dlq"]]
    excl = pd.period_range("2020Q2", "2021Q4", freq="Q")
    res = rolling_residuals(g, 4, 48, excl)
    assert set(excl).issubset(set(res["date"]))
    assert res[["z_p", "z_q"]].notna().all().all()
