import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from infl.var import lag_matrix, rolling_residuals

COVID = pd.period_range("2020Q2", "2021Q4", freq="Q")


def test_matches_statsmodels_forecast(synthetic_panel):
    panel, _ = synthetic_panel
    g = panel[panel["category"] == "Food"][["date", "dlp", "dlq"]].reset_index(drop=True)
    lags, window = 4, 48
    res = rolling_residuals(g, lags, window)

    x, y = lag_matrix(g["dlp"].to_numpy(), g["dlq"].to_numpy(), lags)
    assert res.loc[0, "date"] == g.loc[window + lags, "date"]
    for j, v in enumerate("pq"):
        pred = sm.OLS(y[:window, j], x[:window]).fit().get_prediction(x[[window]])
        assert res.loc[0, f"eps_{v}"] == pytest.approx(y[window, j] - pred.predicted_mean[0])
        assert res.loc[0, f"sd_{v}"] == pytest.approx(pred.se_obs[0])


def _noise_category(rng):
    dates = pd.period_range("1985Q2", "2026Q3", freq="Q")
    e = rng.normal(0, 0.01, (len(dates), 2))
    return pd.DataFrame({"date": dates, "dlp": e[:, 0], "dlq": e[:, 1]})


def test_surprises_have_the_same_scale_in_excluded_quarters():
    rng = np.random.default_rng(1)
    res = pd.concat([rolling_residuals(_noise_category(rng), 4, 48, COVID) for _ in range(100)])
    inside = res["date"].isin(COVID)
    assert res.loc[inside, "z_p"].std() == pytest.approx(1, abs=0.12)
    assert res.loc[~inside, "z_p"].std() == pytest.approx(1, abs=0.06)


def test_excluded_quarters_do_not_affect_later_fits():
    g = _noise_category(np.random.default_rng(2))
    shocked = g.copy()
    shocked.loc[shocked["date"].isin(COVID), ["dlp", "dlq"]] += 0.3
    a, b = (rolling_residuals(d, 4, 48, COVID).set_index("date") for d in (g, shocked))
    # From 2023Q1 the forecast itself has no COVID lags, so nothing should change.
    pd.testing.assert_frame_equal(a.loc["2023Q1":], b.loc["2023Q1":])


def test_excluded_quarters_still_get_residuals(synthetic_panel):
    panel, _ = synthetic_panel
    g = panel[panel["category"] == "Rent"][["date", "dlp", "dlq"]]
    res = rolling_residuals(g, 4, 48, COVID)
    assert set(COVID).issubset(set(res["date"]))
    assert res[["z_p", "z_q"]].notna().all().all()
