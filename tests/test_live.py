import numpy as np
import pandas as pd
import pytest

from infl import forecast_charts, live, models
from infl.backtest import BENCHMARKS, walk_forward
from infl.forecast_data import FEATURE_SETS, load_forecast_config


@pytest.fixture
def fc():
    fc = load_forecast_config("config/forecast_us.yaml")
    fc["models"]["seeds"] = {"forest": 2}
    fc["models"]["forest"]["trees"] = 20
    return fc


@pytest.fixture
def dataset():
    rng = np.random.default_rng(0)
    names = FEATURE_SETS["economy + yield + split"]
    data = pd.DataFrame(rng.normal(0, 1, (240, len(names))), columns=names)
    data["change_3"] = 0.5 * data["spread"] + rng.normal(0, 0.1, 240)
    data["target"] = 3.0
    data["origin"] = pd.date_range("1990-02-04", periods=240, freq="MS")
    data["month"] = (data["origin"].dt.to_period("M") - 2).astype(str)
    return data


def _row(dataset, i=-1):
    return dataset.iloc[i].drop("change_3").to_dict()


def test_live_forecast_equals_the_backtest_forecast(fc, dataset):
    """The live route must give what the backtest gave for the same date and data."""
    fc["models"]["refit_every"] = 1
    got = live.make_forecasts(dataset, _row(dataset), fc).set_index("model")
    test = {**fc["test"], "start": "2009-06-01"}
    columns = ["forecast", "cut", "hold", "hike"]
    for name, (model, inputs) in BENCHMARKS.items():
        want = walk_forward(dataset, model, inputs, 3, test).iloc[-1]
        np.testing.assert_allclose(
            got.loc[name, columns].astype(float), want[columns].astype(float)
        )
    now = {**fc, "test": test}
    seeds = [
        models.forecast_dates(dataset, "forest", FEATURE_SETS["economy + yield"], 3, 0, s, now)
        for s in range(2)
    ]
    want = sum(s.iloc[-1][columns].astype(float) for s in seeds) / 2
    np.testing.assert_allclose(got.loc["forest", columns].astype(float), want)


def test_unknown_outcomes_do_not_affect_the_forecast(fc, dataset):
    a = live.make_forecasts(dataset, _row(dataset), fc)
    dataset.loc[dataset.index[-3:], "change_3"] = np.nan
    pd.testing.assert_frame_equal(a, live.make_forecasts(dataset, _row(dataset), fc))


def test_record_is_append_only(fc, dataset, tmp_path):
    path = tmp_path / "record" / "live.csv"
    first = live.make_forecasts(dataset, _row(dataset, -2), fc)
    second = live.make_forecasts(dataset, _row(dataset), fc)
    assert live.append(path, first, fc, pd.Timestamp("2010-01-02", tz="UTC"))
    before = path.read_bytes()
    assert not live.append(path, first, fc, pd.Timestamp("2010-01-03", tz="UTC"))
    assert path.read_bytes() == before
    assert live.append(path, second, fc, pd.Timestamp("2010-02-02", tz="UTC"))
    assert path.read_bytes().startswith(before)
    assert len(live.read_record(path)) == 6


def test_record_refuses_backdating_and_changed_settings(fc, dataset, tmp_path):
    path = tmp_path / "live.csv"
    forecasts = live.make_forecasts(dataset, _row(dataset), fc)
    with pytest.raises(ValueError, match="backdated"):
        live.append(path, forecasts, fc, pd.Timestamp("2010-03-01", tz="UTC"))
    with pytest.raises(ValueError, match="future"):
        live.append(path, forecasts, fc, pd.Timestamp("2010-01-31", tz="UTC"))
    assert not path.exists()
    live.append(
        path,
        live.make_forecasts(dataset, _row(dataset, -2), fc),
        fc,
        pd.Timestamp("2010-01-02", tz="UTC"),
    )
    fc["models"]["forest"]["trees"] = 21
    with pytest.raises(ValueError, match="Settings differ"):
        live.append(path, forecasts, fc, pd.Timestamp("2010-02-02", tz="UTC"))


def _record(n):
    origins = pd.date_range("2027-01-01", periods=n, freq="MS")
    good = {"cut": 0.05, "hold": 0.05, "hike": 0.9}
    poor = {"cut": 0.3, "hold": 0.4, "hike": 0.3}
    parts = [
        pd.DataFrame({"origin": origins, "model": m, "target": 3.0, "forecast": 0.0, **p})
        for m, p in {"forest": good, "yield rule": poor, "no change": poor}.items()
    ]
    record = pd.concat(parts, ignore_index=True)
    return record.assign(due=record["origin"] + pd.DateOffset(months=3))


def test_only_known_outcomes_are_scored_and_the_verdict_waits(fc):
    days = pd.date_range("2026-12-01", "2032-12-31")
    target = pd.Series(3.25, index=days)
    scores, status = live.score_record(_record(40), target.loc[:"2027-03-31"], fc)
    assert scores.empty and status == "0 of 36 outcomes known"
    scores, status = live.score_record(_record(40), target.loc[:"2027-05-01"], fc)
    assert (scores["n"] == 2).all() and status == "2 of 36 outcomes known"
    scores, status = live.score_record(_record(40), target, fc)
    assert "better" in status
    assert scores.set_index("model").loc["forest", "right_call"] == 1


def test_charts_are_drawn(tmp_path):
    n = 24
    r = pd.DataFrame({"origin": pd.date_range("2024-01-04", periods=n, freq="MS")})
    r = r.assign(actual=0.25, forecast=0.1, target=3.0, cut=0.2, hold=0.5, hike=0.3)
    target = pd.Series(3.0, index=pd.date_range("2024-01-01", "2026-06-01"))
    forecast_charts.history_chart(r, r, target, 3, tmp_path / "history.png")
    names, inputs = ["forest", "ridge", "boosting"], ["economy", "economy + yield"]
    grid = pd.MultiIndex.from_product(
        [names, inputs, [3, 12], [0, 180]], names=["model", "inputs", "horizon", "window"]
    ).to_frame(index=False)
    scores = grid.assign(period="all", rmse_ratio=0.8)
    benchmarks = pd.DataFrame(
        {"model": "yield rule", "horizon": [3, 12], "period": "all", "rmse_ratio": 0.7}
    )
    effect = grid.rename(columns={"inputs": "base"}).assign(change_pct=1.0)
    forecast_charts.scores_chart(scores, benchmarks, effect, tmp_path / "scores.png")
    record = _record(2).assign(forecast=0.1)
    forecast_charts.latest_chart(record, tmp_path / "latest.png")
    assert len(list(tmp_path.glob("*.png"))) == 3
