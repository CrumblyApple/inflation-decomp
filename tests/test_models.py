import numpy as np
import pandas as pd
import pytest

from infl import models
from infl.backtest import BENCHMARKS, walk_forward
from infl.forecast_data import FEATURE_SETS, load_forecast_config


@pytest.fixture
def fc():
    fc = load_forecast_config("config/forecast_us.yaml")
    fc["test"] |= {"horizons": [3], "start": "2003-01-01"}
    fc["models"] |= {"refit_every": 12, "windows": [0], "seeds": {"forest": 2}}
    fc["models"]["forest"]["trees"] = 20
    return fc


def _dataset(n=240, split_matters=True, target=3.0):
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        rng.normal(0, 1, (n, len(FEATURE_SETS["economy + yield + split"]))),
        columns=FEATURE_SETS["economy + yield + split"],
    )
    driver = data["demand"] if split_matters else data["pce"]
    data["change_3"] = 0.5 * driver + rng.normal(0, 0.1, n)
    data["target"] = target
    data["origin"] = pd.date_range("1990-02-04", periods=n, freq="MS")
    return data


@pytest.mark.parametrize("name", ["ridge", "forest", "boosting"])
def test_models_ignore_the_future_and_match_benchmark_dates(fc, name):
    data, inputs = _dataset(), FEATURE_SETS["economy + split"]
    a = models.forecast_dates(data, name, inputs, 3, 0, 0, fc)
    cut = pd.Timestamp("2005-01-01")
    altered = data.copy()
    altered.loc[altered["origin"] + pd.DateOffset(months=3) > cut, "change_3"] += 50
    b = models.forecast_dates(altered, name, inputs, 3, 0, 0, fc)
    before = a["origin"] <= cut
    assert before.sum() > 12
    np.testing.assert_allclose(a.loc[before, "forecast"], b.loc[before, "forecast"])
    np.testing.assert_allclose(a.loc[before, "cut"], b.loc[before, "cut"])
    rule, x = BENCHMARKS["yield rule"]
    assert a["origin"].tolist() == walk_forward(data, rule, x, 3, fc["test"])["origin"].tolist()
    assert np.allclose(a[["cut", "hold", "hike"]].sum(axis=1), 1)


def test_rate_floor_applies_to_models(fc):
    r = models.forecast_dates(
        _dataset(target=0.125), "forest", FEATURE_SETS["economy"], 3, 0, 0, fc
    )
    assert (r["forecast"] >= 0).all() and (r["cut"] < 0.02).all()


@pytest.mark.parametrize(("matters", "expected"), [(True, "helps"), (False, None)])
def test_split_verdict_finds_a_real_effect_only(fc, matters, expected):
    data = _dataset(split_matters=matters)
    benchmarks = pd.concat(
        walk_forward(data, m, x, 3, fc["test"]).assign(model=name, horizon=3)
        for name, (m, x) in BENCHMARKS.items()
    )
    forecasts = models.run_models(data, fc, workers=1)
    scores = models.model_scores(models.average_seeds(forecasts), benchmarks, fc)
    effect = models.split_effect(forecasts, fc)
    verdict = models.verdicts(scores, effect, benchmarks, fc)["stage_4_split"]
    assert (verdict == expected) if expected else (verdict != "helps")
