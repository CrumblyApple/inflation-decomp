import numpy as np
import pandas as pd
import pytest

from infl import forecast_data
from infl.backtest import (
    BENCHMARKS,
    chance_better,
    classify,
    least_squares,
    no_change,
    score,
    score_periods,
    walk_forward,
)
from infl.forecast_data import (
    FEATURE_SETS,
    build_dataset,
    load_forecast_config,
    origins,
    parse_daily,
    parse_vintages,
)
from infl.us_monthly import load_categories, monthly_panel, run_split, stability
from infl.validate_us import CATEGORIES, parse_bea

TEST = {"start": "2000-01-01", "min_train": 24, "move": 0.125, "near_zero": 0.25, "floor": 0.125}


def _dataset(n=240, seed=0):
    rng = np.random.default_rng(seed)
    spread = rng.normal(0, 1, n)
    return pd.DataFrame(
        {
            "origin": pd.date_range("1990-02-04", periods=n, freq="MS"),
            "target": 3.0,
            "spread": spread,
            "change_3": 0.5 * spread + rng.normal(0, 0.1, n),
        }
    )


def test_no_forecast_uses_an_outcome_from_its_future():
    data = _dataset()
    seen = []

    def spy(x, y, now):
        seen.append(len(y))
        return 0.0, np.zeros(len(y))

    r = walk_forward(data, spy, ["spread"], 3, TEST)
    for origin, used in zip(r["origin"], seen, strict=True):
        assert used == (data["origin"] + pd.DateOffset(months=3) <= origin).sum()

    # Changing everything not yet known must leave the forecast untouched.
    cut = pd.Timestamp("2005-01-01")
    altered = data.copy()
    altered.loc[altered["origin"] + pd.DateOffset(months=3) > cut, "change_3"] += 100
    a = walk_forward(data, least_squares, ["spread"], 3, TEST).set_index("origin")["forecast"]
    b = walk_forward(altered, least_squares, ["spread"], 3, TEST).set_index("origin")["forecast"]
    pd.testing.assert_series_equal(a.loc[:cut], b.loc[:cut])


def test_yield_rule_beats_no_change_when_the_yield_matters():
    data = _dataset()
    results = {k: walk_forward(data, m, x, 3, TEST) for k, (m, x) in BENCHMARKS.items()}
    table = score_periods(results, TEST).query("period == 'all'").set_index("model")
    assert table.loc["no change", "rmse_ratio"] == 1
    assert table.loc["yield rule", "rmse_ratio"] < 0.5
    assert table.loc["yield rule", "log_score"] < table.loc["no change", "log_score"]
    better, worse = results["yield rule"], results["no change"]
    assert chance_better(better, worse) > 0.99
    assert chance_better(better, worse.set_index(worse.index + 1000)) > 0.99  # matched by date
    probabilities = results["yield rule"][["cut", "hold", "hike"]]
    assert np.allclose(probabilities.sum(axis=1), 1) and (probabilities > 0).all().all()


def test_no_forecast_goes_below_the_floor():
    data = _dataset().assign(target=0.125)
    r = walk_forward(data, least_squares, ["spread"], 3, TEST)
    assert (r["forecast"] >= 0).all()
    assert (r["cut"] < 0.05).all()


def test_scoring_rejects_different_dates():
    r = walk_forward(_dataset(), no_change, ["spread"], 3, TEST)
    with pytest.raises(ValueError, match="same dates"):
        score(r, r.iloc[1:], 0.125)


def test_classify_treats_a_small_change_as_a_hold():
    assert classify([-0.25, -0.1, 0, 0.125], 0.125).tolist() == [0, 1, 1, 2]


def test_target_joins_the_old_level_and_the_new_range():
    raw = {
        "DFEDTAR": b"d,x\n2008-12-14,1.0\n2008-12-15,1.0\n",
        "DFEDTARU": b"d,x\n2008-12-16,0.25\n",
        "DFEDTARL": b"d,x\n2008-12-16,0.00\n",
        "DGS1": b"d,x\n2008-12-15,0.5\n2008-12-16,.\n",
    }
    assert parse_daily(raw)["target"].tolist() == [1.0, 1.0, 0.125]


def test_vintage_file_is_split_by_publication_date():
    raw = b"observation_date,UNRATE_20050104,UNRATE_20050204\n2004-11-01,5.4,5.4\n2004-12-01,,5.5\n"
    v = parse_vintages(raw, "UNRATE")
    assert v.groupby("vintage").size().tolist() == [1, 2]


def test_a_single_new_vintage_is_requested_with_a_second_date(monkeypatch):
    def archive(url):
        dates = url.split("vintage_date=")[1].split(",")
        assert len(dates) > 1  # alone, a date comes back under another date's label
        names = ",".join(f"X_{d.replace('-', '')}" for d in dates)
        return f"d,{names}\n2026-11-01,{','.join(['4.0'] * len(dates))}\n".encode()

    monkeypatch.setattr(forecast_data, "_download", archive)
    got = forecast_data.fetch_vintages(pd.DatetimeIndex(["2027-01-01"]))
    assert got["vintage"].unique().tolist() == [pd.Timestamp("2027-01-01")]
    assert set(got["series"]) == set(forecast_data.VINTAGE_SERIES)


def test_dataset_uses_only_what_was_published():
    months = pd.period_range("2000-01", "2003-12", freq="M")
    split = pd.DataFrame({"date": months, "demand": 1.0, "supply": 0.5, "ambiguous": 0.5})
    split.loc[split["date"] > "2002-06", "demand"] = 9.0
    days = pd.date_range("1999-01-01", "2003-12-31")
    daily = pd.DataFrame({"target": 2.0, "yield_1y": 2.5}, index=days)
    daily.loc["2002-10-01":, "target"] = 1.0
    data = {"first_month": "2001-01", "release_lag_days": 35}
    dates = origins("2001-01", days[-1], 35)
    past = pd.date_range("1998-01-01", "2003-12-01", freq="MS")
    vintages = pd.concat(
        pd.DataFrame({"series": s, "vintage": o, "date": past[past < o], "value": 5.0})
        for o in dates
        for s in ("UNRATE", "CPIAUCSL")
    )
    out = build_dataset(daily, vintages, split, data, [3]).set_index("month")
    assert out.index[0] == "2002-01"  # the first year only supplies earlier CPI figures
    row = out.loc["2002-06"]
    assert row["origin"] == pd.Timestamp("2002-08-04")
    assert (row["demand"], row["pce"], row["target"], row["spread"]) == (1.0, 2.0, 2.0, 0.5)
    assert row["change_3"] == -1.0  # the cut comes after the forecast date
    assert out["change_3"].isna().sum() == 3  # outcomes not yet known stay empty


def test_monthly_split_runs_and_reports_stability():
    rng = np.random.default_rng(0)
    months = pd.period_range("1990-01", "2012-12", freq="M")
    rows = [
        pd.DataFrame(
            {
                "series": f"{stem}{kind}",
                "date": months.strftime("%YM%m"),
                "value": 100 * np.exp(np.cumsum(rng.normal(0.002, 0.01, len(months)))),
            }
        )
        for stem in ("AAAA", "BBBB", "CCCC")
        for kind in ("RC", "RG")
    ]
    bea = pd.concat(rows, ignore_index=True)
    bea.loc[(bea["series"] == "CCCCRC") & (bea["date"] < "1992"), "value"] = 0.0
    panel = monthly_panel(bea, {"AAAA": "a", "BBBB": "b", "CCCC": "c"}, "1990-01")
    assert panel.loc[panel["category"] == "CCCC", "date"].min() == pd.Period("1992-02", freq="M")
    split = {
        "lags": [2, 3],
        "windows": [60],
        "kappas": [0.1, 0.32],
        "exclude_from_fit": ["2020-04", "2021-12"],
    }
    runs = run_split(panel, split, workers=1)
    assert (runs.groupby("date").size() == 4).all()
    totals = runs.assign(t=runs[["demand", "supply", "ambiguous"]].sum(axis=1)).groupby("date")["t"]
    gap = totals.max() - totals.min()
    # Settings agree on the total once the late category has entered every window.
    assert gap.loc["1999-01":].max() < 1e-9
    assert 0 <= stability(runs)["share_of_months_all_agree"] <= 1


def test_category_list_and_config_are_usable():
    assert len(load_categories()) == 131
    fc = load_forecast_config("config/forecast_us.yaml")
    assert fc["test"]["horizons"] == [3, 12]
    assert set(FEATURE_SETS["economy + split"]) - set(FEATURE_SETS["economy"])


def test_parse_bea_accepts_other_category_lists():
    with pytest.raises(ValueError, match="ZZZZRC"):
        parse_bea(b"s,p,v\nA001RC,1985Q1,1\n", [*CATEGORIES, "ZZZZ"])
