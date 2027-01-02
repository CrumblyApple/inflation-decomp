import numpy as np
import pandas as pd
import pytest

from infl import drivers
from infl.us_monthly import CATEGORY_FILE, monthly_panel, run_split
from infl.validate_us import CATEGORIES

SPLIT = {
    "lags": [2, 3],
    "windows": [60],
    "kappas": [0.1, 0.32],
    "exclude_from_fit": ["2020-04", "2021-12"],
}


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(0)
    months = pd.period_range("1994-01", "2006-12", freq="M").strftime("%YM%m")
    rows = [
        pd.DataFrame(
            {
                "series": stem + kind,
                "date": months,
                "value": 100 * np.exp(np.cumsum(rng.normal(0.002, 0.01, len(months)))),
            }
        )
        for stem in ("DNEA", "DGAS", "DOWN")
        for kind in ("RC", "RG")
    ]
    names = {"DNEA": "a", "DGAS": "b", "DOWN": "c"}
    return monthly_panel(pd.concat(rows, ignore_index=True), names, "1994-01")


def test_categories_add_up_to_the_split(panel):
    contrib = drivers.category_contributions(panel, SPLIT, workers=1)
    total = contrib.groupby(["date", "side"])["average"].sum().unstack()
    want = run_split(panel, SPLIT, workers=1).groupby("date")[["demand", "supply"]].mean()
    pd.testing.assert_frame_equal(total, want, check_names=False)
    assert (contrib["lowest"] <= contrib["average"] + 1e-12).all()
    assert (contrib["average"] <= contrib["highest"] + 1e-12).all()


def test_ranking_and_charts(panel, tmp_path):
    contrib = drivers.category_contributions(panel, SPLIT, workers=1)
    month = contrib["date"].max()
    top = drivers.top_drivers(contrib, month, {"DNEA": "a", "DGAS": "b", "DOWN": "c"}, n=2)
    assert top.groupby("side")["average"].apply(lambda s: s.is_monotonic_decreasing).all()
    assert (top.groupby("side").size() == 2).all()
    totals = contrib[contrib["date"] == month].groupby("side")["average"].sum()
    drivers._top_chart(top, totals, month, tmp_path / "top.png")
    groups = {"DNEA": "DMOT", "DGAS": "DGOE", "DOWN": "DHUT"}
    drivers._history_chart(contrib, groups, tmp_path / "history.png", "2000-01")
    assert len(list(tmp_path.glob("*.png"))) == 2
    with pytest.raises(ValueError, match="Choose a month"):
        drivers.top_drivers(contrib, pd.Period("1950-01", freq="M"), {})


def test_every_category_has_a_known_group():
    assert set(pd.read_csv(CATEGORY_FILE)["group"]) == set(CATEGORIES)
