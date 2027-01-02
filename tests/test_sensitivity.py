from dataclasses import replace

import pandas as pd
import pytest

from infl.config import Config, SensitivityConfig, load_config
from infl.pipeline import decompose_panel
from infl.sensitivity import run_grid, summarise


def test_grid_covers_every_setting_and_matches_a_single_run(synthetic_panel):
    panel, _ = synthetic_panel
    cfg = replace(Config(), sensitivity=SensitivityConfig((2, 4), (40, 48), (0.1, 0.32)))
    runs = run_grid(panel, cfg)
    assert (runs.groupby("date").size() == 8).all()

    _, contrib = decompose_panel(panel, cfg)  # defaults: 4 lags, 48 quarters, 0.32
    one = runs.query("lags == 4 and window == 48 and kappa == 0.32").set_index("date")
    expected = contrib.loc[one.index, "supply_ye"]
    pd.testing.assert_series_equal(one["supply"], expected, check_names=False)


def test_summary_counts_who_leads():
    dates = pd.PeriodIndex(["2026Q1"] * 3, freq="Q")
    runs = pd.DataFrame(
        {"date": dates, "demand": [1.0, 2.0, 1.0], "supply": [2.0, 1.0, 1.0], "ambiguous": 0.5}
    )
    runs["demand_minus_supply"] = runs["demand"] - runs["supply"]
    row = summarise(runs).iloc[0]
    assert (row["demand_leads"], row["supply_leads"], row["runs"]) == (1, 1, 3)  # one tie
    assert row["demand_minus_supply_min"] == pytest.approx(-1)
    assert row["supply_median"] == pytest.approx(1)


def test_baseline_config_sets_the_grid():
    s = load_config("config/baseline.yaml").sensitivity
    assert (s.lags, s.windows, s.kappas) == ((2, 3, 4), (40, 48, 60), (0.1, 0.32))
