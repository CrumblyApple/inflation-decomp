import io

import numpy as np
import openpyxl
import pandas as pd
import pytest

from infl.charts import validation_chart
from infl.config import Config
from infl.pipeline import decompose_panel
from infl.validate_us import (
    CATEGORIES,
    PARTS,
    SFFED_COLUMNS,
    compare,
    parse_bea,
    parse_fed_funds,
    parse_sffed,
    quarterly_split,
    us_panel,
)


def _bea_text(stems):
    rng = np.random.default_rng(0)
    dates = pd.period_range("1985Q1", "2024Q4", freq="Q").astype(str)
    lines = ["%SeriesCode,Period,Value", 'A001RC,1985Q1,"244,142"']
    for stem in stems:
        for kind, start in {"RC": 100_000, "RG": 50}.items():
            values = start * np.exp(np.cumsum(rng.normal(0.006, 0.01, len(dates))))
            lines += [f'{stem}{kind},{d},"{v:,.3f}"' for d, v in zip(dates, values, strict=True)]
    return "\n".join(lines).encode()


def test_bea_text_becomes_a_valid_panel():
    bea = parse_bea(_bea_text(CATEGORIES))
    panel = us_panel(bea, "1985Q1")
    assert set(panel["category"]) == set(CATEGORIES.values())
    first = bea[(bea["series"] == "DFXARG") & (bea["date"] == "1985Q2")]["value"].item()
    food = panel[panel["category"] == CATEGORIES["DFXA"]]
    assert food["price"].iloc[0] == pytest.approx(first)


def test_missing_bea_series_raises():
    with pytest.raises(ValueError, match="DOTSRC"):
        parse_bea(_bea_text([s for s in CATEGORIES if s != "DOTS"]))


def test_sffed_sheet_is_averaged_over_complete_quarters():
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Data"
    sheet.append(["time_month", *SFFED_COLUMNS])
    sheet.append(["2020m12", None, None, None])
    for month in range(1, 5):
        sheet.append([f"2021m{month}", month, 2 * month, 0.5])
    buffer = io.BytesIO()
    book.save(buffer)
    q = quarterly_split(parse_sffed(buffer.getvalue()))
    assert list(q.index.astype(str)) == ["2021Q1"]  # April alone is not a quarter
    assert q.iloc[0][PARTS].tolist() == [2, 4, 0.5]


def test_compare_is_exact_against_its_own_split(synthetic_panel, tmp_path):
    panel, _ = synthetic_panel
    cfg = Config()
    _, contrib = decompose_panel(panel, cfg)
    own = contrib[[f"{p}_ye" for p in PARTS]].set_axis(PARTS, axis=1).dropna()
    scores, series = compare(panel, own, cfg, (0.0, cfg.model.kappa))
    same = scores[scores["kappa"] == cfg.model.kappa]
    assert same["mean_abs_gap"].max() == pytest.approx(0)
    assert scores.loc[scores["kappa"] == 0, "mean_abs_gap"].max() > 0
    assert validation_chart(series[series["kappa"] == 0], tmp_path / "v.png", 0.0).exists()


def test_fed_funds_is_averaged_over_complete_quarters():
    raw = b"observation_date,FEDFUNDS\n2026-01-01,3\n2026-02-01,4\n2026-03-01,5\n2026-04-01,9\n"
    assert parse_fed_funds(raw)["fed_funds"].to_dict() == {"2026Q1": 4}
