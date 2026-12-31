import pandas as pd
import pytest

from infl.aggregate import contributions


def test_parts_sum_to_total():
    dates = pd.period_range("2020Q1", periods=4, freq="Q")
    df = pd.DataFrame(
        {
            "date": dates.repeat(3),
            "category": ["a", "b", "c"] * 4,
            "weight": [0.5, 0.3, 0.2] * 4,
            "infl": [1.0, 2.0, -1.0] * 4,
            "label": ["demand", "supply", "ambiguous"] * 4,
        }
    )
    c = contributions(df)
    assert c.loc[dates[0], "demand"] == pytest.approx(0.5)
    assert c.loc[dates[0], "supply"] == pytest.approx(0.6)
    assert c.loc[dates[0], "ambiguous"] == pytest.approx(-0.2)
    assert c.loc[dates[0], "total"] == pytest.approx(0.9)
    assert c.loc[dates[3], "total_ye"] == pytest.approx(3.6)
