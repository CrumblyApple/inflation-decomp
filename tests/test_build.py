import pandas as pd
import pytest

from infl.build import match_series
from infl.schemas import panel_schema


def test_match_series_pairs_measures_and_drops_totals():
    meta = pd.DataFrame(
        {
            "Data Item Description": [
                "Food: Chain volume measures ;",
                "Food: Current prices ;",
                "Rent and other dwelling services: Chain volume measures ;",
                "Rent and other dwelling services: Current prices ;",
                "FINAL CONSUMPTION EXPENDITURE: Chain volume measures ;",
                "FINAL CONSUMPTION EXPENDITURE: Current prices ;",
                "Clothing and footwear: Chain volume measures ;",
            ],
            "Series Type": ["Seasonally Adjusted"] * 7,
            "Series ID": [f"A{i}" for i in range(7)],
        }
    )
    m = match_series(meta, "Seasonally Adjusted")
    assert sorted(m["category"].unique()) == ["Food", "Rent and other dwelling services"]
    assert len(m) == 4


def test_synthetic_panel_passes_schema(synthetic_panel):
    panel, _ = synthetic_panel
    panel_schema.validate(panel)


def _meta(descriptions):
    return pd.DataFrame(
        {
            "Data Item Description": descriptions,
            "Series Type": "Seasonally Adjusted",
            "Series ID": [f"A{i}" for i in range(len(descriptions))],
        }
    )


def test_match_series_ignores_percentage_changes_and_net_overseas():
    m = match_series(
        _meta(
            [
                "Food: Chain volume measures - Percentage changes ;",
                "Food: Chain volume measures ;",
                "Food: Current prices ;",
                "Net expenditure overseas: Chain volume measures ;",
                "Net expenditure overseas: Current prices ;",
            ]
        ),
        "Seasonally Adjusted",
    )
    assert dict(zip(m["measure"], m["series_id"], strict=True)) == {"real": "A1", "nominal": "A2"}


def test_match_series_raises_on_clash_or_no_match():
    with pytest.raises(ValueError, match="More than one series"):
        match_series(_meta(["Food: Current prices ;"] * 2), "Seasonally Adjusted")
    with pytest.raises(ValueError, match="No 'Seasonally Adjusted' series"):
        match_series(_meta(["Something else"]), "Seasonally Adjusted")
