import pandas as pd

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
