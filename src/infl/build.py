"""Turn raw HFCE series into a tidy category-by-quarter panel.

Panel columns:
    date      quarterly Period
    category  HFCE category name
    nominal   current-price spending ($m)
    real      chain volume measure ($m)
    price     implicit price deflator = nominal / real * 100
    dlp, dlq  quarterly log changes in price and quantity
    infl      quarterly price inflation, percent
    weight    category share of total nominal spending in the previous quarter
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import readabs as ra

MEASURE_PATTERN = re.compile(
    r"^(?P<category>.+?)\s*:\s*(?P<measure>Chain volume measures|Current prices)\s*;?\s*$",
    re.IGNORECASE,
)
# Totals, and the net overseas adjustment, which can be negative and so has no log change.
NON_CATEGORY_PATTERN = re.compile(
    r"total|final consumption expenditure|net expenditure overseas", re.IGNORECASE
)


def match_series(meta: pd.DataFrame, series_type: str) -> pd.DataFrame:
    """Find one current-price and one chain-volume series per category.

    Returns a frame with columns category, measure ('nominal' or 'real') and series_id.
    Only level series match, not percentage changes. Raises if nothing matches, or if a
    category has more than one candidate series for a measure.
    Run `infl inspect` to check the result against the ABS table before modelling.
    """
    mc = ra.metacol
    rows = []
    sel = meta[meta[mc.stype].str.strip().str.lower() == series_type.lower()]
    for _, r in sel.iterrows():
        m = MEASURE_PATTERN.match(str(r[mc.did]).strip())
        if not m:
            continue
        category = m["category"].strip(" ;")
        if NON_CATEGORY_PATTERN.search(category):
            continue
        measure = "real" if m["measure"].lower().startswith("chain") else "nominal"
        rows.append({"category": category, "measure": measure, "series_id": r[mc.id]})
    if not rows:
        raise ValueError(f"No {series_type!r} series match MEASURE_PATTERN. Check the metadata.")
    out = pd.DataFrame(rows).drop_duplicates()
    clash = out[out.duplicated(["category", "measure"], keep=False)]
    if not clash.empty:
        raise ValueError(f"More than one series per category and measure:\n{clash.to_string()}")
    complete = out.groupby("category")["measure"].nunique() == 2
    return out[out["category"].isin(complete[complete].index)].reset_index(drop=True)


def build_panel(
    wide: pd.DataFrame,
    series: pd.DataFrame,
    sample_start: str,
    exclude_categories: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Long panel from the wide raw data and the series map from `match_series`."""
    wide = wide.copy()
    wide.index = pd.PeriodIndex(wide.index, freq="Q")
    series = series[~series["category"].isin(exclude_categories)]

    frames = []
    for category, g in series.groupby("category"):
        ids = dict(zip(g["measure"], g["series_id"], strict=True))
        f = pd.DataFrame(
            {
                "nominal": pd.to_numeric(wide[ids["nominal"]], errors="coerce"),
                "real": pd.to_numeric(wide[ids["real"]], errors="coerce"),
            }
        )
        f["category"] = category
        frames.append(f)
    panel = pd.concat(frames).rename_axis("date").reset_index()
    return finish_panel(panel, sample_start)


def finish_panel(panel: pd.DataFrame, sample_start: str) -> pd.DataFrame:
    """Add prices, log changes, inflation and lagged weights to a date/category/nominal/real frame.

    Split out so tests can build a panel from synthetic data.
    """
    panel = panel.dropna(subset=["nominal", "real"]).sort_values(["category", "date"]).copy()
    panel = panel[panel["date"] >= pd.Period(sample_start, freq=panel["date"].dt.freq)]
    panel["price"] = panel["nominal"] / panel["real"] * 100
    g = panel.groupby("category", group_keys=False)
    panel["dlp"] = g["price"].transform(lambda s: np.log(s).diff())
    panel["dlq"] = g["real"].transform(lambda s: np.log(s).diff())
    panel["infl"] = g["price"].transform(lambda s: s.pct_change() * 100)
    share = panel["nominal"] / panel.groupby("date")["nominal"].transform("sum")
    panel["weight"] = share.groupby(panel["category"]).shift(1)
    return panel.dropna(subset=["dlp", "dlq", "weight"]).reset_index(drop=True)
