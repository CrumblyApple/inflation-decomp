"""Check whether the demand/supply answer survives other reasonable settings.

Runs the decomposition at every combination of lags, window and ambiguity cutoff in the
config, then reports the range of results for each quarter and how often each side leads.
The runs share the same data, so their agreement shows that the answer does not hinge on
the settings. It is not a probability that the answer is right.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import pandas as pd

from infl import charts, fetch, validate_us
from infl.aggregate import PARTS
from infl.config import Config
from infl.pipeline import _read_periods, decompose_panel

MEASURES = [*PARTS, "demand_minus_supply"]


def run_grid(panel: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Year-ended contributions for every setting, on the quarters all settings cover."""
    s = cfg.sensitivity
    runs = []
    for lags, window, kappa in product(s.lags, s.windows, s.kappas):
        model = replace(cfg.model, lags=lags, window=window, kappa=kappa)
        _, contrib = decompose_panel(panel, replace(cfg, model=model))
        ye = contrib[[f"{p}_ye" for p in PARTS]].set_axis(PARTS, axis=1).dropna()
        ye["demand_minus_supply"] = ye["demand"] - ye["supply"]
        ye = ye.rename_axis("date").reset_index()
        runs.append(ye.assign(lags=lags, window=window, kappa=kappa))
    out = pd.concat(runs, ignore_index=True)
    return out[out.groupby("date")["date"].transform("size") == len(runs)].reset_index(drop=True)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per quarter: median, min and max of each measure, and who leads how often."""
    g = runs.groupby("date")
    out = g[MEASURES].agg(["median", "min", "max"])
    out.columns = [f"{measure}_{stat}" for measure, stat in out.columns]
    gap = runs["demand_minus_supply"]
    out["demand_leads"] = (gap > 0).groupby(runs["date"]).sum()
    out["supply_leads"] = (gap < 0).groupby(runs["date"]).sum()
    out["runs"] = g.size()
    return out


def policy_rate(cfg: Config, us: bool) -> pd.Series | None:
    """Saved quarterly policy rate, or None if it has not been downloaded."""
    name, title = (
        ("us_fed_funds", "US federal funds rate") if us else ("cash_rate", "RBA cash rate")
    )
    try:
        path = fetch.latest(cfg.paths.raw, name)
    except FileNotFoundError:
        return None
    return _read_periods(path).iloc[:, 0].rename(title)


def run_sensitivity(
    cfg: Config, us: bool = False, events: charts.Events | None = None
) -> pd.DataFrame:
    """Run the grid on the built panel (or the saved US data) and write the tables and charts."""
    published = None
    source = "Source: ABS 5206.0 household consumption; author's calculations."
    if us:
        bea = pd.read_parquet(fetch.latest(cfg.paths.raw, "us_bea"))
        panel, name = validate_us.us_panel(bea, cfg.data.sample_start), f"us_{cfg.name}"
        sffed = pd.read_parquet(fetch.latest(cfg.paths.raw, "us_sffed"))
        split = validate_us.quarterly_split(sffed)
        published = split["demand"] - split["supply"]
        source = "Source: BEA; Federal Reserve Bank of San Francisco; author's calculations."
    else:
        panel = _read_periods(cfg.paths.processed / f"panel_{cfg.name}.parquet", "date")
        name = cfg.name
    runs = run_grid(panel, cfg)
    summary = summarise(runs)
    cfg.paths.outputs.mkdir(parents=True, exist_ok=True)
    runs.to_csv(cfg.paths.outputs / f"sensitivity_{name}_runs.csv", index=False)
    summary.to_csv(cfg.paths.outputs / f"sensitivity_{name}.csv")
    path = charts.figure_path(cfg.paths.outputs, f"sensitivity_{name}", events)
    charts.sensitivity_chart(summary, path, source, published, events)
    # Settings move inflation between parts but leave the total unchanged, so any run will do.
    total = runs.drop_duplicates("date").set_index("date")[PARTS].sum(axis=1)
    place = "US" if us else "Australian household"
    rate = policy_rate(cfg, us)
    data = "BEA" if us else "ABS 5206.0 household consumption"
    if rate is not None:
        data += "; Federal Reserve via FRED" if us else "; RBA"
    source = f"Source: {data}; author's calculations."
    path = charts.figure_path(cfg.paths.outputs, f"demand_supply_{name}", events)
    charts.split_chart(summary, total, path, source, place, rate, events)
    return summary
