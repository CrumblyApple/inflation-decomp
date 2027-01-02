"""Data for the rate forecasts, arranged by what was known on each forecast date.

Each row is one forecast date: a fixed number of days after a month ends, when that month's
spending data is assumed published. Rates are the target and yield on that exact day.
Unemployment and CPI are the figures published at the time. The demand/supply split uses
today's revised data, which gives it an advantage a real forecaster would not have had.
"""

from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from infl.aggregate import PARTS
from infl.validate_us import _download

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
ALFRED_URL = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={}&vintage_date={}"
DAILY = ("DFEDTAR", "DFEDTARU", "DFEDTARL", "DGS1")
VINTAGE_SERIES = ("UNRATE", "CPIAUCSL")
BATCH = 12  # most vintages the archive returns in one file

ECONOMY = ["target", "target_d3", "target_d12", "unemp", "unemp_d12", "cpi", "cpi_d12"]
ECONOMY += ["pce", "pce_d12"]
SPLIT = ["demand", "supply", "demand_d12", "supply_d12"]
MARKET = ["spread"]
FEATURE_SETS = {
    "economy": ECONOMY,
    "economy + split": ECONOMY + SPLIT,
    "economy + yield": ECONOMY + MARKET,
    "economy + yield + split": ECONOMY + MARKET + SPLIT,
}


def load_forecast_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def parse_daily(raw: dict[str, bytes]) -> pd.DataFrame:
    """Daily target rate (midpoint once the Fed set a range) and one-year Treasury yield."""
    s = {
        k: pd.read_csv(io.BytesIO(v), index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
        for k, v in raw.items()
    }
    midpoint = (s["DFEDTARU"] + s["DFEDTARL"]) / 2
    target = pd.concat([s["DFEDTAR"], midpoint]).sort_index()
    if target.index.has_duplicates:
        raise ValueError("The old and new target series overlap.")
    return pd.DataFrame({"target": target, "yield_1y": s["DGS1"]}).rename_axis("date")


def parse_vintages(raw: bytes, series: str) -> pd.DataFrame:
    """Long frame of series, vintage, date and value from an ALFRED file."""
    df = pd.read_csv(io.BytesIO(raw), index_col=0, parse_dates=True, na_values=".")
    long = df.rename_axis("date").reset_index().melt("date", var_name="column").dropna()
    vintage = pd.to_datetime(long["column"].str.rsplit("_", n=1).str[1], format="%Y%m%d")
    return pd.DataFrame(
        {"series": series, "vintage": vintage, "date": long["date"], "value": long["value"]}
    )


def _fetch_batch(job: tuple[str, list[pd.Timestamp]]) -> pd.DataFrame:
    series, dates = job
    # Asked for one date alone, the archive labels it with some earlier date, so ask for two.
    asked = dates if len(dates) > 1 else [dates[0] - pd.Timedelta(days=1), *dates]
    url = ALFRED_URL.format(
        ",".join([series] * len(asked)), ",".join(f"{d:%Y-%m-%d}" for d in asked)
    )
    for attempt in range(3):
        try:
            got = parse_vintages(_download(url), series)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))
    got = got[got["vintage"].isin(dates)]
    missing = set(dates) - set(got["vintage"])
    if missing:
        raise ValueError(f"ALFRED returned no {series} for {sorted(missing)[:3]}.")
    # Only recent history is used, and older history would make the file very large.
    return got[got["date"] >= got["vintage"] - pd.DateOffset(months=40)]


def fetch_vintages(dates: pd.DatetimeIndex, known: pd.DataFrame | None = None) -> pd.DataFrame:
    """Figures as published on each date. Past vintages never change, so `known` is reused."""
    jobs = []
    for series in VINTAGE_SERIES:
        have = set() if known is None else set(known.loc[known["series"] == series, "vintage"])
        todo = [d for d in dates if d not in have]
        jobs += [(series, todo[i : i + BATCH]) for i in range(0, len(todo), BATCH)]
    with ThreadPoolExecutor(4) as pool:
        new = list(pool.map(_fetch_batch, jobs))
    frames = ([] if known is None else [known]) + new
    return pd.concat(frames, ignore_index=True)


def origins(first_month: str, last_day: pd.Timestamp, lag_days: int) -> pd.Series:
    """Forecast date for each reference month, up to the last day with rate data."""
    months = pd.period_range(first_month, last_day, freq="M")
    dates = months.to_timestamp(how="end").normalize() + pd.Timedelta(days=lag_days)
    s = pd.Series(dates, index=months, name="origin")
    return s[s <= last_day]


def _year_ended(x: pd.Series) -> pd.Series:
    """Percentage change on a year earlier, by date so a missing month is not skipped over."""
    earlier = x.copy()
    earlier.index = earlier.index + pd.DateOffset(years=1)
    return ((x / earlier.reindex(x.index) - 1) * 100).dropna()


def _published(vintages: pd.DataFrame, origin: pd.Timestamp) -> dict[str, float]:
    """Latest unemployment, its 12-month change, and CPI inflation, as then published."""
    v = vintages[vintages["vintage"] == origin]
    unemp = v[v["series"] == "UNRATE"].set_index("date")["value"].sort_index()
    cpi = _year_ended(v[v["series"] == "CPIAUCSL"].set_index("date")["value"].sort_index())
    earlier = unemp.asof(unemp.index[-1] - pd.DateOffset(years=1))
    return {"unemp": unemp.iloc[-1], "unemp_d12": unemp.iloc[-1] - earlier, "cpi": cpi.iloc[-1]}


def _median_split(split_runs: pd.DataFrame) -> pd.DataFrame:
    split = split_runs.groupby("date")[PARTS].median()
    # The total can differ slightly between settings while a new category is entering.
    split["pce"] = split_runs[PARTS].sum(axis=1).groupby(split_runs["date"]).median()
    return split


def _inputs(
    month: pd.Period,
    origin: pd.Timestamp,
    target: pd.Series,
    bond: pd.Series,
    vintages: pd.DataFrame,
    split: pd.DataFrame,
) -> dict:
    """Inputs known on one forecast date, except the 12-month change in CPI inflation."""
    now, before = split.loc[month], split.loc[month - 12]
    rate = target.asof(origin)
    row = {
        "month": str(month),
        "origin": origin,
        "target": rate,
        "target_d3": rate - target.asof(origin - pd.DateOffset(months=3)),
        "target_d12": rate - target.asof(origin - pd.DateOffset(months=12)),
        "spread": bond.asof(origin) - rate,
        **_published(vintages, origin),
    }
    for name in ("pce", "demand", "supply"):
        row[name] = now[name]
        row[f"{name}_d12"] = now[name] - before[name]
    return row


def live_row(
    daily: pd.DataFrame, vintages: pd.DataFrame, split_runs: pd.DataFrame, dataset: pd.DataFrame
) -> dict:
    """Inputs known on the last day with rate data, using the newest month of spending."""
    target, bond = daily["target"].dropna(), daily["yield_1y"].dropna()
    split = _median_split(split_runs)
    month = split.index.max()
    row = _inputs(month, target.index[-1], target, bond, vintages, split)
    row["cpi_d12"] = row["cpi"] - dataset.set_index("month")["cpi"].loc[str(month - 12)]
    if pd.Series(row).isna().any():
        raise ValueError("Missing inputs for the live forecast.")
    return row


def build_dataset(
    daily: pd.DataFrame,
    vintages: pd.DataFrame,
    split_runs: pd.DataFrame,
    data: dict,
    horizons: list[int],
) -> pd.DataFrame:
    """One row per forecast date, with inputs known then and the later change in the target."""
    target = daily["target"].dropna()
    bond = daily["yield_1y"].dropna()
    last = target.index[-1]
    split = _median_split(split_runs)
    rows = []
    for month, origin in origins(data["first_month"], last, data["release_lag_days"]).items():
        if month not in split.index or month - 12 not in split.index:
            continue
        row = _inputs(month, origin, target, bond, vintages, split)
        for h in horizons:
            end = origin + pd.DateOffset(months=h)
            row[f"change_{h}"] = target.asof(end) - row["target"] if end <= last else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    # Early CPI files are too short for a year-old inflation rate, so compare with the rate
    # published a year earlier. This leaves the first 12 forecast dates unused.
    out["cpi_d12"] = out["cpi"].diff(12)
    out = out.iloc[12:].reset_index(drop=True)
    gaps = out[FEATURE_SETS["economy + yield + split"]].isna().any()
    if gaps.any():
        raise ValueError(f"Missing inputs: {list(gaps[gaps].index)}")
    return out
