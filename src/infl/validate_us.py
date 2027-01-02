"""Check the method on US data, where a published answer exists.

The Bureau of Economic Analysis (BEA) publishes quarterly consumption by category, and
the San Francisco Fed publishes the demand/supply split from Shapiro (2022). This module
runs the same decomposition as the Australian pipeline on the BEA data and compares the
two. The SF Fed uses monthly data on many more categories, so a close match is not expected.
"""

from __future__ import annotations

import io
import urllib.request
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import openpyxl
import pandas as pd

from infl import build, charts, fetch
from infl.config import Config
from infl.pipeline import decompose_panel
from infl.schemas import panel_schema

BEA_URL = "https://apps.bea.gov/national/Release/TXT/NipaDataQ.txt"
FED_FUNDS_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=FEDFUNDS"
SFFED_URL = "https://www.frbsf.org/wp-content/uploads/supply-demand-pce-inflation.xlsx"

# BEA series stems. "<stem>RC" is current-dollar spending and "<stem>RG" the price index.
# These are the household categories of NIPA table 2.3.5, excluding nonprofit institutions.
CATEGORIES = {
    "DMOT": "Motor vehicles and parts",
    "DFDH": "Furnishings and durable household equipment",
    "DREQ": "Recreational goods and vehicles",
    "DODG": "Other durable goods",
    "DFXA": "Food and beverages off-premises",
    "DCLO": "Clothing and footwear",
    "DGOE": "Gasoline and other energy goods",
    "DONG": "Other nondurable goods",
    "DHUT": "Housing and utilities",
    "DHLC": "Health care",
    "DTRS": "Transportation services",
    "DRCA": "Recreation services",
    "DFSA": "Food services and accommodations",
    "DIFS": "Financial services and insurance",
    "DOTS": "Other services",
}
SFFED_COLUMNS = {
    "Demand-driven Inflation (headline, y/y)": "demand",
    "Supply-driven Inflation (headline, y/y)": "supply",
    "Ambiguous (headline, y/y)": "ambiguous",
}
PARTS = ["demand", "supply", "ambiguous"]


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def parse_bea(raw: bytes, stems: Iterable[str] = tuple(CATEGORIES)) -> pd.DataFrame:
    """Long frame of series, date (text) and value, for the categories used here."""
    df = pd.read_csv(io.BytesIO(raw), names=["series", "date", "value"], header=0, dtype=str)
    wanted = {f"{stem}{kind}" for stem in stems for kind in ("RC", "RG")}
    df = df[df["series"].isin(wanted)].reset_index(drop=True)
    missing = wanted - set(df["series"])
    if missing:
        raise ValueError(f"BEA file has no series {sorted(missing)}.")
    df["value"] = df["value"].str.replace(",", "").astype(float)
    return df


def parse_sffed(raw: bytes) -> pd.DataFrame:
    """Monthly year-ended demand, supply and ambiguous contributions, indexed by month text."""
    book = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    rows = book["Data"].iter_rows(max_row=5000, max_col=20, values_only=True)
    header = list(next(rows))
    df = pd.DataFrame([r for r in rows if r[0]], columns=header).set_index("time_month")
    df = df[list(SFFED_COLUMNS)].rename(columns=SFFED_COLUMNS).astype(float).dropna()
    df.index = [f"{y}-{int(m):02d}" for y, m in (str(s).split("m") for s in df.index)]
    return df


def parse_fed_funds(raw: bytes) -> pd.DataFrame:
    """Federal funds rate averaged over each complete quarter, indexed by quarter text."""
    monthly = pd.read_csv(io.BytesIO(raw), index_col=0, na_values=".").iloc[:, 0].dropna()
    g = monthly.groupby(pd.PeriodIndex(monthly.index, freq="Q"))
    quarterly = g.mean()[g.size() == 3].rename("fed_funds")
    return quarterly.set_axis(quarterly.index.astype(str)).to_frame()


def fetch_us(cfg: Config) -> tuple[Path, ...]:
    """Download the three sources and save them with a vintage stamp."""
    frames = {
        "us_bea": parse_bea(_download(BEA_URL)),
        "us_sffed": parse_sffed(_download(SFFED_URL)),
        "us_fed_funds": parse_fed_funds(_download(FED_FUNDS_URL)),
    }
    paths = {name: fetch._stamp(cfg.paths.raw, name) for name in frames}
    for name, frame in frames.items():
        frame.to_parquet(paths[name])
    return tuple(paths.values())


def us_panel(bea: pd.DataFrame, sample_start: str) -> pd.DataFrame:
    """Panel in the same shape as the Australian one. Real spending is nominal / price."""
    wide = bea.pivot(index="date", columns="series", values="value")
    wide.index = pd.PeriodIndex(wide.index, freq="Q")
    frames = [
        pd.DataFrame(
            {
                "date": wide.index,
                "category": name,
                "nominal": wide[f"{stem}RC"].to_numpy(),
                "real": (wide[f"{stem}RC"] / wide[f"{stem}RG"] * 100).to_numpy(),
            }
        )
        for stem, name in CATEGORIES.items()
    ]
    return panel_schema.validate(
        build.finish_panel(pd.concat(frames, ignore_index=True), sample_start)
    )


def quarterly_split(monthly: pd.DataFrame) -> pd.DataFrame:
    """Average the SF Fed's monthly year-ended figures over each complete quarter."""
    m = monthly.set_axis(pd.PeriodIndex(monthly.index, freq="M"))
    g = m.groupby(m.index.asfreq("Q"))
    return g.mean()[g.size() == 3]


def compare(
    panel: pd.DataFrame, published: pd.DataFrame, cfg: Config, kappas: tuple[float, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score our year-ended split against the published one for each dead zone `kappa`.

    Returns scores (one row per kappa and part) and the quarterly series behind them.
    Every part moves with total inflation, which flatters its correlation, so the scores
    include `demand_minus_supply`, where most of that common movement cancels.
    """
    scores, series = [], []
    for kappa in kappas:
        run = replace(cfg, model=replace(cfg.model, kappa=kappa))
        _, contrib = decompose_panel(panel, run)
        ours = contrib[[f"{p}_ye" for p in PARTS]].set_axis(PARTS, axis=1).dropna()
        both = ours.add_suffix("_ours").join(published[PARTS].add_suffix("_sffed"), how="inner")
        for side in ("ours", "sffed"):
            both[f"demand_minus_supply_{side}"] = both[f"demand_{side}"] - both[f"supply_{side}"]
        for part in [*PARTS, "demand_minus_supply"]:
            a, b = both[f"{part}_ours"], both[f"{part}_sffed"]
            scores.append(
                {
                    "kappa": kappa,
                    "part": part,
                    "n": len(both),
                    "mean_ours": a.mean(),
                    "mean_sffed": b.mean(),
                    "mean_abs_gap": (a - b).abs().mean(),
                    "correlation": a.corr(b),
                }
            )
        series.append(both.rename_axis("date").reset_index().assign(kappa=kappa))
    return pd.DataFrame(scores), pd.concat(series, ignore_index=True)


def run_validate_us(
    cfg: Config, kappas: tuple[float, ...], events: charts.Events | None = None
) -> pd.DataFrame:
    """Compare saved downloads and write the scores, quarterly series and chart to outputs."""
    bea = pd.read_parquet(fetch.latest(cfg.paths.raw, "us_bea"))
    sffed = pd.read_parquet(fetch.latest(cfg.paths.raw, "us_sffed"))
    panel = us_panel(bea, cfg.data.sample_start)
    scores, series = compare(panel, quarterly_split(sffed), cfg, kappas)
    cfg.paths.outputs.mkdir(parents=True, exist_ok=True)
    scores.to_csv(cfg.paths.outputs / "validation_us.csv", index=False)
    series.to_csv(cfg.paths.outputs / "validation_us_quarters.csv", index=False)
    k = cfg.model.kappa
    path = charts.figure_path(cfg.paths.outputs, "validation_us", events)
    charts.validation_chart(series[series["kappa"] == k], path, k, events)
    return scores
