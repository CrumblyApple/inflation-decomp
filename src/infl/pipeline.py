"""The four pipeline stages.

Each stage reads the previous stage's file, so any stage can be re-run alone.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from infl import benchmark, build, charts, fetch
from infl.aggregate import contributions
from infl.classify import label
from infl.config import Config
from infl.schemas import panel_schema
from infl.var import all_residuals


def _read_periods(path: Path, col: str | None = None) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if col:
        df[col] = pd.PeriodIndex(df[col], freq="Q")
    else:
        df.index = pd.PeriodIndex(df.index, freq="Q")
    return df


def series_map(cfg: Config) -> pd.DataFrame:
    meta = pd.read_parquet(fetch.latest(cfg.paths.raw, "hfce_meta"))
    return build.match_series(meta, cfg.data.series_type)


def run_build(cfg: Config) -> Path:
    wide = pd.read_parquet(fetch.latest(cfg.paths.raw, "hfce"))
    panel = build.build_panel(
        wide, series_map(cfg), cfg.data.sample_start, cfg.data.exclude_categories
    )
    panel = panel_schema.validate(panel)
    out = cfg.paths.processed / f"panel_{cfg.name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.assign(date=panel["date"].astype(str)).to_parquet(out)
    return out


def decompose_panel(panel: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Residuals, labels and contributions for a panel already in memory."""
    m = cfg.model
    res = all_residuals(panel, m.lags, m.window, m.excluded_quarters())
    labelled = res.merge(
        panel[["date", "category", "weight", "infl"]], on=["date", "category"], how="left"
    )
    labelled["label"] = label(labelled["z_p"], labelled["z_q"], m.kappa)
    # Re-normalise weights over the categories that have a label this quarter.
    labelled["weight"] = labelled["weight"] / labelled.groupby("date")["weight"].transform("sum")
    for key, value in {"lags": m.lags, "window": m.window, "kappa": m.kappa}.items():
        labelled[key] = value
    return labelled, contributions(labelled)


def run_decompose(cfg: Config) -> tuple[Path, Path]:
    panel = _read_periods(cfg.paths.processed / f"panel_{cfg.name}.parquet", "date")
    labelled, contrib = decompose_panel(panel, cfg)
    out_dir = cfg.paths.processed
    d_path = out_dir / f"decomposition_{cfg.name}.parquet"
    h_path = out_dir / f"headline_{cfg.name}.parquet"
    labelled.assign(date=labelled["date"].astype(str)).to_parquet(d_path)
    contrib.set_axis(contrib.index.astype(str)).to_parquet(h_path)
    return d_path, h_path


def run_benchmark(cfg: Config) -> pd.DataFrame:
    contrib = _read_periods(cfg.paths.processed / f"headline_{cfg.name}.parquet")
    y = contrib["total"]
    test_start = pd.Period(cfg.benchmark.test_start, freq="Q")
    forecasts = {
        "random_walk": benchmark.random_walk(y),
        f"ar{cfg.benchmark.ar_lags}": benchmark.ar_one_step(y, cfg.benchmark.ar_lags, test_start),
    }
    scores = benchmark.score(y, forecasts, test_start)
    out = cfg.paths.outputs / f"benchmark_{cfg.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out)
    return scores


def run_chart(cfg: Config, start: str = "2015Q1", events: charts.Events | None = None) -> Path:
    contrib = _read_periods(cfg.paths.processed / f"headline_{cfg.name}.parquet")
    stem = "headline" if cfg.name == "baseline" else f"headline_{cfg.name}"
    path = charts.figure_path(cfg.paths.outputs, stem, events)
    return charts.headline_chart(contrib, path, start=start, events=events)
