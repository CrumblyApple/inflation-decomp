"""Stages of the rate-forecast test bed: download, build the data, score the benchmarks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from infl import fetch, forecast_charts, forecast_data, live, models, us_monthly, validate_us
from infl.aggregate import PARTS
from infl.backtest import BENCHMARKS, calibration, chance_better, score_periods, walk_forward
from infl.config import Config


def fetch_inputs(cfg: Config, fc: dict) -> list[Path]:
    """Download monthly spending, daily rates and past data versions, with a date stamp."""
    raw = cfg.paths.raw
    bea = validate_us.parse_bea(
        validate_us._download(us_monthly.BEA_MONTHLY_URL), us_monthly.load_categories()
    )
    daily = forecast_data.parse_daily(
        {s: validate_us._download(forecast_data.FRED_URL.format(s)) for s in forecast_data.DAILY}
    )
    try:
        known = pd.read_parquet(fetch.latest(raw, "us_vintages"))
    except FileNotFoundError:
        known = None
    data = fc["data"]
    last = daily["target"].last_valid_index()
    dates = forecast_data.origins(data["first_month"], last, data["release_lag_days"])
    vintages = forecast_data.fetch_vintages(pd.DatetimeIndex(dates), known)
    paths = []
    frames = {"us_bea_monthly": bea, "us_rates_daily": daily, "us_vintages": vintages}
    for name, frame in frames.items():
        paths.append(fetch._stamp(raw, name))
        frame.to_parquet(paths[-1])
    return paths


def build_split(cfg: Config, fc: dict, workers: int = 5) -> tuple[Path, dict[str, float]]:
    """Monthly split at every setting, with how stable it is and how it tracks the SF Fed."""
    bea = pd.read_parquet(fetch.latest(cfg.paths.raw, "us_bea_monthly"))
    categories = us_monthly.load_categories()
    panel = us_monthly.monthly_panel(bea, categories, fc["split"]["sample_start"])
    runs = us_monthly.run_split(panel, fc["split"], workers)
    checks = us_monthly.stability(runs)
    try:
        sffed = pd.read_parquet(fetch.latest(cfg.paths.raw, "us_sffed"))
    except FileNotFoundError:
        sffed = None
    if sffed is not None:
        published = (sffed["demand"] - sffed["supply"]).set_axis(
            pd.PeriodIndex(sffed.index, freq="M")
        )
        median = runs.groupby("date")["demand_minus_supply"].median()
        checks["correlation_with_sf_fed"] = float(median.corr(published))
    path = cfg.paths.processed / "us_monthly_split_runs.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    runs.assign(date=runs["date"].astype(str)).to_parquet(path)
    return path, checks


def build_data(cfg: Config, fc: dict) -> Path:
    """Forecasting dataset from the saved split and downloads."""
    runs = pd.read_parquet(cfg.paths.processed / "us_monthly_split_runs.parquet")
    runs["date"] = pd.PeriodIndex(runs["date"], freq="M")
    dataset = forecast_data.build_dataset(
        pd.read_parquet(fetch.latest(cfg.paths.raw, "us_rates_daily")),
        pd.read_parquet(fetch.latest(cfg.paths.raw, "us_vintages")),
        runs[["date", *PARTS]],
        fc["data"],
        fc["test"]["horizons"],
    )
    path = cfg.paths.processed / "forecast_us.parquet"
    dataset.to_parquet(path)
    return path


def run_benchmarks(cfg: Config, fc: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the benchmarks at each horizon and save the scores and every forecast."""
    dataset = pd.read_parquet(cfg.paths.processed / "forecast_us.parquet")
    test = fc["test"]
    scores, forecasts, calibrations = [], [], []
    for h in test["horizons"]:
        results = {
            name: walk_forward(dataset, model, inputs, h, test)
            for name, (model, inputs) in BENCHMARKS.items()
        }
        table = score_periods(results, test).assign(horizon=h)
        better = {name: chance_better(r, results["no change"]) for name, r in results.items()}
        overall = table["period"] == "all"
        table.loc[overall, "chance_beats_no_change"] = table["model"].map(better)
        scores.append(table)
        for name, r in results.items():
            forecasts.append(r.assign(model=name, horizon=h))
            c = calibration(r, test["move"]).reset_index()
            calibrations.append(c.assign(model=name, horizon=h))
    out = cfg.paths.outputs
    out.mkdir(parents=True, exist_ok=True)
    table, calibrated = pd.concat(scores), pd.concat(calibrations)
    table.to_csv(out / "forecast_us_scores.csv", index=False)
    calibrated.to_csv(out / "forecast_us_calibration.csv", index=False)
    pd.concat(forecasts).to_csv(out / "forecast_us_forecasts.csv", index=False)
    return table, calibrated


def run_models(
    cfg: Config, fc: dict, workers: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Forecast with every model, score them, and test whether the split helps."""
    dataset = pd.read_parquet(cfg.paths.processed / "forecast_us.parquet")
    run_benchmarks(cfg, fc)
    out = cfg.paths.outputs
    benchmarks = pd.read_csv(out / "forecast_us_forecasts.csv", parse_dates=["origin"])
    forecasts = models.run_models(dataset, fc, workers)
    averaged = models.average_seeds(forecasts)
    scores = models.model_scores(averaged, benchmarks, fc)
    effect = models.split_effect(forecasts, fc)
    averaged.to_csv(out / "forecast_us_model_forecasts.csv", index=False)
    scores.to_csv(out / "forecast_us_model_scores.csv", index=False)
    effect.to_csv(out / "forecast_us_split_effect.csv", index=False)
    return scores, effect, models.verdicts(scores, effect, benchmarks, fc)


def live_forecasts(cfg: Config, fc: dict) -> pd.DataFrame:
    """Forecasts from what is known now, using the saved downloads, split and dataset."""
    raw = cfg.paths.raw
    daily = pd.read_parquet(fetch.latest(raw, "us_rates_daily"))
    runs = pd.read_parquet(cfg.paths.processed / "us_monthly_split_runs.parquet")
    runs["date"] = pd.PeriodIndex(runs["date"], freq="M")
    dataset = pd.read_parquet(cfg.paths.processed / "forecast_us.parquet")
    origin = daily["target"].last_valid_index()
    vintages = forecast_data.fetch_vintages(pd.DatetimeIndex([origin]))
    vintages.to_parquet(fetch._stamp(raw, "us_live_vintages"))
    row = forecast_data.live_row(daily, vintages, runs[["date", *PARTS]], dataset)
    return live.make_forecasts(dataset, row, fc)


def update_record(cfg: Config, fc: dict) -> tuple[pd.DataFrame, bool, pd.DataFrame, str]:
    """Download the latest data, save this month's forecasts and score the past ones."""
    fetch_inputs(cfg, fc)
    build_split(cfg, fc)
    build_data(cfg, fc)
    forecasts = live_forecasts(cfg, fc)
    path = Path(fc["live"]["path"])
    added = live.append(path, forecasts, fc, pd.Timestamp.now(tz="UTC"))
    target = pd.read_parquet(fetch.latest(cfg.paths.raw, "us_rates_daily"))["target"]
    record = live.read_record(path)
    shown = record[record["month"] == forecasts["month"].iloc[0]]
    return shown, added, *live.score_record(record, target, fc)


def draw_charts(cfg: Config, fc: dict) -> list[Path]:
    """Charts of the saved backtest, and of the live record once it has a forecast."""
    out = cfg.paths.outputs
    benchmarks = pd.read_csv(out / "forecast_us_forecasts.csv", parse_dates=["origin"])
    averaged = pd.read_csv(out / "forecast_us_model_forecasts.csv", parse_dates=["origin"])
    target = pd.read_parquet(fetch.latest(cfg.paths.raw, "us_rates_daily"))["target"]
    chosen = fc["live"]
    forest = averaged[
        (averaged["model"] == "forest")
        & (averaged["inputs"] == chosen["inputs"])
        & (averaged["window"] == chosen["window"])
        & (averaged["horizon"] == chosen["horizon"])
    ].sort_values("origin")
    rule = benchmarks[
        (benchmarks["model"] == "yield rule") & (benchmarks["horizon"] == chosen["horizon"])
    ].sort_values("origin")
    figures = out / "figures"
    paths = [
        forecast_charts.history_chart(
            forest, rule, target, chosen["horizon"], figures / "forecast_us_history.png"
        ),
        forecast_charts.scores_chart(
            pd.read_csv(out / "forecast_us_model_scores.csv"),
            pd.read_csv(out / "forecast_us_scores.csv"),
            pd.read_csv(out / "forecast_us_split_effect.csv"),
            figures / "forecast_us_scores.png",
        ),
    ]
    record = live.read_record(Path(chosen["path"]))
    if len(record):
        paths.append(forecast_charts.latest_chart(record, figures / "forecast_us_latest.png"))
    return paths
