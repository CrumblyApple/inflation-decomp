"""Command line entry point: `infl --help`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from infl import charts, drivers, fetch, forecast, pipeline, sensitivity, validate_us
from infl.config import load_config, load_events
from infl.forecast_data import load_forecast_config

app = typer.Typer(help="Demand/supply decomposition of Australian household inflation.")
DEFAULT_CONFIG = Path("config/baseline.yaml")
ConfigOpt = typer.Option(DEFAULT_CONFIG, "--config", "-c", help="Run configuration YAML.")
EventsOpt = Annotated[
    bool, typer.Option("--events", help="Mark the events in config/events.yaml on the charts.")
]


@app.command("fetch")
def fetch_cmd(config: Path = ConfigOpt) -> None:
    """Download ABS 5206.0 household consumption and the RBA cash rate."""
    cfg = load_config(config)
    data_path, meta_path = fetch.fetch_hfce(cfg)
    typer.echo(f"Saved {data_path} and {meta_path}")
    typer.echo(f"Saved {fetch.fetch_cash_rate(cfg)}")


@app.command()
def inspect(config: Path = ConfigOpt) -> None:
    """List the HFCE categories and series IDs the model will use. Check these once."""
    cfg = load_config(config)
    m = pipeline.series_map(cfg)
    wide = m.pivot(index="category", columns="measure", values="series_id")
    typer.echo(wide.to_string())
    typer.echo(f"\n{len(wide)} categories. Excluded by config: {list(cfg.data.exclude_categories)}")


@app.command("build")
def build_cmd(config: Path = ConfigOpt) -> None:
    """Build and validate the category-by-quarter panel."""
    typer.echo(f"Saved {pipeline.run_build(load_config(config))}")


@app.command()
def decompose(config: Path = ConfigOpt) -> None:
    """Run the rolling VARs, label each quarter and aggregate."""
    for p in pipeline.run_decompose(load_config(config)):
        typer.echo(f"Saved {p}")


@app.command("benchmark")
def benchmark_cmd(config: Path = ConfigOpt) -> None:
    """Score the random-walk and AR forecasts over the test period."""
    typer.echo(pipeline.run_benchmark(load_config(config)).round(3).to_string())


@app.command()
def chart(config: Path = ConfigOpt, start: str = "2015Q1", events: EventsOpt = False) -> None:
    """Draw the headline stacked-bar chart."""
    marks = load_events("australia") if events else None
    typer.echo(f"Saved {pipeline.run_chart(load_config(config), start, marks)}")


@app.command("validate-us")
def validate_us_cmd(
    config: Path = ConfigOpt, skip_fetch: bool = False, events: EventsOpt = False
) -> None:
    """Run the method on US data and compare it with the SF Fed's published split."""
    cfg = load_config(config)
    if not skip_fetch:
        for p in validate_us.fetch_us(cfg):
            typer.echo(f"Saved {p}")
    kappas = tuple(sorted({0.0, 0.1, cfg.model.kappa}))
    marks = load_events("us") if events else None
    scores = validate_us.run_validate_us(cfg, kappas, marks)
    typer.echo(scores.round(2).to_string(index=False))
    typer.echo(f"Saved {charts.figure_path(cfg.paths.outputs, 'validation_us', marks)}")


@app.command("sensitivity")
def sensitivity_cmd(
    config: Path = ConfigOpt,
    us: bool = typer.Option(False, "--us", help="Use the data saved by `infl validate-us`."),
    quarters: int = typer.Option(8, min=1, help="Number of latest quarters to print."),
    events: EventsOpt = False,
) -> None:
    """Rerun the decomposition across lags, windows and cutoffs, and report the range."""
    cfg = load_config(config)
    marks = load_events("us" if us else "australia") if events else None
    s = sensitivity.run_sensitivity(cfg, us, marks).tail(quarters)
    typer.echo(f"Year-ended points, median [lowest, highest] of {s['runs'].iloc[-1]} runs")
    shown = pd.DataFrame(
        {
            m: [
                f"{r[f'{m}_median']:.1f} [{r[f'{m}_min']:.1f}, {r[f'{m}_max']:.1f}]"
                for _, r in s.iterrows()
            ]
            for m in sensitivity.MEASURES
        },
        index=s.index,
    )
    typer.echo(shown.join(s[["demand_leads", "supply_leads"]]).to_string())
    for kind in ("sensitivity", "demand_supply"):
        stem = f"{kind}_{'us_' if us else ''}{cfg.name}"
        typer.echo(f"Saved {charts.figure_path(cfg.paths.outputs, stem, marks)}")


ForecastOpt = typer.Option(
    Path("config/forecast_us.yaml"), "--forecast-config", help="Forecast test settings YAML."
)


@app.command("forecast-fetch")
def forecast_fetch_cmd(config: Path = ConfigOpt, forecast_config: Path = ForecastOpt) -> None:
    """Download monthly US spending, exact-date rates and past data versions (slow once)."""
    cfg, fc = load_config(config), load_forecast_config(forecast_config)
    for p in forecast.fetch_inputs(cfg, fc):
        typer.echo(f"Saved {p}")


@app.command("forecast-data")
def forecast_data_cmd(
    config: Path = ConfigOpt,
    forecast_config: Path = ForecastOpt,
    reuse_split: bool = typer.Option(False, "--reuse-split", help="Use the saved split."),
) -> None:
    """Build the monthly split and the dataset of what was known on each forecast date."""
    cfg, fc = load_config(config), load_forecast_config(forecast_config)
    if not reuse_split:
        path, checks = forecast.build_split(cfg, fc)
        typer.echo(f"Saved {path}")
        for name, value in checks.items():
            typer.echo(f"  {name}: {value:.2f}")
    typer.echo(f"Saved {forecast.build_data(cfg, fc)}")


@app.command("forecast-benchmarks")
def forecast_benchmarks_cmd(config: Path = ConfigOpt, forecast_config: Path = ForecastOpt) -> None:
    """Score the two benchmark forecasts of the US federal funds rate."""
    cfg, fc = load_config(config), load_forecast_config(forecast_config)
    scores, calibrated = forecast.run_benchmarks(cfg, fc)
    typer.echo(scores.round(3).to_string(index=False))
    typer.echo("\n" + calibrated.round(2).to_string(index=False))


@app.command("forecast-models")
def forecast_models_cmd(config: Path = ConfigOpt, forecast_config: Path = ForecastOpt) -> None:
    """Run the machine learning models and test whether the demand/supply split helps."""
    cfg, fc = load_config(config), load_forecast_config(forecast_config)
    scores, effect, verdict = forecast.run_models(cfg, fc)
    columns = ["horizon", "window", "model", "inputs", "rmse_ratio", "log_score", "right_call"]
    columns += ["beats_no_change", "beats_yield_rule"]
    overall = scores.loc[scores["period"] == "all", columns]
    typer.echo(overall.round(2).to_string(index=False))
    typer.echo("\nAdding the split:\n" + effect.round(3).to_string(index=False))
    for name, value in verdict.items():
        typer.echo(f"{name}: {value}")


@app.command("forecast-record")
def forecast_record_cmd(config: Path = ConfigOpt, forecast_config: Path = ForecastOpt) -> None:
    """Save this month's live forecasts, and score earlier ones whose outcome is known."""
    cfg, fc = load_config(config), load_forecast_config(forecast_config)
    shown, added, scores, status = forecast.update_record(cfg, fc)
    path = fc["live"]["path"]
    typer.echo(f"Added to {path}" if added else f"This month is already in {path}; not changed.")
    columns = ["origin", "due", "month", "model", "target", "forecast", "cut", "hold", "hike"]
    typer.echo(shown[columns].to_string(index=False, float_format="%.3f"))
    if len(scores):
        typer.echo("\n" + scores.round(3).to_string(index=False))
    typer.echo(status)


@app.command("forecast-chart")
def forecast_chart_cmd(config: Path = ConfigOpt, forecast_config: Path = ForecastOpt) -> None:
    """Draw the forecast track record, the model scores and the latest live forecast."""
    for p in forecast.draw_charts(load_config(config), load_forecast_config(forecast_config)):
        typer.echo(f"Saved {p}")


@app.command("drivers")
def drivers_cmd(
    config: Path = ConfigOpt,
    forecast_config: Path = ForecastOpt,
    month: str = typer.Option("", help="Month to rank, such as 2022-06. Default: the latest."),
    reuse: bool = typer.Option(False, "--reuse", help="Use the saved category results."),
) -> None:
    """Chart which US spending categories drive demand and supply inflation."""
    cfg, fc = load_config(config), load_forecast_config(forecast_config)
    table, paths = drivers.run_drivers(cfg, fc, month or None, reuse)
    for side, t in table.groupby("side"):
        typer.echo(f"\n{side.capitalize()}\n" + t.drop(columns="side").to_string(index=False))
    for p in paths:
        typer.echo(f"Saved {p}")


@app.command("all")
def run_all(config: Path = ConfigOpt, skip_fetch: bool = False, events: EventsOpt = False) -> None:
    """Run every stage in order."""
    if not skip_fetch:
        fetch_cmd(config)
    build_cmd(config)
    decompose(config)
    benchmark_cmd(config)
    chart(config, events=events)


if __name__ == "__main__":
    app()
