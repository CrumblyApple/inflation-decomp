"""Command line entry point: `infl --help`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from infl import charts, fetch, pipeline, sensitivity, validate_us
from infl.config import load_config, load_events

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
