"""Command line entry point: `infl --help`."""

from __future__ import annotations

from pathlib import Path

import typer

from infl import fetch, pipeline
from infl.config import load_config

app = typer.Typer(help="Demand/supply decomposition of Australian household inflation.")
DEFAULT_CONFIG = Path("config/baseline.yaml")
ConfigOpt = typer.Option(DEFAULT_CONFIG, "--config", "-c", help="Run configuration YAML.")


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
def chart(config: Path = ConfigOpt, start: str = "2015Q1") -> None:
    """Draw the headline stacked-bar chart."""
    typer.echo(f"Saved {pipeline.run_chart(load_config(config), start)}")


@app.command("all")
def run_all(config: Path = ConfigOpt, skip_fetch: bool = False) -> None:
    """Run every stage in order."""
    if not skip_fetch:
        fetch_cmd(config)
    build_cmd(config)
    decompose(config)
    benchmark_cmd(config)
    chart(config)


if __name__ == "__main__":
    app()
