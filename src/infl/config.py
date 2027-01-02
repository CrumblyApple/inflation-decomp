"""Load a run configuration from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml


@dataclass(frozen=True)
class DataConfig:
    hfce_catalogue: str = "5206.0"
    hfce_table_match: str = "Household Final Consumption Expenditure"
    series_type: str = "Seasonally Adjusted"
    exclude_categories: tuple[str, ...] = ()
    sample_start: str = "1985Q1"


@dataclass(frozen=True)
class ModelConfig:
    lags: int = 4
    window: int = 48
    kappa: float = 0.32
    exclude_from_fit: tuple[str, ...] = ()

    def excluded_quarters(self) -> pd.PeriodIndex:
        """Quarters left out of each window's fit, from an inclusive [start, end] pair."""
        if not self.exclude_from_fit:
            return pd.PeriodIndex([], freq="Q")
        start, end = self.exclude_from_fit
        return pd.period_range(start, end, freq="Q")


@dataclass(frozen=True)
class BenchmarkConfig:
    test_start: str = "2024Q1"
    ar_lags: int = 4


@dataclass(frozen=True)
class SensitivityConfig:
    """Settings `infl sensitivity` combines. Every combination is run."""

    lags: tuple[int, ...] = (2, 3, 4)
    windows: tuple[int, ...] = (40, 48, 60)
    kappas: tuple[float, ...] = (0.1, 0.32)


@dataclass(frozen=True)
class Paths:
    raw: Path = Path("data/raw")
    processed: Path = Path("data/processed")
    outputs: Path = Path("outputs")


@dataclass(frozen=True)
class Config:
    name: str = "baseline"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)
    paths: Paths = field(default_factory=Paths)


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    data = raw.get("data", {})
    model = raw.get("model", {})
    return Config(
        name=raw.get("name", Path(path).stem),
        data=DataConfig(
            **{**data, "exclude_categories": tuple(data.get("exclude_categories", []))}
        ),
        model=ModelConfig(
            **{**model, "exclude_from_fit": tuple(model.get("exclude_from_fit", []))}
        ),
        benchmark=BenchmarkConfig(**raw.get("benchmark", {})),
        sensitivity=SensitivityConfig(
            **{k: tuple(v) for k, v in raw.get("sensitivity", {}).items()}
        ),
        paths=Paths(**{k: Path(v) for k, v in raw.get("paths", {}).items()}),
    )


def load_events(
    country: str, path: str | Path = "config/events.yaml"
) -> list[tuple[pd.Timestamp, str]]:
    """Dated events to mark on charts for `us` or `australia`, in date order."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return sorted((pd.Timestamp(e["date"]), str(e["label"])) for e in raw[country])
