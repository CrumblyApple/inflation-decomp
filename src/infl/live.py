"""Live record: forecasts saved before the outcome is known, and scored once it is.

The forecasts come from the same functions as the backtest. Rows are only ever added. Git
history is the evidence of when a forecast was made, so commit the file after each run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from infl import models
from infl.backtest import BENCHMARKS, CLASSES, chance_better_probabilities, score, walk_forward
from infl.forecast_data import FEATURE_SETS

COLUMNS = ["recorded_at", "origin", "due", "month", "model", "target", "forecast", *CLASSES]
COLUMNS += ["settings"]


def settings_id(fc: dict) -> str:
    """Short fingerprint of every setting, so a record cannot mix two methods."""
    return hashlib.sha256(json.dumps(fc, sort_keys=True).encode()).hexdigest()[:10]


def read_record(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, parse_dates=["origin", "due"])


def make_forecasts(dataset: pd.DataFrame, row: dict, fc: dict) -> pd.DataFrame:
    """Forecasts from `row`, the inputs known now, by each recorded model."""
    live = fc["live"]
    horizon, outcome = live["horizon"], f"change_{live['horizon']}"
    past = dataset[dataset["month"] < row["month"]]
    # The backtest skips dates without an outcome. This placeholder is never trained on,
    # because that outcome falls after the forecast date, and it is dropped below.
    data = pd.concat([past, pd.DataFrame([{**row, outcome: 0.0}])], ignore_index=True)
    now = {**fc, "test": {**fc["test"], "start": row["origin"]}}
    parts = {
        name: walk_forward(data, model, inputs, horizon, now["test"])
        for name, (model, inputs) in BENCHMARKS.items()
    }
    seeds = [
        models.forecast_dates(
            data, "forest", FEATURE_SETS[live["inputs"]], horizon, live["window"], seed, now
        )
        for seed in range(fc["models"]["seeds"]["forest"])
    ]
    parts["forest"] = pd.concat(seeds).groupby("origin", as_index=False).mean()
    out = pd.concat([p.assign(model=name) for name, p in parts.items()], ignore_index=True)
    if len(out) != len(parts):
        raise ValueError("Expected exactly one forecast from each model.")
    due = row["origin"] + pd.DateOffset(months=horizon)
    return out.drop(columns="actual").assign(month=row["month"], due=due)


def append(path: Path, forecasts: pd.DataFrame, fc: dict, now: pd.Timestamp) -> bool:
    """Add forecasts to the record. Returns False if that month is already recorded."""
    record, settings = read_record(path), settings_id(fc)
    if len(record) and set(record["settings"]) != {settings}:
        raise ValueError(f"Settings differ from those used in {path}. Use a new live: path.")
    if set(forecasts["month"]) & set(record["month"]):
        return False
    age = (now.tz_localize(None).normalize() - forecasts["origin"].max()).days
    if age > fc["live"]["max_age_days"]:
        raise ValueError(f"Rate data is {age} days old, so this would be a backdated forecast.")
    if age < 0:
        raise ValueError("The forecast date is in the future.")
    new = forecasts.assign(recorded_at=f"{now:%Y-%m-%dT%H:%M:%SZ}", settings=settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    first = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        new[COLUMNS].to_csv(
            f,
            index=False,
            header=first,
            lineterminator="\n",
            date_format="%Y-%m-%d",
            float_format="%.6f",
        )
    return True


def score_record(record: pd.DataFrame, target: pd.Series, fc: dict) -> tuple[pd.DataFrame, str]:
    """Scores for forecasts whose outcome is known, and the verdict once it is due."""
    live, move = fc["live"], fc["test"]["move"]
    target = target.dropna()
    known = record[record["due"] <= target.index[-1]]
    need = live["verdict_after"]
    if known.empty:
        return pd.DataFrame(), f"0 of {need} outcomes known"
    known = known.assign(actual=target.asof(known["due"]).to_numpy() - known["target"])
    by = {m: g.sort_values("origin").reset_index(drop=True) for m, g in known.groupby("model")}
    table = pd.DataFrame([{"model": m, **score(r, by["no change"], move)} for m, r in by.items()])
    n = len(by["forest"])
    if n < need:
        return table, f"{n} of {need} outcomes known"
    # Only the first `need` forecasts count, so the verdict cannot change with later looks.
    first = {m: r.iloc[:need] for m, r in by.items()}
    chance = chance_better_probabilities(
        first["forest"], first["yield rule"], move, block=live["block"]
    )
    sure = fc["models"]["confident"]
    verdict = "better" if chance >= sure else "worse" if chance <= 1 - sure else "not clear"
    return table, f"forest against yield rule on probabilities: {verdict} ({chance:.0%} chance)"
