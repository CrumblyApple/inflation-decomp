"""Walk-forward test bed for rate forecasts.

At each forecast date a model is refitted on outcomes already known by then and asked for
one forecast. Every model is scored on the same dates and against the same two benchmarks:
no change, and a rule using only the one-year Treasury yield.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

CLASSES = ["cut", "hold", "hike"]
# A model takes training inputs, training outcomes and one row of inputs. It returns its
# forecast and its fitted values on the training rows.
Model = Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[float, np.ndarray]]


def no_change(x: np.ndarray, y: np.ndarray, now: np.ndarray) -> tuple[float, np.ndarray]:
    return 0.0, np.zeros(len(y))


def least_squares(x: np.ndarray, y: np.ndarray, now: np.ndarray) -> tuple[float, np.ndarray]:
    design = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return float(np.r_[1.0, now] @ beta), design @ beta


BENCHMARKS: dict[str, tuple[Model, list[str]]] = {
    "no change": (no_change, ["target"]),
    "yield rule": (least_squares, ["spread"]),
}


def classify(change: np.ndarray, move: float) -> np.ndarray:
    """0 for a cut, 1 for a hold, 2 for a hike."""
    change = np.asarray(change, dtype=float)
    return np.where(change <= -move, 0, np.where(change >= move, 2, 1))


def walk_forward(
    data: pd.DataFrame, model: Model, inputs: list[str], horizon: int, test: dict
) -> pd.DataFrame:
    """Forecasts for every scored date, with cut, hold and hike probabilities.

    Probabilities come from adding the model's past errors to its forecast and counting how
    often the result is a cut, hold or hike. One count is added to each so none is ever zero.
    No model may forecast a target below `floor`, the lowest the Fed has set.
    """
    outcome = f"change_{horizon}"
    df = data.dropna(subset=[outcome]).sort_values("origin").reset_index(drop=True)
    known = df["origin"] + pd.DateOffset(months=horizon)
    x, y = df[inputs].to_numpy(float), df[outcome].to_numpy(float)
    rows = []
    for i in np.flatnonzero(df["origin"] >= pd.Timestamp(test["start"])):
        train = (known <= df["origin"].iloc[i]).to_numpy()
        if train.sum() < test["min_train"]:
            continue
        forecast, fitted = model(x[train], y[train], x[i])
        lowest = min(test["floor"] - df["target"].iloc[i], 0.0)
        forecast = max(forecast, lowest)
        simulated = classify(np.maximum(forecast + y[train] - fitted, lowest), test["move"])
        counts = np.bincount(simulated, minlength=3) + 1
        rows.append(
            {
                "origin": df["origin"].iloc[i],
                "target": df["target"].iloc[i],
                "actual": y[i],
                "forecast": forecast,
                **dict(zip(CLASSES, counts / counts.sum(), strict=True)),
            }
        )
    return pd.DataFrame(rows)


def _same_dates(a: pd.DataFrame, b: pd.DataFrame) -> None:
    if not np.array_equal(a["origin"].to_numpy(), b["origin"].to_numpy()):
        raise ValueError("Models must be scored on the same dates.")


def _errors(results: pd.DataFrame) -> np.ndarray:
    return results["actual"].to_numpy() - results["forecast"].to_numpy()


def _log_loss(results: pd.DataFrame, move: float) -> np.ndarray:
    p, actual = results[CLASSES].to_numpy(), classify(results["actual"], move)
    return -np.log(p[np.arange(len(p)), actual])


def score(results: pd.DataFrame, baseline: pd.DataFrame, move: float) -> dict[str, float]:
    """Errors, and the same relative to `baseline` forecasts for the same dates."""
    _same_dates(results, baseline)
    err, base = _errors(results), _errors(baseline)
    actual = classify(results["actual"], move)
    p = results[CLASSES].to_numpy()
    rmse = float(np.sqrt((err**2).mean()))
    return {
        "n": len(err),
        "rmse": rmse,
        "rmse_ratio": rmse / float(np.sqrt((base**2).mean())),
        "log_score": float(_log_loss(results, move).mean()),
        "right_call": float((p.argmax(axis=1) == actual).mean()),
    }


def score_periods(
    results: dict[str, pd.DataFrame], test: dict, baseline: str = "no change"
) -> pd.DataFrame:
    """Scores over all dates, and separately with rates near zero and away from it."""
    rows = []
    for name, r in results.items():
        near = (r["target"] <= test["near_zero"]).to_numpy()
        for period, keep in {
            "all": np.ones(len(r), bool),
            "near zero": near,
            "away from zero": ~near,
        }.items():
            if not keep.any():
                continue
            scores = score(r[keep], results[baseline][keep], test["move"])
            rows.append({"model": name, "period": period, **scores})
    return pd.DataFrame(rows)


def calibration(results: pd.DataFrame, move: float) -> pd.DataFrame:
    """Average probability given to each outcome, against how often it happened."""
    actual = classify(results["actual"], move)
    return pd.DataFrame(
        {
            "forecast": [results[c].mean() for c in CLASSES],
            "happened": [(actual == i).mean() for i in range(3)],
        },
        index=pd.Index(CLASSES, name="outcome"),
    )


def chance_better(
    a: pd.DataFrame, b: pd.DataFrame, block: int = 24, draws: int = 2000, seed: int = 0
) -> float:
    """Share of block-bootstrap draws in which `a` has a smaller squared error than `b`.

    Whole blocks of consecutive months are drawn because neighbouring forecasts overlap.
    """
    _same_dates(a, b)
    return _chance_positive(_errors(b) ** 2 - _errors(a) ** 2, block, draws, seed)


def chance_better_probabilities(
    a: pd.DataFrame, b: pd.DataFrame, move: float, block: int = 24, draws: int = 2000, seed: int = 0
) -> float:
    """The same, for the log score of the cut, hold and hike probabilities."""
    _same_dates(a, b)
    return _chance_positive(_log_loss(b, move) - _log_loss(a, move), block, draws, seed)


def _chance_positive(gain: np.ndarray, block: int, draws: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    n = len(gain)
    starts = rng.integers(0, n, (draws, int(np.ceil(n / block))))
    index = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
    return float((gain[index].mean(axis=1) > 0).mean())
