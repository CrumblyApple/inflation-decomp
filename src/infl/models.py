"""Machine learning forecasts, and the test of whether the demand/supply split helps them.

Each model has a regression half, for the size of the move, and a classification half, for
the chance of a cut, hold or hike. Both follow the same rules as the benchmarks in
`backtest`: only outcomes known on the forecast date, the same dates, the same rate floor.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from infl.backtest import CLASSES, chance_better, classify, score_periods
from infl.forecast_data import FEATURE_SETS

KEYS = ["horizon", "window", "model", "inputs"]
# The split is judged by adding it to otherwise identical inputs.
SPLIT_PAIRS = [("economy", "economy + split"), ("economy + yield", "economy + yield + split")]


def make_models(name: str, settings: dict, seed: int) -> tuple:
    """Regressor and classifier for one model."""
    if name == "forest":
        s = settings["forest"]
        kw = {
            "n_estimators": s["trees"],
            "min_samples_leaf": s["min_leaf"],
            "max_features": s["max_features"],
            "random_state": seed,
        }
        return RandomForestRegressor(**kw), RandomForestClassifier(**kw)
    if name == "boosting":
        s = settings["boosting"]
        kw = {
            "n_estimators": s["trees"],
            "max_depth": s["depth"],
            "learning_rate": s["learning_rate"],
            "subsample": s["subsample"],
            "min_samples_leaf": s["min_leaf"],
            "random_state": seed,
        }
        return GradientBoostingRegressor(**kw), GradientBoostingClassifier(**kw)
    if name == "ridge":
        # Penalties are chosen inside the training data, on unshuffled blocks of time because
        # neighbouring months overlap.
        blocks = KFold(5)
        size = GridSearchCV(
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": [1.0, 10.0, 100.0, 1000.0]},
            cv=blocks,
            scoring="neg_mean_squared_error",
        )
        call = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        return size, call
    raise ValueError(f"Unknown model {name!r}.")


def forecast_dates(
    data: pd.DataFrame, name: str, inputs: list[str], horizon: int, window: int, seed: int, fc: dict
) -> pd.DataFrame:
    """Walk-forward forecasts on the dates the benchmarks are scored on."""
    test, settings = fc["test"], fc["models"]
    outcome = f"change_{horizon}"
    df = data.dropna(subset=[outcome]).sort_values("origin").reset_index(drop=True)
    known = (df["origin"] + pd.DateOffset(months=horizon)).to_numpy()
    dates = df["origin"].to_numpy()
    x, y = df[inputs].to_numpy(float), df[outcome].to_numpy(float)
    target = df["target"].to_numpy()
    scored = [
        i
        for i in np.flatnonzero(dates >= np.datetime64(test["start"]))
        if (known <= dates[i]).sum() >= test["min_train"]
    ]
    rows = []
    for start in range(0, len(scored), settings["refit_every"]):
        block = scored[start : start + settings["refit_every"]]
        # Trained once at the first date of the block, so later dates use nothing newer.
        train = np.flatnonzero(known <= dates[block[0]])
        train = train[-window:] if window else train
        size, call = make_models(name, settings, seed)
        size.fit(x[train], y[train])
        forecasts = size.predict(x[block])
        call.fit(x[train], classify(y[train], test["move"]))
        raw = np.zeros((len(block), 3))
        raw[:, call.classes_] = call.predict_proba(x[block])
        for i, forecast, p in zip(block, forecasts, raw, strict=True):
            lowest = min(test["floor"] - target[i], 0.0)
            if lowest > -test["move"]:  # no room to cut
                p = np.r_[0.0, p[1:]] if p[1:].sum() > 0 else np.array([0.0, 1.0, 0.0])
                p = p / p.sum()
            p = (p * len(train) + 1) / (len(train) + 3)  # as for the benchmarks: never zero
            rows.append((dates[i], target[i], y[i], max(forecast, lowest), *p))
    return pd.DataFrame(rows, columns=["origin", "target", "actual", "forecast", *CLASSES])


def _job(args: tuple) -> pd.DataFrame:
    data, name, inputs, horizon, window, seed, fc = args
    r = forecast_dates(data, name, FEATURE_SETS[inputs], horizon, window, seed, fc)
    return r.assign(horizon=horizon, window=window, model=name, inputs=inputs, seed=seed)


def run_models(data: pd.DataFrame, fc: dict, workers: int = 10) -> pd.DataFrame:
    """Every model, input set, horizon, training window and seed."""
    grid = product(fc["models"]["seeds"].items(), FEATURE_SETS, fc["test"]["horizons"])
    jobs = [
        (data, name, inputs, horizon, window, seed, fc)
        for (name, seeds), inputs, horizon in grid
        for window in fc["models"]["windows"]
        for seed in range(seeds)
    ]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_job, jobs))
    else:
        parts = [_job(job) for job in jobs]
    return pd.concat(parts, ignore_index=True)


def average_seeds(forecasts: pd.DataFrame) -> pd.DataFrame:
    """One forecast per model and date: the average over random seeds."""
    values = ["target", "actual", "forecast", *CLASSES]
    return forecasts.groupby([*KEYS, "origin"], as_index=False)[values].mean()


def _pick(averaged: pd.DataFrame, *key) -> pd.DataFrame:
    keep = np.logical_and.reduce([averaged[k] == v for k, v in zip(KEYS, key, strict=True)])
    return averaged[keep].sort_values("origin").reset_index(drop=True)


def model_scores(averaged: pd.DataFrame, benchmarks: pd.DataFrame, fc: dict) -> pd.DataFrame:
    """Scores for every model beside the benchmarks, with the chance of beating each."""
    rows = []
    for horizon in fc["test"]["horizons"]:
        b = benchmarks[benchmarks["horizon"] == horizon]
        bench = {m: g.sort_values("origin").reset_index(drop=True) for m, g in b.groupby("model")}
        for window in fc["models"]["windows"]:
            for (name, inputs), _ in averaged.groupby(["model", "inputs"]):
                r = _pick(averaged, horizon, window, name, inputs)
                table = score_periods({"no change": bench["no change"], "this": r}, fc["test"])
                table = table[table["model"] == "this"].drop(columns="model")
                table = table.assign(horizon=horizon, window=window, model=name, inputs=inputs)
                overall = table["period"] == "all"
                table.loc[overall, "beats_no_change"] = chance_better(r, bench["no change"])
                table.loc[overall, "beats_yield_rule"] = chance_better(r, bench["yield rule"])
                rows.append(table)
    return pd.concat(rows, ignore_index=True)


def split_effect(forecasts: pd.DataFrame, fc: dict) -> pd.DataFrame:
    """Change in error from adding the split to otherwise identical models."""
    averaged = average_seeds(forecasts)

    def rmse(r: pd.DataFrame) -> float:
        return float(np.sqrt(((r["actual"] - r["forecast"]) ** 2).mean()))

    def log_score(r: pd.DataFrame) -> float:
        actual = classify(r["actual"], fc["test"]["move"])
        return float(-np.log(r[CLASSES].to_numpy()[np.arange(len(r)), actual]).mean())

    rows = []
    for (name, seeds), horizon, window, (without, with_split) in product(
        fc["models"]["seeds"].items(),
        fc["test"]["horizons"],
        fc["models"]["windows"],
        SPLIT_PAIRS,
    ):
        a = _pick(averaged, horizon, window, name, without)
        b = _pick(averaged, horizon, window, name, with_split)
        helped = 0
        for seed in range(seeds):
            one = forecasts[forecasts["seed"] == seed]
            pair = [_pick(one, horizon, window, name, k) for k in (without, with_split)]
            helped += rmse(pair[1]) < rmse(pair[0])
        rows.append(
            {
                "model": name,
                "horizon": horizon,
                "window": window,
                "base": without,
                "rmse_without": rmse(a),
                "rmse_with": rmse(b),
                "change_pct": (rmse(b) / rmse(a) - 1) * 100,
                "chance_split_helps": chance_better(b, a),
                "seeds_helped": f"{helped} of {seeds}",
                "log_score_change": log_score(b) - log_score(a),
            }
        )
    return pd.DataFrame(rows)


def verdicts(scores: pd.DataFrame, effect: pd.DataFrame, benchmarks: pd.DataFrame, fc: dict):
    """Apply the pass marks set in advance to the forest at the shortest horizon."""
    horizon, sure = min(fc["test"]["horizons"]), fc["models"]["confident"]
    forest = scores[
        (scores["model"] == "forest")
        & (scores["inputs"] == "economy + yield")
        & (scores["window"] == 0)
        & (scores["period"] == "all")
        & (scores["horizon"] == horizon)
    ].iloc[0]
    rule = benchmarks[(benchmarks["model"] == "yield rule") & (benchmarks["horizon"] == horizon)]
    rule_rmse = float(np.sqrt(((rule["actual"] - rule["forecast"]) ** 2).mean()))
    passed = forest["beats_no_change"] >= sure and forest["rmse"] <= rule_rmse
    chances = effect.loc[
        (effect["model"] == "forest") & (effect["horizon"] == horizon), "chance_split_helps"
    ]
    if (chances >= sure).all():
        split = "helps"
    elif (chances <= 1 - sure).all():
        split = "hurts"
    else:
        split = "no clear evidence"
    return {"stage_3": "pass" if passed else "fail", "stage_4_split": split}
