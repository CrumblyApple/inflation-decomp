"""Charts of the rate forecasts: the track record, the model scores and the latest forecast."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from infl.backtest import CLASSES
from infl.charts import _finish, _year_axis

MODEL_COLOURS = {"forest": "#2f6db5", "yield rule": "#d9822b", "no change": "#8a8a8a"}
CLASS_COLOURS = {"cut": "#6a4ce2", "hold": "#dcdcdc", "hike": "#ec4647"}
NAMES = {"forest": "Random forest", "yield rule": "Treasury yield rule", "no change": "No change"}
SOURCE = "Source: FRED, ALFRED and BEA; author's calculations."


def _clean(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def history_chart(
    forest: pd.DataFrame, rule: pd.DataFrame, target: pd.Series, horizon: int, path: Path
) -> Path:
    """Backtest forecasts beside what happened, and the forest's probabilities."""
    x = pd.DatetimeIndex(forest["origin"])
    fig, (top, mid, low) = plt.subplots(
        3, 1, figsize=(11, 9.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.6, 1.2]}
    )
    shown = target.dropna().loc[x[0] :]
    top.step(shown.index, shown, color="#444444", lw=1.8, where="post")
    top.set_ylim(bottom=0)
    top.set_title("Federal funds target rate", loc="left", fontsize=11)
    top.set_ylabel("Per cent")

    mid.fill_between(x, forest["actual"], color="#c9c9c9", step="mid", lw=0, label="What happened")
    for name, r in {"yield rule": rule, "forest": forest}.items():
        mid.plot(x, r["forecast"], color=MODEL_COLOURS[name], lw=1.7, label=NAMES[name])
    mid.axhline(0, color="black", lw=0.6)
    mid.set_title(
        f"Change over the next {horizon} months, plotted at the date of the forecast",
        loc="left",
        fontsize=11,
    )
    mid.set_ylabel("Percentage points")
    mid.legend(frameon=False, ncol=3, loc="lower right")

    low.stackplot(
        x,
        [forest[c] for c in CLASSES],
        colors=[CLASS_COLOURS[c] for c in CLASSES],
        labels=[c.capitalize() for c in CLASSES],
        edgecolor="white",
        lw=0.5,
    )
    low.set_ylim(0, 1)
    low.yaxis.set_major_formatter(PercentFormatter(1))
    low.set_title("Random forest: chance of a cut, hold or hike", loc="left", fontsize=11)
    low.set_ylabel("Probability")
    low.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 1))
    for ax in (top, mid, low):
        _clean(ax)
        _year_axis(ax, x)
    top.set_xlim(right=shown.index[-1] + pd.Timedelta(days=60))
    return _finish(fig, path, f"Forecasting the Fed {horizon} months ahead: backtest", SOURCE)


def scores_chart(
    scores: pd.DataFrame, benchmarks: pd.DataFrame, effect: pd.DataFrame, path: Path
) -> Path:
    """Model errors against the benchmarks, and the change in error from adding the split."""
    horizons = sorted(scores["horizon"].unique())
    order = ["forest", "ridge", "boosting"]
    fig, axes = plt.subplots(
        2, len(horizons), figsize=(11, 8), sharey="row", sharex="row", squeeze=False
    )
    overall = scores[(scores["period"] == "all") & (scores["window"] == 0)]
    styles = {"economy": "white", "economy + yield": MODEL_COLOURS["forest"]}
    for ax, h in zip(axes[0], horizons, strict=True):
        for inputs, fill in styles.items():
            s = overall[(overall["horizon"] == h) & (overall["inputs"] == inputs)]
            ax.scatter(
                s.set_index("model").loc[order, "rmse_ratio"],
                range(len(order)),
                s=80,
                facecolor=fill,
                edgecolor=MODEL_COLOURS["forest"],
                lw=1.6,
                zorder=3,
                label=inputs.capitalize(),
            )
        b = benchmarks[(benchmarks["horizon"] == h) & (benchmarks["period"] == "all")]
        rule = b.set_index("model").loc["yield rule", "rmse_ratio"]
        ax.axvline(rule, color=MODEL_COLOURS["yield rule"], lw=2, label=NAMES["yield rule"])
        ax.axvline(1, color="#555555", lw=1.2, ls="--", label="No change")
        ax.set_title(f"Error, {h} months ahead (left is better)", loc="left", fontsize=11, pad=26)
        ax.set_xlabel("Error relative to assuming no change")
    axes[0][0].legend(
        frameon=False,
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        borderaxespad=0,
        fontsize=9,
    )
    offsets = {k: i for i, k in enumerate(sorted({(b, w) for b, w in _pairs(effect)}))}
    for ax, h in zip(axes[1], horizons, strict=True):
        e = effect[effect["horizon"] == h]
        for (base, window), i in offsets.items():
            s = e[(e["base"] == base) & (e["window"] == window)].set_index("model")
            ax.scatter(
                s.loc[order, "change_pct"],
                [y + (i - 1.5) * 0.17 for y in range(len(order))],
                s=55,
                color=MODEL_COLOURS["forest"],
                marker="o" if window == 0 else "D",
                facecolor=styles[base],
                lw=1.5,
                zorder=3,
                label=f"{base.capitalize()}, {'all history' if window == 0 else 'last 15 years'}",
            )
        ax.axvline(0, color="black", lw=1)
        ax.set_title(
            f"Effect of adding the split, {h} months ahead", loc="left", fontsize=11, pad=26
        )
        ax.set_xlabel("Change in error, % (below zero: split helps)")
    axes[1][0].legend(
        frameon=False,
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        borderaxespad=0,
        fontsize=9,
    )
    for ax in axes.flat:
        ax.set_yticks(range(len(order)), [NAMES.get(m, m.capitalize()) for m in order])
        ax.set_ylim(len(order) - 0.5, -0.5)
        _clean(ax, "x")
    for ax in axes[:, 0]:
        ax.get_legend().set_in_layout(False)  # it spans both columns, so must not widen the first
    return _finish(fig, path, "How good are the forecasts, and does the split help?", SOURCE)


def _pairs(effect: pd.DataFrame) -> zip:
    return zip(effect["base"], effect["window"], strict=True)


def latest_chart(record: pd.DataFrame, path: Path) -> Path:
    """Probabilities in the newest set of saved live forecasts."""
    last = record[record["origin"] == record["origin"].max()].set_index("model")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.27
    for i, name in enumerate(MODEL_COLOURS):
        r = last.loc[name]
        x = [k + (i - 1) * width for k in range(3)]
        label = f"{NAMES[name]} ({r['forecast']:+.2f} points)"
        bars = ax.bar(x, r[CLASSES], width=width - 0.02, color=MODEL_COLOURS[name], label=label)
        ax.bar_label(bars, [f"{v:.0%}" for v in r[CLASSES]], padding=2, fontsize=9)
    r = last.iloc[0]
    ax.set_xticks(range(3), [c.capitalize() for c in CLASSES])
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Probability")
    ax.set_title(
        f"From {r['target']:.3f}% on {r['origin']:%d %b %Y} to {r['due']:%d %b %Y}. "
        "Brackets: expected change.",
        loc="left",
        fontsize=10,
    )
    ax.legend(frameon=False, loc="upper left")
    _clean(ax)
    return _finish(fig, path, "Latest live forecast of the federal funds target", SOURCE)
