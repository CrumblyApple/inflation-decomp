"""Headline chart: year-ended inflation as stacked demand, supply and ambiguous bars."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLOURS = {"demand": "#2f6db5", "supply": "#d9822b", "ambiguous": "#b8b8b8"}


def headline_chart(
    contrib: pd.DataFrame, path: Path, start: str = "2015Q1", title: str | None = None
) -> Path:
    df = contrib.loc[contrib.index >= pd.Period(start, freq="Q")].dropna(subset=["total_ye"])
    x = df.index.to_timestamp(how="end")
    fig, ax = plt.subplots(figsize=(10, 5.5))

    pos_base = pd.Series(0.0, index=df.index)
    neg_base = pd.Series(0.0, index=df.index)
    for part in ["demand", "supply", "ambiguous"]:
        v = df[f"{part}_ye"]
        base = pos_base.where(v >= 0, neg_base)
        ax.bar(x, v, bottom=base, width=70, color=COLOURS[part], label=part.capitalize())
        pos_base += v.clip(lower=0)
        neg_base += v.clip(upper=0)

    ax.plot(x, df["total_ye"], color="black", lw=1.6, label="Household inflation")
    ax.axhline(0, color="black", lw=0.6)
    ax.axhspan(2, 3, color="grey", alpha=0.08, lw=0)  # RBA target band
    ax.set_ylabel("Year-ended, percentage points")
    ax.set_title(title or "What is driving Australian household inflation?", loc="left", pad=30)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.text(
        0.01,
        0.01,
        "Source: ABS 5206.0 household consumption; author's decomposition (Shapiro method).",
        fontsize=8,
        color="grey",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
