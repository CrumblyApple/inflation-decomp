"""Charts: the headline decomposition, the US validation and the sensitivity range."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLOURS = {"demand": "#2f6db5", "supply": "#d9822b", "ambiguous": "#b8b8b8"}


def _year_axis(ax, x: pd.DatetimeIndex) -> None:
    """Label every year at its start, with a faint line, and add a small tick each quarter."""
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
    ax.tick_params(axis="x", which="major", length=7, labelsize=8)
    ax.tick_params(axis="x", which="minor", length=3)
    ax.grid(axis="x", which="major", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(x[0] - pd.Timedelta(days=100), x[-1] + pd.Timedelta(days=60))


Events = list[tuple[pd.Timestamp, str]]


def figure_path(outputs: Path, stem: str, events: Events | None) -> Path:
    """Where a chart is saved. Charts with events marked get their own file."""
    return outputs / "figures" / f"{stem}{'_events' if events else ''}.png"


def _mark_events(fig, axes: list, events: Events | None, pad: float = 20) -> float:
    """Draw numbered lines at each event in range, with a key at the foot of the figure.

    Returns the share of the figure height to leave free at the bottom.
    """
    lo, hi = axes[0].get_xlim()
    shown = [(d, label) for d, label in events or [] if lo <= mdates.date2num(d) <= hi]
    if not shown:
        return 0.03
    for ax in axes:
        for date, _ in shown:
            ax.axvline(date, color="#555555", lw=0.9, ls=":", zorder=1)
    for i, (date, _) in enumerate(shown, start=1):
        axes[0].annotate(
            str(i),
            (date, 1),
            xycoords=("data", "axes fraction"),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "circle,pad=0.2", "fc": "white", "ec": "#555555", "lw": 0.8},
        )
    title = axes[0].title if axes[0].get_title() else axes[0]._left_title
    axes[0].set_title(title.get_text(), loc="left", fontsize=title.get_fontsize(), pad=pad)
    key = "    ".join(
        f"{i} {label} ({date:%b %Y})".replace(" ", "\u00a0")
        for i, (date, label) in enumerate(shown, start=1)
    )
    lines = textwrap.wrap(key, 135)
    height = fig.get_figheight()
    fig.text(0.01, 0.28 / height, "\n".join(lines), fontsize=8, va="bottom", linespacing=1.4)
    return (0.33 + 0.17 * len(lines)) / height


def headline_chart(
    contrib: pd.DataFrame,
    path: Path,
    start: str = "2015Q1",
    title: str | None = None,
    events: Events | None = None,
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
    _year_axis(ax, x)
    ax.set_ylabel("Year-ended, percentage points")
    ax.set_title(title or "What is driving Australian household inflation?", loc="left", pad=30)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.04 if events else 1.0))
    bottom = _mark_events(fig, [ax], events, pad=46)
    fig.text(
        0.01,
        0.01,
        "Source: ABS 5206.0 household consumption; author's decomposition (Shapiro method).",
        fontsize=8,
        color="grey",
    )
    fig.tight_layout(rect=(0, bottom, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _finish(fig, path: Path, title: str, source: str, events: Events | None = None) -> Path:
    bottom = _mark_events(fig, fig.axes, events)
    for legend in filter(None, (ax.get_legend() for ax in fig.axes if events)):
        # A solid background keeps event lines from crossing the legend text.
        legend.set_frame_on(True)
        legend.get_frame().set(facecolor="white", edgecolor="none", alpha=1)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    fig.text(0.01, 0.01, source, fontsize=8, color="dimgrey")
    fig.tight_layout(rect=(0, bottom, 1, 0.98))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def validation_chart(
    quarters: pd.DataFrame, path: Path, kappa: float, events: Events | None = None
) -> Path:
    """Our year-ended split against the SF Fed's, one panel per part.

    `quarters` has a `date` column and `<part>_ours` and `<part>_sffed` columns.
    """
    x = pd.PeriodIndex(quarters["date"], freq="Q").to_timestamp(how="end")
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True, sharey=True)
    for ax, part in zip(axes, COLOURS, strict=True):
        ours = "#7a7a7a" if part == "ambiguous" else COLOURS[part]
        ax.plot(x, quarters[f"{part}_ours"], color=ours, lw=2, label="This method")
        ax.plot(x, quarters[f"{part}_sffed"], color="black", lw=1.4, ls="--", label="SF Fed")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(part.capitalize(), loc="left", fontsize=11)
        ax.set_ylabel("Percentage points")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, ncol=2, loc="upper left")
        _year_axis(ax, x)
    return _finish(
        fig,
        path,
        f"US check: contributions to year-ended inflation (cutoff {kappa:g})",
        "Source: BEA; Federal Reserve Bank of San Francisco; author's calculations.",
        events,
    )


def sensitivity_chart(
    summary: pd.DataFrame,
    path: Path,
    source: str,
    published: pd.Series | None = None,
    events: Events | None = None,
) -> Path:
    """Range of demand minus supply across settings, and how many runs have supply ahead.

    `published` is an optional demand-minus-supply series to draw for comparison.
    """
    x = summary.index.to_timestamp(how="end")
    total = int(summary["runs"].iloc[-1])
    fig, (top, low) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    gap = "demand_minus_supply"
    top.fill_between(
        x,
        summary[f"{gap}_min"],
        summary[f"{gap}_max"],
        color=COLOURS["demand"],
        alpha=0.25,
        lw=0,
        label=f"Range of {total} settings",
    )
    top.plot(x, summary[f"{gap}_median"], color=COLOURS["demand"], lw=2, label="Median")
    if published is not None:
        top.plot(
            x, published.reindex(summary.index), color="black", lw=1.4, ls="--", label="SF Fed"
        )
    top.axhline(0, color="black", lw=0.8)
    top.set_title("Demand minus supply (above zero: demand ahead)", loc="left", fontsize=11)
    top.set_ylabel("Percentage points")
    top.legend(frameon=False, ncol=3, loc="upper left")
    low.bar(x, summary["supply_leads"], width=70, color=COLOURS["supply"])
    low.axhline(total / 2, color="black", lw=0.6, ls=":")
    low.set_ylim(0, total)
    low.set_yticks([0, total / 2, total])
    low.set_title("Settings with supply ahead", loc="left", fontsize=11)
    low.set_ylabel("Runs")
    for ax in (top, low):
        _year_axis(ax, x)
        ax.spines[["top", "right"]].set_visible(False)
    top.grid(axis="y", color="#e6e6e6", lw=0.6)
    return _finish(fig, path, "Does the answer depend on the settings?", source, events)


def split_chart(
    summary: pd.DataFrame,
    total: pd.Series,
    path: Path,
    source: str,
    place: str,
    rate: pd.Series | None = None,
    events: Events | None = None,
) -> Path:
    """Demand and supply contributions as separate lines, with their range across settings.

    `rate` is an optional quarterly policy rate, drawn in its own panel below. Its name is
    used as the panel title.
    """
    x = summary.index.to_timestamp(how="end")
    if rate is None:
        fig, ax = plt.subplots(figsize=(10, 5.5))
    else:
        fig, (ax, low) = plt.subplots(
            2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
        )
        low.plot(x, rate.reindex(summary.index), color="#444444", lw=2)
        low.set_ylim(bottom=0)
        low.set_title(f"{rate.name}, quarterly average", loc="left", fontsize=10)
        low.set_ylabel("Per cent")
        low.grid(axis="y", color="#e6e6e6", lw=0.6)
        low.spines[["top", "right"]].set_visible(False)
        _year_axis(low, x)
    for part in ("demand", "supply"):
        low, high = summary[f"{part}_min"], summary[f"{part}_max"]
        ax.fill_between(x, low, high, color=COLOURS[part], alpha=0.2, lw=0)
        ax.plot(x, summary[f"{part}_median"], color=COLOURS[part], lw=2, label=part.capitalize())
    ax.plot(x, total.reindex(summary.index), color="black", lw=1.2, ls="--", label="Inflation")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(
        f"Lines: median of {int(summary['runs'].iloc[-1])} settings. Shading: lowest to highest.\n"
        "Below zero, that side is lowering inflation. The ambiguous part is not shown.",
        loc="left",
        fontsize=10,
    )
    ax.set_ylabel("Year-ended, percentage points")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    _year_axis(ax, x)
    return _finish(
        fig, path, f"Demand and supply contributions to {place} inflation", source, events
    )
