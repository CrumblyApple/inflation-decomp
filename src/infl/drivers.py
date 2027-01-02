"""Which US spending categories contribute most to demand and supply inflation.

A category adds to demand inflation through the months in which it was labelled demand, so the
same category can appear on both sides. Contributions are averaged over every setting in the
grid. Averages, unlike medians, still add up across categories.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from infl import fetch, us_monthly
from infl.charts import COLOURS, _finish
from infl.classify import label
from infl.config import Config
from infl.validate_us import CATEGORIES as GROUPS

SIDES = ["demand", "supply"]
SOURCE = "Source: BEA; author's decomposition (Shapiro method). Year-ended contributions."


def _by_category(job: us_monthly.Job) -> list[pd.DataFrame]:
    """Year-ended demand and supply contribution of each category, for each cutoff."""
    res = us_monthly._surprises(job)
    res["contribution"] = res["weight"] * res["infl"]
    out = []
    for kappa in job[3]:
        res["side"] = label(res["z_p"], res["z_q"], kappa)
        wide = res.pivot_table(
            index="date", columns=["side", "category"], values="contribution", aggfunc="sum"
        )
        out.append(wide.fillna(0.0)[SIDES].rolling(12).sum().dropna())
    return out


def category_contributions(panel: pd.DataFrame, split: dict, workers: int = 5) -> pd.DataFrame:
    """Average, lowest and highest contribution across settings, by month, side and category."""
    jobs = us_monthly.split_jobs(panel, split)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            runs = [r for group in pool.map(_by_category, jobs) for r in group]
    else:
        runs = [r for job in jobs for r in _by_category(job)]
    dates = runs[0].index
    columns = runs[0].columns
    for r in runs[1:]:
        dates, columns = dates.intersection(r.index), columns.union(r.columns)
    cube = np.stack([r.reindex(index=dates, columns=columns, fill_value=0.0) for r in runs])
    stats = {"average": cube.mean(axis=0), "lowest": cube.min(axis=0), "highest": cube.max(axis=0)}
    frames = [
        pd.DataFrame(v, index=dates, columns=columns).stack([0, 1]).rename(k)
        for k, v in stats.items()
    ]
    return pd.concat(frames, axis=1).reset_index()


def top_drivers(contrib: pd.DataFrame, month: pd.Period, names: dict, n: int = 10) -> pd.DataFrame:
    """The `n` largest contributors on each side in one month, largest first."""
    now = contrib[contrib["date"] == month]
    if now.empty:
        first, last = contrib["date"].min(), contrib["date"].max()
        raise ValueError(f"No results for {month}. Choose a month from {first} to {last}.")
    top = now.sort_values("average", ascending=False).groupby("side").head(n)
    return top.assign(name=top["category"].map(names))


def _top_chart(top: pd.DataFrame, totals: pd.Series, month: pd.Period, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True)
    for ax, side in zip(axes, SIDES, strict=True):
        t = top[top["side"] == side]
        y = np.arange(len(t))
        ax.barh(y, t["average"], height=0.65, color=COLOURS[side])
        ax.hlines(y, t["lowest"], t["highest"], color="#333333", lw=1.2)
        for i, (value, end) in enumerate(zip(t["average"], t["highest"], strict=True)):
            ax.annotate(f"{value:.2f}", (end, i), (5, 0), textcoords="offset points", va="center")
        ax.set_yticks(y, t["name"])
        ax.invert_yaxis()
        ax.set_title(
            f"{side.capitalize()}: these {len(t)} add {t['average'].sum():.2f} "
            f"of {totals[side]:.2f} points",
            loc="left",
            fontsize=11,
        )
        ax.set_xlabel("Percentage points")
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.axvline(0, color="black", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xlim(right=max(top["highest"]) * 1.15)
    title = f"Largest drivers of US demand and supply inflation, year to {month:%B %Y}"
    note = " Bars: average of all settings. Lines: lowest to highest."
    return _finish(fig, path, title, SOURCE + note)


def _history_chart(contrib: pd.DataFrame, groups: dict, path: Path, start: str) -> Path:
    """Contribution of each broad group over time, one panel per side."""
    recent = contrib[contrib["date"] >= pd.Period(start, freq="M")]
    wide = recent.assign(group=recent["category"].map(groups)).pivot_table(
        index="group", columns=["side", "date"], values="average", aggfunc="sum"
    )
    order = wide.abs().mean(axis=1).sort_values(ascending=False).index
    limit = float(np.ceil(np.nanpercentile(wide.abs(), 99.5) * 10) / 10)
    fig, axes = plt.subplots(2, 1, figsize=(12, 9.5), sharex=True)
    for ax, side in zip(axes, SIDES, strict=True):
        w = wide[side].loc[order]
        edges = mdates.date2num([*w.columns.to_timestamp(), (w.columns[-1] + 1).to_timestamp()])
        mesh = ax.pcolormesh(
            edges, np.arange(len(w) + 1), w, cmap="RdBu_r", vmin=-limit, vmax=limit
        )
        ax.set_yticks(np.arange(len(w)) + 0.5, [GROUPS[g] for g in order], fontsize=9)
        ax.invert_yaxis()
        ax.set_title(f"{side.capitalize()}-driven", loc="left", fontsize=11)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="y", length=0)
        ax.spines[:].set_visible(False)
        bar = fig.colorbar(mesh, ax=ax, extend="both", pad=0.015, aspect=18)
        bar.set_label("Percentage points")
        bar.outline.set_visible(False)
    title = "What has driven US demand and supply inflation (red: raising, blue: lowering)"
    return _finish(fig, path, title, SOURCE + " Average of all settings.")


def run_drivers(
    cfg: Config, fc: dict, month: str | None = None, reuse: bool = False, start: str = "2000-01"
) -> tuple[pd.DataFrame, list[Path]]:
    """Category contributions, the ranking for one month, and both charts."""
    saved = cfg.paths.processed / "us_monthly_drivers.parquet"
    if reuse:
        contrib = pd.read_parquet(saved)
        contrib["date"] = pd.PeriodIndex(contrib["date"], freq="M")
    else:
        bea = pd.read_parquet(fetch.latest(cfg.paths.raw, "us_bea_monthly"))
        panel = us_monthly.monthly_panel(
            bea, us_monthly.load_categories(), fc["split"]["sample_start"]
        )
        contrib = category_contributions(panel, fc["split"])
        saved.parent.mkdir(parents=True, exist_ok=True)
        contrib.assign(date=contrib["date"].astype(str)).to_parquet(saved)
    chosen = pd.Period(month, freq="M") if month else contrib["date"].max()
    table = pd.read_csv(us_monthly.CATEGORY_FILE).set_index("stem")
    # Drop the BEA's table line numbers, and shorten names that would crowd the chart.
    names = table["category"].str.replace(r" \((part of )?\d+\)", "", regex=True)
    names = names.str.replace(" purchased for off-premises consumption", " at home")
    names = names.str.replace("Financial service charges, fees, and", "Financial fees and")
    names = names.str.replace(
        "Financial services furnished without payment", "Unpriced financial services"
    )
    names = names.str.replace("Imputed rental of owner-occupied nonfarm housing", "Owners' rent")
    names = names.str.replace("Rental of tenant-occupied nonfarm housing", "Tenants' rent")
    names = names.map(lambda s: s if len(s) <= 42 else s[:40].rstrip(" ,") + "…").to_dict()
    top = top_drivers(contrib, chosen, names)
    totals = contrib[contrib["date"] == chosen].groupby("side")["average"].sum()
    figures = cfg.paths.outputs / "figures"
    paths = [
        _top_chart(top, totals, chosen, figures / f"drivers_us_{chosen}.png"),
        _history_chart(
            contrib, table["group"].to_dict(), figures / "drivers_us_history.png", start
        ),
    ]
    shown = top[["side", "name", "average", "lowest", "highest"]].round(2)
    return shown, paths
