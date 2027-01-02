"""Monthly demand/supply split for the US on detailed categories.

Same method as the quarterly pipeline, on about 130 categories from the BEA's monthly file.
The data are today's revised figures: the BEA's detailed series are not available here as
first published.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from infl.aggregate import PARTS, contributions
from infl.build import finish_panel
from infl.classify import label
from infl.schemas import monthly_panel_schema
from infl.var import rolling_residuals

BEA_MONTHLY_URL = "https://apps.bea.gov/national/Release/TXT/NipaDataM.txt"
CATEGORY_FILE = Path("config/us_categories_monthly.csv")


def load_categories(path: Path = CATEGORY_FILE) -> dict[str, str]:
    """BEA series stems and names. Together they add up to household spending."""
    return pd.read_csv(path).set_index("stem")["category"].to_dict()


def monthly_panel(bea: pd.DataFrame, categories: dict[str, str], start: str) -> pd.DataFrame:
    """Panel by month and category. A category enters once it has positive spending."""
    wide = bea.pivot(index="date", columns="series", values="value")
    wide.index = pd.PeriodIndex(wide.index.str.replace("M", "-"), freq="M")
    frames = []
    for stem in categories:
        nominal, price = wide[f"{stem}RC"], wide[f"{stem}RG"]
        f = pd.DataFrame({"nominal": nominal, "real": nominal / price * 100})
        frames.append(f[nominal > 0].rename_axis("date").reset_index().assign(category=stem))
    return monthly_panel_schema.validate(finish_panel(pd.concat(frames, ignore_index=True), start))


Job = tuple[pd.DataFrame, int, int, tuple[float, ...], tuple[str, str]]


def _surprises(job: Job) -> pd.DataFrame:
    """Price and quantity surprises for every category at one lag and window."""
    panel, lags, window, _, (first, last) = job
    exclude = pd.period_range(first, last, freq="M")
    parts = []
    for category, g in panel.groupby("category"):
        r = rolling_residuals(g[["date", "dlp", "dlq"]], lags, window, exclude)
        if not r.empty:
            parts.append(r.assign(category=category))
    res = pd.concat(parts, ignore_index=True).merge(
        panel[["date", "category", "weight", "infl"]], on=["date", "category"]
    )
    res["weight"] /= res.groupby("date")["weight"].transform("sum")
    return res


def _split_one(job: Job) -> list[pd.DataFrame]:
    """Year-ended split at one lag and window, for each cutoff (which reuses the residuals)."""
    _, lags, window, kappas, _ = job
    res = _surprises(job)
    out = []
    for kappa in kappas:
        res["label"] = label(res["z_p"], res["z_q"], kappa)
        ye = contributions(res, periods=12)[[f"{p}_ye" for p in PARTS]]
        ye = ye.set_axis(PARTS, axis=1).dropna().rename_axis("date").reset_index()
        out.append(ye.assign(lags=lags, window=window, kappa=kappa))
    return out


def split_jobs(panel: pd.DataFrame, split: dict) -> list[Job]:
    """One job for each lag and window."""
    cols = panel[["date", "category", "dlp", "dlq", "infl", "weight"]]
    return [
        (cols, lags, window, tuple(split["kappas"]), tuple(split["exclude_from_fit"]))
        for lags, window in product(split["lags"], split["windows"])
    ]


def run_split(panel: pd.DataFrame, split: dict, workers: int = 5) -> pd.DataFrame:
    """Year-ended split at every setting, on the months all settings cover."""
    jobs = split_jobs(panel, split)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_split_one, jobs))
    else:
        results = [_split_one(job) for job in jobs]
    runs = pd.concat([r for group in results for r in group], ignore_index=True)
    runs["demand_minus_supply"] = runs["demand"] - runs["supply"]
    total = len(jobs) * len(split["kappas"])
    return runs[runs.groupby("date")["date"].transform("size") == total].reset_index(drop=True)


def stability(runs: pd.DataFrame) -> dict[str, float]:
    """How much demand minus supply depends on the settings."""
    wide = runs.pivot(
        index="date", columns=["lags", "window", "kappa"], values="demand_minus_supply"
    )
    with_median = wide.corrwith(wide.median(axis=1))
    signs = np.sign(wide)
    return {
        "lowest_correlation_with_median": float(with_median.min()),
        "share_of_months_all_agree": float((signs.nunique(axis=1) == 1).mean()),
        "average_range": float((wide.max(axis=1) - wide.min(axis=1)).mean()),
    }
