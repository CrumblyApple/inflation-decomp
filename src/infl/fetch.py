"""Download raw data with readabs and save it with a vintage stamp.

Raw files are never edited. Each download is saved as
`data/raw/<name>_<YYYY-MM-DD>.parquet`, so a result can always be traced to
the ABS release it came from.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import readabs as ra

from infl.config import Config


def _stamp(path_dir: Path, name: str) -> Path:
    path_dir.mkdir(parents=True, exist_ok=True)
    return path_dir / f"{name}_{date.today():%Y-%m-%d}.parquet"


def latest(path_dir: Path, name: str) -> Path:
    """Most recent saved vintage of a raw file."""
    # The digit keeps "hfce" from also matching "hfce_meta_<date>".
    files = sorted(path_dir.glob(f"{name}_[0-9]*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {name}_*.parquet in {path_dir}. Run `infl fetch` first.")
    return files[-1]


def fetch_hfce(cfg: Config) -> tuple[Path, Path]:
    """Household final consumption by category (current prices and chain volumes).

    Returns the paths of the saved data (wide, one column per Series ID) and metadata.
    """
    data, meta = ra.read_abs_cat(cfg.data.hfce_catalogue)
    mc = ra.metacol
    tables = meta.loc[
        meta[mc.tdesc].str.contains(cfg.data.hfce_table_match, case=False, na=False), mc.table
    ].unique()
    if len(tables) == 0:
        raise ValueError(
            f"No table in {cfg.data.hfce_catalogue} matches {cfg.data.hfce_table_match!r}."
        )
    wide = pd.concat([data[t] for t in tables], axis=1)
    wide = wide.loc[:, ~wide.columns.duplicated()]
    hfce_meta = meta[meta[mc.table].isin(tables)].reset_index(drop=True)

    data_path = _stamp(cfg.paths.raw, "hfce")
    meta_path = _stamp(cfg.paths.raw, "hfce_meta")
    wide.index = wide.index.astype(str)  # Parquet stores periods as text
    wide.to_parquet(data_path)
    hfce_meta.astype(str).to_parquet(meta_path)
    return data_path, meta_path


def fetch_cash_rate(cfg: Config) -> Path:
    """RBA cash rate target, averaged to quarters."""
    ocr = ra.read_rba_ocr(monthly=True)
    quarterly = ocr.groupby(ocr.index.asfreq("Q")).mean().rename("cash_rate")
    quarterly.index = quarterly.index.astype(str)
    path = _stamp(cfg.paths.raw, "cash_rate")
    quarterly.to_frame().to_parquet(path)
    return path
