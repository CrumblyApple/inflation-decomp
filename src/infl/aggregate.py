"""Add category inflation up into demand, supply and ambiguous contributions."""

from __future__ import annotations

import pandas as pd

from infl.classify import AMBIGUOUS, DEMAND, SUPPLY

PARTS = [DEMAND, SUPPLY, AMBIGUOUS]


def contributions(labelled: pd.DataFrame) -> pd.DataFrame:
    """Quarterly and year-ended contributions in percentage points.

    `labelled` has date, weight, infl (percent) and label columns.
    Returns one row per quarter with columns demand, supply, ambiguous, total
    (quarterly) and the same with a `_ye` suffix (sum of the last four quarters).
    """
    df = labelled.assign(contribution=labelled["weight"] * labelled["infl"])
    q = (
        df.pivot_table(
            index="date", columns="label", values="contribution", aggfunc="sum", fill_value=0.0
        )
        .reindex(columns=PARTS, fill_value=0.0)
        .sort_index()
    )
    q.columns.name = None
    q["total"] = q[PARTS].sum(axis=1)
    ye = q.rolling(4).sum().add_suffix("_ye")
    return q.join(ye)
