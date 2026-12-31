"""Data checks. These fail loudly when an ABS revision changes a series."""

from __future__ import annotations

import pandera.pandas as pa

panel_schema = pa.DataFrameSchema(
    {
        "date": pa.Column("period[Q-DEC]"),
        "category": pa.Column(str),
        "nominal": pa.Column(float, pa.Check.gt(0)),
        "real": pa.Column(float, pa.Check.gt(0)),
        "price": pa.Column(float, pa.Check.gt(0)),
        "dlp": pa.Column(float, pa.Check.in_range(-0.5, 0.5)),
        "dlq": pa.Column(float, pa.Check.in_range(-1.0, 1.0)),
        "infl": pa.Column(float),
        "weight": pa.Column(float, pa.Check.in_range(0, 1)),
    },
    checks=[
        pa.Check(
            lambda df: df.groupby("date")["weight"].sum().between(0.999, 1.001).all(),
            error="weights must sum to 1 in every quarter",
        ),
    ],
    unique=["date", "category"],
    coerce=True,
)
