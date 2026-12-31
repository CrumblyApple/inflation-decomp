"""Label each category-quarter as demand, supply or ambiguous from residual signs.

Same-sign price and quantity surprises mean at least a demand shock; opposite
signs mean at least a supply shock (Shapiro 2022). A surprise within `kappa`
standard deviations of zero is too small to sign, so the quarter is ambiguous.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEMAND, SUPPLY, AMBIGUOUS = "demand", "supply", "ambiguous"


def label(z_p: pd.Series | np.ndarray, z_q: pd.Series | np.ndarray, kappa: float) -> np.ndarray:
    z_p = np.asarray(z_p, dtype=float)
    z_q = np.asarray(z_q, dtype=float)
    small = (np.abs(z_p) <= kappa) | (np.abs(z_q) <= kappa)
    same_sign = np.sign(z_p) == np.sign(z_q)
    return np.where(small, AMBIGUOUS, np.where(same_sign, DEMAND, SUPPLY))
