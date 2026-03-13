from __future__ import annotations

import numpy as np

from .optimizer import apply_turnover_limit, project_bounded_simplex


def equal_weight(n_assets: int, weight_min: float, weight_max: float) -> np.ndarray:
    w = np.ones(n_assets) / n_assets
    return project_bounded_simplex(w, lower=weight_min, upper=weight_max)


def inverse_vol_weight(window: np.ndarray, weight_min: float, weight_max: float) -> np.ndarray:
    vol = window.std(axis=0, ddof=1)
    vol = np.where(vol < 1e-8, 1e-8, vol)
    inv = 1.0 / vol
    w = inv / inv.sum()
    return project_bounded_simplex(w, lower=weight_min, upper=weight_max)


def trade_limited_weight(
    target: np.ndarray,
    prev: np.ndarray,
    turnover_limit: float,
    weight_min: float,
    weight_max: float,
) -> np.ndarray:
    target = project_bounded_simplex(target, lower=weight_min, upper=weight_max)
    return apply_turnover_limit(
        target=target,
        prev=prev,
        turnover_limit=turnover_limit,
        lower=weight_min,
        upper=weight_max,
    )

