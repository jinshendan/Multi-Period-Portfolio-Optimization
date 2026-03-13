from __future__ import annotations

import numpy as np


def ewma_mean_cov(window: np.ndarray, ewma_lambda: float, shrink: float) -> tuple[np.ndarray, np.ndarray]:
    """基于 EWMA 估计收益均值与协方差，并做对角收缩提升稳健性。"""
    x = np.asarray(window, dtype=float)
    if x.ndim != 2:
        raise ValueError("window must be 2D with shape (time, assets)")
    if x.shape[0] < 2:
        raise ValueError("need at least 2 observations")

    t, n = x.shape
    # 最近样本权重更高，反映短期市场状态。
    weights = (1.0 - ewma_lambda) * ewma_lambda ** np.arange(t - 1, -1, -1)
    weights = weights / weights.sum()

    mu = np.average(x, axis=0, weights=weights)
    demeaned = x - mu
    cov = (demeaned * weights[:, None]).T @ demeaned
    cov = 0.5 * (cov + cov.T)
    # 对角收缩可降低协方差估计噪声，减少过拟合。
    diag = np.diag(np.diag(cov))
    cov = (1.0 - shrink) * cov + shrink * diag
    cov = cov + np.eye(n) * 1e-8
    return mu, cov


def build_forecast_path(
    window: np.ndarray,
    horizon: int,
    ewma_lambda: float,
    shrink: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """构建未来 H 期预测路径；当前版本使用常值外推。"""
    mu, cov = ewma_mean_cov(window, ewma_lambda=ewma_lambda, shrink=shrink)
    return [mu.copy() for _ in range(horizon)], [cov.copy() for _ in range(horizon)]
