from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ExperimentConfig


def simulate_factor_returns(cfg: ExperimentConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.random_seed)
    factor_cov = 0.0001 * (0.25 * np.ones((cfg.n_factors, cfg.n_factors)) + 0.75 * np.eye(cfg.n_factors))
    factors = rng.multivariate_normal(np.zeros(cfg.n_factors), factor_cov, size=cfg.n_periods)

    exposures = rng.normal(0.0, 0.8, size=(cfg.n_assets, cfg.n_factors))
    idio_vol = rng.uniform(0.004, 0.02, size=cfg.n_assets)
    alpha = rng.normal(0.0002, 0.0004, size=cfg.n_assets)

    eps = rng.normal(0.0, idio_vol, size=(cfg.n_periods, cfg.n_assets))
    returns = factors @ exposures.T + eps + alpha
    returns = np.clip(returns, -0.12, 0.12)

    idx = pd.bdate_range("2020-01-01", periods=cfg.n_periods)
    cols = [f"asset_{i:02d}" for i in range(cfg.n_assets)]
    return pd.DataFrame(returns, index=idx, columns=cols)


def load_returns_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df.isna().any().any():
        df = df.dropna()
    return df.astype(float)


def load_tradable_mask_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.astype(bool)


def get_returns(cfg: ExperimentConfig) -> pd.DataFrame:
    if cfg.returns_csv:
        return load_returns_csv(cfg.returns_csv)
    return simulate_factor_returns(cfg)


def get_tradable_mask(cfg: ExperimentConfig, returns: pd.DataFrame) -> pd.DataFrame | None:
    if not cfg.tradable_mask_csv:
        return None
    mask = load_tradable_mask_csv(cfg.tradable_mask_csv)
    mask = mask.reindex(index=returns.index, columns=returns.columns)
    mask = mask.fillna(False)
    return mask.astype(bool)
