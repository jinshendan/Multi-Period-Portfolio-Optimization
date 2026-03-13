from __future__ import annotations

from dataclasses import replace
from typing import Callable

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .config import ExperimentConfig
from .metrics import summarize


StepFn = Callable[[pd.DataFrame, np.ndarray, ExperimentConfig], tuple[np.ndarray, dict[str, str]]]


def split_oos_index(n_obs: int, cfg: ExperimentConfig) -> int:
    """给出样本外区间起点下标，保证不早于 lookback。"""
    raw = int(n_obs * cfg.oos_start_ratio)
    return max(cfg.lookback, min(raw, n_obs - 1))


def summarize_oos(
    strategy_returns: dict[str, tuple[pd.Series, ...]],
    cfg: ExperimentConfig,
    oos_start: int,
) -> pd.DataFrame:
    rows: dict[str, dict[str, float]] = {}
    for name, payload in strategy_returns.items():
        if len(payload) == 2:
            ret, turn = payload
            rows[name] = summarize(ret.iloc[oos_start:], turn.iloc[oos_start:], cfg)
        else:
            ret, turn, cost = payload
            rows[name] = summarize(ret.iloc[oos_start:], turn.iloc[oos_start:], cfg, trading_cost=cost.iloc[oos_start:])
    return pd.DataFrame.from_dict(rows, orient="index").sort_values("sharpe", ascending=False)


def run_walk_forward(
    returns: pd.DataFrame,
    cfg: ExperimentConfig,
    strategies: dict[str, StepFn],
    tradable_mask: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """在多折时间切片上评估样本外稳健性。"""
    n_obs = len(returns)
    first_test_start = max(cfg.lookback, cfg.wf_train_periods)
    last_start = n_obs - cfg.wf_test_periods
    if last_start < first_test_start:
        return pd.DataFrame()

    starts = list(range(first_test_start, last_start + 1, cfg.wf_step_periods))
    starts = starts[: cfg.wf_max_folds]
    rows: list[dict[str, float | str | int]] = []

    for fold_id, test_start in enumerate(starts, start=1):
        test_end = min(test_start + cfg.wf_test_periods, n_obs)
        sub_start = max(0, test_start - cfg.lookback)
        sub = returns.iloc[sub_start:test_end]
        sub_mask = tradable_mask.iloc[sub_start:test_end] if tradable_mask is not None else None

        for name, step_fn in strategies.items():
            bt = run_backtest(sub, cfg, step_fn, name=name, tradable_mask=sub_mask)
            rel_start = test_start - sub_start
            rel_end = test_end - sub_start
            fold_ret = bt.returns.iloc[rel_start:rel_end]
            fold_turn = bt.turnover.iloc[rel_start:rel_end]
            fold_cost = bt.trading_cost.iloc[rel_start:rel_end]
            stats = summarize(fold_ret, fold_turn, cfg, trading_cost=fold_cost)
            row: dict[str, float | str | int] = {
                "fold": fold_id,
                "strategy": name,
                "start_date": str(returns.index[test_start].date()),
                "end_date": str(returns.index[test_end - 1].date()),
            }
            row.update(stats)
            rows.append(row)

    return pd.DataFrame(rows)


def run_sensitivity_scan(
    returns: pd.DataFrame,
    cfg: ExperimentConfig,
    multi_step_fn: StepFn,
    tradable_mask: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """扫描 gamma 与换手限制，检验多周期策略对参数的敏感性。"""
    out_rows: list[dict[str, float]] = []
    oos_start = split_oos_index(len(returns), cfg)

    for gamma in cfg.sweep_gammas:
        for turnover_limit in cfg.sweep_turnover_limits:
            cfg_i = replace(cfg, gamma=float(gamma), turnover_limit=float(turnover_limit))
            bt = run_backtest(
                returns,
                cfg_i,
                multi_step_fn,
                name="multi_period_opt",
                tradable_mask=tradable_mask,
            )
            stats = summarize(
                bt.returns.iloc[oos_start:],
                bt.turnover.iloc[oos_start:],
                cfg_i,
                trading_cost=bt.trading_cost.iloc[oos_start:],
            )
            out_rows.append(
                {
                    "gamma": float(gamma),
                    "turnover_limit": float(turnover_limit),
                    **stats,
                }
            )

    if not out_rows:
        return pd.DataFrame()
    return pd.DataFrame(out_rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
