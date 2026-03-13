from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .baselines import equal_weight
from .config import ExperimentConfig


@dataclass
class BacktestResult:
    name: str
    returns: pd.Series
    wealth: pd.Series
    turnover: pd.Series
    trading_cost: pd.Series
    weights: pd.DataFrame


StepFn = Callable[[pd.DataFrame, np.ndarray, ExperimentConfig], tuple[np.ndarray, dict[str, str]]]


def run_backtest(
    returns: pd.DataFrame,
    cfg: ExperimentConfig,
    step_fn: StepFn,
    name: str,
    tradable_mask: pd.DataFrame | None = None,
) -> BacktestResult:
    """通用回测入口：按给定调仓规则生成收益、净值、换手与权重轨迹。"""
    n_assets = returns.shape[1]
    w = equal_weight(n_assets, cfg.weight_min, cfg.weight_max)

    strat_ret: list[float] = []
    turnover_hist: list[float] = []
    trading_cost_hist: list[float] = []
    weights_hist: list[np.ndarray] = []

    linear_tc = cfg.trade_cost_bps / 10000.0
    buy_fee = (cfg.commission_bps + cfg.slippage_bps) / 10000.0
    sell_fee = (cfg.commission_bps + cfg.slippage_bps + cfg.stamp_duty_bps) / 10000.0
    for t in range(len(returns)):
        turn = 0.0
        trading_cost = 0.0
        # 到达调仓日后，使用历史窗口估计并生成新权重。
        if t >= cfg.lookback and (t - cfg.lookback) % cfg.rebalance_every == 0:
            hist = returns.iloc[t - cfg.lookback : t]
            new_w, _ = step_fn(hist, w, cfg)
            if tradable_mask is not None:
                can_trade = tradable_mask.iloc[t].to_numpy(dtype=bool)
                if not can_trade.all():
                    new_w = _apply_tradable_constraint(prev=w, target=new_w, can_trade=can_trade)
            delta = new_w - w
            turn = float(np.abs(delta).sum())
            if cfg.use_realistic_cost:
                buy_turn = float(delta[delta > 0].sum())
                sell_turn = float(-delta[delta < 0].sum())
                trading_cost = buy_turn * buy_fee + sell_turn * sell_fee
            else:
                trading_cost = linear_tc * turn
            w = new_w

        # 在调仓日扣除交易成本；非调仓日成本为 0。
        r_t = float(returns.iloc[t].to_numpy() @ w)
        net = r_t - trading_cost
        strat_ret.append(net)
        turnover_hist.append(turn)
        trading_cost_hist.append(trading_cost)
        weights_hist.append(w.copy())

    ret = pd.Series(strat_ret, index=returns.index, name=name)
    wealth = (1.0 + ret).cumprod()
    turnover = pd.Series(turnover_hist, index=returns.index, name=f"{name}_turnover")
    trading_cost_series = pd.Series(trading_cost_hist, index=returns.index, name=f"{name}_trading_cost")
    weights = pd.DataFrame(weights_hist, index=returns.index, columns=returns.columns)
    return BacktestResult(
        name=name,
        returns=ret,
        wealth=wealth,
        turnover=turnover,
        trading_cost=trading_cost_series,
        weights=weights,
    )


def _apply_tradable_constraint(prev: np.ndarray, target: np.ndarray, can_trade: np.ndarray) -> np.ndarray:
    """不可交易资产保持原仓位，可交易资产按比例归一化到剩余资金。"""
    if can_trade.all():
        return target
    if not can_trade.any():
        return prev.copy()

    out = target.copy()
    locked = ~can_trade
    out[locked] = prev[locked]

    residual = 1.0 - float(out[locked].sum())
    if residual <= 1e-12:
        return prev.copy()

    free = can_trade
    free_target = np.clip(out[free], 0.0, None)
    if free_target.sum() <= 1e-12:
        free_target = np.ones(free_target.shape[0]) / free_target.shape[0]
    out[free] = free_target / free_target.sum() * residual
    return out
