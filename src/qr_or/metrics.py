from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ExperimentConfig


def _max_drawdown(returns: pd.Series) -> float:
    wealth = (1.0 + returns).cumprod()
    peak = wealth.cummax()
    drawdown = wealth / peak - 1.0
    return float(drawdown.min())


def summarize(
    returns: pd.Series,
    turnover: pd.Series,
    cfg: ExperimentConfig,
    trading_cost: pd.Series | None = None,
) -> dict[str, float]:
    ann = cfg.ann_factor
    mean_daily = float(returns.mean())
    vol_daily = float(returns.std(ddof=1))
    ann_ret = (1.0 + mean_daily) ** ann - 1.0
    ann_vol = vol_daily * np.sqrt(ann)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0

    rebal_turn = turnover[turnover > 0.0]
    avg_turn = float(rebal_turn.mean()) if not rebal_turn.empty else 0.0
    hit_ratio = float((returns > 0.0).mean())
    if trading_cost is not None:
        avg_daily_cost_bps = float(trading_cost.mean() * 10000.0)
        ann_trading_cost = float(trading_cost.mean() * ann)
    else:
        avg_daily_cost_bps = 0.0
        ann_trading_cost = 0.0

    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": _max_drawdown(returns),
        "avg_rebalance_turnover": avg_turn,
        "avg_daily_trading_cost_bps": avg_daily_cost_bps,
        "ann_trading_cost": ann_trading_cost,
        "hit_ratio": hit_ratio,
    }


def summary_frame(results: dict[str, tuple[pd.Series, ...]], cfg: ExperimentConfig) -> pd.DataFrame:
    rows = {}
    for name, payload in results.items():
        if len(payload) == 2:
            ret, turn = payload
            rows[name] = summarize(ret, turn, cfg)
        else:
            ret, turn, cost = payload
            rows[name] = summarize(ret, turn, cfg, trading_cost=cost)
    df = pd.DataFrame.from_dict(rows, orient="index")
    return df.sort_values("sharpe", ascending=False)
