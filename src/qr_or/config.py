from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import tomllib


@dataclass
class ExperimentConfig:
    n_assets: int = 30
    n_periods: int = 756
    n_factors: int = 4
    lookback: int = 120
    rebalance_every: int = 5
    horizon: int = 6
    random_seed: int = 42

    gamma: float = 12.0
    trade_cost_bps: float = 8.0
    turnover_limit: float = 0.30
    weight_min: float = 0.0
    weight_max: float = 0.15
    anchor_penalty: float = 6.0

    # 实盘风格成本模型（买卖分开计费）
    use_realistic_cost: bool = False
    commission_bps: float = 2.0
    slippage_bps: float = 3.0
    stamp_duty_bps: float = 10.0

    cov_ewma_lambda: float = 0.94
    forecast_shrink: float = 0.15
    ann_factor: int = 252
    use_momentum_alpha: bool = False
    momentum_window: int = 20
    momentum_weight: float = 0.5

    # 样本外评估从全样本的该比例位置开始
    oos_start_ratio: float = 0.70

    # Walk-forward 稳健性评估配置
    run_walk_forward: bool = True
    wf_train_periods: int = 252
    wf_test_periods: int = 126
    wf_step_periods: int = 63
    wf_max_folds: int = 4

    # 参数敏感性扫描配置
    run_sensitivity: bool = True
    sweep_gammas: tuple[float, ...] = (8.0, 12.0, 16.0)
    sweep_turnover_limits: tuple[float, ...] = (0.20, 0.30, 0.40)

    tradable_mask_csv: str | None = None
    returns_csv: str | None = None


def _coerce(cfg_dict: dict[str, Any]) -> ExperimentConfig:
    field_map = {f.name: f for f in fields(ExperimentConfig)}
    valid = set(field_map)
    merged: dict[str, Any] = {}
    for key, value in cfg_dict.items():
        if key in valid:
            # TOML 数组默认读成 list，这里转成 tuple 以匹配配置字段定义。
            if isinstance(value, list) and str(field_map[key].type).startswith("tuple"):
                value = tuple(value)
            merged[key] = value
    return ExperimentConfig(**merged)


def load_config(path: str | Path | None) -> ExperimentConfig:
    if path is None:
        return ExperimentConfig()
    cfg_path = Path(path)
    raw = tomllib.loads(cfg_path.read_text())
    return _coerce(raw)
