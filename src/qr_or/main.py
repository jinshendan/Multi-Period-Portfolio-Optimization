from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import run_sensitivity_scan, run_walk_forward, split_oos_index, summarize_oos
from .backtest import run_backtest
from .baselines import equal_weight, inverse_vol_weight, trade_limited_weight
from .config import ExperimentConfig, load_config
from .data import get_returns, get_tradable_mask
from .forecasts import build_forecast_path
from .metrics import summary_frame
from .optimizer import solve_multi_period_qp
from .report import write_report


def _multi_period_step(
    hist: pd.DataFrame,
    prev: np.ndarray,
    cfg: ExperimentConfig,
) -> tuple[np.ndarray, dict[str, str]]:
    """多周期策略：预测未来路径并求解多期优化。"""
    mu_path, cov_path = build_forecast_path(
        window=hist.to_numpy(),
        horizon=cfg.horizon,
        ewma_lambda=cfg.cov_ewma_lambda,
        shrink=cfg.forecast_shrink,
    )
    if cfg.use_momentum_alpha:
        alpha = _build_momentum_alpha(hist, cfg)
        for i in range(len(mu_path)):
            mu_path[i] = (1.0 - cfg.momentum_weight) * mu_path[i] + cfg.momentum_weight * alpha
    return solve_multi_period_qp(mu_path, cov_path, prev, cfg)


def _build_momentum_alpha(hist: pd.DataFrame, cfg: ExperimentConfig) -> np.ndarray:
    """用短期动量构建横截面 alpha，并缩放到与均值预测同量级。"""
    w = min(cfg.momentum_window, len(hist))
    mom = hist.tail(w).mean().to_numpy()
    mom = mom - mom.mean()
    std = float(np.std(mom))
    if std > 1e-12:
        mom = mom / std
    base = hist.mean().to_numpy()
    scale = float(np.median(np.abs(base))) + 1e-6
    return mom * scale


def _equal_weight_step(
    hist: pd.DataFrame,
    prev: np.ndarray,
    cfg: ExperimentConfig,
) -> tuple[np.ndarray, dict[str, str]]:
    """等权基准：目标等权，再加换手限制。"""
    target = equal_weight(hist.shape[1], cfg.weight_min, cfg.weight_max)
    w = trade_limited_weight(target, prev, cfg.turnover_limit, cfg.weight_min, cfg.weight_max)
    return w, {"solver": "closed_form"}


def _risk_parity_step(
    hist: pd.DataFrame,
    prev: np.ndarray,
    cfg: ExperimentConfig,
) -> tuple[np.ndarray, dict[str, str]]:
    """风险平价代理：逆波动权重，再加换手限制。"""
    target = inverse_vol_weight(hist.to_numpy(), cfg.weight_min, cfg.weight_max)
    w = trade_limited_weight(target, prev, cfg.turnover_limit, cfg.weight_min, cfg.weight_max)
    return w, {"solver": "closed_form"}


def run_experiment(cfg: ExperimentConfig, outdir: Path) -> pd.DataFrame:
    """运行完整实验并落盘：全样本、样本外、稳健性与报告。"""
    outdir.mkdir(parents=True, exist_ok=True)
    returns = get_returns(cfg)
    tradable_mask = get_tradable_mask(cfg, returns)
    oos_start = split_oos_index(len(returns), cfg)

    strategies = {
        "multi_period_opt": _multi_period_step,
        "equal_weight": _equal_weight_step,
        "risk_parity": _risk_parity_step,
    }
    results = {
        name: run_backtest(returns, cfg, step_fn, name, tradable_mask=tradable_mask)
        for name, step_fn in strategies.items()
    }

    full_payload = {name: (res.returns, res.turnover, res.trading_cost) for name, res in results.items()}
    summary_full = summary_frame(full_payload, cfg=cfg)
    summary_oos = summarize_oos(full_payload, cfg=cfg, oos_start=oos_start)

    summary_full.to_csv(outdir / "summary_full.csv")
    summary_oos.to_csv(outdir / "summary_oos.csv")
    # 兼容旧流程：summary.csv 默认指向样本外结果。
    summary_oos.to_csv(outdir / "summary.csv")
    returns.to_csv(outdir / "asset_returns.csv")

    for result in results.values():
        pd.DataFrame(
            {
                "returns": result.returns,
                "wealth": result.wealth,
                "turnover": result.turnover,
                "trading_cost": result.trading_cost,
            }
        ).to_csv(outdir / f"{result.name}_timeseries.csv")
        result.weights.to_csv(outdir / f"{result.name}_weights.csv")

    walk_forward = pd.DataFrame()
    if cfg.run_walk_forward:
        walk_forward = run_walk_forward(returns, cfg, strategies, tradable_mask=tradable_mask)
        if not walk_forward.empty:
            walk_forward.to_csv(outdir / "walk_forward_by_fold.csv", index=False)
            (
                walk_forward.groupby("strategy")[["ann_return", "ann_vol", "sharpe", "max_drawdown", "avg_rebalance_turnover"]]
                .mean()
                .sort_values("sharpe", ascending=False)
                .to_csv(outdir / "walk_forward_summary.csv")
            )

    sensitivity = pd.DataFrame()
    if cfg.run_sensitivity:
        sensitivity = run_sensitivity_scan(returns, cfg, _multi_period_step, tradable_mask=tradable_mask)
        if not sensitivity.empty:
            sensitivity.to_csv(outdir / "sensitivity_scan.csv", index=False)

    write_report(
        outdir=outdir,
        cfg=cfg,
        summary_full=summary_full,
        summary_oos=summary_oos,
        walk_forward=walk_forward,
        sensitivity=sensitivity,
        n_obs=len(returns),
        n_assets=returns.shape[1],
        oos_start_date=str(returns.index[oos_start].date()),
    )
    return summary_oos


def cli_main() -> int:
    parser = argparse.ArgumentParser(description="运行多周期投资组合优化实验。")
    parser.add_argument("--config", type=str, default="configs/default.toml")
    parser.add_argument("--outdir", type=str, default="outputs/default_run")
    args = parser.parse_args()

    cfg = load_config(args.config)
    outdir = Path(args.outdir)
    summary = run_experiment(cfg, outdir)
    print("样本外结果（summary.csv）:")
    print(summary.round(4).to_string())
    print(f"\n结果已保存到: {outdir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
