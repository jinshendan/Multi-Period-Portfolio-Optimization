from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import ExperimentConfig


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _safe_delta(base: float, now: float) -> str:
    if abs(base) < 1e-12:
        return "N/A"
    return f"{(now - base) / abs(base) * 100:.2f}%"


def write_report(
    outdir: Path,
    cfg: ExperimentConfig,
    summary_full: pd.DataFrame,
    summary_oos: pd.DataFrame,
    walk_forward: pd.DataFrame | None,
    sensitivity: pd.DataFrame | None,
    n_obs: int,
    n_assets: int,
    oos_start_date: str,
) -> Path:
    """生成中文研究报告。"""
    best = summary_oos.index[0]
    best_row = summary_oos.iloc[0]
    multi_row = summary_oos.loc["multi_period_opt"] if "multi_period_opt" in summary_oos.index else None

    ew_row = summary_oos.loc["equal_weight"] if "equal_weight" in summary_oos.index else None
    rp_row = summary_oos.loc["risk_parity"] if "risk_parity" in summary_oos.index else None

    lines: list[str] = []
    lines.append("# 多周期组合优化研究报告")
    lines.append("")
    lines.append("## 1. 实验设置")
    lines.append(f"- 样本规模：{n_obs} 个交易日，{n_assets} 个资产")
    lines.append(f"- 样本外起点：{oos_start_date}（oos_start_ratio={cfg.oos_start_ratio:.2f}）")
    lines.append(
        f"- 关键参数：lookback={cfg.lookback}, horizon={cfg.horizon}, gamma={cfg.gamma}, "
        f"trade_cost_bps={cfg.trade_cost_bps}, turnover_limit={cfg.turnover_limit}, "
        f"anchor_penalty={cfg.anchor_penalty}"
    )
    lines.append("")
    lines.append("## 2. 样本外主结果")
    lines.append(f"- 样本外 Sharpe 最优策略：`{best}`")
    lines.append(
        f"- 最优策略指标：年化收益 {_pct(float(best_row['ann_return']))}，"
        f"年化波动 {_pct(float(best_row['ann_vol']))}，"
        f"Sharpe {float(best_row['sharpe']):.3f}，"
        f"最大回撤 {_pct(float(best_row['max_drawdown']))}，"
        f"平均调仓换手 {float(best_row['avg_rebalance_turnover']):.3f}"
    )
    if ew_row is not None:
        lines.append(
            f"- 相对等权（样本外）：Sharpe 变化 {_safe_delta(float(ew_row['sharpe']), float(best_row['sharpe']))}，"
            f"年化收益差 {_pct(float(best_row['ann_return']) - float(ew_row['ann_return']))}"
        )
    if rp_row is not None:
        lines.append(
            f"- 相对风险平价（样本外）：Sharpe 变化 {_safe_delta(float(rp_row['sharpe']), float(best_row['sharpe']))}，"
            f"年化收益差 {_pct(float(best_row['ann_return']) - float(rp_row['ann_return']))}"
        )
    lines.append("")
    lines.append("## 3. 全样本参考")
    lines.append("```text")
    lines.append(summary_full.round(4).to_string())
    lines.append("```")
    lines.append("")
    lines.append("## 4. 样本外对比表")
    lines.append("```text")
    lines.append(summary_oos.round(4).to_string())
    lines.append("```")

    if walk_forward is not None and not walk_forward.empty:
        wf_mean = (
            walk_forward.groupby("strategy")[["ann_return", "ann_vol", "sharpe", "max_drawdown", "avg_rebalance_turnover"]]
            .mean()
            .sort_values("sharpe", ascending=False)
        )
        lines.append("")
        lines.append("## 5. Walk-Forward 稳健性")
        lines.append(f"- 折数：{walk_forward['fold'].nunique()}（每折测试窗口 {cfg.wf_test_periods} 个交易日）")
        lines.append("```text")
        lines.append(wf_mean.round(4).to_string())
        lines.append("```")

    if sensitivity is not None and not sensitivity.empty:
        top = sensitivity.iloc[0]
        lines.append("")
        lines.append("## 6. 参数敏感性扫描（样本外）")
        lines.append(
            f"- 最优参数组合：gamma={top['gamma']:.2f}, turnover_limit={top['turnover_limit']:.2f}, "
            f"Sharpe={top['sharpe']:.3f}, 年化收益={_pct(float(top['ann_return']))}"
        )
        lines.append("前 10 组合：")
        lines.append("```text")
        lines.append(sensitivity.head(10).round(4).to_string(index=False))
        lines.append("```")

    lines.append("")
    lines.append("## 7. 研究结论")
    if multi_row is not None:
        lines.append(
            f"- 多周期优化策略样本外 Sharpe 为 {float(multi_row['sharpe']):.3f}，"
            f"样本外年化收益 {_pct(float(multi_row['ann_return']))}。"
        )
    else:
        lines.append(f"- 当前最优策略 `{best}` 的样本外 Sharpe 为 {float(best_row['sharpe']):.3f}。")
    lines.append(
        "- 本项目建立了等权与风险平价基准对照，并形成统一的样本外评估与稳健性检验流程。"
    )
    lines.append(f"- 在当前实验配置下，样本外最优基准为 `{best}`，可用于评估策略在不同市场风格下的相对优势与边界。")
    lines.append("- 实验管线可复现，并自动输出收益、风险、回撤、换手、胜率等关键指标与研究报告。")
    lines.append("")

    report_path = outdir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
