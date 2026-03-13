from __future__ import annotations

import numpy as np

from .config import ExperimentConfig

try:
    import cvxpy as cp
except ImportError:  # pragma: no cover - optional dependency at runtime
    cp = None


def project_bounded_simplex(v: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """投影到带上下界的单纯形：sum(w)=1, lower<=w<=upper。"""
    v = np.asarray(v, dtype=float)
    if lower * v.size > 1.0 or upper * v.size < 1.0:
        raise ValueError("infeasible bounds for simplex projection")

    # 通过二分查找拉格朗日乘子，使投影后权重和精确接近 1。
    lo = np.min(v - upper) - 1.0
    hi = np.max(v - lower) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        w = np.clip(v - mid, lower, upper)
        if w.sum() > 1.0:
            lo = mid
        else:
            hi = mid
    return np.clip(v - hi, lower, upper)


def apply_turnover_limit(
    target: np.ndarray,
    prev: np.ndarray,
    turnover_limit: float,
    lower: float,
    upper: float,
) -> np.ndarray:
    """将目标权重收缩到给定换手约束内，并维持可行域约束。"""
    diff = target - prev
    l1 = float(np.abs(diff).sum())
    if l1 <= turnover_limit + 1e-10:
        return target

    # 先按比例线性收缩，再投影回可行域。
    alpha = turnover_limit / max(l1, 1e-12)
    candidate = prev + alpha * diff
    candidate = project_bounded_simplex(candidate, lower=lower, upper=upper)

    # 投影可能轻微打破换手边界，迭代修正。
    for _ in range(10):
        now = float(np.abs(candidate - prev).sum())
        if now <= turnover_limit + 1e-7:
            break
        shrink = turnover_limit / max(now, 1e-12)
        candidate = prev + shrink * (candidate - prev)
        candidate = project_bounded_simplex(candidate, lower=lower, upper=upper)
    return candidate


def heuristic_single_step(
    mu: np.ndarray,
    cov: np.ndarray,
    prev: np.ndarray,
    cfg: ExperimentConfig,
) -> tuple[np.ndarray, dict[str, str]]:
    """当优化器不可用或失败时，提供可运行的单期启发式解。"""
    n = mu.size
    ridge = 1e-5 * np.eye(n)
    try:
        raw = np.linalg.solve(cov + ridge, mu)
    except np.linalg.LinAlgError:
        raw = np.linalg.pinv(cov + ridge) @ mu

    if np.allclose(raw, 0.0):
        raw = np.ones(n) / n
    raw = np.maximum(raw, 0.0)
    if raw.sum() <= 1e-12:
        raw = np.ones(n) / n
    raw = raw / raw.sum()

    diag = np.diag(cov)
    diag = np.where(diag < 1e-8, 1e-8, diag)
    anchor = (1.0 / diag) / (1.0 / diag).sum()
    # 向风险分散锚点收缩，降低纯 alpha 估计噪声带来的过拟合。
    blend = min(max(cfg.anchor_penalty / (cfg.anchor_penalty + 10.0), 0.0), 0.95)
    raw = (1.0 - blend) * raw + blend * anchor
    raw = raw / raw.sum()

    trade_penalty = min((cfg.trade_cost_bps / 10000.0) * 30.0, 0.95)
    target = (1.0 - trade_penalty) * raw + trade_penalty * prev
    target = project_bounded_simplex(target, lower=cfg.weight_min, upper=cfg.weight_max)
    target = apply_turnover_limit(
        target=target,
        prev=prev,
        turnover_limit=cfg.turnover_limit,
        lower=cfg.weight_min,
        upper=cfg.weight_max,
    )
    return target, {"solver": "heuristic"}


def solve_multi_period_qp(
    mu_path: list[np.ndarray],
    cov_path: list[np.ndarray],
    prev: np.ndarray,
    cfg: ExperimentConfig,
) -> tuple[np.ndarray, dict[str, str]]:
    """求解多周期凸优化问题，并返回当前应执行的第一期权重。"""
    if not mu_path:
        raise ValueError("mu_path is empty")
    if len(mu_path) != len(cov_path):
        raise ValueError("mu_path and cov_path length mismatch")

    if cp is None:
        return heuristic_single_step(mu_path[0], cov_path[0], prev, cfg)

    h = len(mu_path)
    n = prev.size
    w = cp.Variable((h, n))
    tc = cfg.trade_cost_bps / 10000.0
    objective = 0.0
    constraints = []

    for k in range(h):
        mu = np.asarray(mu_path[k], dtype=float)
        cov = np.asarray(cov_path[k], dtype=float)
        cov = 0.5 * (cov + cov.T) + np.eye(n) * 1e-8

        prev_k = prev if k == 0 else w[k - 1]
        trade = cp.norm1(w[k] - prev_k)
        risk = cp.quad_form(w[k], cp.psd_wrap(cov))
        inv_diag = 1.0 / np.clip(np.diag(cov), 1e-8, None)
        anchor = inv_diag / inv_diag.sum()
        anchor_term = cp.sum_squares(w[k] - anchor)
        # 目标函数：收益 - 风险惩罚 - 交易成本惩罚。
        objective += mu @ w[k] - cfg.gamma * risk - tc * trade - cfg.anchor_penalty * anchor_term

        constraints.extend(
            [
                cp.sum(w[k]) == 1.0,
                w[k] >= cfg.weight_min,
                w[k] <= cfg.weight_max,
                cp.norm1(w[k] - prev_k) <= cfg.turnover_limit,
            ]
        )

    problem = cp.Problem(cp.Maximize(objective), constraints)
    available = set(cp.installed_solvers())
    preferred = [s for s in ["CLARABEL", "OSQP", "ECOS", "SCS"] if s in available]
    if not preferred:
        return heuristic_single_step(mu_path[0], cov_path[0], prev, cfg)

    for solver in preferred:
        try:
            problem.solve(solver=solver, warm_start=True, verbose=False)
        except Exception:
            continue
        if problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} and w.value is not None:
            # MPC 只执行第一期，后续会在下一个调仓时重算。
            first = np.asarray(w.value[0], dtype=float)
            first = project_bounded_simplex(first, lower=cfg.weight_min, upper=cfg.weight_max)
            first = apply_turnover_limit(
                target=first,
                prev=prev,
                turnover_limit=cfg.turnover_limit,
                lower=cfg.weight_min,
                upper=cfg.weight_max,
            )
            return first, {"solver": solver, "status": str(problem.status)}

    return heuristic_single_step(mu_path[0], cov_path[0], prev, cfg)
