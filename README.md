# 多周期投资组合优化项目（QR + OR）

这是一个多周期组合优化研究项目，覆盖了量化研究和运筹优化中的核心能力：

- 滚动时域（MPC）多周期组合优化
- 交易成本与换手率约束
- 分散化锚点惩罚（降低过拟合、增强样本外稳健性）
- EWMA 收益/协方差预测与协方差收缩
- 可选动量 alpha 叠加（真实市场配置默认开启）
- 基准策略对照：等权、逆波动（风险平价代理）
- 严格样本外评估 + Walk-forward 稳健性分析 + 参数敏感性扫描
- 自动生成中文研究报告

## 项目结构

```text
.
├── configs/default.toml
├── configs/ashare_research.toml
├── scripts/build_ashare_dataset.py
├── scripts/run_experiment.py
├── src/qr_or/
│   ├── analysis.py
│   ├── backtest.py
│   ├── baselines.py
│   ├── config.py
│   ├── data.py
│   ├── forecasts.py
│   ├── main.py
│   ├── metrics.py
│   ├── optimizer.py
│   └── report.py
└── outputs/
```

## 环境准备（venv + Python 3.11.9）

```bash
./scripts/setup_venv.sh
source .venv/bin/activate
```

## 运行实验

```bash
PYTHONPATH=src .venv/bin/python scripts/run_experiment.py \
  --config configs/default.toml \
  --outdir outputs/default_run
```

## 真实 A 股实盘风格研究

1. 先抓取沪深300真实数据（前复权、成交额、可交易掩码）：

```bash
PYTHONPATH=src .venv/bin/python scripts/build_ashare_dataset.py \
  --top-n 80 \
  --start 20180101 \
  --end 20260310 \
  --outdir data/ashare
```

2. 再运行 A 股研究配置：

```bash
PYTHONPATH=src .venv/bin/python scripts/run_experiment.py \
  --config configs/ashare_research.toml \
  --outdir outputs/ashare_research
```

这个模式下会启用：
- 真实市场收益数据（沪深300成分股）
- 可交易掩码约束（不可交易日不强制调仓）
- 实盘风格交易成本（佣金+滑点+卖出印花税）

## 运行测试

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -q
```

## 核心优化问题

在每次调仓时，求解 `k = 1..H` 的多周期优化问题：

```text
max   sum_k [ mu_k^T w_k - gamma * w_k^T Sigma_k w_k - c * ||w_k - w_{k-1}||_1 ]
s.t.  sum_i w_{k,i} = 1
      w_min <= w_{k,i} <= w_max
      ||w_k - w_{k-1}||_1 <= turnover_limit
```

采用滚动执行方式：每次只执行第一期权重 `w_1`，下一期重新预测并再优化。

## 输出文件

运行后会生成：

- `summary.csv`：样本外主结果
- `summary_oos.csv`：样本外对比表
- `summary_full.csv`：全样本对比表
- `*_timeseries.csv`：策略日收益、净值曲线、换手率
- `*_timeseries.csv`：策略日收益、净值曲线、换手率、交易成本
- `*_weights.csv`：每日组合权重
- `asset_returns.csv`：输入资产收益面板
- `walk_forward_by_fold.csv`：各折样本外结果
- `walk_forward_summary.csv`：Walk-forward 平均表现
- `sensitivity_scan.csv`：参数敏感性扫描结果
- `report.md`：自动生成的中文研究报告

## 研究总结示例

- 基于 CVXPY 搭建多周期投资组合优化引擎，在交易成本与换手约束下完成滚动调仓，并与等权、风险平价基准进行系统对比。
- 实现 EWMA + 协方差收缩风险预测流程，构建样本外评估、Walk-forward 稳健性检验与参数敏感性扫描框架。
- 构建可复现实验管线，自动输出收益、风险、回撤、换手、胜率及研究报告。

## 下一步可扩展方向

- 增加行业/风格因子暴露约束
- 加入涨跌停规则与停牌处理（买卖方向可交易约束）
- 接入更完整的实盘交易规则（分档冲击成本、最小交易单位、开盘/收盘成交假设）
