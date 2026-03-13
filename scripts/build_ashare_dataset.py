from __future__ import annotations

import argparse
import time
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd


def _normalize_code(code: str) -> str:
    return str(code).strip().zfill(6)


def fetch_hs300_universe(top_n: int) -> pd.DataFrame:
    df = ak.index_stock_cons_weight_csindex(symbol="000300")
    df["日期"] = pd.to_datetime(df["日期"])
    latest = df[df["日期"] == df["日期"].max()].copy()
    latest["code"] = latest["成分券代码"].map(_normalize_code)
    latest["weight"] = pd.to_numeric(latest["权重"], errors="coerce")
    latest["name"] = latest["成分券名称"].astype(str)
    latest = latest.sort_values("weight", ascending=False).drop_duplicates("code")
    return latest.head(top_n).reset_index(drop=True)


def fetch_price_amount(
    codes: list[str],
    start: str,
    end: str,
    adjust: str,
    sleep_sec: float,
    min_history: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    close_map: dict[str, pd.Series] = {}
    amount_map: dict[str, pd.Series] = {}

    for i, code in enumerate(codes, start=1):
        try:
            df = ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=start,
                end_date=end,
                adjust=adjust,
            )
        except Exception as exc:  # pragma: no cover - network
            print(f"[{i}/{len(codes)}] {code} fetch failed: {exc}")
            time.sleep(sleep_sec)
            continue

        if df is None or df.empty:
            print(f"[{i}/{len(codes)}] {code} empty")
            time.sleep(sleep_sec)
            continue

        df["日期"] = pd.to_datetime(df["日期"])
        df = df.sort_values("日期").set_index("日期")
        close = pd.to_numeric(df["收盘"], errors="coerce")
        amount = pd.to_numeric(df["成交额"], errors="coerce")
        if int(close.notna().sum()) < min_history:
            print(f"[{i}/{len(codes)}] {code} skipped (history<{min_history})")
            time.sleep(sleep_sec)
            continue

        close_map[code] = close
        amount_map[code] = amount
        print(f"[{i}/{len(codes)}] {code} ok, rows={len(df)}")
        time.sleep(sleep_sec)

    if not close_map:
        raise RuntimeError("No valid A-share history fetched.")
    close_df = pd.DataFrame(close_map).sort_index()
    amount_df = pd.DataFrame(amount_map).sort_index()
    return close_df, amount_df


def build_dataset(
    top_n: int,
    start: str,
    end: str,
    outdir: Path,
    adjust: str,
    min_history: int,
    min_coverage: float,
    liquidity_quantile: float,
    sleep_sec: float,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    universe = fetch_hs300_universe(top_n=top_n)
    codes = universe["code"].tolist()
    print(f"Universe size={len(codes)} (HS300 top-{top_n} by weight).")

    close_df, amount_df = fetch_price_amount(
        codes=codes,
        start=start,
        end=end,
        adjust=adjust,
        sleep_sec=sleep_sec,
        min_history=min_history,
    )

    coverage = close_df.notna().mean()
    keep = coverage[coverage >= min_coverage].index.tolist()
    close_df = close_df[keep].sort_index()
    amount_df = amount_df.reindex(index=close_df.index, columns=close_df.columns)

    close_df = close_df.ffill(limit=5)
    returns = close_df.pct_change().replace([np.inf, -np.inf], np.nan)
    returns = returns.dropna(how="all")
    col_cov = returns.notna().mean()
    keep2 = col_cov[col_cov >= min_coverage].index.tolist()
    close_df = close_df[keep2]
    amount_df = amount_df[keep2]
    returns = returns[keep2].fillna(0.0)

    amount_roll = amount_df.rolling(window=20, min_periods=1).mean()
    rank_pct = amount_roll.rank(axis=1, pct=True)
    tradable = ((rank_pct >= liquidity_quantile) & amount_df.notna() & close_df.notna()).astype(int)

    selected_universe = universe[universe["code"].isin(returns.columns)].copy()
    selected_universe = selected_universe[["日期", "code", "name", "weight"]].sort_values("weight", ascending=False)

    selected_universe.to_csv(outdir / "hs300_universe.csv", index=False)
    close_df.to_csv(outdir / "hs300_close.csv")
    amount_df.to_csv(outdir / "hs300_amount.csv")
    returns.to_csv(outdir / "hs300_returns.csv")
    tradable.to_csv(outdir / "hs300_tradable_mask.csv")

    print(f"Saved universe={len(selected_universe)} stocks, returns shape={returns.shape}")
    print(f"Data dir: {outdir.resolve()}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build real A-share dataset for research.")
    parser.add_argument("--top-n", type=int, default=80, help="Top N HS300 constituents by latest weight.")
    parser.add_argument("--start", type=str, default="20180101", help="YYYYMMDD")
    parser.add_argument("--end", type=str, default="20260310", help="YYYYMMDD")
    parser.add_argument("--adjust", type=str, default="qfq", choices=["", "qfq", "hfq"])
    parser.add_argument("--min-history", type=int, default=500)
    parser.add_argument("--min-coverage", type=float, default=0.85)
    parser.add_argument("--liquidity-quantile", type=float, default=0.2)
    parser.add_argument("--sleep-sec", type=float, default=0.05)
    parser.add_argument("--outdir", type=str, default="data/ashare")
    args = parser.parse_args()

    build_dataset(
        top_n=args.top_n,
        start=args.start,
        end=args.end,
        outdir=Path(args.outdir),
        adjust=args.adjust,
        min_history=args.min_history,
        min_coverage=args.min_coverage,
        liquidity_quantile=args.liquidity_quantile,
        sleep_sec=args.sleep_sec,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

