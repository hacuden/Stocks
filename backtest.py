#!/usr/bin/env python3
"""Backtest the scanner setups: what happened 5/20/60 days after each signal?

Usage:
  python3 backtest.py                  # S&P 500, last 6 years
  python3 backtest.py --tickers AAPL,MSFT,NVDA --years 10
  python3 backtest.py --window 5 --cooldown 10

Caveats: uses today's S&P 500 members (survivorship bias flatters results),
ignores costs/slippage, and signals cluster in time, so treat results as
rough evidence, not proof.
"""
import argparse
import sys

import pandas as pd

import scanner

HORIZONS = (5, 20, 60)


def signal_frames(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Boolean event columns per day for each setup (+ confluence)."""
    d = scanner.add_indicators(df.dropna(subset=["Close"]))
    c = d["Close"]
    ok = d["sma200"].notna()

    above = d["sma50"] > d["sma200"]
    golden = above & ~above.shift(1, fill_value=False) & ok & d["sma200"].shift(1).notna()

    pullback = (
        (c > d["sma200"]) & above
        & (d["rsi"].rolling(window).min() < scanner.RSI_OVERSOLD)
        & (d["rsi"] > d["rsi"].shift(1))
    ) & ok

    m_up = d["macd"] > d["macd_sig"]
    macd = m_up & ~m_up.shift(1, fill_value=False) & (c > d["sma200"]) & ok

    sig = pd.DataFrame({"golden_cross": golden, "trend_pullback": pullback, "macd_turn": macd})
    # "active" = fired within the lookback window, same as the live scanner
    active = sig.rolling(window).max().fillna(0)
    sig["confluence_2plus"] = active.sum(axis=1) >= 2
    return sig.fillna(False).astype(bool)


def apply_cooldown(events: pd.Series, days: int) -> pd.Series:
    """Keep the first signal, drop repeats within `days` bars."""
    out = events.copy()
    last = -10**9
    for i, v in enumerate(events.to_numpy()):
        if v:
            if i - last < days:
                out.iloc[i] = False
            else:
                last = i
    return out


def backtest(data: dict[str, pd.DataFrame], window: int = 5, cooldown: int = 10) -> pd.DataFrame:
    recs = {name: {h: [] for h in HORIZONS} for name in
            ["golden_cross", "trend_pullback", "macd_turn", "confluence_2plus", "ALL DAYS (baseline)"]}
    for t, df in data.items():
        df = df.dropna(subset=["Close"])
        if len(df) < 300:
            continue
        sig = signal_frames(df, window)
        c = df["Close"].reindex(sig.index)
        valid = df["Close"].rolling(200).mean().reindex(sig.index).notna()
        for h in HORIZONS:
            fwd = (c.shift(-h) / c - 1) * 100
            recs["ALL DAYS (baseline)"][h].append(fwd[valid].dropna())
            for name in sig.columns:
                ev = apply_cooldown(sig[name], cooldown)
                recs[name][h].append(fwd[ev].dropna())

    rows = []
    for name, per_h in recs.items():
        for h in HORIZONS:
            s = pd.concat(per_h[h]) if per_h[h] else pd.Series(dtype=float)
            if s.empty:
                continue
            rows.append({
                "setup": name, "days_after": h, "signals": len(s),
                "win_rate_%": round((s > 0).mean() * 100, 1),
                "avg_return_%": round(s.mean(), 2),
                "median_return_%": round(s.median(), 2),
                "worst_%": round(s.min(), 1),
            })
    res = pd.DataFrame(rows)
    base = res[res.setup.str.startswith("ALL")].set_index("days_after")["avg_return_%"]
    res["edge_vs_baseline_%"] = (res["avg_return_%"] - res["days_after"].map(base)).round(2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers")
    ap.add_argument("--file")
    ap.add_argument("--years", type=int, default=6)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--cooldown", type=int, default=10)
    ap.add_argument("--out", default="backtest_results.csv")
    a = ap.parse_args()

    if a.tickers:
        tickers = [t.strip().upper() for t in a.tickers.split(",") if t.strip()]
    elif a.file:
        tickers = [l.strip().upper() for l in open(a.file) if l.strip()]
    else:
        print("Fetching S&P 500 list...")
        tickers = scanner.sp500_tickers()

    print(f"Downloading {len(tickers)} tickers ({a.years}y)...")
    data = scanner.download(tickers, period=f"{a.years}y")
    res = backtest(data, a.window, a.cooldown)
    res.to_csv(a.out, index=False)
    print()
    print(res.to_string(index=False))
    print(f"\nSaved {a.out}. 'edge_vs_baseline_%' = avg return minus the average of ALL days.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
