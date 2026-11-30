#!/usr/bin/env python3
"""Daily stock scanner: SMA 50/200, RSI, MACD setups.

Usage:
  pip install yfinance pandas lxml
  python scanner.py                      # scans the S&P 500
  python scanner.py --tickers AAPL,MSFT  # specific tickers
  python scanner.py --file my_list.txt   # one ticker per line
  python scanner.py --window 5 --min-score 1

Output: results.csv (ranked by number of setups matched) + printed table.
Educational screening tool only. Not financial advice.
"""
import argparse
import sys

import pandas as pd

RSI_PERIOD = 14
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
RSI_OVERSOLD = 35


# ---------- indicators ----------
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["Close"]
    df["sma50"] = c.rolling(50).mean()
    df["sma200"] = c.rolling(200).mean()

    # Wilder's RSI
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    df["rsi"] = 100 - 100 / (1 + rs)

    ema_fast = c.ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = c.ewm(span=MACD_SLOW, adjust=False).mean()
    df["macd"] = ema_fast - ema_slow
    df["macd_sig"] = df["macd"].ewm(span=MACD_SIGNAL, adjust=False).mean()
    return df


# ---------- setups ----------
def crossed_above(a: pd.Series, b: pd.Series, window: int) -> bool:
    """True if a crossed above b at any point in the last `window` bars."""
    above = a > b
    cross = above & ~above.shift(1, fill_value=False)
    # ignore NaN-driven false crosses
    cross &= a.notna() & b.notna() & a.shift(1).notna() & b.shift(1).notna()
    return bool(cross.tail(window).any())


def scan_frame(df: pd.DataFrame, window: int = 5) -> dict | None:
    """Return setup flags for one ticker's OHLCV frame, or None if too short."""
    df = df.dropna(subset=["Close"])
    if len(df) < 210:
        return None
    df = add_indicators(df)
    last, prev = df.iloc[-1], df.iloc[-2]

    golden = crossed_above(df["sma50"], df["sma200"], window)

    pullback = bool(
        last.Close > last.sma200
        and last.sma50 > last.sma200
        and df["rsi"].tail(window).min() < RSI_OVERSOLD
        and last.rsi > prev.rsi
    )

    macd_turn = bool(
        crossed_above(df["macd"], df["macd_sig"], window) and last.Close > last.sma200
    )

    return {
        "close": round(float(last.Close), 2),
        "rsi": round(float(last.rsi), 1),
        "pct_vs_sma200": round(float(last.Close / last.sma200 - 1) * 100, 1),
        "golden_cross": golden,
        "trend_pullback": pullback,
        "macd_turn": macd_turn,
        "score": int(golden) + int(pullback) + int(macd_turn),
    }


# ---------- data ----------
def sp500_tickers() -> list[str]:
    import io
    import urllib.request

    req = urllib.request.Request(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    html = urllib.request.urlopen(req, timeout=30).read().decode()
    table = pd.read_html(io.StringIO(html))[0]
    return [s.replace(".", "-") for s in table["Symbol"]]  # BRK.B -> BRK-B


def download(tickers: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    import yfinance as yf

    raw = yf.download(
        tickers, period=period, auto_adjust=True, group_by="ticker",
        threads=True, progress=False,
    )
    out = {}
    for t in tickers:
        try:
            out[t] = raw[t] if len(tickers) > 1 else raw
        except KeyError:
            pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", help="comma-separated tickers")
    ap.add_argument("--file", help="text file, one ticker per line")
    ap.add_argument("--window", type=int, default=5, help="days to look back for signals")
    ap.add_argument("--min-score", type=int, default=1)
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    elif args.file:
        tickers = [l.strip().upper() for l in open(args.file) if l.strip()]
    else:
        print("Fetching S&P 500 list...")
        tickers = sp500_tickers()

    print(f"Downloading {len(tickers)} tickers...")
    data = download(tickers)

    rows = []
    for t, df in data.items():
        res = scan_frame(df, args.window)
        if res:
            rows.append({"ticker": t, **res})

    if not rows:
        print("No data returned.")
        return 1

    res = pd.DataFrame(rows)
    res = res[res.score >= args.min_score].sort_values(
        ["score", "pct_vs_sma200"], ascending=[False, False]
    )
    res.to_csv(args.out, index=False)
    print(f"\n{len(res)} matches (of {len(rows)} scanned) -> {args.out}\n")
    print(res.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
