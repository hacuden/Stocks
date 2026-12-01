"""Buffett-style value screen using yfinance fundamentals.

Approximates Buffett/Graham rules with numbers available for free:
  quality : ROE >= 15%, operating margin >= 15%, debt/equity <= 0.5
  cash    : free cash flow positive, FCF yield >= 4%
  price   : P/E <= 20, P/B <= 3 (or P/E x P/B <= 22.5), price below Graham number
  growth  : earnings growth > 0
  size    : market cap >= $10B (durable franchises)
It cannot judge moat or management, which is most of what Buffett actually does.
Use it as a shortlist generator, then read about the business.
"""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

CHECKS = [
    "roe_ok", "margin_ok", "debt_ok", "fcf_ok", "fcf_yield_ok",
    "pe_ok", "pb_ok", "growth_ok", "size_ok",
]


def _num(x):
    return x if isinstance(x, (int, float)) and x == x else None


def value_score(info: dict) -> dict | None:
    price = _num(info.get("currentPrice")) or _num(info.get("regularMarketPrice"))
    if not price:
        return None
    roe = _num(info.get("returnOnEquity"))
    opm = _num(info.get("operatingMargins"))
    de = _num(info.get("debtToEquity"))  # yfinance gives percent (50 = 0.5x)
    fcf = _num(info.get("freeCashflow"))
    mcap = _num(info.get("marketCap"))
    pe = _num(info.get("trailingPE"))
    pb = _num(info.get("priceToBook"))
    eps = _num(info.get("trailingEps"))
    bvps = _num(info.get("bookValue"))
    growth = _num(info.get("earningsGrowth"))

    fcf_yield = fcf / mcap if fcf is not None and mcap else None

    graham = None
    if eps and bvps and eps > 0 and bvps > 0:
        graham = (22.5 * eps * bvps) ** 0.5
    mos = (graham - price) / graham * 100 if graham else None

    flags = {
        "roe_ok": roe is not None and roe >= 0.15,
        "margin_ok": opm is not None and opm >= 0.15,
        "debt_ok": de is not None and de <= 50,
        "fcf_ok": fcf is not None and fcf > 0,
        "fcf_yield_ok": fcf_yield is not None and fcf_yield >= 0.04,
        "pe_ok": pe is not None and 0 < pe <= 20,
        "pb_ok": pb is not None and 0 < pb <= 3,
        "growth_ok": growth is not None and growth > 0,
        "size_ok": mcap is not None and mcap >= 10e9,
    }
    return {
        "name": (info.get("shortName") or "")[:28],
        "sector": info.get("sector"),
        "price": round(price, 2),
        "pe": round(pe, 1) if pe else None,
        "pb": round(pb, 1) if pb else None,
        "roe_%": round(roe * 100, 1) if roe is not None else None,
        "op_margin_%": round(opm * 100, 1) if opm is not None else None,
        "debt_to_equity": round(de / 100, 2) if de is not None else None,
        "fcf_yield_%": round(fcf_yield * 100, 1) if fcf_yield is not None else None,
        "graham_value": round(graham, 2) if graham else None,
        "margin_of_safety_%": round(mos, 1) if mos is not None else None,
        "value_score": sum(flags.values()),
        **flags,
    }


def _one(t: str):
    import yfinance as yf

    try:
        r = value_score(yf.Ticker(t).info)
        return (t, r) if r else None
    except Exception:
        return None


def screen(tickers: list[str], workers: int = 8) -> pd.DataFrame:
    with ThreadPoolExecutor(workers) as ex:
        out = [r for r in ex.map(_one, tickers) if r]
    df = pd.DataFrame([{"ticker": t, **r} for t, r in out])
    if df.empty:
        return df
    return df.sort_values(
        ["value_score", "margin_of_safety_%"], ascending=[False, False], na_position="last"
    )
