import pandas as pd
import streamlit as st

import backtest as bt
import scanner
import value

st.set_page_config(page_title="Stock Scanner", layout="wide")
st.title("Stock Scanner")
st.caption("SMA 50/200, RSI, MACD setups on daily data. Screening tool only, not financial advice.")


@st.cache_data(ttl=6 * 3600, show_spinner="Downloading price data...")
def load(tickers: tuple[str, ...], period: str = "2y") -> dict:
    return scanner.download(list(tickers), period=period)


@st.cache_data(ttl=24 * 3600)
def universe() -> list[str]:
    return scanner.sp500_tickers()


with st.sidebar:
    st.header("Settings")
    custom = st.text_area("Tickers (blank = S&P 500)", placeholder="AAPL, MSFT, NVDA")
    window = st.slider("Signal lookback (days)", 1, 10, 5)
    min_score = st.slider("Min setups matched", 1, 3, 2)
    use_golden = st.checkbox("Golden cross", True)
    use_pull = st.checkbox("Trend pullback", True)
    use_macd = st.checkbox("MACD turn", True)
    if st.button("Refresh data"):
        st.cache_data.clear()

tickers = (
    [t.strip().upper() for t in custom.replace("\n", ",").split(",") if t.strip()]
    if custom.strip()
    else universe()
)

tab_scan, tab_bt, tab_val = st.tabs(["Scanner", "Backtest", "Value + Timing"])

# ---------------- Scanner ----------------
with tab_scan:
    data = load(tuple(tickers))
    rows = []
    for t, df in data.items():
        r = scanner.scan_frame(df, window)
        if not r:
            continue
        r["score"] = (
            int(r["golden_cross"] and use_golden)
            + int(r["trend_pullback"] and use_pull)
            + int(r["macd_turn"] and use_macd)
        )
        rows.append({"ticker": t, **r})

    res = pd.DataFrame(rows)
    if res.empty:
        st.warning("No data returned.")
    else:
        res = res[res.score >= min_score].sort_values(["score", "pct_vs_sma200"], ascending=False)
        st.subheader(f"{len(res)} matches of {len(rows)} scanned")
        st.dataframe(res, hide_index=True, use_container_width=True)

        if not res.empty:
            pick = st.selectbox("Chart", res.ticker.tolist())
            d = scanner.add_indicators(data[pick].dropna(subset=["Close"])).tail(250)
            st.line_chart(d[["Close", "sma50", "sma200"]])
            c1, c2 = st.columns(2)
            c1.caption("RSI")
            c1.line_chart(d[["rsi"]])
            c2.caption("MACD")
            c2.line_chart(d[["macd", "macd_sig"]])

# ---------------- Backtest ----------------
with tab_bt:
    st.write(
        "Replays history: what happened 5 / 20 / 60 trading days after each setup fired, "
        "compared with the average of all days (the baseline)."
    )
    c1, c2, c3 = st.columns(3)
    years = c1.slider("Years of history", 3, 10, 6)
    cooldown = c2.slider("Cooldown between signals (days)", 1, 30, 10)
    max_n = c3.slider("Max tickers", 25, max(len(tickers), 26), min(150, max(len(tickers), 26)))
    st.caption(
        "More tickers and years = slower. On the free Streamlit tier, ~150 tickers is a safe start."
    )

    if st.button("Run backtest", type="primary"):
        sample = tickers[:max_n]
        bt_data = load(tuple(sample), period=f"{years}y")
        with st.spinner("Running backtest..."):
            out = bt.backtest(bt_data, window=window, cooldown=cooldown)
        st.session_state["bt_out"] = out

    out = st.session_state.get("bt_out")
    if out is not None:
        st.dataframe(out, hide_index=True, use_container_width=True)
        st.download_button("Download CSV", out.to_csv(index=False), "backtest_results.csv")
        st.warning(
            "Uses today's S&P 500 members (survivorship bias), ignores costs, and signals "
            "cluster in time. 'edge_vs_baseline_%' near zero means the setup adds nothing."
        )

# ---------------- Value + Timing ----------------
with tab_val:
    st.write(
        "Step 1: screen for Buffett-style value (high ROE and margins, low debt, positive free cash "
        "flow, reasonable P/E and P/B, trading below Graham value). Step 2: see which of those "
        "also have a technical setup, and which setup has worked best on them."
    )
    st.caption(
        "A screen cannot judge moat or management, which is most of Buffett's edge. "
        "Treat results as a shortlist to research, not buy signals."
    )
    v1, v2 = st.columns(2)
    n_val = v1.slider("Tickers to screen", 25, max(len(tickers), 26), min(150, max(len(tickers), 26)))
    min_val = v2.slider("Min value score (of 9)", 1, 9, 6)

    @st.cache_data(ttl=24 * 3600, show_spinner="Pulling fundamentals (takes a few minutes)...")
    def run_value(tk: tuple[str, ...]) -> pd.DataFrame:
        return value.screen(list(tk))

    if st.button("Run value screen", type="primary"):
        st.session_state["val_df"] = run_value(tuple(tickers[:n_val]))
        st.session_state.pop("val_bt", None)

    vdf = st.session_state.get("val_df")
    if vdf is not None and not vdf.empty:
        picks = vdf[vdf.value_score >= min_val].copy()
        if picks.empty:
            st.info("No stocks reached that score. Lower the minimum.")
        else:
            px = load(tuple(picks.ticker), period="2y")
            tech = []
            for t in picks.ticker:
                r = scanner.scan_frame(px[t], window) if t in px else None
                tech.append(
                    {
                        "ticker": t,
                        "tech_setups": r["score"] if r else None,
                        "rsi": r["rsi"] if r else None,
                        "active": ", ".join(
                            k for k in ("golden_cross", "trend_pullback", "macd_turn") if r and r[k]
                        ),
                    }
                )
            show = picks.merge(pd.DataFrame(tech), on="ticker", how="left")
            cols = ["ticker", "name", "sector", "value_score", "margin_of_safety_%", "pe", "pb",
                    "roe_%", "debt_to_equity", "fcf_yield_%", "tech_setups", "active", "rsi", "price"]
            st.subheader(f"{len(show)} value stocks")
            st.dataframe(
                show.sort_values(["tech_setups", "value_score"], ascending=False, na_position="last")[cols],
                hide_index=True, use_container_width=True,
            )

            if st.button("Find best technical setup on these stocks"):
                with st.spinner("Backtesting on value stocks..."):
                    bdata = load(tuple(picks.ticker), period="8y")
                    st.session_state["val_bt"] = bt.backtest(bdata, window=window, cooldown=10)

            vb = st.session_state.get("val_bt")
            if vb is not None:
                st.dataframe(vb, hide_index=True, use_container_width=True)
                cand = vb[~vb.setup.str.startswith("ALL") & (vb.days_after == 60) & (vb.signals >= 30)]
                if not cand.empty:
                    best = cand.sort_values("edge_vs_baseline_%", ascending=False).iloc[0]
                    st.success(
                        f"Best at 60 days: {best.setup} (edge {best['edge_vs_baseline_%']}% vs baseline, "
                        f"win rate {best['win_rate_%']}%, {int(best.signals)} signals)."
                    )
                st.warning(
                    "Caution: these stocks were picked using today's numbers, which looks backward at "
                    "history (look-ahead bias), so past results are flattered. Setups with few signals "
                    "are noise."
                )
