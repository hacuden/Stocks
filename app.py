import pandas as pd
import streamlit as st

import backtest as bt
import scanner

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

tab_scan, tab_bt = st.tabs(["Scanner", "Backtest"])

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