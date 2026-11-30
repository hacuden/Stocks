import pandas as pd
import streamlit as st

import scanner

st.set_page_config(page_title="Stock Scanner", layout="wide")
st.title("Stock Scanner")
st.caption("SMA 50/200, RSI, MACD setups on daily data. Screening tool only, not financial advice.")


@st.cache_data(ttl=6 * 3600, show_spinner="Downloading price data...")
def load(tickers: tuple[str, ...]) -> dict:
    return scanner.download(list(tickers))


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
    st.stop()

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
