"""
Täglicher Aktien-Screener (Desktop + Smartphone optimiert)
- Gutes Momentum
- Nähe Support
- Analysten-Kaufempfehlungen
- Sortiert nach Free-Cashflow-Yield

Starten:
    streamlit run stock_screener_app.py
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Stock Screener",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "Täglicher Aktien-Screener · Momentum + Support + FCF + Empfehlungen"
    }
)

st.markdown("""
<style>
    .stButton > button {
        width: 100%;
        min-height: 3rem;
        font-size: 1.05rem;
        border-radius: 12px;
    }
    .stSlider > div { padding-top: 0.3rem; padding-bottom: 0.3rem; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e1e2f 0%, #2a2a40 100%);
        border-radius: 12px;
        padding: 12px 16px;
        border: 1px solid #3a3a55;
    }
    div[data-testid="stMetric"] label { font-size: 0.85rem !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { font-size: 1.4rem !important; }
    .stDataFrame { font-size: 0.85rem; }
    section[data-testid="stSidebar"] .stMarkdown h2 { font-size: 1.15rem; margin-top: 0.8rem; }
    section[data-testid="stSidebar"] .stMarkdown h3 { font-size: 1rem; margin-top: 0.6rem; }
    .stock-card {
        background: #1e1e2f;
        border: 1px solid #3a3a55;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .stock-card .ticker { font-size: 1.25rem; font-weight: 700; color: #7dd3fc; }
    .stock-card .name { font-size: 0.9rem; color: #a0a0b0; margin-bottom: 8px; }
    .stock-card .metrics { display: flex; flex-wrap: wrap; gap: 10px 16px; font-size: 0.9rem; }
    .stock-card .metric span { color: #94a3b8; }
    .positive { color: #4ade80; }
    .negative { color: #f87171; }
    h1 { font-size: 1.6rem !important; }
    @media (max-width: 640px) {
        h1 { font-size: 1.35rem !important; }
        .stCaption { font-size: 0.8rem; }
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=3600 * 6)
def get_sp500_tickers():
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        df = tables[0]
        tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
        return sorted(tickers)
    except Exception:
        return [
            "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "UNH", "JPM",
            "V", "XOM", "LLY", "AVGO", "MA", "JNJ", "PG", "HD", "MRK", "COST",
            "ABBV", "CVX", "PEP", "KO", "WMT", "BAC", "CRM", "TMO", "MCD", "CSCO",
            "ACN", "LIN", "ABT", "DHR", "WFC", "TXN", "NEE", "PM", "ORCL", "IBM",
            "QCOM", "AMD", "INTC", "AMGN", "HON", "UPS", "RTX", "CAT", "GE", "BA",
        ]


@st.cache_data(ttl=3600 * 4)
def download_prices(tickers, period="1y"):
    data = yf.download(
        tickers,
        period=period,
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False,
    )
    return data


def compute_technicals(close: pd.Series) -> dict:
    if close is None or len(close) < 50:
        return {}
    close = close.dropna()
    if len(close) < 50:
        return {}

    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean() if len(close) >= 200 else pd.Series(dtype=float)

    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    ret_1m = (close.iloc[-1] / close.iloc[-21] - 1) * 100 if len(close) >= 21 else np.nan
    ret_3m = (close.iloc[-1] / close.iloc[-63] - 1) * 100 if len(close) >= 63 else np.nan
    ret_6m = (close.iloc[-1] / close.iloc[-126] - 1) * 100 if len(close) >= 126 else np.nan

    low_20 = close.rolling(20).min().iloc[-1]
    dist_to_support_20 = (close.iloc[-1] / low_20 - 1) * 100 if low_20 > 0 else np.nan

    low_52w = close.rolling(min(252, len(close))).min().iloc[-1]
    dist_to_52w_low = (close.iloc[-1] / low_52w - 1) * 100 if low_52w > 0 else np.nan

    current = close.iloc[-1]
    above_sma50 = current > sma50.iloc[-1] if not np.isnan(sma50.iloc[-1]) else False
    above_sma200 = current > sma200.iloc[-1] if len(sma200) and not np.isnan(sma200.iloc[-1]) else False

    return {
        "price": round(current, 2),
        "rsi": round(rsi.iloc[-1], 1) if not np.isnan(rsi.iloc[-1]) else None,
        "ret_1m": round(ret_1m, 1) if not np.isnan(ret_1m) else None,
        "ret_3m": round(ret_3m, 1) if not np.isnan(ret_3m) else None,
        "ret_6m": round(ret_6m, 1) if not np.isnan(ret_6m) else None,
        "dist_support_20": round(dist_to_support_20, 1) if not np.isnan(dist_to_support_20) else None,
        "dist_52w_low": round(dist_to_52w_low, 1) if not np.isnan(dist_to_52w_low) else None,
        "above_sma50": above_sma50,
        "above_sma200": above_sma200,
    }


@st.cache_data(ttl=3600 * 6)
def get_fundamentals_and_recs(ticker: str) -> dict:
    try:
        t = yf.Ticker(ticker)
        info = t.info or {}

        fcf = info.get("freeCashflow")
        mcap = info.get("marketCap")
        fcf_yield = (fcf / mcap * 100) if fcf and mcap and mcap > 0 else None

        rec_score = None
        rec_label = None
        try:
            recs = t.recommendations
            if recs is not None and not recs.empty:
                last = recs.iloc[-1]
                strong_buy = last.get("strongBuy", 0) or 0
                buy = last.get("buy", 0) or 0
                hold = last.get("hold", 0) or 0
                sell = last.get("sell", 0) or 0
                strong_sell = last.get("strongSell", 0) or 0
                total = strong_buy + buy + hold + sell + strong_sell
                if total > 0:
                    rec_score = (strong_buy * 5 + buy * 4 + hold * 3 + sell * 2 + strong_sell * 1) / total
                    if rec_score >= 4.0:
                        rec_label = "Strong Buy"
                    elif rec_score >= 3.5:
                        rec_label = "Buy"
                    elif rec_score >= 2.5:
                        rec_label = "Hold"
                    else:
                        rec_label = "Sell"
        except Exception:
            pass

        target_mean = info.get("targetMeanPrice")
        current = info.get("currentPrice") or info.get("regularMarketPrice")
        upside = (target_mean / current - 1) * 100 if target_mean and current and current > 0 else None

        return {
            "fcf": fcf,
            "market_cap": mcap,
            "fcf_yield": round(fcf_yield, 2) if fcf_yield is not None else None,
            "rec_score": round(rec_score, 2) if rec_score is not None else None,
            "rec_label": rec_label,
            "upside": round(upside, 1) if upside is not None else None,
            "sector": info.get("sector"),
            "pe": info.get("trailingPE") or info.get("forwardPE"),
            "name": info.get("shortName") or info.get("longName") or ticker,
        }
    except Exception:
        return {}


def screen_stocks(
    tickers,
    min_ret_1m=0.0,
    min_ret_3m=0.0,
    max_rsi=70.0,
    min_rsi=40.0,
    max_dist_support=8.0,
    require_above_sma50=True,
    require_above_sma200=False,
    min_rec_score=3.5,
    min_fcf_yield=None,
    max_stocks=60,
):
    results = []
    progress = st.progress(0)
    status = st.empty()

    batch_size = 40
    all_tech = {}

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        status.text(f"Kurse laden… {min(i + batch_size, len(tickers))}/{len(tickers)}")
        try:
            data = download_prices(batch, period="1y")
            for t in batch:
                try:
                    if len(batch) == 1:
                        close = data["Close"] if "Close" in data.columns else data.iloc[:, 0]
                    else:
                        if t in data.columns.get_level_values(0):
                            close = data[t]["Close"]
                        else:
                            continue
                    tech = compute_technicals(close)
                    if tech:
                        all_tech[t] = tech
                except Exception:
                    continue
        except Exception:
            continue
        progress.progress(min((i + batch_size) / len(tickers) * 0.55, 0.55))

    candidates = list(all_tech.keys())
    for idx, t in enumerate(candidates):
        status.text(f"Fundamentals prüfen… {idx + 1}/{len(candidates)}")
        tech = all_tech[t]
        fund = get_fundamentals_and_recs(t)

        if tech.get("ret_1m") is None or tech["ret_1m"] < min_ret_1m:
            continue
        if tech.get("ret_3m") is None or tech["ret_3m"] < min_ret_3m:
            continue
        if tech.get("rsi") is None or not (min_rsi <= tech["rsi"] <= max_rsi):
            continue
        if tech.get("dist_support_20") is None or tech["dist_support_20"] > max_dist_support:
            continue
        if require_above_sma50 and not tech.get("above_sma50"):
            continue
        if require_above_sma200 and not tech.get("above_sma200"):
            continue
        if fund.get("rec_score") is not None and fund["rec_score"] < min_rec_score:
            continue
        if min_fcf_yield is not None and (fund.get("fcf_yield") is None or fund["fcf_yield"] < min_fcf_yield):
            continue

        results.append({
            "Ticker": t,
            "Name": fund.get("name", t),
            "Kurs": tech.get("price"),
            "1M %": tech.get("ret_1m"),
            "3M %": tech.get("ret_3m"),
            "6M %": tech.get("ret_6m"),
            "RSI": tech.get("rsi"),
            "Dist. Support %": tech.get("dist_support_20"),
            "Dist. 52W-Tief %": tech.get("dist_52w_low"),
            "Über SMA50": "✓" if tech.get("above_sma50") else "",
            "Über SMA200": "✓" if tech.get("above_sma200") else "",
            "FCF Yield %": fund.get("fcf_yield"),
            "FCF (Mio)": round(fund["fcf"] / 1e6, 1) if fund.get("fcf") else None,
            "Market Cap (Mrd)": round(fund["market_cap"] / 1e9, 2) if fund.get("market_cap") else None,
            "Rec Score": fund.get("rec_score"),
            "Empfehlung": fund.get("rec_label"),
            "Upside %": fund.get("upside"),
            "Sektor": fund.get("sector"),
            "PE": round(fund["pe"], 1) if fund.get("pe") else None,
        })

        if len(results) >= max_stocks:
            break
        progress.progress(0.55 + 0.45 * (idx + 1) / max(len(candidates), 1))

    progress.empty()
    status.empty()

    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values(
            by=["FCF Yield %", "3M %", "Rec Score"],
            ascending=[False, False, False],
            na_position="last",
        ).reset_index(drop=True)
    return df


def render_stock_cards(df: pd.DataFrame):
    for _, row in df.iterrows():
        ret3 = row.get("3M %")
        ret_class = "positive" if ret3 is not None and ret3 >= 0 else "negative"
        fcf = row.get("FCF Yield %")
        fcf_str = f"{fcf:.1f}%" if fcf is not None else "–"
        upside = row.get("Upside %")
        upside_str = f"+{upside:.0f}%" if upside is not None and upside > 0 else (f"{upside:.0f}%" if upside is not None else "–")

        st.markdown(f"""
        <div class="stock-card">
            <div class="ticker">{row['Ticker']} <span style="font-size:0.9rem;color:#94a3b8;font-weight:400;">· {row.get('Kurs', '–')}</span></div>
            <div class="name">{row.get('Name', '')}</div>
            <div class="metrics">
                <div><span>3M</span> <b class="{ret_class}">{ret3 if ret3 is not None else '–'}%</b></div>
                <div><span>RSI</span> <b>{row.get('RSI', '–')}</b></div>
                <div><span>Support</span> <b>{row.get('Dist. Support %', '–')}%</b></div>
                <div><span>FCF Yield</span> <b>{fcf_str}</b></div>
                <div><span>Empf.</span> <b>{row.get('Empfehlung', '–')}</b></div>
                <div><span>Upside</span> <b>{upside_str}</b></div>
            </div>
        </div>
        """, unsafe_allow_html=True)


st.title("📈 Stock Screener")
st.caption("Momentum · Support · Kaufempfehlungen · Free Cashflow  ·  Optimiert für Smartphone")

with st.sidebar:
    st.header("⚙️ Filter")

    with st.expander("Momentum", expanded=True):
        min_ret_1m = st.slider("Min. 1M Performance %", -20.0, 30.0, 0.0, 0.5)
        min_ret_3m = st.slider("Min. 3M Performance %", -30.0, 50.0, 2.0, 0.5)
        rsi_range = st.slider("RSI Bereich", 10, 90, (40, 68))

    with st.expander("Support / Trend", expanded=True):
        max_dist_support = st.slider("Max. Abstand 20-Tage-Tief %", 1.0, 25.0, 7.0, 0.5)
        require_sma50 = st.checkbox("Über SMA50", value=True)
        require_sma200 = st.checkbox("Über SMA200", value=False)

    with st.expander("Empfehlung & FCF", expanded=True):
        min_rec = st.slider("Min. Analysten-Score", 1.0, 5.0, 3.5, 0.1,
                            help="1 = Sell … 5 = Strong Buy")
        min_fcf = st.number_input("Min. FCF-Yield % (optional)", value=None, step=0.5, format="%.1f")

    with st.expander("Universum", expanded=False):
        use_sp500 = st.checkbox("S&P 500", value=True)
        custom_tickers = st.text_area("Eigene Ticker (kommagetrennt)", height=70,
                                      placeholder="AAPL, MSFT, NVDA")
        max_results = st.slider("Max. Ergebnisse", 15, 100, 40)

    run_btn = st.button("🔍 Screener starten", type="primary", use_container_width=True)

    st.markdown("---")
    st.caption("📱 **Smartphone-Tipp**\n\n"
               "1. App auf Streamlit Cloud deployen\n"
               "2. Im Safari/Chrome öffnen\n"
               "3. „Zum Homescreen hinzufügen“")

view_mode = st.radio(
    "Ansicht",
    ["Karten (Handy)", "Tabelle"],
    horizontal=True,
    index=0,
    label_visibility="collapsed",
)

if run_btn:
    if custom_tickers.strip():
        tickers = [t.strip().upper().replace(".", "-") for t in custom_tickers.split(",") if t.strip()]
    elif use_sp500:
        with st.spinner("S&P 500 Liste laden…"):
            tickers = get_sp500_tickers()
    else:
        st.warning("Bitte S&P 500 aktivieren oder eigene Ticker eingeben.")
        st.stop()

    st.info(f"Scanne {len(tickers)} Aktien… (1–3 Min.)")

    df = screen_stocks(
        tickers=tickers,
        min_ret_1m=min_ret_1m,
        min_ret_3m=min_ret_3m,
        max_rsi=rsi_range[1],
        min_rsi=rsi_range[0],
        max_dist_support=max_dist_support,
        require_above_sma50=require_sma50,
        require_above_sma200=require_sma200,
        min_rec_score=min_rec,
        min_fcf_yield=min_fcf,
        max_stocks=max_results,
    )

    if df.empty:
        st.warning("Keine Treffer. Filter etwas lockern.")
    else:
        st.success(f"**{len(df)} Aktien** gefunden · sortiert nach FCF-Yield")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Treffer", len(df))
        avg_fcf = df["FCF Yield %"].mean()
        c2.metric("Ø FCF Yield", f"{avg_fcf:.1f}%" if pd.notna(avg_fcf) else "–")
        avg_3m = df["3M %"].mean()
        c3.metric("Ø 3M Perf.", f"{avg_3m:.1f}%" if pd.notna(avg_3m) else "–")
        buy_count = df["Empfehlung"].str.contains("Buy", na=False).sum()
        c4.metric("Buy-Empf.", int(buy_count))

        st.markdown("")

        if view_mode.startswith("Karten"):
            render_stock_cards(df)
        else:
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                height=min(600, 50 + len(df) * 38),
            )

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 CSV herunterladen",
            csv,
            file_name=f"screener_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
else:
    st.markdown("""
    ### So nutzt du die App auf dem Smartphone

    **Variante A – Schnell (lokal)**  
    1. App auf dem PC starten: `streamlit run stock_screener_app.py`  
    2. Im gleichen WLAN auf dem Handy die angezeigte Netzwerk-Adresse öffnen  

    **Variante B – Immer verfügbar (empfohlen)**  
    1. Kostenlos auf [Streamlit Community Cloud](https://streamlit.io/cloud) deployen  
    2. Link im Smartphone-Browser öffnen  
    3. **Zum Homescreen hinzufügen**
    """)

st.sidebar.markdown(f"---\nStand: {datetime.now().strftime('%d.%m.%Y %H:%M')}")
