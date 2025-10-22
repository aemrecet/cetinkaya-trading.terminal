import yaml, streamlit as st, pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from data_fetcher import fetch_history
from model_trainer import make_features, load_ensemble, train_symbol, predict_proba_ensemble
from portfolio_backtest import backtest_equal

st.set_page_config(layout="wide", page_title="Mini‑Terminal LITE (Yahoo‑only)")

css_path = Path("assets/style.css")
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.markdown("<h1>Mini‑Terminal LITE <small style='color:#7F9BB3'>— Yahoo only</small></h1>", unsafe_allow_html=True)
st.caption("Sadece Yahoo Finance. Haber/kripto yok. Hızlı, sağlam ve anlaşılır.")

with open("config.yaml","r",encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

tabs = st.tabs(["Keşfet & Grafik","Yapay Zeka Tahmin","Portföy Backtest"])

# ---------- Keşfet & Grafik ----------
with tabs[0]:
    st.subheader("Keşfet & Grafik")
    symbols_default = ["SPY","AAPL","MSFT","NVDA","THYAO.IS","GARAN.IS","BIST:THYAO"]
    sym = st.selectbox("Sembol", symbols_default, index=0, key="exp_symbol")
    start = st.date_input("Başlangıç", pd.Timestamp(cfg['data']['start_date']), key="exp_start")
    df = fetch_history(sym, start=start)
    if df is None or df.empty:
        st.error("Veri bulunamadı (Yahoo erişimi veya sembol). Başka bir sembol dene.")
    else:
        st.success(f"{sym} → {len(df)} bar")
        fig = go.Figure(data=[go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'])])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df.tail(10))

# ---------- Yapay Zeka Tahmin ----------
with tabs[1]:
    st.subheader("Yapay Zeka Tahmin (sadece fiyat)")
    sym = st.selectbox("Sembol (tahmin)", ["SPY","AAPL","MSFT","NVDA","THYAO.IS"], index=0, key="pred_symbol")
    start = st.date_input("Başlangıç", pd.Timestamp(cfg['data']['start_date']), key="pred_start")
    df = fetch_history(sym, start=start)
    cols = st.columns([3,1])
    with cols[1]:
        if st.button("Hızlı Eğitim", key="quick_train"):
            try:
                path = train_symbol(sym, cfg, df)
                st.success(f"Model kaydedildi: {path}")
            except Exception as e:
                st.error(f"Eğitim hatası: {e}")
    models = load_ensemble()
    if not models:
        st.info("Henüz model yok. Sağda **Hızlı Eğitim** düğmesine bas.")
    else:
        feat = make_features(df)
        try:
            X = feat[cfg['model']['features']].iloc[-1:]
        except Exception as e:
            st.error(f"Özellikler hazırlanamadı: {e}")
            X = None
        p = predict_proba_ensemble(models, X) if X is not None else None
        if p is None:
            st.warning("Tahmin üretilemedi.")
        else:
            label = "YUKARI" if p >= 0.5 else "AŞAĞI"
            st.metric("Tahmin", label, delta=f"Güven: {p:.2f}")
            st.caption("Not: Yalnızca fiyattan öğrenir; yatırım tavsiyesi değildir.")

# ---------- Portföy Backtest ----------
with tabs[2]:
    st.subheader("Portföy Backtest (eşit ağırlık)")
    picks = st.multiselect("Semboller", ["SPY","AAPL","MSFT","NVDA","QQQ","DIA","IWM","GLD","TLT","THYAO.IS","GARAN.IS"], default=["SPY","AAPL","MSFT"], key="bt_picks")
    start = st.date_input("Başlangıç", pd.Timestamp("2020-01-01"), key="bt_start")
    if st.button("Backtest Çalıştır", key="bt_run"):
        rets = []
        for s in picks:
            df = fetch_history(s, start=start)
            if df is None or df.empty:
                continue
            rets.append(df['Close'].pct_change().rename(s))
        if not rets:
            st.error("Semboller için veri alınamadı.")
        else:
            R = pd.concat(rets, axis=1).dropna()
            eq, w = backtest_equal(R, rebalance='monthly', fee_bp=10, slippage_bp=5)
            st.line_chart(eq.rename("Portföy (Equal Weight)"))
            st.write("Son ağırlıklar:", w)
