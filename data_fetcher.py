import yfinance as yf
import pandas as pd

def _yf_symbol(sym: str) -> str:
    s = (sym or "").strip().upper()
    if s.startswith("BIST:"):
        s = s.split("BIST:")[1] + ".IS"
    if s.endswith(".IS") or s.isupper():
        return s
    return s

def fetch_history(symbol, start='2018-01-01', end=None, interval='1d'):
    ys = _yf_symbol(symbol)
    try:
        df = yf.download(ys, start=start, end=end, interval=interval, progress=False, threads=False, auto_adjust=False)
        if df is not None and not df.empty:
            df.index = pd.to_datetime(df.index)
            return df.rename(columns={'Adj Close':'AdjClose'})
    except Exception:
        pass
    return pd.DataFrame()
