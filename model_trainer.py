import os, joblib, numpy as np, pandas as pd
USE_LGB = True
try:
    import lightgbm as lgb
except Exception:
    USE_LGB = False
    from sklearn.ensemble import GradientBoostingClassifier

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if df is None or df.empty:
        return pd.DataFrame()
    df["return"] = df["Close"].pct_change()
    df["ma5"] = df["Close"].rolling(5).mean()
    df["ma10"] = df["Close"].rolling(10).mean()
    df["ma20"] = df["Close"].rolling(20).mean()
    df["vol21"] = df["return"].rolling(21).std()
    df["mom5"] = df["Close"].pct_change(5)
    df = df.dropna()
    return df

def _features_and_target(df: pd.DataFrame):
    feat = make_features(df)
    if feat.empty:
        return pd.DataFrame(), pd.Series(dtype=int)
    tgt = (feat["Close"].pct_change().shift(-1) > 0).astype(int)
    feat = feat.dropna()
    y = tgt.loc[feat.index]
    X = feat[["return","ma5","ma10","ma20","vol21","mom5"]].replace([np.inf,-np.inf], np.nan).dropna()
    y = y.loc[X.index]
    return X, y

def train_symbol(symbol: str, cfg: dict, df_price: pd.DataFrame):
    X, y = _features_and_target(df_price)
    if X.empty or y.empty or len(np.unique(y)) < 2:
        raise RuntimeError("Eğitim için yeterli veri yok.")
    model_path = os.path.join(MODEL_DIR, f"model_{symbol.replace('/','_')}.pkl")
    if USE_LGB:
        params = cfg["model"]["lgb_params"]
        dtrain = lgb.Dataset(X, label=y)
        model = lgb.train(params, dtrain, num_boost_round=cfg["model"]["num_boost_round"])
    else:
        from sklearn.ensemble import GradientBoostingClassifier
        model = GradientBoostingClassifier(random_state=42).fit(X, y)
    joblib.dump(model, model_path)
    return model_path

def load_ensemble():
    if not os.path.isdir(MODEL_DIR):
        return []
    models = []
    for fn in os.listdir(MODEL_DIR):
        if fn.endswith(".pkl"):
            try:
                models.append(joblib.load(os.path.join(MODEL_DIR, fn)))
            except Exception:
                continue
    return models

def predict_proba_ensemble(models, X_row: pd.DataFrame):
    if not models or X_row is None or X_row.empty:
        return None
    preds = []
    for m in models:
        try:
            p = m.predict(X_row)
            p = float(p[0])
        except Exception:
            if hasattr(m, "predict_proba"):
                p = float(m.predict_proba(X_row)[0, 1])
            else:
                from math import exp
                s = float(m.decision_function(X_row)[0])
                p = 1/(1+np.exp(-s))
        preds.append(p)
    return float(np.mean(preds)) if preds else None
