from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import time
import traceback
import requests
import pandas as pd
import pandas_ta as ta
from snscrape.modules.twitter import TwitterSearchScraper
from textblob import TextBlob
import joblib
from datetime import datetime, timedelta
import pytz

# --- API Keys ---
ALPHA_VANTAGE_KEY = "5ZUSBWBMUBB6T9GR"
NEWSAPI_KEY = "e57b29a1005946ac94316698b31a8ccc"

# --- Timezone Bogotá ---
BOGOTA_TZ = pytz.timezone("America/Bogota")

app = FastAPI(title="Price Predictor API")

# ---------- Schemas ----------
class MarketDataRequest(BaseModel):
    symbol: str
    interval: str  # "1h", "4h", "1d"

class SentimentRequest(BaseModel):
    symbol: str

class PredictRequest(BaseModel):
    features: dict
    interval: str | None = None  # <-- AHORA OPCIONAL

# ---------- Carga modelo / scaler ----------
MODEL_PATH = os.path.join("model", "price_model.joblib")
if not os.path.isfile(MODEL_PATH):
    raise RuntimeError(f"Model not found at {MODEL_PATH}")
model = joblib.load(MODEL_PATH)

SCALER_PATH = os.path.join("model", "scaler.joblib")
scaler = joblib.load(SCALER_PATH) if os.path.isfile(SCALER_PATH) else None

# ---------- Helpers ----------
def _to_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.replace(",", "", regex=False)
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def _rename_av_columns(raw_df: pd.DataFrame, is_crypto: bool) -> pd.DataFrame:
    """
    AV stocks: '1. open','2. high','3. low','4. close','5. volume'
    AV crypto: '1a. open (USD)', '2a. high (USD)', '4a. close (USD)', '5. volume'
    Nos quedamos con USD y mapeamos a Open/High/Low/Close/Volume.
    """
    cols = {}
    for c in raw_df.columns:
        cl = c.lower()
        if is_crypto:
            if "open" in cl and "(usd)" in cl:
                cols[c] = "Open"
            elif "high" in cl and "(usd)" in cl:
                cols[c] = "High"
            elif "low" in cl and "(usd)" in cl:
                cols[c] = "Low"
            elif "close" in cl and "(usd)" in cl:
                cols[c] = "Close"
            elif "volume" in cl:
                cols[c] = "Volume"
        else:
            if cl.endswith("open") or cl.endswith("1. open"):
                cols[c] = "Open"
            elif cl.endswith("high") or cl.endswith("2. high"):
                cols[c] = "High"
            elif cl.endswith("low") or cl.endswith("3. low"):
                cols[c] = "Low"
            elif cl.endswith("close") or cl.endswith("4. close"):
                cols[c] = "Close"
            elif "volume" in cl:
                cols[c] = "Volume"
    df = raw_df.rename(columns=cols)
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep]
    if "Volume" not in df.columns:
        df["Volume"] = 0
    return df

def fetch_market_data_alpha(symbol: str) -> pd.DataFrame:
    base, market = symbol, None
    is_crypto = False
    if "-" in symbol:
        base, market = symbol.split("-")
        is_crypto = True

    params = {"apikey": ALPHA_VANTAGE_KEY}
    url = "https://www.alphavantage.co/query"
    if is_crypto and market:
        params.update({"function": "DIGITAL_CURRENCY_DAILY", "symbol": base, "market": market})
        ts_key = "Time Series (Digital Currency Daily)"
    else:
        params.update({"function": "TIME_SERIES_DAILY", "symbol": symbol, "outputsize": "compact"})
        ts_key = "Time Series (Daily)"

    resp = requests.get(url, params=params, timeout=15)
    data = resp.json()
    ts = data.get(ts_key)
    if not ts:
        raise HTTPException(status_code=404, detail=f"No market data for {symbol}")

    raw_df = pd.DataFrame.from_dict(ts, orient="index")
    raw_df.index = pd.to_datetime(raw_df.index)
    raw_df.sort_index(inplace=True)

    df = _rename_av_columns(raw_df, is_crypto=is_crypto)
    df = _to_numeric_df(df)

    for col in ["Open", "High", "Low", "Close"]:
        if col not in df.columns:
            raise HTTPException(status_code=500, detail=f"Missing {col} in {symbol} data")
    if df["Close"].dropna().empty:
        raise HTTPException(status_code=404, detail=f"No usable Close data for {symbol}")

    return df

def fetch_market_data(symbol: str, period_days: int, interval: str) -> pd.DataFrame:
    # Intento yfinance primero (si no hay rate limit)
    import yfinance as yf
    for i in range(3):
        try:
            df = yf.download(symbol, period=f"{period_days}d", interval=interval, progress=False)
            if not df.empty:
                if hasattr(df.columns, "nlevels") and df.columns.nlevels > 1:
                    df.columns = df.columns.get_level_values(1)
                df = _to_numeric_df(df.copy())
                df.sort_index(inplace=True)
                return df
        except Exception:
            time.sleep(3)
    # Fallback Alpha Vantage
    return fetch_market_data_alpha(symbol)

# ---------- Endpoints ----------
@app.post("/get_market_data")
def get_market_data(req: MarketDataRequest):
    try:
        df = fetch_market_data(req.symbol, 7, req.interval)
        if df.empty:
            raise HTTPException(status_code=404, detail="No market data found")

        df = _to_numeric_df(df)

        df["EMA21"] = ta.ema(df["Close"], length=21)
        df["EMA50"] = ta.ema(df["Close"], length=50)
        df["RSI14"] = ta.rsi(df["Close"], length=14)
        macd = ta.macd(df["Close"])
        df["MACD"] = macd.get("MACD_12_26_9", macd.iloc[:, 0])

        records = df.dropna().tail(5).reset_index().to_dict("records")
        return {"ohlcv_indicators": records}
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/get_sentiment")
def get_sentiment(req: SentimentRequest):
    try:
        tweets = [t.content for i, t in enumerate(TwitterSearchScraper(f"{req.symbol} lang:en").get_items()) if i < 100]
        if tweets:
            avg_pol = sum(TextBlob(t).sentiment.polarity for t in tweets) / len(tweets)
            return {"polarity": avg_pol, "resumen": f"Analizados {len(tweets)} tweets"}
    except:
        pass
    articles = requests.get(
        "https://newsapi.org/v2/everything",
        params={"q": req.symbol, "language": "en", "pageSize": 20, "apiKey": NEWSAPI_KEY},
        timeout=10,
    ).json().get("articles", [])
    texts = [a["title"] + ". " + (a.get("description") or "") for a in articles if a.get("title")]
    if texts:
        avg_pol = sum(TextBlob(t).sentiment.polarity for t in texts) / len(texts)
        return {"polarity": avg_pol, "resumen": f"Analizados {len(texts)} noticias"}
    return {"polarity": 0.0, "resumen": "Sentimiento no disponible"}

@app.post("/predict_price")
def predict_price(req: PredictRequest):
    try:
        cols = ["Close", "EMA21", "EMA50", "RSI14", "MACD"]
        X_df = pd.DataFrame([req.features])[cols]

        # Escala si hay scaler
        X_in = scaler.transform(X_df) if scaler is not None else X_df

        # Predicción del modelo (fallback simple si falla o <= 0)
        try:
            y = float(model.predict(X_in)[0])
        except Exception:
            y = 0.0

        close = float(req.features.get("Close", 0))
        if not y or y <= 0:
            # Fallback muy simple con RSI
            rsi = float(req.features.get("RSI14", 50))
            y = close * (1 + (rsi - 50) / 1000.0)

        # Decidir dirección: si el objetivo está por debajo del cierre → put
        position = "put" if y < close else "call"

        # Parámetros de gestión de riesgo (puedes ajustar)
        tp_pct = 0.02   # 2% objetivo
        sl_pct = 0.02   # 2% stop

        entry = close   # usar el precio de cierre como “entrada” operativa

        if position == "call":
            take_profit = entry * (1 + tp_pct)
            stop_loss   = entry * (1 - sl_pct)
        else:  # put
            take_profit = entry * (1 - tp_pct)  # TP por debajo en cortos
            stop_loss   = entry * (1 + sl_pct)  # SL por encima en cortos

        # Confianza (simple): distancia entre predicción y entrada
        # cuanto mayor la separación relativa, mayor la “confianza”
        sep = abs(y - entry) / entry if entry > 0 else 0.0
        confidence_score = max(0.5, min(0.95, 0.5 + 5 * sep))  # acota 0.5–0.95
        confidence_label = (
            "Alta" if confidence_score >= 0.85 else
            "Media" if confidence_score >= 0.7 else
            "Baja"
        )

        return {
            "target_price": round(y, 6),
            "stop_loss": round(stop_loss, 6),
            "take_profit": round(take_profit, 6),
            "position": position,
            "confidence_score": round(confidence_score, 2),
            "confidence_label": confidence_label
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/")
def root():
    return {"status": "API running"}
