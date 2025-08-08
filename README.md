# Price Predictor API

This is a FastAPI-based microservice providing three endpoints:

1. **/get_market_data**: Fetches OHLCV and calculates technical indicators.
2. **/get_sentiment**: Scrapes tweets and returns average sentiment.
3. **/predict_price**: Predicts future price using a pre-trained model.

## Usage

1. Place your pre-trained model at `model/price_model.joblib`.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run the server:
   ```
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```
