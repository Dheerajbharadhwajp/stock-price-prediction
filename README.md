# Stock Price Prediction

A Flask web app that forecasts a stock's next 5 trading days using a CNN + LSTM
ensemble model (with a Transformer trained side-by-side for comparison), and
plots the forecast against the stock's historical price.

## How it works

- Pick a ticker from the dropdown and submit.
- The server downloads ~2 years of daily OHLCV history (Yahoo Finance, with a
  NASDAQ fallback if Yahoo is rate-limited).
- Two models are trained per request, on the identical data split:
  - **CNN+LSTM ensemble** (primary): a Conv1D branch (short-term local
    patterns) and an LSTM branch (longer-term dependencies) run over the same
    60-day input window and are concatenated into a shared dense head.
  - **Transformer** (comparison baseline): a single self-attention encoder
    block over the same window, so its out-of-sample RMSE/MAE are directly
    comparable to the ensemble's.
- Both are evaluated on a held-out, chronologically later test split, so the
  reported RMSE/MAE reflect genuine out-of-sample accuracy rather than
  training-set fit.
- The next 5 trading days are forecast recursively by both models, with a 95%
  confidence band (widening with the forecast horizon) built from the
  held-out residual error.
- A "recent accuracy" table shows the last 10 held-out days' actual close
  next to what each model predicted for that day, so accuracy is visible
  day-by-day rather than as a single RMSE number.
- Recent news headlines for the ticker (via Yahoo Finance) are scored with
  VADER sentiment analysis and shown as context - informational only, not
  fed into the forecasting model.
- The chart defaults to a 3-month zoomed-in view with 1M/3M/6M/1Y/All range
  toggles.
- Training runs on a background thread; the browser polls for the result so
  the UI can show a loading state instead of blocking on a single request.

## Project structure

```
app.py                   Flask routes, data download/caching, news sentiment, async job queue
model_utils.py            CNN+LSTM ensemble + Transformer models, training, forecasting
Templates/index.html      UI: ticker dropdown, chart with zoom, forecast/comparison tables, news
Static/style.css          Styling
tests/test_model_utils.py Unit tests for the model pipeline (synthetic data)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

Then open `http://127.0.0.1:5000`.

## Test

```bash
pytest tests/
```

## Notes

- This is a local/single-process app: the in-memory job queue and history
  cache won't survive a restart and won't scale across multiple worker
  processes. Fine for local use; would need a real queue (Celery/RQ) and a
  shared cache (Redis) to run behind multiple workers.
- Forecasts only predict the closing price; Open/High/Low/Volume are held at
  their last known values during the recursive multi-day forecast, since
  those aren't independently predicted.
- Not financial advice — this is a modeling exercise, not a trading signal.
