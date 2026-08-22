import logging
import re
import threading
import time
import uuid

from flask import Flask, jsonify, render_template, request
import pandas as pd
import requests
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from model_utils import train_and_predict_model

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# VADER's polarity_scores is a pure function over its (immutable) lexicon, so
# one shared analyzer instance is safe to call from multiple request threads.
_SENTIMENT_ANALYZER = SentimentIntensityAnalyzer()

TICKER_RE = re.compile(r'^[A-Z]{1,6}(\.[A-Z]{1,3})?$')

# Large-cap, highly liquid tickers with a long, reliable trading history on
# both Yahoo Finance and NASDAQ - a safe "known good" set for the dropdown.
TICKER_CHOICES = [
    ('AAPL', 'Apple Inc.'),
    ('MSFT', 'Microsoft Corp.'),
    ('GOOGL', 'Alphabet Inc. (Class A)'),
    ('AMZN', 'Amazon.com Inc.'),
    ('NVDA', 'NVIDIA Corp.'),
    ('META', 'Meta Platforms Inc.'),
    ('TSLA', 'Tesla Inc.'),
    ('AVGO', 'Broadcom Inc.'),
    ('NFLX', 'Netflix Inc.'),
    ('AMD', 'Advanced Micro Devices Inc.'),
    ('INTC', 'Intel Corp.'),
    ('CRM', 'Salesforce Inc.'),
    ('ORCL', 'Oracle Corp.'),
    ('ADBE', 'Adobe Inc.'),
    ('IBM', 'IBM Corp.'),
    ('CSCO', 'Cisco Systems Inc.'),
    ('QCOM', 'Qualcomm Inc.'),
    ('JPM', 'JPMorgan Chase & Co.'),
    ('BAC', 'Bank of America Corp.'),
    ('WFC', 'Wells Fargo & Co.'),
    ('GS', 'Goldman Sachs Group Inc.'),
    ('V', 'Visa Inc.'),
    ('MA', 'Mastercard Inc.'),
    ('PYPL', 'PayPal Holdings Inc.'),
    ('DIS', 'Walt Disney Co.'),
    ('KO', 'Coca-Cola Co.'),
    ('PEP', 'PepsiCo Inc.'),
    ('WMT', 'Walmart Inc.'),
    ('COST', 'Costco Wholesale Corp.'),
    ('MCD', "McDonald's Corp."),
    ('NKE', 'Nike Inc.'),
    ('SBUX', 'Starbucks Corp.'),
    ('PFE', 'Pfizer Inc.'),
    ('JNJ', 'Johnson & Johnson'),
    ('UNH', 'UnitedHealth Group Inc.'),
    ('XOM', 'Exxon Mobil Corp.'),
    ('CVX', 'Chevron Corp.'),
    ('BA', 'Boeing Co.'),
    ('T', 'AT&T Inc.'),
    ('VZ', 'Verizon Communications Inc.'),
]

# Simple in-memory TTL cache for downloaded price history. Daily OHLCV data
# doesn't change intraday, so short-lived reuse avoids re-downloading the
# full 2y history on every request for a popular ticker.
_HISTORY_CACHE = {}
_HISTORY_TTL_SECONDS = 15 * 60

# In-memory job store backing the async predict flow. Training takes several
# seconds to a couple of minutes, so predictions run on a background thread
# while the browser polls /status/<job_id> instead of holding the request open.
_JOBS = {}
_JOBS_LOCK = threading.Lock()

# Keras/TensorFlow training is CPU-heavy; running several fits concurrently
# on a laptop just makes every one of them slower (and, under enough
# contention, more error-prone). One training run at a time, queued.
_TRAIN_LOCK = threading.Lock()


def _prepare_price_frame(frame):
    """Return the five market columns required by the forecast model."""
    frame = frame[['Close', 'Open', 'High', 'Low', 'Volume']].dropna()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    return frame


def _download_nasdaq_history(ticker):
    """Fetch U.S. equities from NASDAQ if Yahoo Finance is rate-limited."""
    if '.' in ticker:
        return pd.DataFrame()

    today = pd.Timestamp.now().date()
    start = today - pd.DateOffset(years=2)
    response = requests.get(
        f'https://api.nasdaq.com/api/quote/{ticker}/historical',
        params={
            'assetclass': 'stocks',
            'fromdate': start.strftime('%Y-%m-%d'),
            'todate': today.strftime('%Y-%m-%d'),
            'limit': 5000,
        },
        headers={'User-Agent': 'Mozilla/5.0'},
        timeout=20,
    )
    response.raise_for_status()
    rows = response.json().get('data', {}).get('tradesTable', {}).get('rows', [])
    if not rows:
        return pd.DataFrame()

    frame = pd.DataFrame(rows).rename(
        columns={'close': 'Close', 'open': 'Open', 'high': 'High', 'low': 'Low', 'volume': 'Volume'}
    )
    frame.index = pd.to_datetime(frame.pop('date'))
    for column in ['Close', 'Open', 'High', 'Low', 'Volume']:
        frame[column] = frame[column].str.replace(r'[$,]', '', regex=True).astype(float)
    return frame.sort_index()


def _download_yahoo_history(ticker, attempts=3, backoff_seconds=2):
    """Download from Yahoo Finance, retrying on the transient errors (rate
    limits, dropped connections, momentarily malformed responses) that
    yfinance surfaces as exceptions rather than an empty result."""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            frame = yf.download(ticker, period='2y', auto_adjust=True, progress=False)
            if not frame.empty:
                return frame
            last_error = None  # empty-but-no-exception: let the NASDAQ fallback try
            break
        except Exception as e:
            last_error = e
            logger.warning(
                "Yahoo Finance download failed for %s (attempt %d/%d): %s",
                ticker, attempt, attempts, e,
            )
            if attempt < attempts:
                time.sleep(backoff_seconds * attempt)
    if last_error is not None:
        logger.warning("Yahoo Finance exhausted retries for %s, falling back to NASDAQ", ticker)
    return pd.DataFrame()


def download_stock_history(ticker):
    """Download two years of history, with a NASDAQ fallback for U.S. stocks.

    Results are cached in-memory for a short TTL so repeated predictions for
    the same ticker don't all re-download the full history.
    """
    cached = _HISTORY_CACHE.get(ticker)
    if cached is not None:
        fetched_at, frame = cached
        if time.time() - fetched_at < _HISTORY_TTL_SECONDS:
            return frame

    yahoo_frame = _download_yahoo_history(ticker)
    if not yahoo_frame.empty:
        yahoo_frame = _prepare_price_frame(yahoo_frame)
    if len(yahoo_frame) > 60:
        _HISTORY_CACHE[ticker] = (time.time(), yahoo_frame)
        return yahoo_frame

    try:
        nasdaq_frame = _download_nasdaq_history(ticker)
    except Exception as e:
        logger.warning("NASDAQ fallback failed for %s: %s", ticker, e)
        nasdaq_frame = pd.DataFrame()
    if not nasdaq_frame.empty:
        nasdaq_frame = _prepare_price_frame(nasdaq_frame)
    if not nasdaq_frame.empty:
        _HISTORY_CACHE[ticker] = (time.time(), nasdaq_frame)
    return nasdaq_frame


def _sentiment_label(compound_score):
    if compound_score >= 0.05:
        return 'positive'
    if compound_score <= -0.05:
        return 'negative'
    return 'neutral'


def fetch_news_sentiment(ticker, limit=6):
    """Recent headlines for the ticker (via yfinance) scored with VADER.

    News/sentiment is informational context only - it is not fed into the
    forecasting model. Best-effort: returns an empty result rather than
    failing the whole prediction if Yahoo has no news or the request fails.
    """
    try:
        raw_items = yf.Ticker(ticker).news or []
    except Exception as e:
        logger.warning("News fetch failed for %s: %s", ticker, e)
        return {'articles': [], 'overall_score': None, 'overall_label': None}

    articles = []
    for item in raw_items[:limit]:
        content = item.get('content', item)  # tolerate older/newer yfinance shapes
        title = content.get('title')
        if not title:
            continue

        provider = content.get('provider') or {}
        url = (content.get('canonicalUrl') or content.get('clickThroughUrl') or {}).get('url')
        pub_date = content.get('pubDate')
        published = None
        if pub_date:
            try:
                published = pd.to_datetime(pub_date).strftime('%b %d, %Y')
            except (ValueError, TypeError):
                published = None

        score = _SENTIMENT_ANALYZER.polarity_scores(title)['compound']
        articles.append({
            'title': title,
            'publisher': provider.get('displayName') or 'Unknown source',
            'url': url,
            'published': published,
            'score': round(score, 3),
            'label': _sentiment_label(score),
        })

    overall_score = round(sum(a['score'] for a in articles) / len(articles), 3) if articles else None
    overall_label = _sentiment_label(overall_score) if overall_score is not None else None

    return {'articles': articles, 'overall_score': overall_score, 'overall_label': overall_label}


def _run_prediction_job(job_id, ticker):
    try:
        df = download_stock_history(ticker)
        if len(df) <= 60:
            raise ValueError(
                "No sufficient price history was returned. Please verify the "
                "ticker and try again shortly."
            )
        with _TRAIN_LOCK:
            result = train_and_predict_model(df.values, forecast_days=5)
        forecast_dates = pd.bdate_range(
            start=df.index[-1] + pd.offsets.BDay(1), periods=5
        )

        transformer = result.get('transformer')

        # Recent held-out days: actual close vs. what each model predicted,
        # so accuracy is visible day-by-day rather than only as one RMSE number.
        recent_actual = result['test_actual']
        recent_predicted = result['test_predicted']
        recent_offset = result['test_size'] - len(recent_actual)
        recent_start_row = result['test_start_row'] + recent_offset
        recent_dates = df.index[recent_start_row:recent_start_row + len(recent_actual)]
        transformer_recent_predicted = transformer['test_predicted'] if transformer else [None] * len(recent_actual)
        recent_comparison = [
            {
                'date': date.strftime('%a, %b %d'),
                'actual': actual,
                'ensemble_predicted': predicted,
                'transformer_predicted': t_predicted,
            }
            for date, actual, predicted, t_predicted in zip(
                recent_dates, recent_actual, recent_predicted, transformer_recent_predicted
            )
        ]

        news = fetch_news_sentiment(ticker)

        prediction = {
            'ticker': ticker,
            'forecasts': [
                {'date': date.strftime('%a, %b %d'), 'price': price}
                for date, price in zip(forecast_dates, result['prices'])
            ],
            'rmse': result['rmse'],
            'mae': result['mae'],
            'test_size': result['test_size'],
            'history_labels': [d.strftime('%Y-%m-%d') for d in df.index],
            'history_prices': [round(float(p), 2) for p in df['Close'].tolist()],
            'forecast_labels': [d.strftime('%Y-%m-%d') for d in forecast_dates],
            'forecast_prices': result['prices'],
            'forecast_lower': result['lower'],
            'forecast_upper': result['upper'],
            'recent_comparison': recent_comparison,
            'news': news,
        }

        if transformer:
            prediction['transformer'] = {
                'rmse': transformer['rmse'],
                'mae': transformer['mae'],
                'forecasts': [
                    {'date': date.strftime('%a, %b %d'), 'price': price}
                    for date, price in zip(forecast_dates, transformer['prices'])
                ],
            }

        with _JOBS_LOCK:
            _JOBS[job_id] = {'status': 'done', 'prediction': prediction}
    except ValueError as e:
        with _JOBS_LOCK:
            _JOBS[job_id] = {'status': 'error', 'error': str(e)}
    except Exception as e:
        logger.exception("Prediction job %s failed for ticker %s", job_id, ticker)
        with _JOBS_LOCK:
            _JOBS[job_id] = {
                'status': 'error',
                'error': (
                    "Something went wrong while fetching data or training the "
                    f"model ({type(e).__name__}: {e}). Please try again shortly."
                ),
            }


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', ticker_choices=TICKER_CHOICES)


@app.route('/predict', methods=['POST'])
def predict():
    raw_ticker = (request.form.get('ticker') or '').strip().upper()
    if not TICKER_RE.match(raw_ticker):
        return jsonify({
            'error': (
                'Please enter a valid ticker symbol (1-6 letters, optionally '
                'with a dot suffix like BRK.B).'
            )
        }), 400

    job_id = uuid.uuid4().hex
    with _JOBS_LOCK:
        _JOBS[job_id] = {'status': 'pending'}

    thread = threading.Thread(target=_run_prediction_job, args=(job_id, raw_ticker), daemon=True)
    thread.start()

    return jsonify({'job_id': job_id})


@app.route('/status/<job_id>', methods=['GET'])
def status(job_id):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        return jsonify({'status': 'error', 'error': 'Unknown job.'}), 404
    return jsonify(job)


if __name__ == '__main__':
    app.run(debug=False, host='127.0.0.1', port=5000)
