import numpy as np
import pytest

from model_utils import MIN_ROWS, create_dataset, look_back, train_and_predict_model


def _synthetic_ohlcv(n_rows, seed=0):
    """A smooth, mildly noisy synthetic price series shaped like the five
    columns the model expects: Close, Open, High, Low, Volume."""
    rng = np.random.default_rng(seed)
    trend = np.linspace(100, 140, n_rows)
    noise = rng.normal(0, 0.5, n_rows)
    close = trend + noise
    open_ = close + rng.normal(0, 0.3, n_rows)
    high = np.maximum(close, open_) + rng.uniform(0, 0.5, n_rows)
    low = np.minimum(close, open_) - rng.uniform(0, 0.5, n_rows)
    volume = rng.uniform(1e6, 5e6, n_rows)
    return np.column_stack([close, open_, high, low, volume])


def test_create_dataset_shapes():
    data = _synthetic_ohlcv(150)
    X, y = create_dataset(data, look_back)
    assert X.shape == (150 - look_back, look_back, 5)
    assert y.shape == (150 - look_back,)
    # target at index i is the Close (column 0) right after window i
    assert y[0] == data[look_back, 0]


def test_train_and_predict_model_raises_below_min_rows():
    data = _synthetic_ohlcv(MIN_ROWS - 1)
    with pytest.raises(ValueError):
        train_and_predict_model(data, forecast_days=5)


def test_train_and_predict_model_rejects_invalid_forecast_days():
    data = _synthetic_ohlcv(MIN_ROWS + 20)
    with pytest.raises(ValueError):
        train_and_predict_model(data, forecast_days=0)


def test_train_and_predict_model_shapes_and_metrics():
    data = _synthetic_ohlcv(MIN_ROWS + 40)
    result = train_and_predict_model(data, forecast_days=5, epochs=2, include_transformer=False)

    assert len(result['prices']) == 5
    assert len(result['lower']) == 5
    assert len(result['upper']) == 5
    assert result['rmse'] >= 0
    assert result['mae'] >= 0
    assert result['test_size'] > 0
    assert 'transformer' not in result

    # test_actual/test_predicted line up and are capped at RECENT_TEST_DAYS
    assert len(result['test_actual']) == len(result['test_predicted'])
    assert len(result['test_actual']) <= result['test_size']
    assert result['test_start_row'] + result['test_size'] == MIN_ROWS + 40

    # confidence band should bracket the point forecast and widen with horizon
    for lo, price, hi in zip(result['lower'], result['prices'], result['upper']):
        assert lo <= price <= hi
    widths = [hi - lo for lo, hi in zip(result['lower'], result['upper'])]
    assert widths == sorted(widths)


def test_train_and_predict_model_includes_transformer_comparison():
    data = _synthetic_ohlcv(MIN_ROWS + 40)
    result = train_and_predict_model(data, forecast_days=5, epochs=2, include_transformer=True)

    assert 'transformer' in result
    transformer = result['transformer']
    assert len(transformer['prices']) == 5
    assert len(transformer['lower']) == 5
    assert len(transformer['upper']) == 5
    assert transformer['rmse'] >= 0
    assert transformer['mae'] >= 0
    assert len(transformer['test_predicted']) == len(result['test_actual'])
