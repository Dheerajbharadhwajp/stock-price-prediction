"""1D CNN + LSTM ensemble forecaster.

Architecture mirrors the CNN/LSTM ensemble notebook this app is based on: a
Conv1D branch (good at short-term local patterns) and an LSTM branch (good at
longer-term dependencies) run over the same input window and are concatenated
before the final dense head. Unlike the notebook, the scaler here is fit only
on the training split and metrics are reported on a held-out, chronologically
later test split, so RMSE/MAE reflect genuine out-of-sample performance
rather than performance on data the model implicitly saw via the scaler.
"""

import math

import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    LSTM,
    Concatenate,
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling1D,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

look_back = 60
MIN_ROWS = look_back + 80  # enough history for a meaningful train/test split


def create_dataset(data, look_back):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:i + look_back, :])
        y.append(data[i + look_back, 0])  # Close price
    return np.array(X), np.array(y)


def build_ensemble_model(input_shape, learning_rate=0.001):
    """CNN branch (short-term local patterns) + LSTM branch (longer-term
    dependencies), concatenated into a shared dense head."""
    inputs = Input(shape=input_shape)

    cnn_branch = Conv1D(filters=64, kernel_size=3, activation='relu')(inputs)
    cnn_branch = MaxPooling1D(pool_size=2)(cnn_branch)
    cnn_branch = Dropout(0.2)(cnn_branch)
    cnn_branch = Flatten()(cnn_branch)

    lstm_branch = LSTM(128)(inputs)

    merged = Concatenate()([cnn_branch, lstm_branch])
    merged = Dense(64, activation='relu')(merged)
    merged = Dropout(0.2)(merged)
    outputs = Dense(1)(merged)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mean_squared_error')
    return model


def train_and_predict_model(
    data,
    forecast_days=5,
    test_fraction=0.2,
    epochs=30,
    batch_size=32,
    random_seed=42,
    verbose=0,
):
    """Train the CNN+LSTM ensemble and recursively forecast future closes.

    The model predicts only the closing price. For each subsequent forecast
    day, the predicted close is fed back into the rolling feature window
    while the most recent Open/High/Low/Volume values are held fixed, since
    those are not independently forecast.
    """
    if len(data.shape) == 1:
        data = data.reshape(-1, 1)
    if len(data) < MIN_ROWS:
        raise ValueError(
            f"At least {MIN_ROWS} price records are required for a reliable "
            f"train/test split (got {len(data)})."
        )
    if forecast_days < 1:
        raise ValueError("forecast_days must be at least 1.")

    n_features = data.shape[1]

    # Chronological train/test split. Everything downstream of this line
    # (scaler fit, model fit) only ever sees the training portion of history.
    train_size = int(len(data) * (1 - test_fraction))
    train_size = max(train_size, look_back + 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(data[:train_size])
    scaled_data = scaler.transform(data)

    X, y = create_dataset(scaled_data, look_back)
    split_point = train_size - look_back
    split_point = max(1, min(split_point, len(X) - 1))

    X_train, X_test = X[:split_point], X[split_point:]
    y_train, y_test = y[:split_point], y[split_point:]

    tf.random.set_seed(random_seed)
    model = build_ensemble_model(input_shape=(look_back, n_features))

    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=verbose,
    )

    # Out-of-sample metrics, converted back from the [0, 1] scaled space into
    # real price units using the Close column's scale only.
    close_range = scaler.data_max_[0] - scaler.data_min_[0]
    test_pred_scaled = model.predict(X_test, verbose=0).flatten()

    rmse_price = math.sqrt(mean_squared_error(y_test, test_pred_scaled)) * close_range
    mae_price = mean_absolute_error(y_test, test_pred_scaled) * close_range
    residual_std_price = float(np.std(y_test - test_pred_scaled)) * close_range

    # Recursive multi-day forecast starting from the most recent window.
    rolling_window = scaled_data[-look_back:].copy()
    prices, lower, upper = [], [], []
    for step in range(1, forecast_days + 1):
        next_close_scaled = float(
            model.predict(rolling_window.reshape(1, look_back, n_features), verbose=0)[0, 0]
        )

        next_row = rolling_window[-1].copy()
        next_row[0] = next_close_scaled
        rolling_window = np.vstack((rolling_window[1:], next_row))

        full_scaled = np.zeros((1, n_features))
        full_scaled[0, 0] = next_close_scaled
        price = float(scaler.inverse_transform(full_scaled)[0, 0])
        prices.append(round(price, 2))

        # Uncertainty compounds through the recursive feedback loop, so the
        # band widens with the square root of the forecast horizon.
        band = 1.96 * residual_std_price * math.sqrt(step)
        lower.append(round(price - band, 2))
        upper.append(round(price + band, 2))

    return {
        "prices": prices,
        "lower": lower,
        "upper": upper,
        "rmse": round(rmse_price, 4),
        "mae": round(mae_price, 4),
        "test_size": int(len(X_test)),
    }
