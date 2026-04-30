"""
Weather LSTM data pipeline: load GlobalWeatherRepository.csv, clean, build sequences, train model.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Optional: tensorflow imported lazily for train-only workflows
def _import_tf():
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    return tf, keras, layers

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_CSV = PROJECT_ROOT / "GlobalWeatherRepository.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"

# Multivariate input features (all numeric, available at each observation time)
FEATURE_COLS = [
    "temperature_celsius",
    "humidity",
    "pressure_mb",
    "wind_kph",
    "precip_mm",
    "cloud",
    "feels_like_celsius",
    "uv_index",
    "visibility_km",
]
TARGET_COL = "temperature_celsius"
TARGET_IDX_IN_FEATURES = FEATURE_COLS.index(TARGET_COL)

DEFAULT_LOOKBACK = 48
DEFAULT_MIN_CITY_ROWS = 200
TEST_FRACTION = 0.15


def load_raw(csv_path: Path | None = None) -> pd.DataFrame:
    path = csv_path or RAW_CSV
    df = pd.read_csv(path, low_memory=False)
    df["last_updated"] = pd.to_datetime(df["last_updated"], errors="coerce")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["location_name", "last_updated", "temperature_celsius"])
    df = df.drop_duplicates(subset=["country", "location_name", "last_updated"], keep="last")
    for c in FEATURE_COLS:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
    df[FEATURE_COLS] = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=FEATURE_COLS)
    return df


def get_city_series(df: pd.DataFrame, city: str) -> pd.DataFrame:
    sub = df.loc[df["location_name"] == city].sort_values("last_updated").reset_index(drop=True)
    return sub


def list_eligible_cities(df: pd.DataFrame, min_rows: int = DEFAULT_MIN_CITY_ROWS) -> list[str]:
    counts = df.groupby("location_name").size()
    return sorted(counts[counts >= min_rows].index.tolist())


def make_sequences(
    values: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    values: (T, n_features) scaled
    X: (samples, lookback, n_features)
    y: (samples,) next-step temperature (scaled, same scale as TARGET_IDX column)
    """
    X, y = [], []
    for i in range(lookback, len(values)):
        X.append(values[i - lookback : i])
        y.append(values[i, TARGET_IDX_IN_FEATURES])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def time_series_split(
    X: np.ndarray,
    y: np.ndarray,
    test_fraction: float = TEST_FRACTION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(X)
    split = int(n * (1.0 - test_fraction))
    split = max(1, min(split, n - 1))
    return X[:split], X[split:], y[:split], y[split:]


def build_lstm_model(lookback: int, n_features: int, keras, layers):
    model = keras.Sequential(
        [
            layers.Input(shape=(lookback, n_features)),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(32),
            layers.Dropout(0.2),
            layers.Dense(16, activation="relu"),
            layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def run_pipeline(
    city: str,
    lookback: int = DEFAULT_LOOKBACK,
    epochs: int = 40,
    batch_size: int = 32,
    csv_path: Path | None = None,
) -> dict:
    """Clean data, fit scaler, train LSTM for one city, save artifacts."""
    tf, keras, layers = _import_tf()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = clean(load_raw(csv_path))
    min_rows = max(DEFAULT_MIN_CITY_ROWS, lookback + 50)
    eligible = list_eligible_cities(df, min_rows=min_rows)
    if city not in eligible and city not in df["location_name"].unique():
        raise ValueError(f"Unknown city: {city}. Example eligible: {eligible[:5]}...")
    if city not in eligible:
        sub = get_city_series(df, city)
        if len(sub) < lookback + 10:
            raise ValueError(
                f"City {city!r} has only {len(sub)} rows; need at least {lookback + 10}."
            )

    city_df = get_city_series(df, city)
    values = city_df[FEATURE_COLS].values.astype(np.float64)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    X, y = make_sequences(scaled, lookback)
    if len(X) < 20:
        raise ValueError("Not enough sequence samples after lookback; pick another city.")

    X_train, X_test, y_train, y_test = time_series_split(X, y)
    model = build_lstm_model(lookback, len(FEATURE_COLS), keras, layers)
    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )

    stem = city.replace(" ", "_").replace("/", "-")
    model_path = MODELS_DIR / f"lstm_{stem}.keras"
    scaler_path = ARTIFACTS_DIR / f"scaler_{stem}.joblib"
    meta_path = ARTIFACTS_DIR / f"meta_{stem}.json"

    model.save(model_path)
    joblib.dump(scaler, scaler_path)

    meta = {
        "city": city,
        "lookback": lookback,
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
        "target_idx": TARGET_IDX_IN_FEATURES,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "scaler_path": str(scaler_path.relative_to(PROJECT_ROOT)),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    test_preds = model.predict(X_test, verbose=0).flatten()
    mae_scaled = float(np.mean(np.abs(test_preds - y_test)))

    return {
        "meta": meta,
        "test_mae_scaled": mae_scaled,
        "model_path": model_path,
        "scaler_path": scaler_path,
    }


def load_trained_artifacts(city: str):
    """Return (keras_model, scaler, meta dict)."""
    _, keras, _ = _import_tf()
    stem = city.replace(" ", "_").replace("/", "-")
    meta_path = ARTIFACTS_DIR / f"meta_{stem}.json"
    if not meta_path.exists():
        return None, None, None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = keras.models.load_model(MODELS_DIR / f"lstm_{stem}.keras")
    scaler = joblib.load(ARTIFACTS_DIR / f"scaler_{stem}.joblib")
    return model, scaler, meta


def inverse_target_column(scaler: MinMaxScaler, y_scaled: np.ndarray) -> np.ndarray:
    n = len(np.asarray(y_scaled))
    buf = np.zeros((n, len(FEATURE_COLS)))
    buf[:, TARGET_IDX_IN_FEATURES] = y_scaled
    return scaler.inverse_transform(buf)[:, TARGET_IDX_IN_FEATURES]


FEELS_LIKE_IDX = FEATURE_COLS.index("feels_like_celsius")


def estimate_typical_timestep(city_df: pd.DataFrame) -> pd.Timedelta:
    t = city_df["last_updated"]
    if len(t) < 2:
        return pd.Timedelta(hours=1)
    d = t.diff().dt.total_seconds()
    d = d[(d > 0) & np.isfinite(d)]
    if len(d) == 0:
        return pd.Timedelta(hours=1)
    med_sec = float(np.median(d))
    if med_sec <= 0:
        return pd.Timedelta(hours=1)
    return pd.Timedelta(seconds=med_sec)


def operational_forecast(
    city: str,
    csv_path: Path | None = None,
    horizon_hours: float = 24.0,
    max_steps: int = 96,
) -> dict | None:
    """
    Use the latest `lookback` observations and roll forward with autoregressive 1-step LSTM
    predictions. Forecast times are spaced by the median gap between rows for this city.

    Returns None if no model or insufficient history.
    """
    model, scaler, meta = load_trained_artifacts(city)
    if model is None or scaler is None or meta is None:
        return None
    lookback = meta["lookback"]

    df = clean(load_raw(csv_path))
    city_df = get_city_series(df, city)
    if len(city_df) < lookback:
        return None

    values = city_df[FEATURE_COLS].values.astype(np.float64)
    scaled = scaler.transform(values).astype(np.float32)
    window = scaled[-lookback:].copy()

    median_td = estimate_typical_timestep(city_df)
    step_h = max(median_td.total_seconds() / 3600.0, 1e-3)
    n_steps = int(np.ceil(float(horizon_hours) / step_h))
    n_steps = max(1, min(n_steps, int(max_steps)))

    last_row = city_df.iloc[-1]
    last_t = pd.Timestamp(last_row["last_updated"])
    last_temp = float(last_row["temperature_celsius"])
    cond = last_row["condition_text"] if "condition_text" in city_df.columns else None

    forecasts: list[dict] = []
    w = window
    for k in range(n_steps):
        x = w.reshape(1, lookback, len(FEATURE_COLS))
        y_s = float(model.predict(x, verbose=0).flatten()[0])
        pred_c = float(inverse_target_column(scaler, np.array([y_s]))[0])
        when = last_t + median_td * (k + 1)
        forecasts.append({"step": k + 1, "forecast_time": when, "temperature_c": pred_c})

        last_orig = scaler.inverse_transform(w[-1:].astype(np.float64))
        last_orig[0, TARGET_IDX_IN_FEATURES] = pred_c
        last_orig[0, FEELS_LIKE_IDX] = pred_c
        new_scaled = scaler.transform(last_orig)[0].astype(np.float32)
        w = np.vstack([w[1:], new_scaled])

    next_reading = forecasts[0]

    return {
        "city": city,
        "last_obs_time": last_t,
        "last_temperature_c": last_temp,
        "last_condition": cond,
        "median_step": median_td,
        "horizon_hours": horizon_hours,
        "steps_used": n_steps,
        "next_reading": next_reading,
        "forecasts": forecasts,
    }


def build_test_predictions_celsius(
    city: str,
    csv_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict] | None:
    """
    Rebuild sequences with the saved scaler and return held-out test predictions in °C.
    """
    model, scaler, meta = load_trained_artifacts(city)
    if model is None or scaler is None or meta is None:
        return None
    lookback = meta["lookback"]
    df = clean(load_raw(csv_path))
    city_df = get_city_series(df, city)
    if len(city_df) < lookback + 5:
        return None
    values = city_df[FEATURE_COLS].values.astype(np.float64)
    scaled = scaler.transform(values)
    X, y = make_sequences(scaled, lookback)
    times = city_df["last_updated"].values[lookback:]
    n = len(X)
    split = int(n * (1.0 - TEST_FRACTION))
    split = max(1, min(split, n - 1))
    X_test = X[split:]
    y_test = y[split:]
    times_test = times[split:]

    y_pred_s = model.predict(X_test, verbose=0).flatten()
    y_true_c = inverse_target_column(scaler, y_test)
    y_pred_c = inverse_target_column(scaler, y_pred_s)
    mae = float(np.mean(np.abs(y_true_c - y_pred_c)))
    return y_true_c, y_pred_c, times_test, mae, meta


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Train LSTM on GlobalWeatherRepository for one city.")
    p.add_argument("--city", default="London", help="location_name value")
    p.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--csv", type=Path, default=None)
    args = p.parse_args()
    out = run_pipeline(
        city=args.city,
        lookback=args.lookback,
        epochs=args.epochs,
        csv_path=args.csv,
    )
    print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in out.items()}, indent=2))
