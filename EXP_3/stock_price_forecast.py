from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


DATASET_DIR = Path("dataset")
OUTPUT_DIR = Path("output")


@dataclass
class ForecastResult:
    symbol: str
    metrics: dict[str, float]
    output_dir: Path
    test_frame: pd.DataFrame
    forecast_frame: pd.DataFrame


def list_stock_files() -> list[Path]:
    return sorted([path for path in DATASET_DIR.iterdir() if path.is_file()])


def load_stock_frame(stock_file: Path) -> pd.DataFrame:
    with stock_file.open("rb") as handle:
        records = pickle.load(handle)

    frame = pd.DataFrame.from_records(records)
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").reset_index(drop=True)
    frame = frame[["date", "open", "high", "low", "close", "volume"]].copy()
    return frame


def build_feature_frame(frame: pd.DataFrame, lookback: int) -> pd.DataFrame:
    feature_frame = frame[["date", "close"]].copy()
    feature_frame["return_1"] = feature_frame["close"].pct_change()

    for lag in range(1, lookback + 1):
        feature_frame[f"close_lag_{lag}"] = feature_frame["close"].shift(lag)
        feature_frame[f"return_lag_{lag}"] = feature_frame["return_1"].shift(lag)

    feature_frame["rolling_mean_5"] = feature_frame["close"].shift(1).rolling(5).mean()
    feature_frame["rolling_std_5"] = feature_frame["close"].shift(1).rolling(5).std()
    feature_frame["rolling_mean_20"] = feature_frame["close"].shift(1).rolling(20).mean()
    feature_frame["rolling_std_20"] = feature_frame["close"].shift(1).rolling(20).std()
    feature_frame["momentum_5"] = feature_frame["close"] - feature_frame["close"].shift(5)
    feature_frame["momentum_20"] = feature_frame["close"] - feature_frame["close"].shift(20)
    feature_frame["target"] = feature_frame["close"].shift(-1)

    feature_frame = feature_frame.dropna().reset_index(drop=True)
    return feature_frame


def split_train_test(feature_frame: pd.DataFrame, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = max(int(len(feature_frame) * (1 - test_fraction)), 1)
    train_frame = feature_frame.iloc[:split_index].copy()
    test_frame = feature_frame.iloc[split_index:].copy()
    return train_frame, test_frame


def fit_model(train_frame: pd.DataFrame, feature_columns: list[str]) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=300,
        max_depth=5,
        min_samples_leaf=30,
        l2_regularization=0.1,
        random_state=42,
    )
    model.fit(train_frame[feature_columns], train_frame["target"])
    return model


def evaluate_model(model: HistGradientBoostingRegressor, test_frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    predictions = model.predict(test_frame[feature_columns])
    result_frame = test_frame[["date", "close", "target"]].copy()
    result_frame["prediction"] = predictions
    return result_frame


def recursive_forecast(
    model: HistGradientBoostingRegressor,
    feature_frame: pd.DataFrame,
    feature_columns: list[str],
    lookback: int,
    steps: int,
) -> pd.DataFrame:
    history = feature_frame["close"].tolist()
    forecast_rows = []
    last_date = feature_frame["date"].iloc[-1]

    for offset in range(1, steps + 1):
        close_series = pd.Series(history)
        return_series = close_series.pct_change()

        row: dict[str, float] = {}
        row["return_1"] = float(return_series.iloc[-1]) if not pd.isna(return_series.iloc[-1]) else 0.0

        for lag in range(1, lookback + 1):
            row[f"close_lag_{lag}"] = float(close_series.iloc[-lag])
            lagged_return = return_series.iloc[-1 - (lag - 1)] if len(return_series) > lag - 1 else np.nan
            row[f"return_lag_{lag}"] = float(lagged_return) if not pd.isna(lagged_return) else 0.0

        shifted_close = close_series.shift(1)
        row["rolling_mean_5"] = float(shifted_close.tail(5).mean())
        row["rolling_std_5"] = float(shifted_close.tail(5).std(ddof=0))
        row["rolling_mean_20"] = float(shifted_close.tail(20).mean())
        row["rolling_std_20"] = float(shifted_close.tail(20).std(ddof=0))
        row["momentum_5"] = float(close_series.iloc[-1] - close_series.iloc[-6]) if len(close_series) >= 6 else 0.0
        row["momentum_20"] = float(close_series.iloc[-1] - close_series.iloc[-21]) if len(close_series) >= 21 else 0.0

        next_close = float(model.predict(pd.DataFrame([row], columns=feature_columns))[0])
        next_date = last_date + pd.Timedelta(minutes=15 * offset)
        forecast_rows.append({"date": next_date, "forecast": next_close})
        history.append(next_close)

    return pd.DataFrame(forecast_rows)


def save_visuals(symbol: str, output_dir: Path, result_frame: pd.DataFrame, forecast_frame: pd.DataFrame) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")

    figure, axis = plt.subplots(figsize=(14, 7))
    axis.plot(result_frame["date"], result_frame["close"], label="Actual close", color="#0f766e", linewidth=1.6)
    axis.plot(result_frame["date"], result_frame["prediction"], label="Predicted close", color="#f97316", linewidth=1.2)
    axis.set_title(f"{symbol} - Actual vs Predicted Close")
    axis.set_xlabel("Date")
    axis.set_ylabel("Price")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / f"{symbol}_actual_vs_predicted.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(14, 6))
    errors = result_frame["target"] - result_frame["prediction"]
    axis.hist(errors, bins=50, color="#2563eb", alpha=0.85)
    axis.set_title(f"{symbol} - Prediction Error Distribution")
    axis.set_xlabel("Error")
    axis.set_ylabel("Frequency")
    figure.tight_layout()
    figure.savefig(output_dir / f"{symbol}_error_distribution.png", dpi=160)
    plt.close(figure)

    history_start = max(len(result_frame) - 200, 0)
    history_dates = result_frame["date"].iloc[history_start:]
    history_close = result_frame["close"].iloc[history_start:]

    figure, axis = plt.subplots(figsize=(14, 7))
    axis.plot(history_dates, history_close, label="Observed close", color="#111827", linewidth=1.6)
    axis.plot(result_frame["date"], result_frame["prediction"], label="Test predictions", color="#dc2626", linewidth=1.2)
    axis.plot(forecast_frame["date"], forecast_frame["forecast"], label="Forward forecast", color="#7c3aed", linewidth=2.0)
    axis.axvline(result_frame["date"].iloc[-1], color="#6b7280", linestyle="--", linewidth=1)
    axis.set_title(f"{symbol} - Recent History and Forward Forecast")
    axis.set_xlabel("Date")
    axis.set_ylabel("Price")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / f"{symbol}_forecast_path.png", dpi=160)
    plt.close(figure)


def run_forecast(stock_file: Path, lookback: int, test_fraction: float, forecast_steps: int) -> ForecastResult:
    symbol = stock_file.name
    frame = load_stock_frame(stock_file)
    feature_frame = build_feature_frame(frame, lookback=lookback)
    train_frame, test_frame = split_train_test(feature_frame, test_fraction=test_fraction)

    feature_columns = [column for column in feature_frame.columns if column not in {"date", "close", "target"}]
    model = fit_model(train_frame, feature_columns)
    result_frame = evaluate_model(model, test_frame, feature_columns)
    forecast_frame = recursive_forecast(model, feature_frame, feature_columns, lookback, steps=forecast_steps)

    mae = mean_absolute_error(result_frame["target"], result_frame["prediction"])
    rmse = float(np.sqrt(mean_squared_error(result_frame["target"], result_frame["prediction"])))
    mape = np.mean(np.abs((result_frame["target"] - result_frame["prediction"]) / result_frame["target"])) * 100
    directional_accuracy = np.mean(np.sign(result_frame["target"].diff().fillna(0)) == np.sign(result_frame["prediction"].diff().fillna(0))) * 100

    output_dir = OUTPUT_DIR / symbol
    save_visuals(symbol, output_dir, result_frame, forecast_frame)

    metrics = {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape_percent": float(mape),
        "directional_accuracy_percent": float(directional_accuracy),
        "train_rows": float(len(train_frame)),
        "test_rows": float(len(test_frame)),
        "forecast_steps": float(forecast_steps),
    }

    return ForecastResult(symbol=symbol, metrics=metrics, output_dir=output_dir, test_frame=result_frame, forecast_frame=forecast_frame)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a stock price forecasting model from the historical pickle files.")
    parser.add_argument("--symbol", help="Dataset file name to use, for example RELIANCE-15minute-Hist")
    parser.add_argument("--lookback", type=int, default=20, help="Number of lagged steps to use as features")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Fraction of rows held out for testing")
    parser.add_argument("--forecast-steps", type=int, default=30, help="Number of future 15-minute steps to forecast")
    return parser.parse_args()


def resolve_stock_file(symbol: str | None) -> Path:
    files = list_stock_files()
    if not files:
        raise FileNotFoundError(f"No stock files found in {DATASET_DIR.resolve()}")

    if symbol:
        candidate = DATASET_DIR / symbol
        if not candidate.exists():
            available = ", ".join(path.name for path in files[:10])
            raise FileNotFoundError(f"Could not find {symbol!r}. Available examples: {available}")
        return candidate

    return files[0]


def main() -> None:
    args = parse_args()
    stock_file = resolve_stock_file(args.symbol)
    result = run_forecast(stock_file, lookback=args.lookback, test_fraction=args.test_fraction, forecast_steps=args.forecast_steps)

    print(f"Symbol: {result.symbol}")
    print(f"Output directory: {result.output_dir}")
    for key, value in result.metrics.items():
        if key.endswith("percent"):
            print(f"{key}: {value:.2f}")
        elif key in {"train_rows", "test_rows", "forecast_steps"}:
            print(f"{key}: {int(value)}")
        else:
            print(f"{key}: {value:.4f}")
    print("Generated plots:")
    for image_path in sorted(result.output_dir.glob("*.png")):
        print(f"- {image_path}")


if __name__ == "__main__":
    main()