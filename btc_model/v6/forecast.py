"""Forecast next-bar BTC log returns from the assignment ZIP or extracted CSVs."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def read_data(source):
    names = ("train.csv", "test.csv", "sample_submission.csv")
    with (nullcontext(None) if source.is_dir() else ZipFile(source)) as archive:
        if archive is None:
            return [pd.read_csv(source / name) for name in names]
        return [pd.read_csv(archive.open(name)) for name in names]


def features(bars):
    close, opn, high, low = (np.log(bars[col]) for col in ("Close", "Open", "High", "Low"))
    ret = close.diff()
    scale = ret.pow(2).rolling(96, min_periods=12).mean().pow(0.5).clip(lower=0.0003)
    volume = np.log1p(bars.Volume)
    span = high - low
    position = (2 * close - high - low) / span.where(span > 0)
    directional = {
        "body": (close - opn) / scale,
        "gap": (opn - close.shift()) / scale,
        "position": position,
    }
    for lag in (0, 1, 2, 3, 4, 8, 12):
        directional[f"ret_lag_{lag}"] = ret.shift(lag) / scale
    for window in (4, 12, 24, 48, 96, 288):
        directional[f"momentum_{window}"] = close.diff(window) / (scale * np.sqrt(window))

    x = pd.DataFrame(directional).clip(-8, 8).fillna(0)
    relative_volume = volume - volume.rolling(96, min_periods=12).median()
    for col in ("body", "gap", "position", "ret_lag_0", "momentum_4"):
        x[f"{col}_volume"] = x[col] * relative_volume.clip(-3, 3)
    linear_columns = list(x.columns)
    x["range"] = (span / scale).clip(0, 10)
    x["relative_volume"] = relative_volume
    x["log_volatility"] = np.log(scale)
    for window in (4, 16, 288):
        x[f"volatility_{window}"] = ret.pow(2).rolling(window).mean().pow(0.5) / scale
    timestamp = pd.to_datetime(bars.Timestamp, utc=True)
    phase = 2 * np.pi * (timestamp.dt.hour * 60 + timestamp.dt.minute) / 1440
    x["utc_sin"] = np.sin(phase)
    x["utc_cos"] = np.cos(phase)
    x["weekend"] = timestamp.dt.dayofweek.ge(5)
    return x.fillna(0), scale.fillna(0.0003).to_numpy(), linear_columns, ret


def predict(x, scale, y, linear_columns, stop, end):
    # The target at stop - 1 uses the first evaluation close, so purge it.
    stop_fit = stop - 1
    candidates = []
    for days in (365, 1095):
        start = max(0, stop_fit - 96 * days)
        rows = slice(start, stop_fit)
        normalized = np.clip(y[rows] / scale[rows], -5, 5)
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=3000))
        ridge.fit(x[linear_columns].iloc[rows], normalized)
        candidates.append(ridge.predict(x[linear_columns].iloc[stop:end]))

    rows = slice(max(0, stop_fit - 96 * 730), stop_fit)
    tree = HistGradientBoostingRegressor(
        max_iter=90, learning_rate=0.045, max_leaf_nodes=7,
        min_samples_leaf=600, l2_regularization=12, early_stopping=False,
        random_state=42,
    )
    tree.fit(x.iloc[rows], np.clip(y[rows] / scale[rows], -5, 5))
    candidates.append(tree.predict(x.iloc[stop:end]))
    raw = np.column_stack(candidates) * scale[stop:end, None]
    return {
        "Ridge 1y": raw[:, 0],
        "Ridge 3y": raw[:, 1],
        "HGB 2y": raw[:, 2],
        "Ridge blend": raw[:, :2].mean(axis=1),
        "Ridge + HGB": 0.35 * raw[:, 0] + 0.35 * raw[:, 1] + 0.30 * raw[:, 2],
    }


def pearson(actual, predicted):
    return np.corrcoef(actual, predicted)[0, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Assignment ZIP or extracted directory")
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()
    train, test, sample = read_data(args.source)
    bars = pd.concat([train.drop(columns="Target"), test], ignore_index=True)
    timestamp = pd.to_datetime(bars.Timestamp, utc=True)
    if not timestamp.diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("Expected contiguous chronological 15-minute bars")
    if list(sample) != ["Timestamp", "Prediction"] or not sample.Timestamp.equals(test.Timestamp):
        raise ValueError("Submission template does not match test timestamps")
    x, scale, linear_columns, ret = features(bars)
    y = train.Target.to_numpy()
    n = len(train)
    block = 96 * 30
    # Skip the final training row in evaluation because its label uses a test close.
    holdout_end = n - 1
    holdout_start = holdout_end - block
    records = []
    with threadpool_limits(limits=4):
        for stop in range(holdout_start - 6 * block, holdout_start, block):
            end = stop + block
            forecasts = predict(x, scale, y, linear_columns, stop, end)
            row = {name: pearson(y[stop:end], p) for name, p in forecasts.items()}
            row["Lag return"] = pearson(y[stop:end], ret.iloc[stop:end])
            records.append(row)
        validation = pd.DataFrame(records)
        chosen = validation.drop(columns="Lag return").mean().idxmax()
        validation.index = [
            str(timestamp.iloc[start].date())
            for start in range(holdout_start - 6 * block, holdout_start, block)
        ]
        print("Selection blocks (UTC start):")
        print(validation.to_string(float_format=lambda value: f"{value:.5f}"))
        print("Selection mean:\n" + validation.mean().to_string(float_format=lambda value: f"{value:.5f}"))
        forecasts = predict(x, scale, y, linear_columns, holdout_start, holdout_end)
        actual = y[holdout_start:holdout_end]
        print(f"Selected: {chosen}")
        print(f"Holdout UTC: {timestamp.iloc[holdout_start]} through {timestamp.iloc[holdout_end - 1]}")
        print(f"Holdout Pearson: {pearson(actual, forecasts[chosen]):.5f}")
        print(f"Holdout lag-return Pearson: {pearson(actual, ret.iloc[holdout_start:holdout_end]):.5f}")
        prediction = predict(x, scale, y, linear_columns, n, len(bars))[chosen]
    if len(prediction) != len(test) or not np.isfinite(prediction).all() or prediction.std() == 0:
        raise ValueError("Submission must contain a finite, nonconstant prediction for every row")
    sample.assign(Prediction=prediction).to_csv(args.output, index=False)
    print(f"Wrote {len(sample)} predictions to {args.output}")


if __name__ == "__main__":
    main()
