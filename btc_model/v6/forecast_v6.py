"""Evaluate feature subsampling for the symmetric BTC model."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from forecast import features, pearson, read_data
from forecast_v4 import predict as predict_v4


def symmetric_model(x, reflected, scale, target, stop, end, seed):
    fit = slice(max(0, stop - 1 - 96 * 730), stop - 1)
    evaluation = slice(stop, end)
    y = np.clip(target[fit] / scale[fit], -5, 5)
    model = HistGradientBoostingRegressor(
        max_iter=90, learning_rate=0.045, max_leaf_nodes=7, max_features=0.65,
        min_samples_leaf=1200, l2_regularization=12,
        early_stopping=False, random_state=seed,
    )
    model.fit(np.concatenate([x[fit], reflected[fit]]), np.concatenate([y, -y]))
    return 0.5 * (model.predict(x[evaluation]) -
                  model.predict(reflected[evaluation])) * scale[evaluation]


def predict(x, reflected, scale, target, stop, end):
    args = (x, reflected, scale, target, stop, end)
    baseline = predict_v4(*args)
    v4 = baseline["50% symmetric"]
    sampled = np.mean([symmetric_model(*args, seed=seed) for seed in (11, 73)], axis=0)
    return {
        "v4": v4,
        "v6": 0.5 * v4 + 0.25 * baseline["original"] + 0.25 * sampled,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("submission_v6.csv"))
    args = parser.parse_args()
    train, test, template = read_data(args.source)
    bars = pd.concat([train.drop(columns="Target"), test], ignore_index=True)
    dates = pd.to_datetime(bars.Timestamp, utc=True)
    if not dates.diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("Expected contiguous chronological bars")
    if list(template) != ["Timestamp", "Prediction"] or not template.Timestamp.equals(test.Timestamp):
        raise ValueError("Submission template mismatch")
    frame, scale, signed, _ = features(bars)
    x = frame.to_numpy(dtype=float)
    reflected = x.copy()
    reflected[:, frame.columns.isin(signed)] *= -1
    target = train.Target.to_numpy()
    n = len(train)
    block = 30 * 96
    rows = []
    with threadpool_limits(limits=4):
        for start in range(n - 1 - 24 * block, n - 1, block):
            end = start + block
            forecasts = predict(x, reflected, scale, target, start, end)
            rows.append({k: pearson(target[start:end], p) for k, p in forecasts.items()})
            print(dates.iloc[start].date(), pd.Series(rows[-1]).round(5).to_dict(), flush=True)
        scores = pd.DataFrame(rows)
        summary = pd.DataFrame({
            "first_12": scores.iloc[:12].mean(),
            "last_12": scores.iloc[12:].mean(),
            "last_6": scores.iloc[-6:].mean(),
            "all_24": scores.mean(),
        })
        print(summary.round(5).to_string())
        chosen = "v6" if (summary.loc["v6", ["last_12", "last_6", "all_24"]] >
                          summary.loc["v4", ["last_12", "last_6", "all_24"]]).all() else "v4"
        print("Preferred model based on historical comparison:", chosen)
        if chosen == "v4":
            return
        prediction = predict(x, reflected, scale, target, n, len(bars))[chosen]
    if len(prediction) != len(test) or not np.isfinite(prediction).all() or prediction.std() == 0:
        raise ValueError("Invalid predictions")
    template.assign(Prediction=prediction).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
