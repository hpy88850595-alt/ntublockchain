"""Compare symmetry-regularized gradient boosting to the original forecast."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from forecast import features, pearson, read_data


def predict(x, mirrored, scale, target, stop, end):
    first = stop - 1 - 96 * 730
    fit = slice(max(0, first), stop - 1)
    evaluation = slice(stop, end)
    y = np.clip(target[fit] / scale[fit], -5, 5)

    model = HistGradientBoostingRegressor(
        max_iter=90, learning_rate=0.045, max_leaf_nodes=7,
        min_samples_leaf=600, l2_regularization=12, early_stopping=False,
        random_state=42,
    )
    model.fit(x[fit], y)
    original = model.predict(x[evaluation]) * scale[evaluation]

    # Reflect direction-dependent features and the label, retaining volume and volatility.
    model.set_params(min_samples_leaf=1200)
    model.fit(np.concatenate([x[fit], mirrored[fit]]), np.concatenate([y, -y]))
    symmetric = 0.5 * (model.predict(x[evaluation]) -
                       model.predict(mirrored[evaluation])) * scale[evaluation]
    return {
        "original": original,
        "25% symmetric": 0.75 * original + 0.25 * symmetric,
        "50% symmetric": 0.5 * original + 0.5 * symmetric,
        "symmetric": symmetric,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("submission_v4.csv"))
    args = parser.parse_args()
    train, test, template = read_data(args.source)
    bars = pd.concat([train.drop(columns="Target"), test], ignore_index=True)
    timestamp = pd.to_datetime(bars.Timestamp, utc=True)
    if not timestamp.diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("Expected chronological, contiguous bars")
    if list(template) != ["Timestamp", "Prediction"] or not template.Timestamp.equals(test.Timestamp):
        raise ValueError("Submission template mismatch")
    frame, scale, directional, _ = features(bars)
    x = frame.to_numpy(dtype=float)
    mirrored = x.copy()
    mirrored[:, frame.columns.isin(directional)] *= -1
    target = train.Target.to_numpy()
    n = len(target)
    block = 96 * 30
    stops = range(n - 1 - 24 * block, n - 1, block)
    with threadpool_limits(limits=4):
        records = []
        for stop in stops:
            end = stop + block
            predictions = predict(x, mirrored, scale, target, stop, end)
            records.append({k: pearson(target[stop:end], p) for k, p in predictions.items()})
        scores = pd.DataFrame(records, index=[str(timestamp.iloc[stop].date()) for stop in stops])
        summary = pd.DataFrame({
            "first_12": scores.iloc[:12].mean(),
            "last_12": scores.iloc[12:].mean(),
            "last_6": scores.iloc[18:].mean(),
            "all_24": scores.mean(),
        })
        print(scores.round(5).to_string())
        print(summary.round(5).to_string())
        choice = summary.first_12.drop("original").idxmax()
        print("Challenger selected on first 12 windows:", choice)
        prediction = predict(x, mirrored, scale, target, n, len(bars))[choice]
    if not np.isfinite(prediction).all() or prediction.std() == 0:
        raise ValueError("Invalid predictions")
    template.assign(Prediction=prediction).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
