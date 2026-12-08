"""
Final model segment_A (A3) -- end-to-end pipeline, from scratch
===============================================================
Inputs: train.csv.zip (or train.csv), test.csv, sample_submission.csv only.

    python -m btc_model.final_pipeline          # all steps (about 1 hour on 4 CPU cores)

Steps (notebook.ipynb calls the same functions one by one):

1. ``prepare_data``       unzip train.csv.zip -> data/train.csv
2. ``build_features``     156 causal features (base 87 + MTF 27 + HMM 4 + ES/VN 38) and sigma;
                          the HMM is fitted on 2018-01 -> 2024-01 only
3. ``leakage_audit``      static source scan + 15 future-tampering tests (5 cut points x NaN / noise / truncate)
                          + determinism check
4. ``train_folds``        24 validation folds of 30 days + the test fold (fold 24); each fold trains on data up to
                          1 hour before the fold starts; A3 = lgb_esvn / cat_full / cat_esvn, 3 seeds each (0, 1, 2),
                          sample weights decay with age (half-life 365 days)
5. ``postprocess``        locked configuration (results/postproc_selected.json, results/segment_selected.json):
                          per-model z predictions -> causal normalisation (divide by the previous window's std)
                          -> equal-weight mean -> causal normalisation again
                          -> x min(Parkinson sigma, 2 x trailing 30-day median)^3 -> x weekend weight
                          (walk-forward, lambda = 1: fold k uses folds 0..k-1 only, weight 1 for the first 6 folds;
                          the test fold uses all 24 folds)
6. ``write_deliverables`` submission.csv (2,881 rows, validated) and model.pkl (test-fold models, normalisation
                          constants, weights, configuration)

Only training-period labels are used; test.csv closes are never used to compute any test-period return or score.
"""
from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                                     # btc_model scripts use paths relative to the repo root

from btc_model import fresh_cv as FC              # noqa: E402
from btc_model.es_vn import es_vn_features, sigma as seg_sigma  # noqa: E402
from btc_model.features import base_features, fit_hmm, hmm_filter, load_ohlcv, mtf_features  # noqa: E402
from btc_model.postproc import causal_fold_norm, fold_corr, sigma_table  # noqa: E402

A3 = ["lgb_esvn", "cat_full", "cat_esvn"]
SEEDS = 3
MIN_HIST = 6                                       # weekend weights need at least 6 past folds
SEL, CONF = range(6, 18), range(18, 24)            # selection folds / confirmation folds
FOLD_DIR = ROOT / "outputs" / "segment_A"
SUBMISSION = ROOT / "submission.csv"
MODEL_PKL = ROOT / "model.pkl"
CFG = json.load(open(ROOT / "results" / "postproc_selected.json"))
SEG = json.load(open(ROOT / "results" / "segment_selected.json"))
FINAL = "final (+ weekend weights)"


# ---------------------------------------------------------------------------
def prepare_data():
    """Prepare data/train.csv: unzip train.csv.zip, or copy a plain train.csv from the repo root (Kaggle download)."""
    if not (ROOT / "data" / "train.csv").exists():
        (ROOT / "data").mkdir(exist_ok=True)
        if (ROOT / "train.csv.zip").exists():
            with zipfile.ZipFile(ROOT / "train.csv.zip") as z:
                z.extract("train.csv", ROOT / "data")
        else:
            import shutil
            shutil.copy(ROOT / "train.csv", ROOT / "data" / "train.csv")
    print("data/train.csv ready")


def build_features():
    """156 features + sigma (cached in outputs/features_esvn.parquet)."""
    d = FC.load()
    meta = {"Timestamp", "Target", "is_test", "sigma"}
    cols = [c for c in d.columns if c not in meta]
    assert len(cols) == 156, len(cols)
    sets = FC.feature_sets(cols)
    print(f"feature table {d.shape}; train rows {int((~d.is_test).sum()):,}; test rows {int(d.is_test.sum()):,}")
    return d, sets


def leakage_audit(d, sets):
    from gemini_idea.leakage import future_tamper_test, static_scan
    issues = static_scan([ROOT / "btc_model" / "features.py", ROOT / "btc_model" / "es_vn.py"])
    print("static scan:", issues or "no issues")
    raw = load_ohlcv("data/train.csv", "test.csv")
    params = fit_hmm(raw[raw.Timestamp >= "2017-01-01"].reset_index(drop=True), fit_end=FC.HMM_FIT_END)

    def builder(x):
        x = x.reset_index(drop=True)
        b = base_features(x)
        out = pd.concat([b, mtf_features(x), hmm_filter(x, params), es_vn_features(x, b),
                         seg_sigma(x).rename("sigma")], axis=1).astype("float64")
        return out, list(out.columns)

    t0 = int(raw.Target.notna().sum())             # row index of the first test bar
    cuts = sorted({t0 - 1, t0, t0 + 700, t0 + 1440, len(raw) - 50})
    tamper = future_tamper_test(raw.drop(columns=["Target"]), cuts, builder=builder)

    # determinism: train lgb_esvn twice (one seed) on the same data and compare predictions
    ts = d.Timestamp
    vs = FC.fold_start(23)
    tr = (d.Target.notna() & ~d.is_test & (ts < vs - FC.EMBARGO)).values
    va = ((ts >= vs) & (ts < vs + pd.Timedelta(days=FC.FOLD_DAYS))).values
    X = d[sets["base_esvn"]].values
    y = np.clip(d.Target.values[tr] / d.sigma.values[tr], -10, 10)
    w = FC.time_weights(ts[tr], vs)
    p1, p2 = (FC.fit_predict("lgb", X[tr], y, w, [X[va]], dict(iters=200, seeds=1))[0] for _ in range(2))
    diff = float(np.abs(p1 - p2).max())
    print(f"determinism: max abs difference between two runs {diff:.1e} (<= 1e-12: {diff <= 1e-12})")
    return dict(static=issues, tamper=tamper, max_diff=diff)


def train_folds(d, sets):
    """A3 x 3 seeds on folds 0-24; the fold-24 (test) models are saved to outputs/segment_A/test_models.pkl."""
    FOLD_DIR.mkdir(parents=True, exist_ok=True)
    spec = {m: (FC.MODELS[m][0], FC.MODELS[m][1], FC.MODELS[m][2], dict(FC.MODELS[m][3], seeds=SEEDS)) for m in A3}
    t0 = time.time()
    for k in range(FC.N_FOLDS + 1):
        path = FOLD_DIR / f"fold_{k:02d}.parquet"
        if path.exists():
            continue
        keep = {} if k == FC.N_FOLDS else None
        R = FC.run_fold(d, k, sets, spec, keep=keep)
        R[R.age == 0].to_parquet(path)
        if keep is not None:
            joblib.dump(keep, FOLD_DIR / "test_models.pkl")
        print(f"  fold {k} done, {time.time() - t0:.0f}s elapsed", flush=True)


def postprocess():
    R = pd.concat([pd.read_parquet(p) for p in sorted(FOLD_DIR.glob("fold_*.parquet"))], ignore_index=True)
    W = R.pivot_table(index=["fold", "Timestamp"], columns="model", values="pred_z").reset_index()
    W = W.merge(R[R.model == A3[0]][["fold", "Timestamp", "y"]], on=["fold", "Timestamp"])
    W = W.sort_values(["fold", "Timestamp"]).reset_index(drop=True)
    W = W.merge(sigma_table(), on="Timestamp", how="left")
    f = W.fold.values
    y = W.y.fillna(0).values                       # the test fold has no labels (never used in any calculation)
    assert CFG["combo"] == "A3" and CFG["h"] == 0 and CFG["clip"] is None

    norm_sd = {}                                    # normalisation constants used by the test fold (from fold 23)
    for m in A3:
        norm_sd[m] = float(W.loc[f == FC.N_FOLDS - 1, m].std())
        W[m] = causal_fold_norm(W[m].values, f)
    zraw = W[A3].mean(axis=1).values
    norm_sd["combo"] = float(zraw[f == FC.N_FOLDS - 1].std())
    z = causal_fold_norm(zraw, f)
    sg = np.minimum(W[CFG["sigma"]].values, CFG["cap"] * W[f"{CFG['sigma']}_med30"].values)
    x = z * sg ** CFG["p"]

    lam = SEG["lam"]
    assert SEG["dims"] == ["wkend"]
    wk = (W.Timestamp.dt.dayofweek >= 5).values
    seg = {lv: fold_corr(z[wk == lv], y[wk == lv], f[wk == lv])[:24] for lv in (False, True)}
    overall = fold_corr(z, y, f)[:24]
    final = x.copy()
    weights = {}
    for k in range(FC.N_FOLDS + 1):
        rows = f == k
        ww = {False: 1.0, True: 1.0}
        if k >= MIN_HIST:
            for lv in (False, True):
                r = np.nanmean(seg[lv][:k]) / np.mean(overall[:k])
                ww[lv] = float(np.clip(1 + lam * (r - 1), 0.5, 2.0))
        final[rows] = x[rows] * np.where(wk[rows], ww[True], ww[False])
        weights[k] = ww

    rho = pd.DataFrame({"z-space (equal-weight blend)": fold_corr(z, y, f)[:24], "x sigma^p": fold_corr(x, y, f)[:24],
                        FINAL: fold_corr(final, y, f)[:24]})
    return dict(W=W, f=f, final=final, rho=rho, weights=weights, norm_sd=norm_sd)


def cv_report(res, audit=None) -> str:
    rho = res["rho"]
    summ = lambda s: dict(sel_mean=s[list(SEL)].mean(), sel_std=s[list(SEL)].std(ddof=0),
                          sel_mms=s[list(SEL)].mean() - s[list(SEL)].std(ddof=0),
                          conf_mean=s[list(CONF)].mean(), all_mean=s.mean(), n_pos=int((s > 0).sum()))
    L = ["# segment_A (final model) -- 24 x 30-day freshness-aligned validation", "",
         "Each fold trains on data up to 1 hour before the fold starts; folds 6-17 are the selection set, "
         "folds 18-23 the confirmation set.", "",
         "| Stage | Folds 6-17 mean | Std | Mean - std | Folds 18-23 mean | All 24 folds mean | Positive folds |",
         "|---|---|---|---|---|---|---|"]
    for name in rho.columns:
        s = summ(rho[name])
        L.append(f"| {name} | {s['sel_mean']:+.4f} | {s['sel_std']:.4f} | {s['sel_mms']:+.4f} | "
                 f"{s['conf_mean']:+.4f} | {s['all_mean']:+.4f} | {s['n_pos']}/24 |")
    L += ["", "Per fold (final): " + ", ".join(f"F{k} {v:+.4f}" for k, v in rho[FINAL].items()), "",
          f"Weekend weights used for the test fold: weekend x{res['weights'][FC.N_FOLDS][True]:.3f}, "
          f"weekday x{res['weights'][FC.N_FOLDS][False]:.3f}",
          "", "The comparison with Row P on the same 5 x 90-day split is in `results/final_cv_comparison.md`.", ""]
    if audit is not None:
        t = audit["tamper"]
        L += ["## Leakage audit", "",
              f"- Future-tampering tests ({len(t)}): all mismatched_cols == 0 = {bool((t.mismatched_cols == 0).all())}, "
              f"bit-identical = {bool(t.identical.all())}, test is sensitive = {bool(t.sensitive.all())}",
              f"- Static scan: {'; '.join(audit['static']) or 'no issues'} (`.fit()` is the HMM fit on training data "
              "before 2024-01; `fillna(0.0)` is a constant fill of the HMM inputs during warm-up)",
              f"- Determinism: max abs difference between two training runs {audit['max_diff']:.1e}", ""]
    (ROOT / "results" / "segment_A_final_cv.md").write_text("\n".join(L), encoding="utf-8")
    return "\n".join(L)


def write_deliverables(res, d):
    W, f, final = res["W"], res["f"], res["final"]
    t = f == FC.N_FOLDS
    scale = 5e-4 / float(final[f == FC.N_FOLDS - 1].std())   # causal scale from fold 23 (does not affect Pearson)
    pred = final[t] * scale
    sample = pd.read_csv(ROOT / "sample_submission.csv")
    assert t.sum() == len(sample) == 2881, "row count is not 2,881"
    assert (pd.to_datetime(sample.Timestamp).values == W.Timestamp[t].values).all(), "timestamps differ from sample_submission.csv"
    sub = pd.DataFrame({"Timestamp": sample.Timestamp, "Prediction": pred})
    assert list(sub.columns) == list(sample.columns)
    assert np.isfinite(sub.Prediction).all() and sub.Prediction.std() > 0
    sub.to_csv(SUBMISSION, index=False)
    back = pd.read_csv(SUBMISSION)
    assert back.shape == sample.shape and (back.Timestamp == sample.Timestamp).all() and np.isfinite(back.Prediction).all()

    raw = load_ohlcv("data/train.csv")
    hmm = fit_hmm(raw[raw.Timestamp >= "2017-01-01"].reset_index(drop=True), fit_end=FC.HMM_FIT_END)
    models = joblib.load(FOLD_DIR / "test_models.pkl")
    bundle = dict(
        pipeline="segment_A", models=models, hmm_params=hmm, feature_sets={m: models[m]["cols"] for m in A3},
        postproc=dict(combo=A3, sigma=CFG["sigma"], cap=CFG["cap"], p=CFG["p"],
                      norm_sd_from_fold23=res["norm_sd"], weekend_weights=res["weights"][FC.N_FOLDS],
                      output_scale=scale),
        train=dict(train_start=FC.TRAIN_START, half_life_days=FC.HALF_LIFE_DAYS, embargo=str(FC.EMBARGO),
                   seeds=list(range(SEEDS))),
    )
    joblib.dump(bundle, MODEL_PKL, compress=3)
    print(f"submission.csv: {sub.shape}, std={sub.Prediction.std():.3e}; model.pkl: {MODEL_PKL.stat().st_size / 2**20:.1f} MB")
    return sub


def main():
    prepare_data()
    d, sets = build_features()
    audit = leakage_audit(d, sets)
    train_folds(d, sets)
    res = postprocess()
    print(cv_report(res, audit))
    write_deliverables(res, d)


if __name__ == "__main__":
    main()
