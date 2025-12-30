"""Tune, train, calibrate, pick a threshold, evaluate, save.
Author: Meraol Alemayehu

Usage: python -m fraud.train --trials 30
"""
import argparse
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (PrecisionRecallDisplay, average_precision_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from .config import (CHARGEBACK_FEE, DATA_PATH, MODEL_DIR, REPORT_DIR,
                     REVIEW_COST, SEED, SPLITS)
from .data import generate
from .features import FEATURE_NAMES, build_features


def total_cost(y, flagged, amount):
    missed = (y == 1) & ~flagged
    return float(flagged.sum() * REVIEW_COST + (amount[missed] + CHARGEBACK_FEE).sum())


def best_threshold(y, p, amount):
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), np.quantile(p, np.linspace(0.9, 0.999, 100))]))
    return float(min(grid, key=lambda t: total_cost(y, p >= t, amount)))


def main(trials):
    for folder in (DATA_PATH.parent, MODEL_DIR, REPORT_DIR):
        folder.mkdir(exist_ok=True)
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = generate()
        df.to_csv(DATA_PATH, index=False)

    X, store = build_features(df)
    y, amount = df.is_fraud.to_numpy(), df.amount.to_numpy()
    cut = [int(len(df) * s) for s in SPLITS]
    tr, va = slice(0, cut[0]), slice(cut[0], cut[1])
    ca, te = slice(cut[1], cut[2]), slice(cut[2], cut[3])

    dtrain = xgb.DMatrix(X.iloc[tr], label=y[tr])
    dvalid = xgb.DMatrix(X.iloc[va], label=y[va])
    base = {"objective": "binary:logistic", "eval_metric": "aucpr",
            "tree_method": "hist", "seed": SEED}
    imbalance = (y[tr] == 0).sum() / (y[tr] == 1).sum()

    def fit(params):
        return xgb.train({**base, **params}, dtrain, 800, evals=[(dvalid, "valid")],
                         early_stopping_rounds=40, verbose_eval=False)

    def objective(trial):
        params = {
            "eta": trial.suggest_float("eta", 0.02, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "lambda": trial.suggest_float("lambda", 0.1, 20, log=True),
            "alpha": trial.suggest_float("alpha", 1e-3, 5, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, imbalance, log=True),
        }
        return fit(params).best_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    model = fit(study.best_params)
    model = model[: model.best_iteration + 1]

    def raw(part):
        return model.predict(xgb.DMatrix(X.iloc[part]))

    calibrator = IsotonicRegression(out_of_bounds="clip").fit(raw(ca), y[ca])
    threshold = best_threshold(y[ca], calibrator.predict(raw(ca)), amount[ca])

    p_raw = raw(te)
    p = calibrator.predict(p_raw)
    flag = p >= threshold
    yt = y[te]
    tn, fp, fn, tp = confusion_matrix(yt, flag).ravel()
    by_type = (df.iloc[te].assign(hit=flag).query("is_fraud == 1")
               .groupby("fraud_type").hit.mean().round(3).to_dict())
    metrics = {
        "test_rows": int(len(yt)), "test_frauds": int(yt.sum()),
        "pr_auc": average_precision_score(yt, p_raw),
        "roc_auc": roc_auc_score(yt, p_raw),
        "brier": brier_score_loss(yt, p),
        "threshold": threshold,
        "precision": precision_score(yt, flag),
        "recall": recall_score(yt, flag),
        "f1": f1_score(yt, flag),
        "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        "cost_with_model": total_cost(yt, flag, amount[te]),
        "cost_without_model": total_cost(yt, np.zeros(len(yt), bool), amount[te]),
        "recall_by_fraud_type": by_type,
        "best_params": study.best_params,
    }

    model.save_model(MODEL_DIR / "xgb_fraud.json")
    joblib.dump(calibrator, MODEL_DIR / "calibrator.joblib")
    joblib.dump(store, MODEL_DIR / "feature_store.joblib", compress=3)
    (MODEL_DIR / "meta.json").write_text(json.dumps(
        {"threshold": threshold, "features": FEATURE_NAMES}, indent=2))
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    PrecisionRecallDisplay.from_predictions(yt, p_raw, name="XGBoost")
    plt.title("Precision-Recall (test period)")
    plt.savefig(REPORT_DIR / "pr_curve.png", dpi=140)
    plt.close()

    contrib = model.predict(xgb.DMatrix(X.iloc[te]), pred_contribs=True)[:, :-1]
    importance = pd.Series(np.abs(contrib).mean(0), index=FEATURE_NAMES).nlargest(15)
    importance[::-1].plot.barh(figsize=(8, 6))
    plt.title("Mean |SHAP| value")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "shap_importance.png", dpi=140)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    main(parser.parse_args().trials)
