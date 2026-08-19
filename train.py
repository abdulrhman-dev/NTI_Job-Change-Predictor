"""Train an XGBoost model that matches the notebook and persist a joblib bundle.

Run:
    python train.py --csv aug_train.csv --out artifacts/model_bundle.joblib
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)
from xgboost import XGBClassifier

from app.preprocessing import fit_preprocessing, transform_preprocessing

RANDOM_STATE = 42


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="aug_train.csv")
    parser.add_argument("--out", default="artifacts/model_bundle.joblib")
    parser.add_argument("--n_iter", type=int, default=25,
                        help="RandomizedSearchCV iterations (notebook uses 30)")
    parser.add_argument("--quick", action="store_true",
                        help="Tiny search grid for smoke-testing.")
    args = parser.parse_args()

    print(f"[train] reading {args.csv} ...")
    df = pd.read_csv(args.csv)

    # === replicate notebook cleaning of the FULL frame ===
    if "enrollee_id" in df.columns:
        df.drop(columns="enrollee_id", inplace=True)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

    y = df["target"].astype(int)
    X = df.drop(columns="target")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=RANDOM_STATE,
    )

    # Fit preprocessing on training data only (no leakage).
    print("[train] fitting preprocessing ...")
    X_train_enc, prep_state = fit_preprocessing(X_train)
    X_test_enc = transform_preprocessing(X_test, prep_state)

    # De-dup train exactly like the notebook.
    mask = ~X_train_enc.duplicated()
    X_train_enc = X_train_enc.loc[mask]
    y_train = y_train.loc[X_train_enc.index]

    mask = ~X_test_enc.duplicated()
    X_test_enc = X_test_enc.loc[mask]
    y_test = y_test.loc[X_test_enc.index]

    print(
        f"[train] X_train shape: {X_train_enc.shape}, X_test shape: {X_test_enc.shape}")

    # === XGBoost tuning (same distribution as the notebook) ===
    spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    base = XGBClassifier(
        eval_metric="logloss",
        scale_pos_weight=spw,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        tree_method="hist",
    )

    if args.quick:
        dist = {
            "n_estimators":     [200],
            "max_depth":        [4, 6],
            "learning_rate":    [0.1],
            "subsample":        [0.9],
            "colsample_bytree": [0.9],
        }
        n_iter = 2
    else:
        dist = {
            "n_estimators":     randint(200, 700),
            "max_depth":        randint(3, 10),
            "learning_rate":    uniform(0.01, 0.29),
            "subsample":        uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4),
            "gamma":            uniform(0, 5),
            "reg_lambda":       uniform(0, 3),
        }
        n_iter = args.n_iter

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        base, dist, n_iter=n_iter, scoring="roc_auc",
        cv=cv, n_jobs=-1, verbose=1, random_state=RANDOM_STATE,
    )
    t0 = time.time()
    print(
        f"[train] RandomizedSearchCV over XGBoost ({n_iter} iters, 5-fold) ...")
    search.fit(X_train_enc, y_train)
    print(f"[train] tuning took {time.time()-t0:0.1f}s")
    print(f"[train] best params: {search.best_params_}")
    print(f"[train] best CV ROC-AUC: {search.best_score_:.4f}")

    best_model = search.best_estimator_

    y_pred = best_model.predict(X_test_enc)
    y_proba = best_model.predict_proba(X_test_enc)[:, 1]
    metrics = {
        "cv_best_roc_auc":     float(search.best_score_),
        "test_accuracy":       float(accuracy_score(y_test, y_pred)),
        "test_precision":      float(precision_score(y_test, y_pred)),
        "test_recall":         float(recall_score(y_test, y_pred)),
        "test_f1":             float(f1_score(y_test, y_pred)),
        "test_roc_auc":        float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix":    confusion_matrix(y_test, y_pred).tolist(),
        "best_params":         {k: (int(v) if isinstance(v, np.integer) else
                                    float(v) if isinstance(v, np.floating) else v)
                                for k, v in search.best_params_.items()},
        "n_train_rows":        int(len(X_train_enc)),
        "n_test_rows":         int(len(X_test_enc)),
        "feature_columns":     prep_state.final_columns,
    }

    print("\n=== TEST SET METRICS ===")
    for k in ("test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"):
        print(f"{k:>16}: {metrics[k]:.4f}")
    print("\n" + classification_report(y_test, y_pred))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Persist the fitted booster in XGBoost's own portable .ubj format instead
    # of relying on pickling the XGBClassifier wrapper (which breaks across
    # xgboost/sklearn version upgrades). Only JSON/plain-Python metadata goes
    # into the joblib bundle.
    booster_filename = out.stem + "_booster.ubj"
    best_model.get_booster().save_model(str(out.parent / booster_filename))

    bundle = {
        "booster_filename": booster_filename,
        "xgb_init_params": best_model.get_params(),
        "preprocessor": prep_state,
        "metrics": metrics,
        "sklearn_columns": prep_state.final_columns,
    }
    joblib.dump(bundle, out)
    with open(out.with_suffix(".metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[train] saved booster → {out.parent / booster_filename}")
    print(f"[train] saved bundle → {out} ({out.stat().st_size/1024:.1f} KB)")
    print(f"[train] saved metrics → {out.with_suffix('.metrics.json')}")


if __name__ == "__main__":
    main()
