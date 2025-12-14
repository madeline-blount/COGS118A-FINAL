"""
Fast experimental replication of classifier comparison
Dataset: diabetes_binary_health_indicators_BRFSS2015.csv

Update:
- Subsample a smaller dataset (default 5000 rows) BEFORE doing 20/80, 50/50, 80/20 splits
- Output a dataframe called diabetes_3split_results with all results
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, accuracy_score,
    precision_score, recall_score, f1_score
)

from xgboost import XGBClassifier

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers.legacy import SGD

# -----------------------------
# Reproducibility
# -----------------------------
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# -----------------------------
# Paths
# -----------------------------
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "diabetes_indicators" / "diabetes_binary_health_indicators_BRFSS2015.csv"
RESULTS_PATH = ROOT / "results_log_3splits_subsampled.csv"

# -----------------------------
# Experiment parameters (FAST)
# -----------------------------
N_FOLDS = 5
SUBSAMPLE_N = 5000  # <-- NEW: size of working subset

# -----------------------------
# FAST hyperparameter grids
# -----------------------------
RF_TREES = 200
RF_MAX_FEATURES = [4, 8]

XGB_TREES = [50, 100]
XGB_MAX_DEPTH = 3

ANN_HIDDEN_UNITS = [8, 32]
ANN_MOMENTUM = [0.0, 0.5]
ANN_EPOCHS = 50
ANN_BATCH_SIZE = 64
ANN_LR = 0.01

# -----------------------------
# Utility: metrics
# -----------------------------
def metrics(y_true, y_prob):
    y_true = np.asarray(y_true).ravel().astype(int)
    y_prob = np.asarray(y_prob).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "auc": roc_auc_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

# -----------------------------
# ANN model
# -----------------------------
def build_ann(input_dim, hidden_units):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(hidden_units, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    return model

# -----------------------------
# Run one split experiment
# -----------------------------
def run_one_split(X, y, pool_frac, n_folds=N_FOLDS, seed=SEED):
    """
    pool_frac: fraction of *subsampled* data used for CV pool (rest is held-out test)
              e.g., 0.2 => 20/80 pool/test
    """
    n = len(y)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)

    n_pool = int(round(pool_frac * n))
    pool_idx = idx[:n_pool]
    test_idx = idx[n_pool:]

    X_pool, y_pool = X.iloc[pool_idx], y[pool_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]

    if len(X_pool) < n_folds:
        raise ValueError(f"Pool size ({len(X_pool)}) too small for {n_folds}-fold CV.")

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    results = []
    for trial, (train_idx, val_idx) in enumerate(kf.split(X_pool), start=1):
        print(f"\n=== Split {int(pool_frac*100)}/{int((1-pool_frac)*100)} | Trial {trial} ===")

        X_train, y_train = X_pool.iloc[train_idx], y_pool[train_idx]
        X_val, y_val = X_pool.iloc[val_idx], y_pool[val_idx]

        # -------------------------
        # Random Forest
        # -------------------------
        best_rf, best_auc = None, -1
        for mf in RF_MAX_FEATURES:
            mf_eff = max(1, min(mf, X_train.shape[1]))  # clip to valid range
            rf = RandomForestClassifier(
                n_estimators=RF_TREES,
                max_features=mf_eff,
                random_state=seed,
                n_jobs=-1
            )
            rf.fit(X_train, y_train)
            auc = roc_auc_score(y_val, rf.predict_proba(X_val)[:, 1])
            if auc > best_auc:
                best_auc, best_rf = auc, rf

        m = metrics(y_test, best_rf.predict_proba(X_test)[:, 1])
        results.append({
            "subset_n": n,
            "split_pool_frac": pool_frac,
            "split_name": f"{int(pool_frac*100)}/{int((1-pool_frac)*100)}",
            "trial": trial,
            "model": "RF",
            **m
        })
        print(f"RF AUC: {m['auc']:.3f}")

        # -------------------------
        # XGBoost
        # -------------------------
        best_xgb, best_auc = None, -1
        for n_estimators in XGB_TREES:
            xgb = XGBClassifier(
                n_estimators=n_estimators,
                max_depth=XGB_MAX_DEPTH,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1
            )
            xgb.fit(X_train, y_train)
            auc = roc_auc_score(y_val, xgb.predict_proba(X_val)[:, 1])
            if auc > best_auc:
                best_auc, best_xgb = auc, xgb

        m = metrics(y_test, best_xgb.predict_proba(X_test)[:, 1])
        results.append({
            "subset_n": n,
            "split_pool_frac": pool_frac,
            "split_name": f"{int(pool_frac*100)}/{int((1-pool_frac)*100)}",
            "trial": trial,
            "model": "XGB",
            **m
        })
        print(f"XGB AUC: {m['auc']:.3f}")

        # -------------------------
        # Neural Network
        # -------------------------
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_train)
        Xva = scaler.transform(X_val)
        Xte = scaler.transform(X_test)

        best_ann, best_auc = None, -1
        for hu in ANN_HIDDEN_UNITS:
            for mom in ANN_MOMENTUM:
                ann = build_ann(Xtr.shape[1], hu)
                ann.compile(
                    optimizer=SGD(learning_rate=ANN_LR, momentum=mom),
                    loss="binary_crossentropy"
                )
                ann.fit(
                    Xtr, y_train,
                    validation_data=(Xva, y_val),
                    epochs=ANN_EPOCHS,
                    batch_size=ANN_BATCH_SIZE,
                    verbose=0
                )
                auc = roc_auc_score(y_val, ann.predict(Xva, verbose=0).ravel())
                if auc > best_auc:
                    best_auc, best_ann = auc, ann

        m = metrics(y_test, best_ann.predict(Xte, verbose=0).ravel())
        results.append({
            "subset_n": n,
            "split_pool_frac": pool_frac,
            "split_name": f"{int(pool_frac*100)}/{int((1-pool_frac)*100)}",
            "trial": trial,
            "model": "ANN",
            **m
        })
        print(f"ANN AUC: {m['auc']:.3f}")

    return pd.DataFrame(results)

# -----------------------------
# Main experiment: subsample + 3 splits
# -----------------------------
def run():
    df = pd.read_csv(DATA_PATH)

    # ---- NEW: subsample BEFORE splitting ----
    if SUBSAMPLE_N is not None and SUBSAMPLE_N < len(df):
        df_sub = df.sample(n=SUBSAMPLE_N, random_state=SEED).reset_index(drop=True)
    else:
        df_sub = df

    X = df_sub.drop(columns=["Diabetes_binary"])
    y = df_sub["Diabetes_binary"].values

    print(f"Using subset size: {len(df_sub)} (of full {len(df)})")

    split_fracs = [0.20, 0.50, 0.80]  # pool/test fractions
    all_results = []

    for pool_frac in split_fracs:
        split_df = run_one_split(X, y, pool_frac=pool_frac, n_folds=N_FOLDS, seed=SEED)
        all_results.append(split_df)

    global diabetes_3split_results
    diabetes_3split_results = pd.concat(all_results, ignore_index=True)

    diabetes_3split_results.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved results to {RESULTS_PATH}")
    print("\nMean metrics by split and model:")
    print(
        diabetes_3split_results
        .groupby(["split_name", "model"])[["auc", "accuracy", "precision", "recall", "f1"]]
        .mean()
    )

if __name__ == "__main__":
    run()

