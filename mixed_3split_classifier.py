# mixed_3split_classifier.py
# Mixed lung abnormal classifier with robust CV for small datasets.
# - 3 splits: 20/80, 50/50, 80/20 (pool/test)
# - StratifiedKFold on pool
# - Hyperparam selection uses AUC when possible, otherwise falls back to accuracy
# - Writes: mixed_3split_results.csv
# - Creates dataframe: mixed_3split_results

import os
import glob
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers.legacy import SGD

# =========================
# Reproducibility
# =========================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================
# Paths (run from HLS-CMDS/)
# =========================
DATASET_ROOT = "HLS-CMDS"
CSV_PATH = os.path.join(DATASET_ROOT, "Mix.csv")
AUDIO_DIR = os.path.join(DATASET_ROOT, "Mix")

RESULTS_PATH = "mixed_3split_results.csv"

# =========================
# Task definition
# =========================
NORMAL_STR = "normal"  # "Normal" -> 0, else -> 1

# =========================
# Audio feature extraction
# =========================
TARGET_SR = 22050
N_MFCC = 20
USE_DELTAS = True

def _import_librosa():
    try:
        import librosa
        return librosa
    except Exception as e:
        raise ImportError(
            "This script requires librosa.\n"
            "Install with: pip install librosa\n"
            f"Original error: {e}"
        )

def extract_mfcc_features(wav_path: str):
    librosa = _import_librosa()
    y, sr = librosa.load(wav_path, sr=TARGET_SR, mono=True)
    if y.size == 0:
        return None

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    feats = [np.mean(mfcc, axis=1), np.std(mfcc, axis=1)]

    if USE_DELTAS:
        d1 = librosa.feature.delta(mfcc)
        d2 = librosa.feature.delta(mfcc, order=2)
        feats += [
            np.mean(d1, axis=1), np.std(d1, axis=1),
            np.mean(d2, axis=1), np.std(d2, axis=1),
        ]

    return np.concatenate(feats).astype(float)

# =========================
# Experiment parameters
# =========================
N_FOLDS = 5
SPLIT_FRACS = [0.20, 0.50, 0.80]  # pool/test

RF_TREES = 200
RF_MAX_FEATURES = [4, 8]  # clipped

XGB_TREES = [50, 100]
XGB_MAX_DEPTH = 3

ANN_HIDDEN_UNITS = [8, 32]
ANN_MOMENTUM = [0.0, 0.5]
ANN_EPOCHS = 50
ANN_BATCH_SIZE = 64
ANN_LR = 0.01

# =========================
# Metrics + safe scoring
# =========================
def metrics(y_true, y_prob):
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    # AUC only if both classes present
    if len(np.unique(y_true)) == 2:
        out["auc"] = roc_auc_score(y_true, y_prob)
    else:
        out["auc"] = np.nan
    return out

def confusion(y_true, y_prob, thresh=0.5):
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = (np.asarray(y_prob).ravel() >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return tn, fp, fn, tp

def safe_auc(y_true, y_prob):
    """Return AUC or np.nan if undefined (single-class y_true)."""
    y_true = np.asarray(y_true).astype(int).ravel()
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, np.asarray(y_prob).ravel())

def selection_score(y_val, y_prob):
    """
    Prefer AUC; if undefined, fall back to accuracy.
    This prevents best_model from staying None on tiny folds.
    """
    auc = safe_auc(y_val, y_prob)
    if np.isfinite(auc):
        return auc
    y_pred = (np.asarray(y_prob).ravel() >= 0.5).astype(int)
    return accuracy_score(np.asarray(y_val).astype(int).ravel(), y_pred)

# =========================
# ANN model
# =========================
def build_ann(input_dim, hidden_units):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(hidden_units, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    return model

# =========================
# Load dataset
# =========================
def load_mix_dataset():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Missing Mix.csv at: {CSV_PATH}")
    if not os.path.isdir(AUDIO_DIR):
        raise FileNotFoundError(f"Missing Mix/ folder at: {AUDIO_DIR}")

    df = pd.read_csv(CSV_PATH, sep=None, engine="python")
    TYPE_COL = "Lung Sound Type"
    ID_COL = "Mixed Sound ID"

    if TYPE_COL not in df.columns or ID_COL not in df.columns:
        raise ValueError(
            f"Expected columns not found.\n"
            f"Found: {list(df.columns)}\n"
            f"Need: '{TYPE_COL}' and '{ID_COL}'"
        )

    wav_paths = glob.glob(os.path.join(AUDIO_DIR, "*.wav"))
    by_base = {os.path.basename(p): p for p in wav_paths}
    by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in wav_paths}

    X_list, y_list, ids_list = [], [], []
    missing = 0

    for _, row in df.iterrows():
        lung_type = str(row[TYPE_COL]).strip()
        y = 0 if lung_type.lower() == NORMAL_STR else 1

        sid = str(row[ID_COL]).strip()

        wav_path = None
        if sid in by_stem:
            wav_path = by_stem[sid]
        elif sid + ".wav" in by_base:
            wav_path = by_base[sid + ".wav"]
        elif sid in by_base:
            wav_path = by_base[sid]

        if wav_path is None:
            missing += 1
            continue

        feats = extract_mfcc_features(wav_path)
        if feats is None or not np.all(np.isfinite(feats)):
            continue

        X_list.append(feats)
        y_list.append(y)
        ids_list.append(sid)

    if len(X_list) == 0:
        raise RuntimeError(
            "No usable samples loaded.\n"
            f"Missing wav matches: {missing}"
        )

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=int)
    ids = np.array(ids_list)

    print("\nDataset summary (Mixed audio labeled by Lung Sound Type):")
    print(f"Samples used: {len(y)}")
    print(f"Missing wav matches: {missing}")
    print(f"X shape: {X.shape}")
    print(f"Class distribution [normal(0), abnormal(1)]: {np.bincount(y)}")

    return X, y, ids

# =========================
# One split experiment
# =========================
def run_one_split(X, y, ids, pool_frac, n_folds=N_FOLDS, seed=SEED):
    n = len(y)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)

    n_pool = int(round(pool_frac * n))
    pool_idx = perm[:n_pool]
    test_idx = perm[n_pool:]

    X_pool, y_pool, ids_pool = X[pool_idx], y[pool_idx], ids[pool_idx]
    X_test, y_test, ids_test = X[test_idx], y[test_idx], ids[test_idx]

    split_name = f"{int(pool_frac*100)}/{100-int(pool_frac*100)}"

    print("\n------------------------------")
    print(f"Split {split_name}")
    print(f"Pool size: {len(X_pool)} | Test size: {len(X_test)}")
    print("Pool class counts:", np.bincount(y_pool))
    print("Test class counts:", np.bincount(y_test))
    print("ID overlap pool/test:", len(set(ids_pool).intersection(set(ids_test))))

    # If the pool is too small, reduce folds automatically (still stratified)
    min_class = np.min(np.bincount(y_pool)) if len(np.unique(y_pool)) == 2 else 0
    max_folds_allowed = int(min_class) if min_class > 0 else 2
    folds = min(n_folds, max_folds_allowed)
    folds = max(2, folds)

    if folds != n_folds:
        print(f"[NOTE] Reducing N_FOLDS from {n_folds} -> {folds} due to small pool class counts.")

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    rf_mf_grid = sorted({max(1, min(mf, X.shape[1])) for mf in RF_MAX_FEATURES})

    results = []
    for trial, (train_idx, val_idx) in enumerate(skf.split(X_pool, y_pool), start=1):
        print(f"\n=== Split {split_name} | Trial {trial} ===")

        X_train, y_train = X_pool[train_idx], y_pool[train_idx]
        X_val, y_val = X_pool[val_idx], y_pool[val_idx]

        # -------------------------
        # Random Forest
        # -------------------------
        best_rf, best_score = None, -np.inf
        for mf in rf_mf_grid:
            # if a fold's training set is single-class, RF can still fit but is useless; skip it
            if len(np.unique(y_train)) < 2:
                continue

            rf = RandomForestClassifier(
                n_estimators=RF_TREES,
                max_features=mf,
                random_state=seed,
                n_jobs=-1
            )
            rf.fit(X_train, y_train)
            val_prob = rf.predict_proba(X_val)[:, 1]
            score = selection_score(y_val, val_prob)
            if score > best_score:
                best_score, best_rf = score, rf

        if best_rf is None:
            raise RuntimeError(f"RF could not be trained on split {split_name}, trial {trial} (likely single-class fold).")

        rf_probs = best_rf.predict_proba(X_test)[:, 1]
        m = metrics(y_test, rf_probs)
        tn, fp, fn, tp = confusion(y_test, rf_probs)
        results.append({
            "split_pool_frac": pool_frac,
            "split_name": split_name,
            "trial": trial,
            "model": "RF",
            **m,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "folds_used": folds,
        })
        print(f"RF score(sel): {best_score:.3f} | test AUC: {m['auc'] if np.isfinite(m['auc']) else np.nan:.3f}")

        # -------------------------
        # XGBoost
        # -------------------------
        best_xgb, best_score = None, -np.inf
        for n_estimators in XGB_TREES:
            if len(np.unique(y_train)) < 2:
                continue

            xgb = XGBClassifier(
                n_estimators=n_estimators,
                max_depth=XGB_MAX_DEPTH,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1
            )
            xgb.fit(X_train, y_train)
            val_prob = xgb.predict_proba(X_val)[:, 1]
            score = selection_score(y_val, val_prob)
            if score > best_score:
                best_score, best_xgb = score, xgb

        if best_xgb is None:
            raise RuntimeError(f"XGB could not be trained on split {split_name}, trial {trial}.")

        xgb_probs = best_xgb.predict_proba(X_test)[:, 1]
        m = metrics(y_test, xgb_probs)
        tn, fp, fn, tp = confusion(y_test, xgb_probs)
        results.append({
            "split_pool_frac": pool_frac,
            "split_name": split_name,
            "trial": trial,
            "model": "XGB",
            **m,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "folds_used": folds,
        })
        print(f"XGB score(sel): {best_score:.3f} | test AUC: {m['auc'] if np.isfinite(m['auc']) else np.nan:.3f}")

        # -------------------------
        # Neural Network
        # -------------------------
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_train)
        Xva = scaler.transform(X_val)
        Xte = scaler.transform(X_test)

        best_ann, best_score = None, -np.inf
        for hu in ANN_HIDDEN_UNITS:
            for mom in ANN_MOMENTUM:
                if len(np.unique(y_train)) < 2:
                    continue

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
                val_prob = ann.predict(Xva, verbose=0).ravel()
                score = selection_score(y_val, val_prob)
                if score > best_score:
                    best_score, best_ann = score, ann

        if best_ann is None:
            raise RuntimeError(f"ANN could not be trained on split {split_name}, trial {trial}.")

        ann_probs = best_ann.predict(Xte, verbose=0).ravel()
        m = metrics(y_test, ann_probs)
        tn, fp, fn, tp = confusion(y_test, ann_probs)
        results.append({
            "split_pool_frac": pool_frac,
            "split_name": split_name,
            "trial": trial,
            "model": "ANN",
            **m,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "folds_used": folds,
        })
        print(f"ANN score(sel): {best_score:.3f} | test AUC: {m['auc'] if np.isfinite(m['auc']) else np.nan:.3f}")

    return pd.DataFrame(results)

# =========================
# Main
# =========================
def run():
    X, y, ids = load_mix_dataset()

    all_results = []
    for pool_frac in SPLIT_FRACS:
        split_df = run_one_split(X, y, ids, pool_frac=pool_frac, n_folds=N_FOLDS, seed=SEED)
        all_results.append(split_df)

    global mixed_3split_results
    mixed_3split_results = pd.concat(all_results, ignore_index=True)

    mixed_3split_results.to_csv(RESULTS_PATH, index=False)

    print(f"\nSaved results to {RESULTS_PATH}")
    print("\nMean metrics by split and model:")
    print(
        mixed_3split_results
        .groupby(["split_name", "model"])[["auc", "accuracy", "precision", "recall", "f1"]]
        .mean()
    )

if __name__ == "__main__":
    run()

