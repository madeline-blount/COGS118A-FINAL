import os
import glob
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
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
CSV_PATH = os.path.join(DATASET_ROOT, "LS.csv")
AUDIO_DIR = os.path.join(DATASET_ROOT, "LS")

RESULTS_PATH = "ls_results_3splits.csv"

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
            "This script requires librosa for audio feature extraction.\n"
            "Install with: pip install librosa\n"
            f"Original error: {e}"
        )

def extract_mfcc_features(wav_path):
    librosa = _import_librosa()

    y, sr = librosa.load(wav_path, sr=TARGET_SR, mono=True)
    if y.size == 0:
        return None

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)

    feats = [
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
    ]

    if USE_DELTAS:
        d1 = librosa.feature.delta(mfcc)
        d2 = librosa.feature.delta(mfcc, order=2)
        feats += [
            np.mean(d1, axis=1),
            np.std(d1, axis=1),
            np.mean(d2, axis=1),
            np.std(d2, axis=1),
        ]

    return np.concatenate(feats).astype(float)

# =========================
# Helpers
# =========================
def report_cm(name, y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"{name} CM: TN={tn} FP={fp} FN={fn} TP={tp}")
    return tn, fp, fn, tp

# =========================
# Experiment parameters
# =========================
N_FOLDS = 5

# Random Forest
RF_TREES = 200
RF_MAX_FEATURES = [4, 8]  # clipped to <= num_features automatically

# XGBoost
XGB_TREES = [50, 100]
XGB_MAX_DEPTH = 3

# Neural Net
ANN_HIDDEN_UNITS = [8, 32]
ANN_MOMENTUM = [0.0, 0.5]
ANN_EPOCHS = 50
ANN_BATCH_SIZE = 64
ANN_LR = 0.01

# =========================
# Metrics
# =========================
def metrics(y_true, y_prob):
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "auc": roc_auc_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)
    }

def build_ann(input_dim, hidden_units):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(hidden_units, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    return model

# =========================
# Load LS dataset (Normal vs Abnormal)
# =========================
def load_ls_dataset():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Missing LS.csv at: {CSV_PATH}")
    if not os.path.isdir(AUDIO_DIR):
        raise FileNotFoundError(f"Missing LS/ folder at: {AUDIO_DIR}")

    df = pd.read_csv(CSV_PATH, sep=None, engine="python")

    TYPE_COL = "Lung Sound Type"
    ID_COL = "Lung Sound ID"

    if TYPE_COL not in df.columns or ID_COL not in df.columns:
        raise ValueError(
            f"Expected columns not found.\n"
            f"Found: {list(df.columns)}\n"
            f"Need: {TYPE_COL} and {ID_COL}"
        )

    wav_paths = glob.glob(os.path.join(AUDIO_DIR, "*.wav"))
    by_base = {os.path.basename(p): p for p in wav_paths}
    by_stem = {os.path.splitext(os.path.basename(p))[0]: p for p in wav_paths}

    X_list, y_list = [], []
    missing = 0

    for _, row in df.iterrows():
        sound_type = str(row[TYPE_COL]).strip()
        y = 0 if sound_type.lower() == "normal" else 1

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

    if len(X_list) == 0:
        raise RuntimeError(
            "No usable samples loaded. Likely Sound IDs don't match wav stems.\n"
            f"Missing wav matches: {missing}"
        )

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=int)

    print("\nDataset summary (Lung: Normal vs Abnormal):")
    print(f"Samples used: {len(y)}")
    print(f"Missing wav matches: {missing}")
    print(f"X shape: {X.shape}")
    print(f"Class distribution [normal(0), abnormal(1)]: {np.bincount(y)}")

    return X, y

# =========================
# Run one split experiment
# =========================
def run_one_split(X, y, pool_frac, n_folds=N_FOLDS, seed=SEED):
    """
    For a given split:
      - Take pool_frac of data as CV pool
      - Hold out the rest as test
      - Run KFold on pool, tune per fold, evaluate on fixed test set
      - Return a DataFrame of per-trial metrics for RF/XGB/ANN
    """
    n = len(y)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)

    n_pool = int(round(pool_frac * n))
    pool_idx = idx[:n_pool]
    test_idx = idx[n_pool:]

    X_pool, y_pool = X[pool_idx], y[pool_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    print("\n------------------------------")
    print(f"Split {int(pool_frac*100)}/{int((1-pool_frac)*100)}")
    print(f"Pool size: {len(X_pool)} | Test size: {len(X_test)}")
    print("Pool class counts:", np.bincount(y_pool))
    print("Test class counts:", np.bincount(y_test))

    if len(X_pool) < n_folds:
        raise ValueError(f"Pool size ({len(X_pool)}) too small for {n_folds}-fold CV.")

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rf_mf_grid = sorted({max(1, min(mf, X.shape[1])) for mf in RF_MAX_FEATURES})

    results = []

    for trial, (train_idx, val_idx) in enumerate(kf.split(X_pool), start=1):
        print(f"\n=== Split {int(pool_frac*100)}/{int((1-pool_frac)*100)} | Trial {trial} ===")

        X_train, y_train = X_pool[train_idx], y_pool[train_idx]
        X_val, y_val = X_pool[val_idx], y_pool[val_idx]

        # -------------------------
        # Random Forest
        # -------------------------
        best_rf, best_auc = None, -1
        for mf in rf_mf_grid:
            rf = RandomForestClassifier(
                n_estimators=RF_TREES,
                max_features=mf,
                random_state=seed,
                n_jobs=-1
            )
            rf.fit(X_train, y_train)
            auc = roc_auc_score(y_val, rf.predict_proba(X_val)[:, 1])
            if auc > best_auc:
                best_auc, best_rf = auc, rf

        rf_probs = best_rf.predict_proba(X_test)[:, 1]
        m = metrics(y_test, rf_probs)
        tn, fp, fn, tp = report_cm("RF", y_test, rf_probs)
        results.append({
            "split_pool_frac": pool_frac,
            "split_name": f"{int(pool_frac*100)}/{int((1-pool_frac)*100)}",
            "trial": trial,
            "model": "RF",
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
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

        xgb_probs = best_xgb.predict_proba(X_test)[:, 1]
        m = metrics(y_test, xgb_probs)
        tn, fp, fn, tp = report_cm("XGB", y_test, xgb_probs)
        results.append({
            "split_pool_frac": pool_frac,
            "split_name": f"{int(pool_frac*100)}/{int((1-pool_frac)*100)}",
            "trial": trial,
            "model": "XGB",
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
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

        ann_probs = best_ann.predict(Xte, verbose=0).ravel()
        m = metrics(y_test, ann_probs)
        tn, fp, fn, tp = report_cm("ANN", y_test, ann_probs)
        results.append({
            "split_pool_frac": pool_frac,
            "split_name": f"{int(pool_frac*100)}/{int((1-pool_frac)*100)}",
            "trial": trial,
            "model": "ANN",
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            **m
        })
        print(f"ANN AUC: {m['auc']:.3f}")

    return pd.DataFrame(results)

# =========================
# Main: run 3 splits and output ls_3split_results
# =========================
def run():
    X, y = load_ls_dataset()

    split_fracs = [0.20, 0.50, 0.80]  # pool/test
    all_results = []

    for pool_frac in split_fracs:
        split_df = run_one_split(X, y, pool_frac=pool_frac, n_folds=N_FOLDS, seed=SEED)
        all_results.append(split_df)

    # Required output dataframe name (per your request)
    global ls_3split_results
    ls_3split_results = pd.concat(all_results, ignore_index=True)

    ls_3split_results.to_csv(RESULTS_PATH, index=False)

    print(f"\nSaved results to {RESULTS_PATH}")
    print("\nMean metrics by split and model:")
    print(
        ls_3split_results
        .groupby(["split_name", "model"])[["auc", "accuracy", "precision", "recall", "f1"]]
        .mean()
    )

if __name__ == "__main__":
    run()
