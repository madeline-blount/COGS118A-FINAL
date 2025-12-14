# stress_classifier_3splits.py
# Train RF / XGBoost / ANN on WESAD (stress vs non-stress) using:
#   - 3 different pool/test splits: 20/80, 50/50, 80/20
#   - For each split: fixed holdout test set + KFold on pool for hyperparam selection (per fold)
#   - Evaluate on the same test set each trial
#
# Produces a dataframe called `wesad_3split_results` with all results.

import os
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers.legacy import SGD

# =========================
# Configuration
# =========================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_ROOT = "WESAD"
RESULTS_PATH = "wesad_results_3splits.csv"

# Windowing (seconds)
WINDOW_SECONDS = 60
STEP_SECONDS = 60

# Label sampling rate in WESAD pkl
FS_LABEL = 700

# Sampling rates
FS_MAP = {
    ("wrist", "EDA"): 4,
    ("wrist", "TEMP"): 4,
    ("wrist", "BVP"): 64,
    ("wrist", "ACC"): 32,

    ("chest", "ACC"): 700,
    ("chest", "ECG"): 700,
    ("chest", "EDA"): 700,
    ("chest", "EMG"): 700,
    ("chest", "RESP"): 700,
    ("chest", "TEMP"): 700,
}

# Label IDs (per WESAD description)
LABEL_UNDEFINED = 0
LABEL_BASELINE  = 1
LABEL_STRESS    = 2
LABEL_AMUSE     = 3
LABEL_MEDIT     = 4
LABEL_IGNORE    = {5, 6, 7}

NON_STRESS_LABELS = {LABEL_BASELINE, LABEL_AMUSE, LABEL_MEDIT}
STRESS_LABELS = {LABEL_STRESS}
VALID_LABELS = NON_STRESS_LABELS | STRESS_LABELS  # {1,2,3,4}

# Window -> binary label rule
STRESS_RULE = "any"  # "any" or "majority"

# -----------------------------
# Experiment parameters (FAST)
# -----------------------------
N_FOLDS = 5

# -----------------------------
# FAST hyperparameter grids
# -----------------------------
RF_TREES = 200
RF_MAX_FEATURES = [2, 4]

XGB_TREES = [50, 100]
XGB_MAX_DEPTH = 3

ANN_HIDDEN_UNITS = [8, 32]
ANN_MOMENTUM = [0.0, 0.5]
ANN_EPOCHS = 50
ANN_BATCH_SIZE = 64
ANN_LR = 0.01

# =========================
# Utility: metrics
# =========================
def metrics(y_true, y_prob):
    y_prob = np.asarray(y_prob).ravel()
    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "auc": roc_auc_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

# =========================
# Feature extraction
# =========================
def extract_features_1d(x: np.ndarray):
    x = np.asarray(x)
    if x.size == 0:
        return None
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return np.array([np.mean(x), np.std(x), np.min(x), np.max(x)], dtype=float)

def extract_features(window: np.ndarray):
    w = np.asarray(window)
    if w.ndim == 1:
        return extract_features_1d(w)
    if w.ndim == 2:
        feats = []
        for ch in range(w.shape[1]):
            f = extract_features_1d(w[:, ch])
            if f is None:
                return None
            feats.append(f)
        return np.concatenate(feats)
    return None

# =========================
# Label alignment helpers
# =========================
def signal_idx_to_label_idx(i_signal: int, fs_signal: int) -> int:
    return int(round(i_signal * FS_LABEL / fs_signal))

def window_label_from_label_slice(lbl_slice: np.ndarray):
    lbl_slice = np.asarray(lbl_slice).astype(int)
    u = set(np.unique(lbl_slice).tolist())
    if len(u) == 0:
        return None

    if LABEL_UNDEFINED in u:
        return None
    if any(x in LABEL_IGNORE for x in u):
        return None
    if not u.issubset(VALID_LABELS):
        return None

    if STRESS_RULE == "any":
        return 1 if np.any(lbl_slice == LABEL_STRESS) else 0
    if STRESS_RULE == "majority":
        return 1 if (np.mean(lbl_slice == LABEL_STRESS) >= 0.5) else 0

    raise ValueError(f"Unknown STRESS_RULE: {STRESS_RULE}")

# =========================
# Windowing
# =========================
def make_windows(signal: np.ndarray, labels_700hz: np.ndarray, fs_signal: int):
    signal = np.asarray(signal)
    labels_700hz = np.asarray(labels_700hz).flatten().astype(int)

    win_len = int(WINDOW_SECONDS * fs_signal)
    step = int(STEP_SECONDS * fs_signal)

    if signal.shape[0] < win_len:
        return None, None

    X, y = [], []
    for start in range(0, signal.shape[0] - win_len + 1, step):
        end = start + win_len

        l_start = signal_idx_to_label_idx(start, fs_signal)
        l_end = signal_idx_to_label_idx(end, fs_signal)

        l_start = max(0, min(l_start, len(labels_700hz)))
        l_end = max(0, min(l_end, len(labels_700hz)))
        if l_end <= l_start:
            continue

        bin_label = window_label_from_label_slice(labels_700hz[l_start:l_end])
        if bin_label is None:
            continue

        feats = extract_features(signal[start:end])
        if feats is None:
            continue

        X.append(feats)
        y.append(bin_label)

    if len(X) == 0:
        return None, None

    return np.vstack(X), np.array(y, dtype=int)

# =========================
# Load WESAD binary dataset from SX.pkl
# =========================
def load_wesad_binary(modalities=None):
    if modalities is None:
        modalities = [("wrist", "EDA")]

    for loc, mod in modalities:
        if (loc, mod) not in FS_MAP:
            raise ValueError(f"Unknown modality {(loc, mod)}. Add its sampling rate to FS_MAP.")

    subjects = sorted(d for d in os.listdir(DATA_ROOT) if d.startswith("S"))
    X_all, y_all = [], []

    print("Loading WESAD subjects...")
    for s in subjects:
        pkl_path = os.path.join(DATA_ROOT, s, f"{s}.pkl")
        if not os.path.exists(pkl_path):
            continue

        with open(pkl_path, "rb") as f:
            data = pickle.load(f, encoding="latin1")

        labels_700hz = np.asarray(data["label"]).flatten().astype(int)

        X_mods = []
        y_ref = None

        for (loc, mod) in modalities:
            sig = np.asarray(data["signal"][loc][mod])
            fs_sig = FS_MAP[(loc, mod)]

            Xm, ym = make_windows(sig, labels_700hz, fs_sig)
            if Xm is None:
                X_mods = None
                break

            if y_ref is None:
                y_ref = ym
            else:
                n = min(len(y_ref), len(ym))
                y_ref = y_ref[:n]
                Xm = Xm[:n]

            X_mods.append(Xm)

        if X_mods is None or y_ref is None:
            print(f"Processing {s}...  ✗ no usable windows")
            continue

        Xs = np.hstack(X_mods)
        ys = y_ref

        print(f"Processing {s}...")
        print(f"  ✓ {len(Xs)} windows | stress={int(np.sum(ys==1))} non-stress={int(np.sum(ys==0))}")

        X_all.append(Xs)
        y_all.append(ys)

    if len(X_all) == 0:
        raise RuntimeError("No windows created. Check DATA_ROOT and your modalities.")

    X = np.vstack(X_all)
    y = np.concatenate(y_all)

    print("\nDataset summary:")
    print(f"Total windows: {len(X)}")
    print(f"Stress windows: {int(np.sum(y==1))}")
    print(f"Non-stress windows: {int(np.sum(y==0))}")

    return X, y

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
# Run one split experiment
# =========================
def run_one_split(X, y, pool_frac, n_folds=N_FOLDS, seed=SEED):
    """
    pool_frac: fraction used for CV pool; remainder is fixed test set.
      - 0.20 => pool/test = 20/80
      - 0.50 => pool/test = 50/50
      - 0.80 => pool/test = 80/20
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
    if len(np.unique(y_pool)) > 1:
        print("Pool class counts:", np.bincount(y_pool))
    if len(np.unique(y_test)) > 1:
        print("Test class counts:", np.bincount(y_test))

    if len(X_pool) < n_folds:
        raise ValueError(f"Pool size ({len(X_pool)}) too small for {n_folds}-fold CV.")

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    results = []

    for trial, (train_idx, val_idx) in enumerate(kf.split(X_pool), start=1):
        print(f"\n=== Split {int(pool_frac*100)}/{int((1-pool_frac)*100)} | Trial {trial} ===")

        X_train, y_train = X_pool[train_idx], y_pool[train_idx]
        X_val, y_val = X_pool[val_idx], y_pool[val_idx]

        # -------------------------
        # Random Forest
        # -------------------------
        best_rf, best_auc = None, -1
        for mf in RF_MAX_FEATURES:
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

        m = metrics(y_test, best_rf.predict_proba(X_test)[:, 1])
        results.append({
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
                n_jobs=-1,
                use_label_encoder=False
            )
            xgb.fit(X_train, y_train)
            auc = roc_auc_score(y_val, xgb.predict_proba(X_val)[:, 1])
            if auc > best_auc:
                best_auc, best_xgb = auc, xgb

        m = metrics(y_test, best_xgb.predict_proba(X_test)[:, 1])
        results.append({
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
            "split_pool_frac": pool_frac,
            "split_name": f"{int(pool_frac*100)}/{int((1-pool_frac)*100)}",
            "trial": trial,
            "model": "ANN",
            **m
        })
        print(f"ANN AUC: {m['auc']:.3f}")

    return pd.DataFrame(results)

# =========================
# Main: run 3 splits and output wesad_3split_results
# =========================
def run():
    # 1) Load features/labels
    X, y = load_wesad_binary(modalities=[("wrist", "EDA")])
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)

    split_fracs = [0.20, 0.50, 0.80]  # pool/test = 20/80, 50/50, 80/20
    all_results = []

    for pool_frac in split_fracs:
        split_df = run_one_split(X, y, pool_frac=pool_frac, n_folds=N_FOLDS, seed=SEED)
        all_results.append(split_df)

    # Required output dataframe name
    global wesad_3split_results
    wesad_3split_results = pd.concat(all_results, ignore_index=True)

    wesad_3split_results.to_csv(RESULTS_PATH, index=False)

    print(f"\nSaved results to {RESULTS_PATH}")
    print("\nMean metrics by split and model:")
    print(
        wesad_3split_results
        .groupby(["split_name", "model"])[["auc", "accuracy", "precision", "recall", "f1"]]
        .mean()
    )

if __name__ == "__main__":
    run()
