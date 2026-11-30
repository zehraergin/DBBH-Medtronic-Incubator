"""
classify.py — Beat classifier (Role #4, Ana).
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupKFold

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLASSES = ["N", "S", "V", "F", "Q"]

# MIT-BIH beat symbol -> AAMI class. Anything not listed (+, ~, |, ", x, etc.)
# is NOT a beat and is skipped.
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",   # normal & bundle branch blocks
    "A": "S", "a": "S", "J": "S", "S": "S",             # supraventricular ectopic
    "V": "V", "E": "V",                                 # ventricular ectopic
    "F": "F",                                           # fusion
    "/": "Q", "f": "Q", "Q": "Q",                       # paced / unclassifiable
}

# de Chazal et al. (2004) inter-patient split. Paced records 102, 104, 107, 217
# are excluded per AAMI convention.
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122,
       124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
       212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]

# Beat window around each R peak (seconds)
PRE_S, POST_S = 0.25, 0.40
# Number of previous beats averaged for the local RR reference
N_LOCAL = 10


# ---------------------------------------------------------------------------
# Stand-ins for roles #1 (loader) and #2 (cleaning)
# ---------------------------------------------------------------------------

def load_record(record, data_dir):
    """Return (signal, fs, ann_samples, ann_symbols) for one MIT-BIH record.

    Uses channel 0, which is MLII for almost every MIT-BIH record.
    """
    import wfdb
    path = os.path.join(data_dir, str(record))
    rec = wfdb.rdrecord(path, channels=[0])
    ann = wfdb.rdann(path, "atr")
    return rec.p_signal[:, 0], rec.fs, np.asarray(ann.sample), list(ann.symbol)


def clean(signal, fs):
    """Band-pass 0.5–40 Hz: removes baseline wander and high-frequency noise."""
    b, a = butter(2, [0.5 / (fs / 2), 40 / (fs / 2)], btype="band")
    return filtfilt(b, a, signal)


def beats_from_annotations(samples, symbols):
    """Keep only real beats; return (peak_samples, aami_labels)."""
    keep = [i for i, s in enumerate(symbols) if s in AAMI_MAP]
    peaks = samples[keep]
    labels = np.array([AAMI_MAP[symbols[i]] for i in keep])
    return peaks, labels


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def rr_features(peaks, fs):
    """Timing features. All ratios are relative to the patient's own rhythm.

    RR_pre_i  = t_i - t_{i-1}
    RR_post_i = t_{i+1} - t_i
    RR_local_i = mean of the previous N_LOCAL RR_pre values
    r1 = RR_pre / RR_local   (< 1 means premature)
    r2 = RR_post / RR_pre    (> 1 means compensatory pause)
    """
    t = peaks / fs
    rr = np.diff(t)
    n = len(peaks)

    pre = np.empty(n)
    post = np.empty(n)
    pre[1:] = rr
    pre[0] = rr[0] if len(rr) else 1.0          # first beat has no predecessor
    post[:-1] = rr
    post[-1] = rr[-1] if len(rr) else 1.0       # last beat has no successor

    # local average of the previous N_LOCAL RR intervals (use what's available)
    csum = np.concatenate([[0.0], np.cumsum(pre)])
    local = np.empty(n)
    for i in range(n):
        lo = max(0, i - N_LOCAL)
        if i - lo == 0:
            local[i] = pre[i]
        else:
            local[i] = (csum[i] - csum[lo]) / (i - lo)

    record_mean = np.median(pre)

    return pd.DataFrame({
        "rr_pre": pre,
        "rr_post": post,
        "rr_local": local,
        "r1_pre_over_local": pre / local,
        "r2_post_over_pre": post / pre,
        "r3_pre_over_record": pre / record_mean,
        "r4_local_over_record": local / record_mean,
    })


def cut_windows(signal, peaks, fs):
    """Return an (n_beats, window_len) array; pads edges so every peak gets a window."""
    n_pre, n_post = int(round(PRE_S * fs)), int(round(POST_S * fs))
    padded = np.pad(signal, (n_pre, n_post), mode="edge")
    idx = peaks[:, None] + np.arange(0, n_pre + n_post)[None, :]
    return padded[idx], n_pre


def qrs_width(beat, r_idx, fs):
    """Estimate QRS width (seconds) from where the slope is large around the R peak."""
    half = int(0.12 * fs)
    lo, hi = max(1, r_idx - half), min(len(beat) - 1, r_idx + half)
    seg = np.abs(np.diff(beat[lo - 1:hi + 1]))
    if seg.max() == 0:
        return 0.0
    above = np.where(seg > 0.2 * seg.max())[0]
    return (above[-1] - above[0]) / fs


def morphology_features(windows, r_idx, fs, n_shape=20):
    """Shape features, normalised to this patient's average beat."""
    # Baseline = median of the first 50 ms of each window (the PR segment region)
    base = np.median(windows[:, : int(0.05 * fs)], axis=1, keepdims=True)
    w = windows - base

    template = np.median(w, axis=0)                 # median beat for this record
    t_amp = np.abs(template[r_idx]) or 1.0          # template R amplitude for scaling

    qrs_lo, qrs_hi = r_idx - int(0.06 * fs), r_idx + int(0.06 * fs)
    qrs = w[:, qrs_lo:qrs_hi]

    # Pearson correlation of each beat with the template
    wc = w - w.mean(axis=1, keepdims=True)
    tc = template - template.mean()
    denom = np.linalg.norm(wc, axis=1) * np.linalg.norm(tc)
    corr = np.where(denom > 0, wc @ tc / np.maximum(denom, 1e-12), 0.0)

    feats = pd.DataFrame({
        "r_amp": w[:, r_idx] / t_amp,
        "qrs_max": qrs.max(axis=1) / t_amp,
        "qrs_min": qrs.min(axis=1) / t_amp,
        "qrs_area": np.abs(qrs).sum(axis=1) / fs / t_amp,
        "qrs_width": [qrs_width(b, r_idx, fs) for b in w],
        "corr_template": corr,
        "rmse_template": np.sqrt(((w - template) ** 2).mean(axis=1)) / t_amp,
        "t_wave_max": w[:, r_idx + int(0.15 * fs):].max(axis=1) / t_amp,
        "t_wave_min": w[:, r_idx + int(0.15 * fs):].min(axis=1) / t_amp,
    })

    # Down-sampled waveform around the QRS (±150 ms): gives the model raw shape too
    lo, hi = r_idx - int(0.15 * fs), r_idx + int(0.15 * fs)
    pick = np.linspace(lo, hi - 1, n_shape).astype(int)
    shape = w[:, pick] / t_amp
    for k in range(n_shape):
        feats[f"shape_{k:02d}"] = shape[:, k]

    return feats


def extract_features(signal, peaks, fs):
    """One row of features per peak, same order as `peaks`."""
    peaks = np.asarray(peaks, dtype=int)
    windows, r_idx = cut_windows(signal, peaks, fs)
    X = pd.concat([rr_features(peaks, fs), morphology_features(windows, r_idx, fs)], axis=1)
    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


# ---------------------------------------------------------------------------
# Dataset building
# ---------------------------------------------------------------------------

def build_dataset(records, data_dir):
    Xs, ys, groups = [], [], []
    for rec in records:
        sig, fs, samples, symbols = load_record(rec, data_dir)
        sig = clean(sig, fs)
        peaks, labels = beats_from_annotations(samples, symbols)
        X = extract_features(sig, peaks, fs)
        Xs.append(X)
        ys.append(labels)
        groups.append(np.full(len(labels), rec))
        print(f"  record {rec}: {len(labels):5d} beats  "
              + "  ".join(f"{c}={np.sum(labels == c)}" for c in CLASSES))
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.concatenate(groups)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def make_model(**kw):
    params = dict(n_estimators=300, class_weight="balanced", min_samples_leaf=5,
                  max_features="sqrt", n_jobs=-1, random_state=0)
    params.update(kw)
    return RandomForestClassifier(**params)


def train(X, y, groups, tune=False):
    if not tune:
        model = make_model()
        model.fit(X, y)
        return model

    grid = {
        "max_depth": [10, 20, None],
        "min_samples_leaf": [1, 5, 20],
        "max_features": ["sqrt", 0.5],
    }
    n_splits = min(5, len(np.unique(groups)))
    search = GridSearchCV(make_model(n_estimators=150), grid,
                          cv=GroupKFold(n_splits=n_splits),
                          scoring="f1_macro", n_jobs=1, verbose=1)
    search.fit(X, y, groups=groups)          # groups keeps each patient on one side
    print(f"Best params: {search.best_params_}  (CV macro-F1 = {search.best_score_:.3f})")
    model = make_model(**search.best_params_)
    model.fit(X, y)                          # retrain on all of DS1
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    cm_df = pd.DataFrame(cm, index=[f"true {c}" for c in CLASSES],
                         columns=[f"pred {c}" for c in CLASSES])
    rows = []
    for i, c in enumerate(CLASSES):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        se = tp / (tp + fn) if tp + fn else np.nan
        ppv = tp / (tp + fp) if tp + fp else np.nan
        f1 = 2 * se * ppv / (se + ppv) if (se + ppv) else np.nan
        rows.append({"class": c, "n_true": int(cm[i, :].sum()),
                     "Se": se, "PPV": ppv, "F1": f1})
    metrics = pd.DataFrame(rows).set_index("class")
    acc = np.trace(cm) / cm.sum()
    return cm_df, metrics, acc


# ---------------------------------------------------------------------------
# Public interface for the rest of the team
# ---------------------------------------------------------------------------

_MODEL = None


def load_model(path="beat_rf.joblib"):
    global _MODEL
    _MODEL = joblib.load(path)
    return _MODEL


def classify(signal, peaks, fs, model=None):
    """Label each beat.

    signal : 1-D cleaned ECG (output of clean())
    peaks  : R-peak positions in SAMPLES (output of detect_beats())
    fs     : sampling rate in Hz
    returns: np.array of labels in {'N','S','V','F','Q'}, same length/order as peaks
    """
    model = model or _MODEL or load_model()
    if len(peaks) < 2:
        return np.array(["Q"] * len(peaks))
    X = extract_features(signal, peaks, fs)
    return model.predict(X[model.feature_names_in_])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="mitdb", help="folder with 100.dat/.hea/.atr etc.")
    ap.add_argument("--download", action="store_true", help="download MIT-BIH from PhysioNet first")
    ap.add_argument("--tune", action="store_true", help="grid-search hyperparameters on DS1")
    ap.add_argument("--train-records", type=int, nargs="+", default=DS1)
    ap.add_argument("--test-records", type=int, nargs="+", default=DS2)
    ap.add_argument("--out", default="beat_rf.joblib")
    args = ap.parse_args()

    if args.download:
        import wfdb
        print(f"Downloading MIT-BIH into {args.data_dir}/ ...")
        wfdb.dl_database("mitdb", dl_dir=args.data_dir)

    print("\nBuilding training set (DS1)")
    X_tr, y_tr, g_tr = build_dataset(args.train_records, args.data_dir)
    print("\nBuilding test set (DS2)")
    X_te, y_te, _ = build_dataset(args.test_records, args.data_dir)

    print(f"\nTraining on {len(y_tr)} beats, {X_tr.shape[1]} features")
    model = train(X_tr, y_tr, g_tr, tune=args.tune)
    joblib.dump(model, args.out)
    print(f"Saved model -> {args.out}")

    y_pred = model.predict(X_te)
    cm_df, metrics, acc = evaluate(y_te, y_pred)

    pd.set_option("display.width", 120)
    print("\n=== DS2 confusion matrix (rows = truth) ===")
    print(cm_df)
    print("\n=== DS2 per-class metrics ===")
    print(metrics.round(3))
    print(f"\nOverall accuracy: {acc:.3f}   (don't lead with this — N is ~90% of beats)")

    imp = pd.Series(model.feature_importances_, index=X_tr.columns).sort_values(ascending=False)
    print("\n=== Top 10 features ===")
    print(imp.head(10).round(4))

    cm_df.to_csv("confusion_matrix.csv")
    metrics.to_csv("metrics_per_class.csv")
    pd.DataFrame({"y_true": y_te, "y_pred": y_pred}).to_csv("ds2_predictions.csv", index=False)
    print("\nWrote confusion_matrix.csv, metrics_per_class.csv, ds2_predictions.csv")


if __name__ == "__main__":
    main()
