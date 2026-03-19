"""
EEG Motor Imagery Classification
==================================
Comparative study of Bandpower and CSP feature extraction
for left-hand vs right-hand motor imagery classification.

Dataset : PhysioNet EEGBCI (subjects 1, 2, 3 | runs 6, 10, 14)
Author  : Amrutha Satyamoorthy
DOI     : 10.5281/zenodo.19118709
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, f1_score
import mne
from mne.datasets import eegbci
from mne.decoding import CSP

SUBJECTS = [1, 2, 3]
RUNS = [6, 10, 14]
NOTCH_FREQ = 50.0
L_FREQ, H_FREQ = 7.0, 30.0
TMIN, TMAX = 0.0, 4.0
N_FOLDS = 5
N_CSP = 6
RANDOM_SEED = 42

BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}

def load_and_preprocess(subjects, runs):
    raws = []
    for subj in subjects:
        fnames = eegbci.load_data(subj, runs)
        raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True) for f in fnames])
        eegbci.standardize(raw)
        raw.set_montage("standard_1005", on_missing="ignore")
        raw.notch_filter(NOTCH_FREQ, fir_design="firwin")
        raw.filter(L_FREQ, H_FREQ, fir_design="firwin")
        raws.append(raw)
    raw_all = mne.concatenate_raws(raws)
    events, event_id = mne.events_from_annotations(raw_all)
    event_id = {k: v for k, v in event_id.items() if k in ("T1", "T2")}
    epochs = mne.Epochs(raw_all, events, event_id, tmin=TMIN, tmax=TMAX, baseline=None, preload=True)
    labels = epochs.events[:, -1]
    unique = np.unique(labels)
    label_map = {unique[0]: 0, unique[1]: 1}
    y = np.array([label_map[l] for l in labels])
    return epochs, y

def compute_bandpower(epochs):
    psds, freqs = epochs.compute_psd(method="welch", fmin=1, fmax=40).get_data(return_freqs=True)
    features = []
    for band_name, (fmin, fmax) in BANDS.items():
        freq_mask = (freqs >= fmin) & (freqs <= fmax)
        features.append(psds[:, :, freq_mask].mean(axis=-1))
    return np.concatenate(features, axis=1)

def evaluate_pipeline(X, y, pipeline, name):
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    scoring = {"accuracy": "accuracy", "f1": make_scorer(f1_score, average="macro")}
    results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring)
    acc = results["test_accuracy"].mean()
    f1 = results["test_f1"].mean()
    print(f"\n{name}\n  Accuracy: {acc:.3f} (+/- {results['test_accuracy'].std():.3f})\n  F1 Score: {f1:.3f}")
    return acc, f1

if __name__ == "__main__":
    print("Loading and preprocessing EEG data...")
    epochs, y = load_and_preprocess(SUBJECTS, RUNS)
    X_raw = epochs.get_data()
    print(f"Data shape: {X_raw.shape} | Labels: {np.bincount(y)}")

    print("\nComputing bandpower features...")
    X_bp = compute_bandpower(epochs)
    bp_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
    ])
    acc_bp, f1_bp = evaluate_pipeline(X_bp, y, bp_pipeline, "Bandpower + Logistic Regression")

    print("\nFitting CSP features...")
    csp_pipeline = Pipeline([
        ("csp", CSP(n_components=N_CSP, reg=None, log=True, norm_trace=False)),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
    ])
    acc_csp, f1_csp = evaluate_pipeline(X_raw, y, csp_pipeline, "CSP + Logistic Regression")

    print(f"\n{'='*50}\n{'Method':<30} {'Accuracy':>8} {'F1':>8}\n{'-'*50}")
    print(f"{'Bandpower + LR':<30} {acc_bp:>8.3f} {f1_bp:>8.3f}")
    print(f"{'CSP + LR':<30} {acc_csp:>8.3f} {f1_csp:>8.3f}")
    print('='*50)
