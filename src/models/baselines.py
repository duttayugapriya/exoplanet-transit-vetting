import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.ndimage import uniform_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
)

RAW_DIR = Path("data/raw")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_kaggle_data():
    train_df = pd.read_csv(RAW_DIR / "exoTrain.csv")
    test_df = pd.read_csv(RAW_DIR / "exoTest.csv")

    # Map Kaggle labels: 2 -> 1 (Exoplanet), 1 -> 0 (Non-exoplanet)
    y_train = (train_df["LABEL"].values == 2).astype(int)
    y_test = (test_df["LABEL"].values == 2).astype(int)

    X_train_raw = train_df.drop(columns=["LABEL"]).values.astype(np.float32)
    X_test_raw = test_df.drop(columns=["LABEL"]).values.astype(np.float32)
    return X_train_raw, y_train, X_test_raw, y_test


def detrend_and_normalize(X: np.ndarray, window: int = 101) -> np.ndarray:
    """Remove slow stellar drift with a moving average and standardize per star."""
    trend = uniform_filter1d(X, size=window, axis=1, mode="nearest")
    detrended = X - trend
    med = np.median(detrended, axis=1, keepdims=True)
    mad = np.median(np.abs(detrended - med), axis=1, keepdims=True) + 1e-6
    return (detrended - med) / (1.4826 * mad)


def extract_features(X_norm: np.ndarray) -> np.ndarray:
    """Extract summary statistics + top low-frequency FFT power features per star."""
    feats = []
    # Time-domain statistical descriptors (sensitive to downward transit dips)
    mean = np.mean(X_norm, axis=1)
    std = np.std(X_norm, axis=1)
    skew = stats.skew(X_norm, axis=1)          # Transits create strong negative skewness
    kurt = stats.kurtosis(X_norm, axis=1)  # Sharp periodic dips increase kurtosis
    q01 = np.percentile(X_norm, 1, axis=1)
    q05 = np.percentile(X_norm, 5, axis=1)
    q95 = np.percentile(X_norm, 95, axis=1)
    min_val = np.min(X_norm, axis=1)
    dip_asymmetry = np.abs(q01) / (np.abs(q95) + 1e-6)

    # Frequency-domain FFT magnitudes (first 200 frequency bins capture orbital harmonics)
    fft_mag = np.abs(np.fft.rfft(X_norm, axis=1))[:, 1:201]
    fft_max = np.max(fft_mag, axis=1)
    fft_mean = np.mean(fft_mag, axis=1)
    fft_ratio = fft_max / (fft_mean + 1e-6)

    summary = np.column_stack(
        [mean, std, skew, kurt, q01, q05, q95, min_val, dip_asymmetry, fft_max, fft_ratio]
    )
    return np.hstack([summary, fft_mag])


def evaluate_predictions(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "PR_AUC": float(average_precision_score(y_true, y_prob)),
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def main():
    print("[1/4] Loading Kaggle exoTrain.csv and exoTest.csv...")
    X_train_raw, y_train, X_test_raw, y_test = load_kaggle_data()
    print(f"Train shape: {X_train_raw.shape} | Positives: {y_train.sum()}/{len(y_train)}")
    print(f"Test shape:  {X_test_raw.shape}  | Positives: {y_test.sum()}/{len(y_test)}")

    print("[2/4] Detrending flux series and extracting time + FFT features...")
    X_train_norm = detrend_and_normalize(X_train_raw)
    X_test_norm = detrend_and_normalize(X_test_raw)

    X_train_feat = extract_features(X_train_norm)
    X_test_feat = extract_features(X_test_norm)

    models = {
        "LogisticRegression_Balanced": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, C=0.1, random_state=42),
        ),
        "RandomForest_Balanced": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            max_depth=12,
            random_state=42,
            n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    report = {}

    plt.figure(figsize=(8, 6))
    for name, clf in models.items():
        print(f"[3/4] Running 5-Fold Stratified CV for {name}...")
        oof_probs = cross_val_predict(clf, X_train_feat, y_train, cv=cv, method="predict_proba")[:, 1]
        cv_metrics = evaluate_predictions(y_train, oof_probs)

        # Fit on full training set and evaluate once on holdout test set
        clf.fit(X_train_feat, y_train)
        test_probs = clf.predict_proba(X_test_feat)[:, 1]
        test_metrics = evaluate_predictions(y_test, test_probs)

        report[name] = {"5Fold_CV": cv_metrics, "Holdout_Test": test_metrics}
        print(f"  -> {name} | CV PR-AUC: {cv_metrics['PR_AUC']:.4f} | Test PR-AUC: {test_metrics['PR_AUC']:.4f}")

        prec, rec, _ = precision_recall_curve(y_train, oof_probs)
        plt.plot(rec, prec, lw=2, label=f"{name} (CV PR-AUC = {cv_metrics['PR_AUC']:.3f})")

    baseline_rate = y_train.mean()
    plt.axhline(baseline_rate, linestyle="--", color="gray", label=f"Random Baseline ({baseline_rate:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Phase 2 Baselines: 5-Fold Out-of-Fold Precision-Recall Curves")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "phase2_baselines_pr_curve.png", dpi=150)

    with open(RESULTS_DIR / "phase2_baseline_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print("[4/4] Saved results/phase2_baselines_pr_curve.png and results/phase2_baseline_metrics.json")


if __name__ == "__main__":
    main()