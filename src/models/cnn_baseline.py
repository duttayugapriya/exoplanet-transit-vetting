import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_curve

from baselines import load_kaggle_data, detrend_and_normalize, evaluate_predictions

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_fft_channel(X_norm: np.ndarray) -> np.ndarray:
    """Compute standardized log-magnitude FFT spectrum per star."""
    fft_mag = np.log1p(np.abs(np.fft.rfft(X_norm, axis=1)))
    mean = fft_mag.mean(axis=1, keepdims=True)
    std = fft_mag.std(axis=1, keepdims=True) + 1e-6
    return ((fft_mag - mean) / std).astype(np.float32)


class DualDomainCNN1D(nn.Module):
    """1D CNN combining time-domain flux convolutions and frequency-domain FFT convolutions."""

    def __init__(self):
        super().__init__()
        self.time_branch = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=11, padding=5),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
        )
        self.freq_branch = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, padding=4),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64 * 8 + 32 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x_time, x_freq):
        h_t = self.time_branch(x_time)
        h_f = self.freq_branch(x_freq)
        return self.head(torch.cat([h_t, h_f], dim=1)).squeeze(1)


def train_and_predict(
    X_t_tr,
    X_f_tr,
    y_tr,
    X_t_val,
    X_f_val,
    y_val,
    X_t_test,
    X_f_test,
    epochs=25,
    batch_size=64,
    lr=1e-3,
    device="cpu",
):
    model = DualDomainCNN1D().to(device)
    num_pos = max(float(y_tr.sum()), 1.0)
    num_neg = float(len(y_tr) - num_pos)
    # Dampened pos_weight prevents extreme gradient spikes on 37 positives
    pos_weight = torch.tensor([np.sqrt(num_neg / num_pos)], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    train_ds = TensorDataset(
        torch.tensor(X_t_tr[:, None, :]),
        torch.tensor(X_f_tr[:, None, :]),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    best_val_pr = -1.0
    best_val_probs = None
    best_test_probs = None

    val_t_tensor = torch.tensor(X_t_val[:, None, :], device=device)
    val_f_tensor = torch.tensor(X_f_val[:, None, :], device=device)
    test_t_tensor = torch.tensor(X_t_test[:, None, :], device=device)
    test_f_tensor = torch.tensor(X_f_test[:, None, :], device=device)

    for _ in range(epochs):
        model.train()
        for bt, bf, by in train_loader:
            bt, bf, by = bt.to(device), bf.to(device), by.to(device)
            # Random circular shift augmentation preserves transit periodicity
            shift = np.random.randint(0, bt.shape[-1])
            bt = torch.roll(bt, shifts=shift, dims=-1)

            optimizer.zero_grad()
            logits = model(bt, bf)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(val_t_tensor, val_f_tensor)).cpu().numpy()
            val_pr = evaluate_predictions(y_val, val_probs)["PR_AUC"]
            if val_pr >= best_val_pr:
                best_val_pr = val_pr
                best_val_probs = val_probs
                best_test_probs = torch.sigmoid(model(test_t_tensor, test_f_tensor)).cpu().numpy()

    return best_val_probs, best_test_probs


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/3] Running DualDomainCNN1D on device: {device}")

    X_train_raw, y_train, X_test_raw, y_test = load_kaggle_data()
    X_train_norm = detrend_and_normalize(X_train_raw).astype(np.float32)
    X_test_norm = detrend_and_normalize(X_test_raw).astype(np.float32)

    X_train_fft = compute_fft_channel(X_train_norm)
    X_test_fft = compute_fft_channel(X_test_norm)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y_train), dtype=np.float32)
    fold_test_probs = []

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train_norm, y_train), 1):
        val_probs, test_probs = train_and_predict(
            X_train_norm[tr_idx],
            X_train_fft[tr_idx],
            y_train[tr_idx],
            X_train_norm[val_idx],
            X_train_fft[val_idx],
            y_train[val_idx],
            X_test_norm,
            X_test_fft,
            device=device,
        )
        oof_probs[val_idx] = val_probs
        fold_test_probs.append(test_probs)
        fold_pr = evaluate_predictions(y_train[val_idx], val_probs)["PR_AUC"]
        print(f"  Fold {fold}/5 | Val PR-AUC: {fold_pr:.4f}")

    mean_test_probs = np.mean(fold_test_probs, axis=0)
    cv_metrics = evaluate_predictions(y_train, oof_probs)
    test_metrics = evaluate_predictions(y_test, mean_test_probs)

    print(
        f"[2/3] DualDomainCNN1D | OOF CV PR-AUC: {cv_metrics['PR_AUC']:.4f} "
        f"| Ensemble Test PR-AUC: {test_metrics['PR_AUC']:.4f}"
    )

    metrics_path = RESULTS_DIR / "phase2_baseline_metrics.json"
    report = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    report["DualDomainCNN1D"] = {"5Fold_CV": cv_metrics, "Holdout_Test": test_metrics}
    metrics_path.write_text(json.dumps(report, indent=2))

    prec, rec, _ = precision_recall_curve(y_train, oof_probs)
    plt.figure(figsize=(8, 6))
    plt.plot(rec, prec, lw=2, color="crimson", label=f"DualDomainCNN1D (CV PR-AUC = {cv_metrics['PR_AUC']:.3f})")
    plt.axhline(y_train.mean(), linestyle="--", color="gray", label=f"Random Baseline ({y_train.mean():.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Phase 2: 1D CNN Out-of-Fold Precision-Recall Curve")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "phase2_cnn_pr_curve.png", dpi=150)
    print("[3/3] Updated results/phase2_baseline_metrics.json and saved results/phase2_cnn_pr_curve.png")


if __name__ == "__main__":
    main()