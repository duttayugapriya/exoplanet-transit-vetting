import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
)

DATA_PATH = Path("data/processed/astronet_views.npz")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ConvBranch(nn.Module):
    def __init__(self, in_len: int, conv_blocks):
        super().__init__()
        layers = []
        in_ch = 1
        for out_ch, n_convs in conv_blocks:
            for _ in range(n_convs):
                layers += [
                    nn.Conv1d(in_ch, out_ch, kernel_size=5, padding=2),
                    nn.BatchNorm1d(out_ch),
                    nn.ReLU(),
                ]
                in_ch = out_ch
            layers += [nn.MaxPool1d(kernel_size=5, stride=2, padding=2)]
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            self.out_dim = self.conv(torch.zeros(1, 1, in_len)).flatten(1).shape[1]

    def forward(self, x):
        return self.conv(x).flatten(1)


class AstroNet(nn.Module):
    """Two-view 1D CNN (Global 2001 bins + Local 201 bins)."""

    def __init__(self, global_len: int = 2001, local_len: int = 201):
        super().__init__()
        self.global_branch = ConvBranch(
            global_len, conv_blocks=[(16, 2), (32, 2), (64, 2), (128, 2)]
        )
        self.local_branch = ConvBranch(
            local_len, conv_blocks=[(16, 2), (32, 2)]
        )
        fc_in = self.global_branch.out_dim + self.local_branch.out_dim
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(fc_in, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, global_view, local_view):
        g = self.global_branch(global_view)
        l = self.local_branch(local_view)
        return self.head(torch.cat([g, l], dim=1)).squeeze(1)


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "PR_AUC": float(average_precision_score(y_true, y_prob)),
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/4] Loading {DATA_PATH} on device: {device}")

    data = np.load(DATA_PATH)
    gv = data["global_views"].astype(np.float32)
    lv = data["local_views"].astype(np.float32)
    y = data["labels"].astype(np.int64)
    print(f"Dataset: {len(y)} TCEs | Positives (PC): {y.sum()} ({y.mean():.1%})")

    # Stratified 70 / 15 / 15 split (fixed seed so Phase 4 Transformer uses identical splits)
    idx = np.arange(len(y))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx, y, test_size=0.30, stratify=y, random_state=42
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    train_ds = TensorDataset(
        torch.tensor(gv[idx_train, None, :]),
        torch.tensor(lv[idx_train, None, :]),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    val_gv = torch.tensor(gv[idx_val, None, :], device=device)
    val_lv = torch.tensor(lv[idx_val, None, :], device=device)
    test_gv = torch.tensor(gv[idx_test, None, :], device=device)
    test_lv = torch.tensor(lv[idx_test, None, :], device=device)

    model = AstroNet().to(device)
    pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)

    best_val_pr = -1.0
    best_path = RESULTS_DIR / "astronet_best.pt"

    print("[2/4] Training AstroNet (40 epochs)...")
    for epoch in range(1, 41):
        model.train()
        for bg, bl, by in train_loader:
            bg, bl, by = bg.to(device), bl.to(device), by.to(device)
            # Horizontal flip augmentation (time-reversal symmetry of a transit)
            if np.random.rand() < 0.5:
                bg = torch.flip(bg, dims=[-1])
                bl = torch.flip(bl, dims=[-1])

            optimizer.zero_grad()
            loss = criterion(model(bg, bl), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(val_gv, val_lv)).cpu().numpy()
            val_pr = average_precision_score(y_val, val_probs)
            if val_pr > best_val_pr:
                best_val_pr = val_pr
                torch.save(model.state_dict(), best_path)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:02d}/40 | Val PR-AUC: {val_pr:.4f} (Best: {best_val_pr:.4f})")

    print("[3/4] Evaluating best checkpoint on holdout test set...")
    model.load_state_dict(torch.load(best_path, weights_only=True))
    model.eval()
    with torch.no_grad():
        test_probs = torch.sigmoid(model(test_gv, test_lv)).cpu().numpy()

    test_metrics = compute_metrics(y_test, test_probs)
    print(f"AstroNet Test Metrics: {json.dumps(test_metrics, indent=2)}")

    with open(RESULTS_DIR / "phase3_astronet_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    prec, rec, _ = precision_recall_curve(y_test, test_probs)
    plt.figure(figsize=(7, 5))
    plt.plot(rec, prec, lw=2, color="navy", label=f"AstroNet (Test PR-AUC = {test_metrics['PR_AUC']:.3f})")
    plt.axhline(y_test.mean(), linestyle="--", color="gray", label=f"Random ({y_test.mean():.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Phase 3: Two-View AstroNet Test Precision-Recall Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "phase3_astronet_pr_curve.png", dpi=150)
    print("[4/4] Saved results/astronet_best.pt and results/phase3_astronet_pr_curve.png")


if __name__ == "__main__":
    main()