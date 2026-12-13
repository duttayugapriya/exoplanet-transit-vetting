import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from train_astronet import AstroNet, compute_metrics, set_seed

DATA_PATH = Path("data/processed/astronet_views.npz")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


class TwoViewTransformer(nn.Module):
    """
    Patch-based 1D Transformer for Exoplanet Vetting.
    Tokenizes Global (2001 -> 80 tokens) and Local (201 -> 40 tokens) views,
    then applies cross-view self-attention.
    """

    def __init__(self, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        # Non-overlapping patch embeddings
        self.global_patch = nn.Conv1d(1, d_model, kernel_size=25, stride=25)  # 2001 -> 80 tokens
        self.local_patch = nn.Conv1d(1, d_model, kernel_size=5, stride=5)     # 201  -> 40 tokens

        self.pos_embed = nn.Parameter(torch.randn(1, 80 + 40, d_model) * 0.02)
        self.view_embed = nn.Parameter(torch.randn(2, 1, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, global_view, local_view):
        # (B, 1, L) -> (B, tokens, d_model)
        g_tok = self.global_patch(global_view).transpose(1, 2) + self.view_embed[0]
        l_tok = self.local_patch(local_view).transpose(1, 2) + self.view_embed[1]

        x = torch.cat([g_tok, l_tok], dim=1) + self.pos_embed
        x = self.encoder(x)
        x = self.norm(x.mean(dim=1))  # Global average pooling over tokens
        return self.head(x).squeeze(1)


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/4] Loading {DATA_PATH} on device: {device}")

    data = np.load(DATA_PATH)
    gv = data["global_views"].astype(np.float32)
    lv = data["local_views"].astype(np.float32)
    y = data["labels"].astype(np.int64)

    # Identical 70 / 15 / 15 split as train_astronet.py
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

    model = TwoViewTransformer().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"TwoViewTransformer parameters: {n_params:,}")

    pos_weight = torch.tensor(
        [(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    best_val_pr = -1.0
    best_path = RESULTS_DIR / "transformer_best.pt"

    print("[2/4] Training TwoViewTransformer (50 epochs)...")
    t0 = time.time()
    for epoch in range(1, 51):
        model.train()
        for bg, bl, by in train_loader:
            bg, bl, by = bg.to(device), bl.to(device), by.to(device)
            if np.random.rand() < 0.5:
                bg = torch.flip(bg, dims=[-1])
                bl = torch.flip(bl, dims=[-1])

            optimizer.zero_grad()
            loss = criterion(model(bg, bl), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(val_gv, val_lv)).cpu().numpy()
            val_pr = average_precision_score(y_val, val_probs)
            if val_pr > best_val_pr:
                best_val_pr = val_pr
                torch.save(model.state_dict(), best_path)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:02d}/50 | Val PR-AUC: {val_pr:.4f} (Best: {best_val_pr:.4f})")

    train_secs = time.time() - t0
    print(f"[3/4] Evaluating best Transformer checkpoint (trained in {train_secs:.1f}s)...")
    model.load_state_dict(torch.load(best_path, weights_only=True))
    model.eval()
    with torch.no_grad():
        tf_probs = torch.sigmoid(model(test_gv, test_lv)).cpu().numpy()

    tf_metrics = compute_metrics(y_test, tf_probs)
    tf_metrics["Params"] = n_params
    with open(RESULTS_DIR / "phase4_transformer_metrics.json", "w") as f:
        json.dump(tf_metrics, f, indent=2)

    # Load AstroNet checkpoint to plot overlaid PR curves on the exact same test set
    astronet = AstroNet().to(device)
    astronet.load_state_dict(torch.load(RESULTS_DIR / "astronet_best.pt", weights_only=True))
    astronet.eval()
    with torch.no_grad():
        cn_probs = torch.sigmoid(astronet(test_gv, test_lv)).cpu().numpy()
    cn_metrics = compute_metrics(y_test, cn_probs)
    cn_params = sum(p.numel() for p in astronet.parameters() if p.requires_grad)

    print("\n=== Phase 4 Head-to-Head Test Comparison ===")
    print(f"{'Model':<22} | {'PR-AUC':>7} | {'ROC-AUC':>7} | {'F1':>7} | {'Params':>10}")
    print("-" * 64)
    print(
        f"{'AstroNet (1D CNN)':<22} | {cn_metrics['PR_AUC']:>7.4f} | "
        f"{cn_metrics['ROC_AUC']:>7.4f} | {cn_metrics['F1']:>7.4f} | {cn_params:>10,}"
    )
    print(
        f"{'TwoViewTransformer':<22} | {tf_metrics['PR_AUC']:>7.4f} | "
        f"{tf_metrics['ROC_AUC']:>7.4f} | {tf_metrics['F1']:>7.4f} | {n_params:>10,}"
    )

    prec_cn, rec_cn, _ = precision_recall_curve(y_test, cn_probs)
    prec_tf, rec_tf, _ = precision_recall_curve(y_test, tf_probs)

    plt.figure(figsize=(8, 6))
    plt.plot(rec_cn, prec_cn, lw=2, color="navy", label=f"AstroNet 1D CNN (PR-AUC = {cn_metrics['PR_AUC']:.3f})")
    plt.plot(rec_tf, prec_tf, lw=2, color="darkorange", label=f"TwoViewTransformer (PR-AUC = {tf_metrics['PR_AUC']:.3f})")
    plt.axhline(y_test.mean(), linestyle="--", color="gray", label=f"Random ({y_test.mean():.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Phase 4: AstroNet CNN vs. Two-View 1D Transformer (Test Set)")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "phase4_model_comparison.png", dpi=150)
    print("\n[4/4] Saved results/transformer_best.pt and results/phase4_model_comparison.png")


if __name__ == "__main__":
    main()