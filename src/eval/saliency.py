import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split

# Allow importing AstroNet from src/models
sys.path.append(str(Path("src/models").resolve()))
from train_astronet import AstroNet  # noqa: E402

DATA_PATH = Path("data/processed/astronet_views.npz")
MODEL_PATH = Path("results/astronet_best.pt")
RESULTS_DIR = Path("results")


def compute_saliency(model, gv_np, lv_np, device):
    """Compute smoothed absolute input gradients |d(logit)/dx| for both views."""
    gv = torch.tensor(gv_np[None, None, :], dtype=torch.float32, device=device, requires_grad=True)
    lv = torch.tensor(lv_np[None, None, :], dtype=torch.float32, device=device, requires_grad=True)

    model.zero_grad()
    logit = model(gv, lv)
    prob = torch.sigmoid(logit).item()
    logit.backward()

    g_sal = gv.grad.abs().squeeze().cpu().numpy()
    l_sal = lv.grad.abs().squeeze().cpu().numpy()

    # Light moving-average smoothing + [0, 1] normalization for clear visualization
    g_sal = np.convolve(g_sal, np.ones(15) / 15, mode="same")
    l_sal = np.convolve(l_sal, np.ones(5) / 5, mode="same")
    g_sal /= g_sal.max() + 1e-8
    l_sal /= l_sal.max() + 1e-8
    return prob, g_sal, l_sal


def plot_view_with_saliency(ax, x, flux, sal, title):
    ax.plot(x, flux, color="black", lw=1.0, alpha=0.85)
    # Overlay saliency as vertical shaded heat bands
    for i in range(len(x) - 1):
        if sal[i] > 0.25:
            ax.axvspan(x[i], x[i + 1], color="crimson", alpha=float(sal[i]) * 0.45, lw=0)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("Normalized Flux")
    ax.grid(alpha=0.25)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(DATA_PATH)
    gv = data["global_views"].astype(np.float32)
    lv = data["local_views"].astype(np.float32)
    y = data["labels"].astype(np.int64)
    tce_ids = data["tce_ids"]

    # Reproduce exact test split
    idx = np.arange(len(y))
    _, idx_temp, _, y_temp = train_test_split(idx, y, test_size=0.30, stratify=y, random_state=42)
    _, idx_test, _, y_test = train_test_split(idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

    model = AstroNet().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()

    with torch.no_grad():
        probs = torch.sigmoid(
            model(
                torch.tensor(gv[idx_test, None, :], device=device),
                torch.tensor(lv[idx_test, None, :], device=device),
            )
        ).cpu().numpy()

    # Pick highest-confidence True Positive and highest-confidence True Negative
    pos_mask = y_test == 1
    neg_mask = y_test == 0
    tp_local = np.where(pos_mask)[0][np.argmax(probs[pos_mask])]
    tn_local = np.where(neg_mask)[0][np.argmin(probs[neg_mask])]

    tp_idx, tn_idx = idx_test[tp_local], idx_test[tn_local]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    x_global = np.linspace(-0.5, 0.5, 2001)
    x_local = np.linspace(-1.0, 1.0, 201)

    for row_i, (sample_idx, label_name) in enumerate(
        [(tp_idx, "True Planet Candidate (PC)"), (tn_idx, "True False Positive (FP)")]
    ):
        prob, g_sal, l_sal = compute_saliency(model, gv[sample_idx], lv[sample_idx], device)
        tid = tce_ids[sample_idx]
        plot_view_with_saliency(
            axes[row_i, 0],
            x_global,
            gv[sample_idx],
            g_sal,
            f"{label_name} | TCE {tid} | Global View (p={prob:.3f})",
        )
        plot_view_with_saliency(
            axes[row_i, 1],
            x_local,
            lv[sample_idx],
            l_sal,
            f"{label_name} | TCE {tid} | Local View (p={prob:.3f})",
        )

    axes[1, 0].set_xlabel("Orbital Phase")
    axes[1, 1].set_xlabel("Normalized Local Transit Window")
    plt.suptitle("Phase 4 Explainability: AstroNet Input-Gradient Saliency (Red = High Attribution)", fontsize=12)
    plt.tight_layout()
    out_path = RESULTS_DIR / "phase4_saliency_maps.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()