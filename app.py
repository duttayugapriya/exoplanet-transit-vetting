import sys
import warnings
from pathlib import Path

import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

warnings.filterwarnings("ignore")

# Import project modules
sys.path.append(str(Path("src/data").resolve()))
sys.path.append(str(Path("src/models").resolve()))
sys.path.append(str(Path("src/eval").resolve()))

from build_views import median_bin  # noqa: E402
from saliency import compute_saliency, plot_view_with_saliency  # noqa: E402
from train_astronet import AstroNet  # noqa: E402
from train_transformer import TwoViewTransformer  # noqa: E402

DATA_PATH = Path("data/processed/astronet_views.npz")
ASTRONET_PATH = Path("results/astronet_best.pt")
TRANSFORMER_PATH = Path("results/transformer_best.pt")

st.set_page_config(page_title="Exoplanet Transit Vetting", layout="wide")


@st.cache_resource
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    astronet = AstroNet().to(device)
    astronet.load_state_dict(torch.load(ASTRONET_PATH, map_location=device, weights_only=True))
    astronet.eval()

    transformer = TwoViewTransformer().to(device)
    transformer.load_state_dict(torch.load(TRANSFORMER_PATH, map_location=device, weights_only=True))
    transformer.eval()
    return astronet, transformer, device


@st.cache_data
def load_dataset():
    data = np.load(DATA_PATH)
    return (
        data["global_views"].astype(np.float32),
        data["local_views"].astype(np.float32),
        data["labels"].astype(np.int64),
        data["tce_ids"].astype(str),
    )


@st.cache_data(show_spinner=False)
def fetch_live_star(target_name: str, min_period: float, max_period: float):
    search = lk.search_lightcurve(target_name, author="Kepler", exptime="long", quarter=[9, 10])
    if len(search) == 0:
        search = lk.search_lightcurve(target_name, author="Kepler", exptime="long", limit=2)
    if len(search) == 0:
        raise ValueError(f"No Kepler long-cadence light curve found for '{target_name}'.")

    lc = search.download_all().stitch().remove_nans().flatten(window_length=401).remove_outliers(sigma=5)
    period_grid = np.linspace(min_period, max_period, 3000)
    bls = lc.to_periodogram(method="bls", period=period_grid, frequency_factor=200)

    best_period = float(bls.period_at_max_power.value)
    best_t0 = float(bls.transit_time_at_max_power.value)
    best_dur_days = float(bls.duration_at_max_power.value)

    folded = lc.fold(period=best_period, epoch_time=best_t0, normalize_phase=True)
    phase = np.asarray(folded.phase.value, dtype=np.float64)
    flux = np.asarray(folded.flux.value, dtype=np.float64)

    gv = median_bin(phase, flux, n_bins=2001, p_min=-0.5, p_max=0.5)
    half_win = float(np.clip(2.0 * (best_dur_days / best_period), 0.02, 0.25))
    lv = median_bin(phase, flux, n_bins=201, p_min=-half_win, p_max=half_win)
    return gv, lv, best_period, best_dur_days * 24.0


def render_results(gv, lv, astronet, transformer, device, title_prefix, true_label=None):
    prob_cnn, g_sal, l_sal = compute_saliency(astronet, gv, lv, device)
    with torch.no_grad():
        prob_tf = torch.sigmoid(
            transformer(
                torch.tensor(gv[None, None, :], device=device),
                torch.tensor(lv[None, None, :], device=device),
            )
        ).item()

    verdict = "Planet Candidate (PC)" if prob_cnn >= 0.5 else "False Positive (FP)"
    c1, c2, c3 = st.columns(3)
    c1.metric("AstroNet (1D CNN) Probability", f"{prob_cnn:.1%}", verdict)
    c2.metric("TwoViewTransformer Probability", f"{prob_tf:.1%}")
    if true_label is not None:
        gt = "Planet Candidate (PC)" if true_label == 1 else "False Positive (FP)"
        c3.metric("NASA DR24 Ground Truth", gt)
    else:
        c3.metric("Inference Device", device.upper())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x_global = np.linspace(-0.5, 0.5, 2001)
    x_local = np.linspace(-1.0, 1.0, 201)
    plot_view_with_saliency(axes[0], x_global, gv, g_sal, f"{title_prefix} — Global View (2001 bins)")
    plot_view_with_saliency(axes[1], x_local, lv, l_sal, f"{title_prefix} — Local View (201 bins)")
    axes[0].set_xlabel("Orbital Phase")
    axes[1].set_xlabel("Normalized Local Transit Window")
    plt.tight_layout()
    st.pyplot(fig)


def main():
    st.title("Exoplanet Transit Vetting — AstroNet & 1D Transformer")
    st.caption("Automated vetting of NASA Kepler light curves using Dual-View 1D CNN and Patch Transformer models.")

    astronet, transformer, device = load_models()
    mode = st.sidebar.radio("Demo Mode", ["Saved Kepler TCE Catalog (Instant)", "Live NASA MAST Lookup"])

    if mode == "Saved Kepler TCE Catalog (Instant)":
        gvs, lvs, labels, tce_ids = load_dataset()
        filter_opt = st.sidebar.selectbox("Filter by Ground Truth", ["All", "Planet Candidates (PC)", "False Positives (FP)"])
        if filter_opt == "Planet Candidates (PC)":
            valid_idx = np.where(labels == 1)[0]
        elif filter_opt == "False Positives (FP)":
            valid_idx = np.where(labels == 0)[0]
        else:
            valid_idx = np.arange(len(labels))

        selected_id = st.sidebar.selectbox("Select TCE ID", tce_ids[valid_idx])
        idx = int(np.where(tce_ids == selected_id)[0][0])
        render_results(gvs[idx], lvs[idx], astronet, transformer, device, f"TCE {selected_id}", true_label=int(labels[idx]))

    else:
        target = st.sidebar.text_input("Kepler Star ID", value="Kepler-69")
        min_p = st.sidebar.number_input("BLS Min Period (days)", value=10.0, min_value=0.5)
        max_p = st.sidebar.number_input("BLS Max Period (days)", value=18.0, min_value=1.0)
        if st.sidebar.button("Fetch & Vet Star", type="primary"):
            with st.spinner(f"Downloading Kepler photometry for {target} and running BLS..."):
                try:
                    gv, lv, period, dur_hr = fetch_live_star(target, min_p, max_p)
                    st.success(f"Detected Period: {period:.4f} days | Transit Duration: {dur_hr:.2f} hours")
                    render_results(gv, lv, astronet, transformer, device, target)
                except Exception as e:
                    st.error(f"Error: {e}")


if __name__ == "__main__":
    main()