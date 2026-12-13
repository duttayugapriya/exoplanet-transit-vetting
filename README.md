# Exoplanet Transit Vetting with Deep Learning

Automated vetting of Threshold Crossing Events (TCEs) from NASA **Kepler** stellar light curves using dual-view 1D Convolutional Neural Networks (**AstroNet**), a patch-based **Two-View 1D Transformer**, and input-gradient saliency maps, deployed via an interactive **Streamlit** application.

---

## Overview

Space-based transit surveys such as NASA's Kepler and TESS missions monitor hundreds of thousands of stars for periodic dips in brightness caused by transiting exoplanets. Traditional Box Least Squares (BLS) detection pipelines generate thousands of candidate signals dominated by astrophysical false positives—such as eclipsing binary stars, grazing eclipses, starspot rotational modulation, and spacecraft instrumental artifacts.

This project implements an end-to-end machine learning pipeline to classify stellar light curves into **Planet Candidates (PC)** versus **False Positives (FP)**, progressing from unphased Kaggle baselines to a PyTorch replication of Shallue & Vanderburg's (2018) dual-view **AstroNet** architecture, a head-to-head **1D Transformer** benchmark, explainability via saliency maps, and a live vetting web app.

---

## Project Roadmap & Status

- [x] **Phase 1 — Foundations & Lightkurve Pipeline:** Detrended real NASA Kepler Quarter 10 photometry via `lightkurve`, detected transit periods with Box Least Squares (BLS), and recovered **Kepler-69b** ($P = 13.7209\text{ d}$).
- [x] **Phase 2 — Imbalanced Tabular & 1D Baselines:** Benchmarked Logistic Regression, Random Forest, and a Dual-Domain 1D CNN (time + FFT) on the Kaggle *Exoplanet Hunting in Deep Space* dataset using 5-fold Stratified CV and Precision-Recall AUC (PR-AUC).
- [x] **Phase 3 — Two-View AstroNet Replication:** Queried the NASA Exoplanet Archive Kepler DR24 TCE catalog (`15,737` labeled TCEs), preprocessed a stratified subset (`393` TCEs) into normalized **Global Views** (`2001` bins) and **Local Views** (`201` bins), and trained a dual-branch PyTorch AstroNet model.
- [x] **Phase 4 — Architectural Extension & Explainability:** Benchmarked a compact **Two-View 1D Patch Transformer** against AstroNet on identical train/val/test splits and generated input-gradient saliency maps to visualize model attribution across primary and secondary eclipses.
- [x] **Phase 5 — Interactive Inference App:** Built a Streamlit web app (`app.py`) supporting both instant offline catalog vetting and live NASA MAST lookups by Kepler star ID.

---

## Key Results

### Phase 2: Unphased Kaggle Light Curves (`5,087` Train / `570` Test; `0.73%` Positives)

| Model | 5-Fold OOF CV PR-AUC | Holdout Test PR-AUC | Gain vs. Random (Test) |
| :--- | :---: | :---: | :---: |
| Random Baseline | 0.0073 | 0.0088 | 1.0× |
| Random Forest (Balanced) | 0.0713 | 0.1480 | 16.8× |
| Logistic Regression (Balanced) | 0.1479 | 0.2496 | 28.4× |
| **DualDomainCNN1D (5-Fold Ensemble)** | **0.2686** | **0.5629** | **64.0×** |

### Phases 3 & 4: Phase-Folded NASA Kepler DR24 TCEs (`393` TCEs; `22.9%` Positives; 70/15/15 Split)

| Model | Test PR-AUC | Test ROC-AUC | Test F1 | Parameters |
| :--- | :---: | :---: | :---: | :---: |
| Random Baseline | 0.2290 | 0.5000 | — | — |
| TwoViewTransformer (Patch 1D) | 0.4168 | 0.6773 | 0.4348 | 81,153 |
| **AstroNet (Two-View 1D CNN)** | **0.5507** | **0.7843** | **0.5714** | **4,753,249** |

**Key Takeaways:**
* **Frequency + Time Context:** On unphased light curves, combining detrended flux with log-magnitude FFT spectra in a 1D CNN more than doubled Test PR-AUC over classical feature baselines (`0.2496` → `0.5629`).
* **CNN vs. Transformer in Low-Data Regimes:** On ~275 training TCEs, AstroNet's convolutional inductive bias outperformed the Patch Transformer (`0.5507` vs. `0.4168` PR-AUC), while the Transformer achieved ~2× random performance with **58× fewer parameters** (`81K` vs. `4.75M`) and a 5.2-second training runtime on CUDA.

---

## Architecture: Two-View Light Curve Representation

Following Shallue & Vanderburg (2018), each phase-folded light curve is median-binned and normalized (out-of-transit baseline at `0.0`, deepest dip at `-1.0`) into two complementary views:

1. **Global View (`2001` bins):** Covers the full orbital phase $[-0.5, 0.5]$, allowing the model to detect **secondary eclipses** near phase `0.5` and sinusoidal stellar variability typical of eclipsing binaries.
2. **Local View (`201` bins):** Zooms into $\pm 2\times$ transit duration around phase `0.0`, capturing ingress/egress slopes to distinguish flat-bottomed **U-shaped** planetary transits from **V-shaped** grazing eclipses.

---

## Repository Structure

```text
exoplanet-transit-vetting/
├── data/
│   ├── raw/                        # Kaggle exoTrain.csv / exoTest.csv (gitignored)
│   └── processed/                  # kepler_dr24_tce.csv & astronet_views.npz (gitignored)
├── results/                        # Saved PR curves, saliency maps, metrics JSONs, checkpoints
│   ├── kepler69_transit.png
│   ├── phase2_baselines_pr_curve.png
│   ├── phase2_cnn_pr_curve.png
│   ├── phase3_astronet_pr_curve.png
│   ├── phase4_model_comparison.png
│   └── phase4_saliency_maps.png
├── src/
│   ├── data/
│   │   ├── fetch_tce_catalog.py    # Query NASA Exoplanet Archive DR24 TCE table
│   │   └── build_views.py          # Parallel Lightkurve download, detrending & 2-view binning
│   ├── models/
│   │   ├── baselines.py            # Logistic Regression & Random Forest (5-fold CV)
│   │   ├── cnn_baseline.py         # DualDomainCNN1D (time + FFT) on Kaggle dataset
│   │   ├── train_astronet.py       # Two-View AstroNet 1D CNN on Kepler TCEs
│   │   └── train_transformer.py    # Two-View Patch 1D Transformer + head-to-head comparison
│   └── eval/
│       └── saliency.py             # Input-gradient saliency map generation
├── app.py                          # Interactive Streamlit vetting app (catalog + live MAST)
├── phase1_explore.py               # Lightkurve + BLS transit recovery script (Kepler-69b)
├── requirements.txt
└── README.md