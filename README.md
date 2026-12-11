# Exoplanet Transit Vetting with Deep Learning

Automated vetting of Threshold Crossing Events (TCEs) from NASA **Kepler** and **TESS** stellar light curves using dual-view 1D Convolutional Neural Networks (**AstroNet**) and sequence-based **Transformer** architectures.

---

## Overview

Space-based transit surveys like Kepler and TESS monitor hundreds of thousands of stars for periodic dips in brightness caused by transiting exoplanets. However, traditional Box Least Squares (BLS) pipelines generate thousands of candidate signals dominated by astrophysical false positives—such as eclipsing binary stars, grazing eclipses, starspot rotational modulation, and spacecraft instrumental artifacts.

This project builds an end-to-end machine learning pipeline to classify phase-folded stellar light curves into **Planet Candidates (PC)** versus **False Positives (FP)**, replicating the dual-view CNN methodology introduced by Shallue & Vanderburg (2018) and benchmarking modern 1D sequence architectures under severe class imbalance.

---

## Key Objectives & Roadmap

- [x] **Phase 1 — Foundations & Lightkurve Pipeline:** Detrend real NASA Kepler FITS light curves, detect transit periods via Box Least Squares (BLS) periodograms, and extract phase-folded light curves (verified on **Kepler-69b**, $P = 13.7209\text{ d}$).
- [ ] **Phase 2 — Imbalanced Tabular & 1D Baselines:** Benchmark Logistic Regression, Random Forest, and a single-branch 1D CNN on the Kaggle *Exoplanet Hunting in Deep Space* dataset using Precision-Recall AUC (PR-AUC) and ROC-AUC.
- [ ] **Phase 3 — Two-View AstroNet Replication:** Preprocess Kepler TCE light curves into normalized **Global Views** (2001 bins) and **Local Views** (201 bins centered on phase `0.0`) and train the dual-branch PyTorch AstroNet architecture.
- [ ] **Phase 4 — Architectural Extension & Interpretability:** Benchmark a **1D Time-Series Transformer** against AstroNet on identical splits, evaluate imbalance handling (`pos_weight`, Focal Loss), and generate saliency / Integrated Gradients attribution maps to verify attention on primary vs. secondary eclipses.
- [ ] **Phase 5 — Interactive Inference App:** Deploy a Streamlit web app that fetches any Kepler/TESS target ID via `lightkurve`, runs preprocessing, and returns transit vetting probabilities with visual diagnostics.

---

## Repository Structure

```text
exoplanet-transit-vetting/
├── data/
│   ├── raw/                  # Raw Kaggle CSVs & cached FITS files (gitignored)
│   └── processed/            # Binned global/local view tensors (.npz / .pt)
├── notebooks/                # Exploratory analysis and visualization notebooks
├── results/                  # Saved plots, PR curves, and evaluation metrics
│   └── kepler69_transit.png
├── src/
│   ├── data/                 # Lightkurve downloading, detrending, phase-folding, binning
│   ├── models/               # Baselines, Two-View AstroNet, and 1D Transformer
│   └── eval/                 # PR-AUC, ROC-AUC, calibration, and saliency diagnostics
├── phase1_explore.py         # End-to-end Lightkurve + BLS verification script
├── requirements.txt
└── README.md