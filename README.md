# Physics-Informed Anomaly Detection on HAI 23.05 (PIAD)

This repository investigates anomaly detection in industrial control systems (ICS) using the **HAI 23.05 (HIL-based Augmented ICS)** dataset. It implements baseline sequential models (Vanilla RNN, LSTM) alongside a **two-stage physics-informed hybrid pipeline** combining a fast pointwise/statistical filter (**Stage 1: Isolation Forest + MaxZ**) with a deep sequential model (**Stage 2: Physics-Informed LSTM Seq2Seq Autoencoder**).

---

## 1. Repository Structure

```text
physics-informed-hai-ad/
├── configs/
│   └── hybrid_pipeline.yaml        # Hyperparameters, seeds, and relative data/model paths
├── data/
│   ├── README.md                   # Dataset download and preprocessing instructions
│   ├── raw/                        # Git-ignored HAI 23.05 CSVs
│   └── processed/                  # Git-ignored .npy arrays and scalers
├── checkpoints/                    # Git-ignored trained weights (.pt, .joblib)
├── src/
│   ├── utils/                      # Relative path resolver, config loader, data utilities
│   ├── models/                     # LSTMSeq2SeqAutoencoder
│   └── evaluation/                 # EWMA smoothing, Stage 1/2 scoring, PA-F1, cascade logic
├── scripts/
│   ├── run_pipeline.py             # End-to-end hybrid pipeline evaluation & latency benchmark
│   ├── analyze_missed_attacks.py   # Per-window attack hit analysis on hai-test1
│   ├── root_cause_diagnosis.py     # Feature-wise Z-shift diagnosis for missed attacks
│   └── build_hybrid_notebook.py    # Programmatic notebook builder/runner
├── notebooks/
│   ├── 00_exploration_and_preprocessing/
│   ├── v1_baselines/               # Initial RNN/LSTM baselines
│   ├── v2_physics_hybrid/          # Physics feature extraction & hybrid experiments
│   └── v3_fno/                     # 1D Fourier Neural Operator reconstruction
├── docs/                           # Architecture specs, experiment notes, and summaries
├── results/                        # Git-ignored plots, score arrays, and benchmark CSVs
├── requirements.txt
└── pyproject.toml
```

---

## 2. Setup & Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

---

## 3. Data Preparation

Datasets are excluded from version control. See [data/README.md](data/README.md) for instructions on placing the **HAI 23.05** CSVs in `data/raw/hai-23.05/` and running preprocessing + physics feature extraction.

---

## 4. Running the Hybrid Pipeline & Diagnostics

Run all commands from the repository root (`physics-informed-hai-ad/`):

```bash
# Run two-stage hybrid evaluation & latency benchmark (writes to results/)
python scripts/run_pipeline.py

# Inspect per-window attack detection hits on hai-test1
python scripts/analyze_missed_attacks.py

# Run feature-drift root cause diagnosis on missed attack windows
python scripts/root_cause_diagnosis.py
```

### Two Hybrid Fusion Paradigms
- **Scheme 1 (Weighted Normalized Score Fusion):** Normalizes Stage 1 and Stage 2 scores using normal validation statistics (`mu_val`, `sigma_val`) and sweeps `alpha in [0.1, 0.9]` on a chronological calibration split.
- **Scheme 2 (Hierarchical Cascade Trigger):** Routes samples through Stage 1 (`tau_1_high` at the 99.9th normal validation percentile) and invokes Stage 2 only when needed, reducing average inference latency.
