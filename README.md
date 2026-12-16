# Physics-Informed Anomaly Detection on HAI 23.05 (PIAD)

This repository investigates multivariate time-series anomaly detection for industrial control systems (ICS) using the **HAI 23.05 (HIL-based Augmented ICS)** dataset. It provides a systematic empirical comparison across statistical/tree-based baselines, recurrent neural networks (Vanilla RNN and LSTM in both forecasting and Seq2Seq reconstruction formulations), a 1D Fourier Neural Operator (`FNO1D`), and a two-stage physics-informed hybrid pipeline combining a fast pointwise filter (**Stage 1: Isolation Forest + MaxZ**) with a deep sequential autoencoder (**Stage 2: Physics-Informed LSTM Seq2Seq Autoencoder**).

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
│   ├── v1_baselines/               # Initial RNN/LSTM baselines on 64 raw SCADA features
│   ├── v2_physics_hybrid/          # Physics feature extraction (41 dims) & hybrid experiments
│   └── v3_fno/                     # 1D Fourier Neural Operator reconstruction
├── docs/                           # Architecture specs, experiment notes, and summaries
├── results/                        # Git-ignored plots, score arrays, and benchmark CSVs
├── requirements.txt
└── pyproject.toml
```

---

## 2. Feature Engineering & Evaluation Protocol

### Input Representations
- **Raw SCADA Baseline (`v1_baselines`, 64 features):** Active sensor and actuator tags from `hai-train1` through `hai-train4` (896,400 samples at 1 Hz) after removing static/constant channels.
- **Physics-Informed Control Features (`v2_physics_hybrid` & `v3_fno`, 41 features):** Engineered across 7 closed PID control loops (Boiler P1, Turbine P2, Water Treatment P3) to replace raw tags with physical residuals:
  - **Loop PID Dynamics (35 features):** Tracking error $|SP_i - PV_i|$, tracking error derivative, actuator-feedback mismatch $|CV_i - FB_i|$, mismatch derivative, and 15 s rolling sensor volatility $\sigma_{15s}(PV_i)$.
  - **Cross-Loop Thermodynamic Balances (3 features):** Boiler mass-level continuity, pressure-flow correlation, and pressure-level/energy balance deviations.
  - **System Health & Integrity (3 features):** Frozen/flatline sensor count and watchdog communication indicators.

### Evaluation Splits & Leak-Free Thresholding
All models operate on sliding windows of $T = 60$ seconds (`batch_size=256`, Adam $lr = 10^{-3}$, 10 epochs) with Exponentially Weighted Moving Average (EWMA, $\alpha = 0.1$) post-processing on anomaly scores:
- **Test Splits:** `hai-test1` (53,940 aligned samples, 14 attack windows) and `hai-test2` (230,340 aligned samples, 38 attack windows).
- **Paper Evaluation Split (Out-of-Sample 30%):** Concatenates `hai-test1` and `hai-test2` chronologically; uses the first 70% (199,080 samples, 35 attacks) for **Strategy A** threshold calibration (maximizing PA-F1 over $[q_{0.90}, q_{0.999}]$) and evaluates strictly out-of-sample on the future 30% (85,320 samples, 17 attacks).
- **Strategy B (Unsupervised $z\sigma$ Rule):** Sets $\tau = \mu_{\text{val}} + 3.5 \cdot \sigma_{\text{val}}$ using only the 10% held-out normal validation split ($N = 89,640$), with zero access to attack labels.

---

## 3. Evaluated Model Architectures

1. **Stage 1 Pointwise Filter (`Isolation Forest + MaxZ`):**
   Combines an Isolation Forest (200 trees, `contamination=0.01`) with a clipped maximum absolute standardized deviation ($s_{\text{MaxZ}} = \min(\max_i |Z_i(t)|, 5.0)/5.0$) via $s_1(t) = 0.6 \cdot s_{\text{IF}}(t) + 0.4 \cdot s_{\text{MaxZ}}(t)$. Tests the hypothesis that single-timestep outliers and physical invariant violations can be isolated without temporal sequence modeling.
2. **Vanilla RNN (Forecasting & Seq2Seq Autoencoder):**
   Elman recurrent networks (`nn.RNN`, `tanh`, `hidden_size=64`, bottleneck `32` for Seq2Seq) trained to either predict future steps or reconstruct the 60 s window. Serves as a non-gated recurrent baseline to quantify the impact of vanishing gradients over 60 s industrial horizons.
3. **LSTM Forecasting (`PurePhysicsLSTM`):**
   Single-layer `LSTM(41, 64)` followed by `Linear(64, 41)` predicting the next timestep from the preceding 60 s window. Tests autoregressive next-step prediction on smooth control residuals.
4. **LSTM Seq2Seq Autoencoder (`LSTMSeq2SeqAutoencoder`):**
   `LSTM(41, 64)` encoder compressed through a `Linear(64, 32) + ReLU` bottleneck, expanded and repeated across $T = 60$ steps, and decoded via `LSTM(64, 64) -> Linear(64, 41)`. Scores anomalies using last-timestep reconstruction MSE. Tests whether compressing normal 60 s trajectories into a 32-dim manifold isolates off-manifold attacks.
5. **1D Fourier Neural Operator (`FNO1D`):**
   Lifts 41 features to width 64 (`Linear(41, 64)`), applies 4 cascaded `SpectralConv1d` blocks (`modes=16`, retaining the lowest 16 frequency modes via `rfft`/`irfft`) paired with `Conv1d(kernel_size=1)` skip connections and `ReLU`, and projects back to 41 channels. Tests whether spectral low-pass operator learning suppresses high-frequency SCADA noise while preserving slow thermodynamic drift.
6. **Two-Stage Hybrid Pipeline (`configs/hybrid_pipeline.yaml`):**
   - **Scheme 1 (Soft Normalized Score Fusion):** Standardizes Stage 1 and Stage 2 scores using normal validation statistics ($\mu_{\text{val}}, \sigma_{\text{val}}$) and sweeps $\alpha \in [0.1, 0.9]$ on the calibration split ($\alpha^* = 0.40$ selected).
   - **Scheme 2 (Hierarchical Cascade Filter):** Routes samples through Stage 1 (`tau_1_high = 0.8384` at the 99.9th normal validation percentile) and triggers Stage 2 (`tau_2`) otherwise.

---

## 4. Quantitative Benchmark Results

### 4.1 Raw SCADA Baselines (`v1_baselines`, 64 features)
Evaluated on `hai-test1` and `hai-test2` using Point-wise F1, Precision, Recall, and ROC-AUC (99.5th percentile validation threshold unless noted):

| Model (64 Raw Features) | Best Val MSE | `hai-test1` Prec / Rec / F1 | `hai-test1` ROC-AUC | `hai-test2` Prec / Rec / F1 | `hai-test2` ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Vanilla RNN Forecasting** (`01_RNN_baseline`) | 0.000961 | 22.30% / 2.21% / 0.0403 | 0.7415 | N/A | N/A |
| **RNN Seq2Seq Recon** (`02_RNN_seq2seq_recon`) | 0.000007 | 86.10% / 35.52% / 0.5030 | 0.9090 | 61.34% / 30.63% / 0.4086 | 0.6810 |
| **RNN Seq2Seq Forecast** (`03_RNN_seq2seq_forecast`, $H=10$) | 0.002585 | 39.86% / 3.96% / 0.0720 | 0.7920 | 61.10% / 26.20% / 0.3668 | 0.6499 |
| **LSTM Seq2Seq Forecast** (`04_LSTM_seq2seq_forecast`, $H=10$) | 0.001642 | 14.29% / 1.64% / 0.0295 | 0.8117 | 56.01% / 27.12% / 0.3655 | 0.6387 |

### 4.2 Physics-Informed Single Models (`v2_physics_hybrid` & `v3_fno`, 41 features)
Evaluated on the out-of-sample **Paper Eval (Future 30%)** split and full test files under **Strategy A** (Past 70% PA-F1 tuning) and **Strategy B** (Unsupervised $\mu + 3.5\sigma$). Reference USAD benchmark on HAI 23.05: Precision 68.12%, Recall 79.64%, PA-F1 0.7343, eTaPR-F1 0.2718.

| Model (41 Physics Features) | Best Val MSE | Strategy | Paper Eval PA-F1 | Paper Eval Point-F1 (P / R) | Paper Eval ROC-AUC | Paper Eval eTaPR-F1 | Paper Eval Hits | `hai-test1` PA-F1 (Hits) | `hai-test2` PA-F1 (Hits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 (IF + MaxZ)** | N/A | Strat A | 0.6278 | 0.5585 (54.23% / 57.57%) | 0.7810 | N/A | 9/17 (52.9%) | 0.6775 (11/14) | 0.5430 (21/38) |
| **Stage 1 (IF + MaxZ)** | N/A | Strat B | 0.6970 | 0.5796 (74.87% / 47.28%) | 0.7810 | N/A | 7/17 (41.2%) | 0.7348 (9/14) | 0.5274 (13/38) |
| **Vanilla RNN Seq2Seq** | 0.430544 | Strat A | 0.6819 | 0.5852 (63.40% / 54.34%) | 0.8139 | 0.1425 | 9/17 (52.9%) | 0.8706 (12/14) | 0.6156 (22/38) |
| **Vanilla RNN Seq2Seq** | 0.430544 | Strat B | 0.6957 | 0.5973 (77.04% / 48.78%) | 0.8139 | 0.2000 | 7/17 (41.2%) | 0.7837 (10/14) | 0.6330 (16/38) |
| **LSTM Forecasting** | 0.160597 | Strat A | 0.7370 | 0.6113 (70.64% / 53.87%) | 0.8148 | 0.2494 | 10/17 (58.8%) | 0.8966 (12/14) | 0.6733 (23/38) |
| **LSTM Forecasting** | 0.160597 | Strat B | 0.7114 | 0.6006 (81.69% / 47.48%) | 0.8148 | 0.2835 | 7/17 (41.2%) | 0.5295 (7/14) | 0.5984 (16/38) |
| **LSTM Seq2Seq AE** | 0.340895 | Strat A | 0.7181 | 0.6157 (71.67% / 53.96%) | 0.8152 | 0.1478 | 9/17 (52.9%) | 0.9051 (12/14) | 0.6679 (22/38) |
| **LSTM Seq2Seq AE** | 0.340895 | Strat B | 0.7000 | 0.6158 (78.96% / 50.47%) | 0.8152 | 0.2042 | 7/17 (41.2%) | 0.8206 (11/14) | 0.5879 (16/38) |
| **FNO-1D (`modes=16`)** | **0.000460** | Strat A | 0.6788 | 0.6051 (80.04% / 48.64%) | 0.8139 | **0.3174** | 6/17 (35.3%) | 0.6780 (8/14) | 0.5828 (15/38) |
| **FNO-1D (`modes=16`)** | **0.000460** | Strat B | **0.7397** | 0.6225 (72.68% / 54.43%) | 0.8139 | 0.3021 | **10/17 (58.8%)** | 0.7243 (10/14) | 0.6027 (20/38) |

*Note: Stage 1 metrics in Section 4.2 are from `results/hybrid_results_summary.csv` (EWMA $\alpha=0.1$, `stage1_alpha=0.6`). Inference latency was not logged in the standalone `v1`/`v3` notebooks and is marked `N/A` where unmeasured.*

### 4.3 Two-Stage Hybrid Pipeline & Latency Benchmark (`scripts/run_pipeline.py`)
Measured in `results/hybrid_results_summary.csv` (1,000-rep per-window latency profiling):

| Pipeline Configuration | Latency (ms/win) | Strategy | Paper Eval PA-F1 | Paper Eval Point-F1 (P / R) | Paper Eval PR-AUC | `hai-test1` PA-F1 (Hits) | `hai-test2` PA-F1 (Hits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 Alone (IF + MaxZ)** | 5.0422 | Strat A | 0.6278 | 0.5585 (54.23% / 57.57%) | 0.4884 | 0.6775 (11/14) | 0.5430 (21/38) |
| **Stage 2 Alone (LSTM AE)** | **0.6842** | Strat A | 0.7142 | 0.6169 (70.93% / 54.59%) | **0.5805** | 0.8957 (12/14) | 0.6571 (22/38) |
| **Hybrid Scheme 1 (Soft Fusion, $\alpha=0.40$)** | 5.7265 | Strat A | **0.7432** | **0.6344** (72.98% / 56.10%) | 0.5732 | **0.9073 (12/14)** | **0.6766 (23/38)** |
| **Hybrid Scheme 1 (Soft Fusion, $\alpha=0.40$)** | 5.7265 | Strat B | 0.7136 | 0.6247 (77.80% / 52.18%) | 0.5732 | 0.6595 (10/14) | 0.6146 (19/38) |
| **Hybrid Scheme 2 (Cascade Filter)** | 5.7245 | Strat A | 0.7142 | 0.6169 (70.93% / 54.59%) | 0.4111 | 0.8957 (12/14) | 0.6571 (22/38) |
| **Hybrid Scheme 2 (Cascade Filter)** | 5.7245 | Strat B | 0.6991 | 0.6134 (78.63% / 50.29%) | 0.4216 | 0.8204 (11/14) | 0.5970 (17/38) |

---

## 5. Key Empirical Findings & Error Analysis

1. **Physics-Informed Features vs. Raw SCADA Signals:**
   Raw 64-channel forecasting baselines suffered from high sensor noise and low recall on `hai-test1` (2.21% for Vanilla RNN, 1.64% for LSTM Seq2Seq Forecast). Transforming raw tags into 41 control-loop residuals (tracking errors, valve mismatches, cross-loop balances) raised `hai-test1` Strategy A PA-F1 to `0.8966` (LSTM Forecasting) and `0.9051` (LSTM Seq2Seq AE), and lifted `Paper Eval` Point-F1 from `<0.10` (on `test1`) to `0.61–0.63`.
2. **Sequential Models (RNN/LSTM) vs. Spectral Neural Operators (FNO-1D):**
   - **Recurrent Bottlenecks:** Vanilla RNN Seq2Seq (`Val MSE = 0.4305`) saturated early due to vanishing gradients over 60 s windows, trailing LSTM Seq2Seq (`Val MSE = 0.3409`, `hai-test1` PA-F1 `0.9051` vs `0.8706`).
   - **Spectral Smoothing in FNO-1D:** Retaining only the lowest 16 Fourier modes yielded orders-of-magnitude lower normal validation MSE (`0.000460`) and the highest single-model unsupervised Strategy B PA-F1 (`0.7397`) and eTaPR-F1 (`0.3174` Strat A / `0.3021` Strat B) on `Paper Eval`. However, low-pass spectral truncation caused FNO-1D to miss 4/14 attacks on `hai-test1` (including Attacks #1 and #14) compared to 2/14 missed by LSTM models.
3. **Missed Attack & Root-Cause Diagnosis (`analyze_missed_attacks.py` & `root_cause_diagnosis.py`):**
   On `hai-test1`, Hybrid Scheme 1 detects 12/14 attack windows (`85.7%`) and misses two short attacks:
   - **Attack #08 (`[27255:27351]`, 97 s):** Peak hybrid score `0.7716` (40.0% of threshold `1.9312`), mean `-0.0506`. Maximum feature Z-shift is `2.84 sigma` (Feature #22), indicating a low-amplitude perturbation masked by closed-loop PID compensation.
   - **Attack #12 (`[41103:41181]`, 79 s):** Peak hybrid score `0.5703` (29.5% of threshold `1.9312`), mean `-0.0358`. Despite a localized `5.91 sigma` shift on Feature #36 (`3.28 sigma` on #37 and #00), uniform MSE averaging across all 41 features and EWMA smoothing ($\alpha = 0.1$) diluted the localized spike below the global threshold.
4. **Accuracy vs. Latency Trade-off (Scheme 1 vs. Scheme 2):**
   - **Scheme 1 (Soft Fusion, $\alpha=0.40$)** consistently achieves the highest detection performance across all splits (`Paper Eval` PA-F1 `0.7432`, `hai-test1` `0.9073`, `hai-test2` `0.6766`) by combining Stage 1 pointwise sensitivity with Stage 2 temporal context.
   - **Scheme 2 (Cascade Filter)** routes only `0.29%` of windows to the fast path at `tau_1_high = 0.8384` (99.9th normal validation percentile), yielding negligible latency savings (`5.7245 ms` vs `5.7265 ms`) because Stage 1 Isolation Forest tree traversal (`5.0422 ms`) dominates GPU/batch LSTM-AE inference (`0.6842 ms`).

---

## 6. Setup & Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## 7. Data Preparation & Running the Pipeline

Datasets are excluded from version control. See [data/README.md](data/README.md) for instructions on placing the **HAI 23.05** CSVs in `data/raw/hai-23.05/` and running preprocessing + physics feature extraction.

Run all commands from the repository root (`physics-informed-hai-ad/`):

```bash
# Run two-stage hybrid evaluation & latency benchmark (writes to results/)
python scripts/run_pipeline.py

# Inspect per-window attack detection hits on hai-test1
python scripts/analyze_missed_attacks.py

# Run feature-drift root cause diagnosis on missed attack windows
python scripts/root_cause_diagnosis.py
```
