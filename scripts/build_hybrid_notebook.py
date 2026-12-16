import json
import nbformat
from nbclient import NotebookClient
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = PROJECT_ROOT / 'notebooks' / 'v2_physics_hybrid' / '09_physics_hybrid_pipeline.ipynb'

nb = nbformat.v4.new_notebook()

# Cell 0: Markdown
markdown_cell_0 = """# Two-Stage Hybrid Anomaly Detection Pipeline (HAI 23.05)
## Fusing Stage 1 (Fast Pointwise / Statistical Filter) with Stage 2 (Deep Sequential Model)

This notebook implements an end-to-end evaluation pipeline that fuses:
1. **Stage 1 (Pointwise / Statistical Filter):** Isolation Forest + MaxZ detector operating on instantaneous control-theoretic physical invariants.
2. **Stage 2 (Deep Sequential Model):** Physics-Informed LSTM Sequence-to-Sequence Autoencoder (Reconstruction) capturing multi-step temporal dynamics.

### Two Hybrid Fusion Paradigms:
- **Scheme 1: Weighted Normalized Score Fusion (Soft Combination):**
  $$\\tilde{S}_1(t) = \\frac{S_1(t) - \\mu_{S_1,\\text{val}}}{\\sigma_{S_1,\\text{val}}}, \\quad \\tilde{S}_2(t) = \\frac{S_2(t) - \\mu_{S_2,\\text{val}}}{\\sigma_{S_2,\\text{val}}}$$
  $$S_{\\text{hybrid}}(t) = \\alpha \\cdot \\tilde{S}_1(t) + (1 - \\alpha) \\cdot \\tilde{S}_2(t)$$
  Sweeps $\\alpha \\in [0.1, 0.9]$ on calibration data to find optimal weighting, tested under Strategy A (Chronological attack split) and Strategy B ($3.5\\sigma$ rule on normal validation).

- **Scheme 2: Hierarchical / Cascade Trigger (Hard Logic):**
  - **Fast-path:** If $S_1(t) > \\tau_{1,\\text{high}}$ (instant large physical violation), immediately flag sample as anomaly ($y_{\\text{pred}}(t) = 1$).
  - **Deep-path:** Otherwise, inspect Stage 2 sequential reconstruction error: $y_{\\text{pred}}(t) = \\mathbb{I}(S_2(t) > \\tau_2)$."""

# Cell 1: Environment Setup
code_cell_1 = """# ============================================================
# Cell 1: Environment Setup, Paths & Reproducibility
# ============================================================

import os
import json
import time
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / 'data').exists():
    PROJECT_ROOT = PROJECT_ROOT.parents[1]
PHYSICS_DIR = PROJECT_ROOT / 'data' / 'processed' / 'physics'
LABEL_DIR = PROJECT_ROOT / 'data' / 'processed' / 'labels'
CHECKPOINT_DIR = PROJECT_ROOT / 'checkpoints'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')

WINDOW_SIZE = 60
INPUT_SIZE = 41
LATENT_SIZE = 32
HIDDEN_SIZE = 64
BATCH_SIZE = 512
EWMA_ALPHA = 0.1
print(f'Configuration: Window={WINDOW_SIZE} | Features={INPUT_SIZE} | Latent={LATENT_SIZE}')"""

# Cell 2: Data Loading
code_cell_2 = """# ============================================================
# Cell 2: Data Loading & Preprocessing
# ============================================================

print('Loading precomputed 41 physics features...')
train_files = [
    'hai-train1_physics.npy',
    'hai-train2_physics.npy',
    'hai-train3_physics.npy',
    'hai-train4_physics.npy',
]
X_train_raw = np.vstack([np.load(PHYSICS_DIR / f) for f in train_files])
X_test1_raw = np.load(PHYSICS_DIR / 'hai-test1_physics.npy')
X_test2_raw = np.load(PHYSICS_DIR / 'hai-test2_physics.npy')

y_test1 = np.load(LABEL_DIR / 'hai-test1-label.npy').astype(int)
y_test2 = np.load(LABEL_DIR / 'hai-test2-label.npy').astype(int)

def sanitize(arr):
    return np.clip(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)

X_train_clean = sanitize(X_train_raw)
X_test1_clean = sanitize(X_test1_raw)
X_test2_clean = sanitize(X_test2_raw)

# Chronological 90/10 split on training data for normal validation
split_train_idx = int(len(X_train_clean) * 0.90)
X_train_sub = X_train_clean[:split_train_idx]
X_val_sub = X_train_clean[split_train_idx:]

print(f'Train sub-split: {X_train_sub.shape}')
print(f'Normal validation sub-split: {X_val_sub.shape}')
print(f'Test 1 shape: {X_test1_clean.shape} | Attack points: {y_test1.sum()} ({100*y_test1.sum()/len(y_test1):.2f}%)')
print(f'Test 2 shape: {X_test2_clean.shape} | Attack points: {y_test2.sum()} ({100*y_test2.sum()/len(y_test2):.2f}%)')"""

# Cell 3: Models & Checkpoint Loading
code_cell_3 = """# ============================================================
# Cell 3: Model Architecture & Checkpoint Loading
# ============================================================

class LSTMSeq2SeqAutoencoder(nn.Module):
    def __init__(self, input_size=41, hidden_size=64, latent_size=32, window_size=60):
        super().__init__()
        self.window_size = window_size
        self.encoder_lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.enc_to_latent = nn.Linear(hidden_size, latent_size)
        self.latent_to_dec = nn.Linear(latent_size, hidden_size)
        self.decoder_lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        _, (h_n, _) = self.encoder_lstm(x)
        latent = torch.relu(self.enc_to_latent(h_n[-1]))
        dec_init = torch.relu(self.latent_to_dec(latent)).unsqueeze(1)
        dec_input = dec_init.repeat(1, self.window_size, 1)
        dec_out, _ = self.decoder_lstm(dec_input)
        reconstruction = self.output_layer(dec_out)
        return reconstruction

class ReconstructionDataset(Dataset):
    def __init__(self, sequence, window_size=60):
        self.sequence = sequence
        self.window_size = window_size
        self.num_samples = len(sequence) - window_size + 1

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        x = self.sequence[idx : idx + self.window_size]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(x, dtype=torch.float32)

# Load Checkpoints
scaler = joblib.load(CHECKPOINT_DIR / 'scaler.joblib')
iso_forest = joblib.load(CHECKPOINT_DIR / 'stage1_isolation_forest.joblib')
with open(CHECKPOINT_DIR / 'stage1_meta.json', 'r') as f:
    stage1_meta = json.load(f)
min_if, max_if = stage1_meta['min_if'], stage1_meta['max_if']

model_ae = LSTMSeq2SeqAutoencoder(INPUT_SIZE, HIDDEN_SIZE, LATENT_SIZE, WINDOW_SIZE).to(DEVICE)
model_ae.load_state_dict(torch.load(CHECKPOINT_DIR / 'stage2_lstm_ae.pt', map_location=DEVICE))
model_ae.eval()

print('Loaded Stage 1 (StandardScaler, IsolationForest) and Stage 2 (LSTM Seq2Seq) checkpoints successfully.')"""

# Cell 4: Inference with EWMA Smoothing
code_cell_4 = """# ============================================================
# Cell 4: Stage 1 & Stage 2 Inference with EWMA Smoothing
# ============================================================

def apply_ewma(errors, alpha=0.1):
    smoothed = np.zeros_like(errors)
    smoothed[0] = errors[0]
    for i in range(1, len(errors)):
        smoothed[i] = alpha * errors[i] + (1 - alpha) * smoothed[i - 1]
    return smoothed

def compute_stage1_scores(X_scaled, iso_model, min_if, max_if, alpha=0.6):
    raw_if = -iso_model.score_samples(X_scaled)
    s_if = np.clip((raw_if - min_if) / (max_if - min_if + 1e-8), 0.0, 1.0)
    max_z = np.max(np.abs(X_scaled), axis=1)
    s_maxz = np.clip(max_z, 0.0, 5.0) / 5.0
    return alpha * s_if + (1.0 - alpha) * s_maxz

def compute_stage2_scores(model, data_scaled, window_size=60, batch_size=512, device='cuda'):
    model.eval()
    dataset = ReconstructionDataset(data_scaled, window_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    errors = []
    with torch.no_grad():
        for X_b, _ in loader:
            X_b = X_b.to(device)
            recon = model(X_b)
            b_err = torch.mean((recon[:, -1, :] - X_b[:, -1, :]) ** 2, dim=1)
            errors.extend(b_err.cpu().numpy())
    return np.array(errors, dtype=np.float32)

print('Standardizing inputs with pre-fitted scaler...')
X_val_scaled = scaler.transform(X_val_sub)
X_test1_scaled = scaler.transform(X_test1_clean)
X_test2_scaled = scaler.transform(X_test2_clean)

# Stage 1
print('Computing Stage 1 pointwise scores & EWMA smoothing...')
s1_val = apply_ewma(compute_stage1_scores(X_val_scaled, iso_forest, min_if, max_if), EWMA_ALPHA)
s1_t1 = apply_ewma(compute_stage1_scores(X_test1_scaled, iso_forest, min_if, max_if), EWMA_ALPHA)
s1_t2 = apply_ewma(compute_stage1_scores(X_test2_scaled, iso_forest, min_if, max_if), EWMA_ALPHA)

# Stage 2
print('Computing Stage 2 sequential reconstruction errors & EWMA smoothing...')
s2_val = apply_ewma(compute_stage2_scores(model_ae, X_val_scaled, WINDOW_SIZE, BATCH_SIZE, DEVICE), EWMA_ALPHA)
s2_t1 = apply_ewma(compute_stage2_scores(model_ae, X_test1_scaled, WINDOW_SIZE, BATCH_SIZE, DEVICE), EWMA_ALPHA)
s2_t2 = apply_ewma(compute_stage2_scores(model_ae, X_test2_scaled, WINDOW_SIZE, BATCH_SIZE, DEVICE), EWMA_ALPHA)

# Temporal alignment (slice Stage 1 and labels to window_size - 1 : len)
s1_val_align = s1_val[WINDOW_SIZE - 1 :]
s1_t1_align = s1_t1[WINDOW_SIZE - 1 :]
s1_t2_align = s1_t2[WINDOW_SIZE - 1 :]

y_t1_align = y_test1[WINDOW_SIZE - 1 :]
y_t2_align = y_test2[WINDOW_SIZE - 1 :]

print(f'Test 1 aligned samples: {len(y_t1_align)} | Test 2 aligned samples: {len(y_t2_align)}')"""

# Cell 5: Normalization & Alpha Sweep
code_cell_5 = """# ============================================================
# Cell 5: Score Standardization & Scheme 1 (Soft Fusion Alpha Sweep)
# ============================================================

# Normal Validation Statistics for zero-leakage scaling
mu_s1, std_s1 = float(s1_val_align.mean()), float(s1_val_align.std())
mu_s2, std_s2 = float(s2_val.mean()), float(s2_val.std())

print(f'Validation Baseline Stats: Stage 1 mu={mu_s1:.4f}, sigma={std_s1:.4f} | Stage 2 mu={mu_s2:.4f}, sigma={std_s2:.4f}')

# Standardized Anomaly Scores: S_tilde = (S - mu_val) / sigma_val
s1_val_norm = (s1_val_align - mu_s1) / (std_s1 + 1e-8)
s2_val_norm = (s2_val - mu_s2) / (std_s2 + 1e-8)

s1_t1_norm = (s1_t1_align - mu_s1) / (std_s1 + 1e-8)
s2_t1_norm = (s2_t1 - mu_s2) / (std_s2 + 1e-8)

s1_t2_norm = (s1_t2_align - mu_s1) / (std_s1 + 1e-8)
s2_t2_norm = (s2_t2 - mu_s2) / (std_s2 + 1e-8)

# Concatenated Stream & Chronological 70/30 Split
all_s1 = np.concatenate([s1_t1_align, s1_t2_align])
all_s2 = np.concatenate([s2_t1, s2_t2])
all_s1_norm = np.concatenate([s1_t1_norm, s1_t2_norm])
all_s2_norm = np.concatenate([s2_t1_norm, s2_t2_norm])
all_y = np.concatenate([y_t1_align, y_t2_align])

split_70 = int(len(all_y) * 0.70)
calib_s1_norm, eval_s1_norm = all_s1_norm[:split_70], all_s1_norm[split_70:]
calib_s2_norm, eval_s2_norm = all_s2_norm[:split_70], all_s2_norm[split_70:]
calib_s1, eval_s1 = all_s1[:split_70], all_s1[split_70:]
calib_s2, eval_s2 = all_s2[:split_70], all_s2[split_70:]
calib_y, eval_y = all_y[:split_70], all_y[split_70:]

print(f'Calibration Split (Past 70%): {len(calib_y)} samples | Paper Eval Split (Future 30%): {len(eval_y)} samples')

def get_attack_intervals(labels):
    intervals = []
    start = None
    for i, val in enumerate(labels):
        if val == 1 and start is None:
            start = i
        elif val == 0 and start is not None:
            intervals.append((start, i - 1))
            start = None
    if start is not None:
        intervals.append((start, len(labels) - 1))
    return intervals

def apply_point_adjust(y_true, y_pred):
    y_adj = np.copy(y_pred)
    intervals = get_attack_intervals(y_true)
    for st, en in intervals:
        if np.any(y_pred[st : en + 1] == 1):
            y_adj[st : en + 1] = 1
    return y_adj

# Alpha Parameter Sweep
alpha_candidates = np.round(np.linspace(0.1, 0.9, 9), 1)
best_alpha = 0.5
best_calib_pa_f1 = -1.0
best_calib_thr = 0.0

print('--- Tuning Alpha on Past 70% Calibration Stream ---')
for a in alpha_candidates:
    calib_hyb = a * calib_s1_norm + (1.0 - a) * calib_s2_norm
    quantiles = np.linspace(np.percentile(calib_hyb, 90.0), np.percentile(calib_hyb, 99.9), 100)
    top_f1 = 0.0
    top_thr = quantiles[0]
    for q in quantiles:
        f1 = f1_score(calib_y, apply_point_adjust(calib_y, (calib_hyb > q).astype(int)), zero_division=0)
        if f1 > top_f1:
            top_f1 = f1
            top_thr = q
    if top_f1 > best_calib_pa_f1:
        best_calib_pa_f1 = top_f1
        best_alpha = a
        best_calib_thr = top_thr
    print(f'alpha={a:.1f} | Best Calib PA-F1: {top_f1:.4f} (tau={top_thr:.4f})')

print(f'\\n=> Optimal Alpha Selected: {best_alpha:.2f} (Calibration PA-F1: {best_calib_pa_f1:.4f})')

# Hybrid Scores for all sets
hybrid_val_scores = best_alpha * s1_val_norm + (1.0 - best_alpha) * s2_val_norm
hybrid_t1_scores = best_alpha * s1_t1_norm + (1.0 - best_alpha) * s2_t1_norm
hybrid_t2_scores = best_alpha * s1_t2_norm + (1.0 - best_alpha) * s2_t2_norm
hybrid_eval_scores = best_alpha * eval_s1_norm + (1.0 - best_alpha) * eval_s2_norm

# Strategy B Threshold for Hybrid Model
mu_hyb_val, std_hyb_val = float(hybrid_val_scores.mean()), float(hybrid_val_scores.std())
thr_b_hybrid = mu_hyb_val + 3.5 * std_hyb_val
print(f'Scheme 1 Strategy B Threshold (mu + 3.5*sigma): {thr_b_hybrid:.4f}')"""

# Cell 6: Scheme 2 Cascade
code_cell_6 = """# ============================================================
# Cell 6: Scheme 2 (Hierarchical / Cascade Filter Configuration)
# ============================================================

# Stage 1 & Stage 2 Strategy B Thresholds
thr_b_s1 = mu_s1 + 3.5 * std_s1
thr_b_s2 = mu_s2 + 3.5 * std_s2

# Strategy A Thresholds
q_s1 = np.linspace(np.percentile(calib_s1, 90.0), np.percentile(calib_s1, 99.9), 100)
f1_s1 = [f1_score(calib_y, apply_point_adjust(calib_y, (calib_s1 > q).astype(int)), zero_division=0) for q in q_s1]
thr_a_s1 = q_s1[np.argmax(f1_s1)]

q_s2 = np.linspace(np.percentile(calib_s2, 90.0), np.percentile(calib_s2, 99.9), 100)
f1_s2 = [f1_score(calib_y, apply_point_adjust(calib_y, (calib_s2 > q).astype(int)), zero_division=0) for q in q_s2]
thr_a_s2 = q_s2[np.argmax(f1_s2)]

# Fast-path trigger: 99.9th percentile of normal validation in Stage 1
tau_1_high = float(np.percentile(s1_val_align, 99.9))
print(f'Fast-Path Extreme Physical Trigger (tau_1_high): {tau_1_high:.4f}')
print(f'Deep-Path Sequential Trigger (tau_2 Strategy B): {thr_b_s2:.4f}')
print(f'Deep-Path Sequential Trigger (tau_2 Strategy A): {thr_a_s2:.4f}')

def cascade_predict(s1_arr, s2_arr, tau_high, tau_deep):
    is_fast = s1_arr > tau_high
    is_deep = s2_arr > tau_deep
    return np.where(is_fast, 1, np.where(is_deep, 1, 0))

cascade_eval_preds_b = cascade_predict(eval_s1, eval_s2, tau_1_high, thr_b_s2)
cascade_t1_preds_b = cascade_predict(s1_t1_align, s2_t1, tau_1_high, thr_b_s2)
cascade_t2_preds_b = cascade_predict(s1_t2_align, s2_t2, tau_1_high, thr_b_s2)

cascade_eval_preds_a = cascade_predict(eval_s1, eval_s2, tau_1_high, thr_a_s2)
cascade_t1_preds_a = cascade_predict(s1_t1_align, s2_t1, tau_1_high, thr_a_s2)
cascade_t2_preds_a = cascade_predict(s1_t2_align, s2_t2, tau_1_high, thr_a_s2)
print('Cascade predictions generated for all splits.')"""

# Cell 7: Latency Profiling
code_cell_7 = """# ============================================================
# Cell 7: Latency Profiling (ms / window)
# ============================================================

sample_window_raw = X_test1_clean[:WINDOW_SIZE]
sample_last_scaled = scaler.transform(sample_window_raw[-1:])
sample_seq_tensor = torch.tensor(scaler.transform(sample_window_raw), dtype=torch.float32).unsqueeze(0).to(DEVICE)

N_REPS = 1000
# Stage 1 latency
t0 = time.time()
for _ in range(N_REPS):
    _ = compute_stage1_scores(sample_last_scaled, iso_forest, min_if, max_if)
latency_s1_ms = ((time.time() - t0) / N_REPS) * 1000.0

# Stage 2 latency
t0 = time.time()
with torch.no_grad():
    for _ in range(N_REPS):
        r = model_ae(sample_seq_tensor)
        _ = torch.mean((r[:, -1, :] - sample_seq_tensor[:, -1, :]) ** 2)
if torch.cuda.is_available():
    torch.cuda.synchronize()
latency_s2_ms = ((time.time() - t0) / N_REPS) * 1000.0

# Cascade latency
fast_pct_all = (all_s1 > tau_1_high).sum() / len(all_s1)
latency_cascade_ms = latency_s1_ms + (1.0 - fast_pct_all) * latency_s2_ms

print(f'Stage 1 (Pointwise Filter) Latency : {latency_s1_ms:.4f} ms / window')
print(f'Stage 2 (LSTM Seq2Seq) Latency     : {latency_s2_ms:.4f} ms / window')
print(f'Hybrid Scheme 1 (Soft) Latency     : {latency_s1_ms + latency_s2_ms:.4f} ms / window')
print(f'Cascade Filter Latency             : {latency_cascade_ms:.4f} ms / window ({fast_pct_all*100:.2f}% bypassed to fast path)')"""

# Cell 8: Benchmarking & Export
code_cell_8 = """# ============================================================
# Cell 8: Comprehensive Benchmark Evaluation & Results Export
# ============================================================

def evaluate_all(y_true, scores_or_preds, threshold=None, is_binary=False):
    if is_binary:
        preds_raw = scores_or_preds.astype(int)
        scores = scores_or_preds.astype(float)
    else:
        scores = scores_or_preds
        preds_raw = (scores > threshold).astype(int)
    preds_pa = apply_point_adjust(y_true, preds_raw)
    auc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = average_precision_score(y_true, scores) if len(np.unique(y_true)) > 1 else 0.0

    intervals = get_attack_intervals(y_true)
    det = sum([1 for st, en in intervals if np.any(preds_raw[st : en + 1] == 1)]) if intervals else 0
    tot = len(intervals)
    pct = (det / tot) * 100.0 if tot > 0 else 0.0

    return {
        'Threshold': f'{threshold:.4f}' if isinstance(threshold, float) else str(threshold),
        'Point-F1': round(f1_score(y_true, preds_raw, zero_division=0), 4),
        'Precision': f"{precision_score(y_true, preds_raw, zero_division=0)*100:.2f}%",
        'Recall': f"{recall_score(y_true, preds_raw, zero_division=0)*100:.2f}%",
        'PA-F1': round(f1_score(y_true, preds_pa, zero_division=0), 4),
        'ROC-AUC': round(auc, 4),
        'PR-AUC': round(pr_auc, 4),
        'Window Hits': f'{det}/{tot} ({pct:.1f}%)',
    }

rows = []
def record(model, dataset, strat, thr, res_dict, lat):
    r = {'Model': model, 'Dataset': dataset, 'Strategy': strat, 'Latency (ms)': round(lat, 4)}
    r.update(res_dict)
    rows.append(r)

# Test 1
record('Stage 1 Alone (IF + MaxZ)', 'hai-test1', 'Strategy A', thr_a_s1, evaluate_all(y_t1_align, s1_t1_align, thr_a_s1), latency_s1_ms)
record('Stage 1 Alone (IF + MaxZ)', 'hai-test1', 'Strategy B', thr_b_s1, evaluate_all(y_t1_align, s1_t1_align, thr_b_s1), latency_s1_ms)
record('Stage 2 Alone (LSTM AE)', 'hai-test1', 'Strategy A', thr_a_s2, evaluate_all(y_t1_align, s2_t1, thr_a_s2), latency_s2_ms)
record('Stage 2 Alone (LSTM AE)', 'hai-test1', 'Strategy B', thr_b_s2, evaluate_all(y_t1_align, s2_t1, thr_b_s2), latency_s2_ms)
record('Hybrid Scheme 1 (Soft Fusion)', 'hai-test1', 'Strategy A', best_calib_thr, evaluate_all(y_t1_align, hybrid_t1_scores, best_calib_thr), latency_s1_ms + latency_s2_ms)
record('Hybrid Scheme 1 (Soft Fusion)', 'hai-test1', 'Strategy B', thr_b_hybrid, evaluate_all(y_t1_align, hybrid_t1_scores, thr_b_hybrid), latency_s1_ms + latency_s2_ms)
record('Hybrid Scheme 2 (Cascade Filter)', 'hai-test1', 'Strategy A', f'T1>{tau_1_high:.3f}|T2>{thr_a_s2:.3f}', evaluate_all(y_t1_align, cascade_t1_preds_a, is_binary=True), latency_cascade_ms)
record('Hybrid Scheme 2 (Cascade Filter)', 'hai-test1', 'Strategy B', f'T1>{tau_1_high:.3f}|T2>{thr_b_s2:.3f}', evaluate_all(y_t1_align, cascade_t1_preds_b, is_binary=True), latency_cascade_ms)

# Test 2
record('Stage 1 Alone (IF + MaxZ)', 'hai-test2', 'Strategy A', thr_a_s1, evaluate_all(y_t2_align, s1_t2_align, thr_a_s1), latency_s1_ms)
record('Stage 1 Alone (IF + MaxZ)', 'hai-test2', 'Strategy B', thr_b_s1, evaluate_all(y_t2_align, s1_t2_align, thr_b_s1), latency_s1_ms)
record('Stage 2 Alone (LSTM AE)', 'hai-test2', 'Strategy A', thr_a_s2, evaluate_all(y_t2_align, s2_t2, thr_a_s2), latency_s2_ms)
record('Stage 2 Alone (LSTM AE)', 'hai-test2', 'Strategy B', thr_b_s2, evaluate_all(y_t2_align, s2_t2, thr_b_s2), latency_s2_ms)
record('Hybrid Scheme 1 (Soft Fusion)', 'hai-test2', 'Strategy A', best_calib_thr, evaluate_all(y_t2_align, hybrid_t2_scores, best_calib_thr), latency_s1_ms + latency_s2_ms)
record('Hybrid Scheme 1 (Soft Fusion)', 'hai-test2', 'Strategy B', thr_b_hybrid, evaluate_all(y_t2_align, hybrid_t2_scores, thr_b_hybrid), latency_s1_ms + latency_s2_ms)
record('Hybrid Scheme 2 (Cascade Filter)', 'hai-test2', 'Strategy A', f'T1>{tau_1_high:.3f}|T2>{thr_a_s2:.3f}', evaluate_all(y_t2_align, cascade_t2_preds_a, is_binary=True), latency_cascade_ms)
record('Hybrid Scheme 2 (Cascade Filter)', 'hai-test2', 'Strategy B', f'T1>{tau_1_high:.3f}|T2>{thr_b_s2:.3f}', evaluate_all(y_t2_align, cascade_t2_preds_b, is_binary=True), latency_cascade_ms)

# Paper Eval Split (Last 30%)
record('Stage 1 Alone (IF + MaxZ)', 'Paper Eval (30%)', 'Strategy A', thr_a_s1, evaluate_all(eval_y, eval_s1, thr_a_s1), latency_s1_ms)
record('Stage 1 Alone (IF + MaxZ)', 'Paper Eval (30%)', 'Strategy B', thr_b_s1, evaluate_all(eval_y, eval_s1, thr_b_s1), latency_s1_ms)
record('Stage 2 Alone (LSTM AE)', 'Paper Eval (30%)', 'Strategy A', thr_a_s2, evaluate_all(eval_y, eval_s2, thr_a_s2), latency_s2_ms)
record('Stage 2 Alone (LSTM AE)', 'Paper Eval (30%)', 'Strategy B', thr_b_s2, evaluate_all(eval_y, eval_s2, thr_b_s2), latency_s2_ms)
record('Hybrid Scheme 1 (Soft Fusion)', 'Paper Eval (30%)', 'Strategy A', best_calib_thr, evaluate_all(eval_y, hybrid_eval_scores, best_calib_thr), latency_s1_ms + latency_s2_ms)
record('Hybrid Scheme 1 (Soft Fusion)', 'Paper Eval (30%)', 'Strategy B', thr_b_hybrid, evaluate_all(eval_y, hybrid_eval_scores, thr_b_hybrid), latency_s1_ms + latency_s2_ms)
record('Hybrid Scheme 2 (Cascade Filter)', 'Paper Eval (30%)', 'Strategy A', f'T1>{tau_1_high:.3f}|T2>{thr_a_s2:.3f}', evaluate_all(eval_y, cascade_eval_preds_a, is_binary=True), latency_cascade_ms)
record('Hybrid Scheme 2 (Cascade Filter)', 'Paper Eval (30%)', 'Strategy B', f'T1>{tau_1_high:.3f}|T2>{thr_b_s2:.3f}', evaluate_all(eval_y, cascade_eval_preds_b, is_binary=True), latency_cascade_ms)

df_bench = pd.DataFrame(rows)
df_bench.to_csv(PROJECT_ROOT / 'hybrid_results_summary.csv', index=False)
display(df_bench)"""

# Cell 9: Visualization
code_cell_9 = """# ============================================================
# Cell 9: Visualizing Detection Profiles & Attack Intervals
# ============================================================

fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharey=False)

# Test 1 plot
axes[0].plot(hybrid_t1_scores, label='Hybrid Anomaly Score (Scheme 1)', color='#1f77b4', lw=1.2, alpha=0.85)
axes[0].axhline(thr_b_hybrid, color='#d62728', linestyle='--', lw=1.5, label=f'Threshold Strategy B (tau={thr_b_hybrid:.3f})')
axes[0].axhline(best_calib_thr, color='#2ca02c', linestyle=':', lw=1.5, label=f'Threshold Strategy A (tau={best_calib_thr:.3f})')

first = True
for start, end in get_attack_intervals(y_t1_align):
    axes[0].axvspan(start, end, color='orange', alpha=0.35, label='Attack Interval' if first else None)
    first = False

axes[0].set_title('Two-Stage Hybrid Anomaly Detection on hai-test1 (14 Attack Windows)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Timestamp Index (Seconds)', fontsize=11)
axes[0].set_ylabel('Standardized Hybrid Score', fontsize=11)
axes[0].legend(loc='upper right', frameon=True)
axes[0].grid(True, linestyle=':', alpha=0.6)

# Test 2 plot
axes[1].plot(hybrid_t2_scores, label='Hybrid Anomaly Score (Scheme 1)', color='#1f77b4', lw=1.0, alpha=0.85)
axes[1].axhline(thr_b_hybrid, color='#d62728', linestyle='--', lw=1.5, label=f'Threshold Strategy B (tau={thr_b_hybrid:.3f})')
axes[1].axhline(best_calib_thr, color='#2ca02c', linestyle=':', lw=1.5, label=f'Threshold Strategy A (tau={best_calib_thr:.3f})')

first = True
for start, end in get_attack_intervals(y_t2_align):
    axes[1].axvspan(start, end, color='orange', alpha=0.35, label='Attack Interval' if first else None)
    first = False

axes[1].set_title('Two-Stage Hybrid Anomaly Detection on hai-test2 (38 Attack Windows)', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Timestamp Index (Seconds)', fontsize=11)
axes[1].set_ylabel('Standardized Hybrid Score', fontsize=11)
axes[1].legend(loc='upper right', frameon=True)
axes[1].grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.savefig(PROJECT_ROOT / 'hybrid_detection_benchmark.png', dpi=200)
plt.show()
print('Visualization saved to hybrid_detection_benchmark.png.')"""

nb.cells = [
    nbformat.v4.new_markdown_cell(markdown_cell_0),
    nbformat.v4.new_code_cell(code_cell_1),
    nbformat.v4.new_code_cell(code_cell_2),
    nbformat.v4.new_code_cell(code_cell_3),
    nbformat.v4.new_code_cell(code_cell_4),
    nbformat.v4.new_code_cell(code_cell_5),
    nbformat.v4.new_code_cell(code_cell_6),
    nbformat.v4.new_code_cell(code_cell_7),
    nbformat.v4.new_code_cell(code_cell_8),
    nbformat.v4.new_code_cell(code_cell_9),
]

with open(NB_PATH, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print(f'Successfully built notebook at {NB_PATH}')
