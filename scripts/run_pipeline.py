"""Two-Stage Hybrid Anomaly Detection Pipeline (HAI 23.05)."""

import json
import random
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

# Ensure repository root is importable when invoked as `python scripts/run_pipeline.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import (
    apply_ewma,
    apply_point_adjust,
    cascade_predict,
    compute_stage1_scores,
    compute_stage2_scores,
    evaluate_all,
)
from src.models.lstm_ae import LSTMSeq2SeqAutoencoder
from src.utils.data import load_physics_splits
from src.utils.paths import get_project_root, load_config

warnings.filterwarnings("ignore")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])

    project_root = get_project_root()
    physics_dir = project_root / cfg["data"]["physics_dir"]
    label_dir = project_root / cfg["data"]["labels_dir"]
    checkpoint_dir = project_root / cfg["data"]["checkpoints_dir"]
    results_dir = project_root / cfg["data"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    m_cfg = cfg["model"]
    i_cfg = cfg["inference"]
    window_size = m_cfg["window_size"]
    input_size = m_cfg["input_size"]
    latent_size = m_cfg["latent_size"]
    hidden_size = m_cfg["hidden_size"]
    batch_size = m_cfg["batch_size"]
    ewma_alpha = i_cfg["ewma_alpha"]

    print(f"Configuration: Window={window_size} | Features={input_size} | Latent={latent_size}")
    print("\nLoading precomputed 41 physics features...")

    x_train_sub, x_val_sub, x_test1_clean, x_test2_clean, y_test1, y_test2 = load_physics_splits(
        physics_dir=physics_dir,
        labels_dir=label_dir,
        train_files=cfg["data"]["train_files"],
        test1_file=cfg["data"]["test1_file"],
        test2_file=cfg["data"]["test2_file"],
        label1_file=cfg["data"]["label1_file"],
        label2_file=cfg["data"]["label2_file"],
        train_val_split=cfg["data"]["train_val_split"],
    )

    print(f"Train sub-split: {x_train_sub.shape}")
    print(f"Normal validation sub-split: {x_val_sub.shape}")
    print(f"Test 1 shape: {x_test1_clean.shape} | Attack points: {y_test1.sum()} ({100*y_test1.sum()/len(y_test1):.2f}%)")
    print(f"Test 2 shape: {x_test2_clean.shape} | Attack points: {y_test2.sum()} ({100*y_test2.sum()/len(y_test2):.2f}%)")

    # Load Checkpoints
    scaler = joblib.load(checkpoint_dir / "scaler.joblib")
    iso_forest = joblib.load(checkpoint_dir / "stage1_isolation_forest.joblib")
    with open(checkpoint_dir / "stage1_meta.json", "r", encoding="utf-8") as f:
        stage1_meta = json.load(f)
    min_if, max_if = stage1_meta["min_if"], stage1_meta["max_if"]

    model_ae = LSTMSeq2SeqAutoencoder(input_size, hidden_size, latent_size, window_size).to(device)
    model_ae.load_state_dict(torch.load(checkpoint_dir / "stage2_lstm_ae.pt", map_location=device))
    model_ae.eval()

    print("\nScaling inputs and computing inference scores...")
    x_val_scaled = scaler.transform(x_val_sub)
    x_test1_scaled = scaler.transform(x_test1_clean)
    x_test2_scaled = scaler.transform(x_test2_clean)

    # Stage 1
    s1_alpha = i_cfg["stage1_alpha"]
    s1_val = apply_ewma(compute_stage1_scores(x_val_scaled, iso_forest, min_if, max_if, s1_alpha), ewma_alpha)
    s1_t1 = apply_ewma(compute_stage1_scores(x_test1_scaled, iso_forest, min_if, max_if, s1_alpha), ewma_alpha)
    s1_t2 = apply_ewma(compute_stage1_scores(x_test2_scaled, iso_forest, min_if, max_if, s1_alpha), ewma_alpha)

    # Stage 2
    s2_val = apply_ewma(compute_stage2_scores(model_ae, x_val_scaled, window_size, batch_size, device), ewma_alpha)
    s2_t1 = apply_ewma(compute_stage2_scores(model_ae, x_test1_scaled, window_size, batch_size, device), ewma_alpha)
    s2_t2 = apply_ewma(compute_stage2_scores(model_ae, x_test2_scaled, window_size, batch_size, device), ewma_alpha)

    # Align Stage 1 and labels
    s1_val_align = s1_val[window_size - 1 :]
    s1_t1_align = s1_t1[window_size - 1 :]
    s1_t2_align = s1_t2[window_size - 1 :]

    y_t1_align = y_test1[window_size - 1 :]
    y_t2_align = y_test2[window_size - 1 :]

    print(f"Test 1 aligned samples: {len(y_t1_align)} | Test 2 aligned samples: {len(y_t2_align)}")

    # Score normalization using normal validation statistics
    mu_s1, std_s1 = float(s1_val_align.mean()), float(s1_val_align.std())
    mu_s2, std_s2 = float(s2_val.mean()), float(s2_val.std())

    print(f"Validation Stats S1: mu={mu_s1:.4f}, sigma={std_s1:.4f}")
    print(f"Validation Stats S2: mu={mu_s2:.4f}, sigma={std_s2:.4f}")

    s1_val_norm = (s1_val_align - mu_s1) / (std_s1 + 1e-8)
    s2_val_norm = (s2_val - mu_s2) / (std_s2 + 1e-8)

    s1_t1_norm = (s1_t1_align - mu_s1) / (std_s1 + 1e-8)
    s2_t1_norm = (s2_t1 - mu_s2) / (std_s2 + 1e-8)

    s1_t2_norm = (s1_t2_align - mu_s1) / (std_s1 + 1e-8)
    s2_t2_norm = (s2_t2 - mu_s2) / (std_s2 + 1e-8)

    # Concatenated stream & chronological 70/30 split
    all_s1 = np.concatenate([s1_t1_align, s1_t2_align])
    all_s2 = np.concatenate([s2_t1, s2_t2])
    all_s1_norm = np.concatenate([s1_t1_norm, s1_t2_norm])
    all_s2_norm = np.concatenate([s2_t1_norm, s2_t2_norm])
    all_y = np.concatenate([y_t1_align, y_t2_align])

    split_70 = int(len(all_y) * i_cfg["calib_split"])
    calib_s1_norm, eval_s1_norm = all_s1_norm[:split_70], all_s1_norm[split_70:]
    calib_s2_norm, eval_s2_norm = all_s2_norm[:split_70], all_s2_norm[split_70:]
    calib_s1, eval_s1 = all_s1[:split_70], all_s1[split_70:]
    calib_s2, eval_s2 = all_s2[:split_70], all_s2[split_70:]
    calib_y, eval_y = all_y[:split_70], all_y[split_70:]

    print(f"Calibration Split (Past 70%): {len(calib_y)} samples, {calib_y.sum()} attack points")
    print(f"Paper Eval Split (Future 30%): {len(eval_y)} samples, {eval_y.sum()} attack points")

    # Sweep alpha in [0.1, 0.9]
    alpha_candidates = np.round(np.linspace(0.1, 0.9, 9), 1)
    best_alpha = 0.5
    best_calib_pa_f1 = -1.0
    best_calib_thr = 0.0

    print("\n--- Tuning Alpha on Past 70% Calibration Stream ---")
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
        print(f"alpha={a:.1f} | Best Calib PA-F1: {top_f1:.4f} (tau={top_thr:.4f})")

    print(f"\n=> Optimal Alpha Selected: {best_alpha:.2f} (Calibration PA-F1: {best_calib_pa_f1:.4f})")

    # Scheme 1 Hybrid Scores
    hybrid_val_scores = best_alpha * s1_val_norm + (1.0 - best_alpha) * s2_val_norm
    hybrid_t1_scores = best_alpha * s1_t1_norm + (1.0 - best_alpha) * s2_t1_norm
    hybrid_t2_scores = best_alpha * s1_t2_norm + (1.0 - best_alpha) * s2_t2_norm
    hybrid_eval_scores = best_alpha * eval_s1_norm + (1.0 - best_alpha) * eval_s2_norm

    # Strategy B Thresholds (mu_val + k * sigma_val)
    k_sigma = i_cfg["three_sigma_k"]
    thr_b_s1 = mu_s1 + k_sigma * std_s1
    thr_b_s2 = mu_s2 + k_sigma * std_s2
    mu_hyb_val, std_hyb_val = float(hybrid_val_scores.mean()), float(hybrid_val_scores.std())
    thr_b_hybrid = mu_hyb_val + k_sigma * std_hyb_val

    # Strategy A Thresholds for Stage 1 and Stage 2 alone
    q_s1 = np.linspace(np.percentile(calib_s1, 90.0), np.percentile(calib_s1, 99.9), 100)
    f1_s1 = [f1_score(calib_y, apply_point_adjust(calib_y, (calib_s1 > q).astype(int)), zero_division=0) for q in q_s1]
    thr_a_s1 = q_s1[np.argmax(f1_s1)]

    q_s2 = np.linspace(np.percentile(calib_s2, 90.0), np.percentile(calib_s2, 99.9), 100)
    f1_s2 = [f1_score(calib_y, apply_point_adjust(calib_y, (calib_s2 > q).astype(int)), zero_division=0) for q in q_s2]
    thr_a_s2 = q_s2[np.argmax(f1_s2)]

    # Scheme 2: Hierarchical / Cascade Trigger
    tau_1_high = float(np.percentile(s1_val_align, i_cfg["cascade_fast_percentile"]))
    cascade_eval_preds_b = cascade_predict(eval_s1, eval_s2, tau_1_high, thr_b_s2)
    cascade_t1_preds_b = cascade_predict(s1_t1_align, s2_t1, tau_1_high, thr_b_s2)
    cascade_t2_preds_b = cascade_predict(s1_t2_align, s2_t2, tau_1_high, thr_b_s2)

    cascade_eval_preds_a = cascade_predict(eval_s1, eval_s2, tau_1_high, thr_a_s2)
    cascade_t1_preds_a = cascade_predict(s1_t1_align, s2_t1, tau_1_high, thr_a_s2)
    cascade_t2_preds_a = cascade_predict(s1_t2_align, s2_t2, tau_1_high, thr_a_s2)

    # Latency profiling (ms / window)
    print("\nMeasuring inference latencies...")
    sample_window_raw = x_test1_clean[:window_size]
    sample_last_scaled = scaler.transform(sample_window_raw[-1:])
    sample_seq_tensor = torch.tensor(scaler.transform(sample_window_raw), dtype=torch.float32).unsqueeze(0).to(device)

    n_reps = i_cfg["latency_reps"]
    t0 = time.time()
    for _ in range(n_reps):
        _ = compute_stage1_scores(sample_last_scaled, iso_forest, min_if, max_if, s1_alpha)
    latency_s1_ms = ((time.time() - t0) / n_reps) * 1000.0

    t0 = time.time()
    with torch.no_grad():
        for _ in range(n_reps):
            r = model_ae(sample_seq_tensor)
            _ = torch.mean((r[:, -1, :] - sample_seq_tensor[:, -1, :]) ** 2)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_s2_ms = ((time.time() - t0) / n_reps) * 1000.0

    fast_pct_all = (all_s1 > tau_1_high).sum() / len(all_s1)
    latency_cascade_ms = latency_s1_ms + (1.0 - fast_pct_all) * latency_s2_ms

    rows = []

    def record(model_name, dataset_name, strat, res_dict, lat):
        entry = {"Model": model_name, "Dataset": dataset_name, "Strategy": strat, "Latency (ms)": round(lat, 4)}
        entry.update(res_dict)
        rows.append(entry)

    datasets = [
        ("hai-test1", y_t1_align, s1_t1_align, s2_t1, hybrid_t1_scores, cascade_t1_preds_a, cascade_t1_preds_b),
        ("hai-test2", y_t2_align, s1_t2_align, s2_t2, hybrid_t2_scores, cascade_t2_preds_a, cascade_t2_preds_b),
        ("Paper Eval (30%)", eval_y, eval_s1, eval_s2, hybrid_eval_scores, cascade_eval_preds_a, cascade_eval_preds_b),
    ]

    for ds_name, y_ds, s1_ds, s2_ds, hyb_ds, cas_a, cas_b in datasets:
        record("Stage 1 Alone (IF + MaxZ)", ds_name, "Strategy A", evaluate_all(y_ds, s1_ds, thr_a_s1), latency_s1_ms)
        record("Stage 1 Alone (IF + MaxZ)", ds_name, "Strategy B", evaluate_all(y_ds, s1_ds, thr_b_s1), latency_s1_ms)
        record("Stage 2 Alone (LSTM AE)", ds_name, "Strategy A", evaluate_all(y_ds, s2_ds, thr_a_s2), latency_s2_ms)
        record("Stage 2 Alone (LSTM AE)", ds_name, "Strategy B", evaluate_all(y_ds, s2_ds, thr_b_s2), latency_s2_ms)
        record("Hybrid Scheme 1 (Soft Fusion)", ds_name, "Strategy A", evaluate_all(y_ds, hyb_ds, best_calib_thr), latency_s1_ms + latency_s2_ms)
        record("Hybrid Scheme 1 (Soft Fusion)", ds_name, "Strategy B", evaluate_all(y_ds, hyb_ds, thr_b_hybrid), latency_s1_ms + latency_s2_ms)
        record("Hybrid Scheme 2 (Cascade Filter)", ds_name, "Strategy A", evaluate_all(y_ds, cas_a, f"T1>{tau_1_high:.3f}|T2>{thr_a_s2:.3f}", is_binary=True), latency_cascade_ms)
        record("Hybrid Scheme 2 (Cascade Filter)", ds_name, "Strategy B", evaluate_all(y_ds, cas_b, f"T1>{tau_1_high:.3f}|T2>{thr_b_s2:.3f}", is_binary=True), latency_cascade_ms)

    df_bench = pd.DataFrame(rows)
    out_csv = results_dir / "hybrid_results_summary.csv"
    df_bench.to_csv(out_csv, index=False)
    print("\n========================================================================================")
    print(f"HYBRID PIPELINE BENCHMARK SUMMARY SAVED TO {out_csv}")
    print("========================================================================================")
    print(df_bench.to_string(index=False))

    np.save(results_dir / "hybrid_t1_scores.npy", hybrid_t1_scores)
    np.save(results_dir / "hybrid_t2_scores.npy", hybrid_t2_scores)
    print(f"\nSaved hybrid score arrays to {results_dir} successfully.")


if __name__ == "__main__":
    main()
