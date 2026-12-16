"""Scoring, smoothing, point-adjust, and evaluation metrics."""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.data import ReconstructionDataset


def apply_ewma(errors: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Apply Exponentially Weighted Moving Average smoothing to a 1D score array."""
    smoothed = np.zeros_like(errors)
    smoothed[0] = errors[0]
    for i in range(1, len(errors)):
        smoothed[i] = alpha * errors[i] + (1.0 - alpha) * smoothed[i - 1]
    return smoothed


def compute_stage1_scores(
    x_scaled: np.ndarray,
    iso_model,
    min_if: float,
    max_if: float,
    alpha: float = 0.6,
) -> np.ndarray:
    """Compute Stage 1 pointwise anomaly score combining Isolation Forest and MaxZ."""
    raw_if = -iso_model.score_samples(x_scaled)
    s_if = np.clip((raw_if - min_if) / (max_if - min_if + 1e-8), 0.0, 1.0)
    max_z = np.max(np.abs(x_scaled), axis=1)
    s_maxz = np.clip(max_z, 0.0, 5.0) / 5.0
    return alpha * s_if + (1.0 - alpha) * s_maxz


def compute_stage2_scores(
    model,
    data_scaled: np.ndarray,
    window_size: int = 60,
    batch_size: int = 512,
    device: str | torch.device = "cuda",
) -> np.ndarray:
    """Compute Stage 2 LSTM-AE last-step reconstruction MSE over sliding windows."""
    model.eval()
    dataset = ReconstructionDataset(data_scaled, window_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    errors: List[float] = []
    with torch.no_grad():
        for x_batch, _ in loader:
            x_batch = x_batch.to(device)
            recon = model(x_batch)
            b_err = torch.mean((recon[:, -1, :] - x_batch[:, -1, :]) ** 2, dim=1)
            errors.extend(b_err.cpu().numpy())
    return np.array(errors, dtype=np.float32)


def get_attack_intervals(labels: np.ndarray) -> List[Tuple[int, int]]:
    """Extract inclusive (start, end) index intervals for contiguous attack segments."""
    intervals: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for i, val in enumerate(labels):
        if val == 1 and start is None:
            start = i
        elif val == 0 and start is not None:
            intervals.append((start, i - 1))
            start = None
    if start is not None:
        intervals.append((start, len(labels) - 1))
    return intervals


def apply_point_adjust(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Apply standard time-series point-adjust evaluation over attack intervals."""
    y_adj = np.copy(y_pred)
    for start, end in get_attack_intervals(y_true):
        if np.any(y_pred[start : end + 1] == 1):
            y_adj[start : end + 1] = 1
    return y_adj


def cascade_predict(
    s1_arr: np.ndarray,
    s2_arr: np.ndarray,
    tau_high: float,
    tau_deep: float,
) -> np.ndarray:
    """Hierarchical cascade trigger: fast-path Stage 1 or deep-path Stage 2."""
    is_fast = s1_arr > tau_high
    is_deep = s2_arr > tau_deep
    return np.where(is_fast | is_deep, 1, 0)


def evaluate_all(
    y_true: np.ndarray,
    scores_or_preds: np.ndarray,
    threshold: Optional[float | str] = None,
    is_binary: bool = False,
) -> Dict[str, object]:
    """Compute Point-F1, Precision, Recall, PA-F1, ROC-AUC, PR-AUC, and Window Hits."""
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
    det = sum(1 for st, en in intervals if np.any(preds_raw[st : en + 1] == 1)) if intervals else 0
    tot = len(intervals)
    pct = (det / tot) * 100.0 if tot > 0 else 0.0

    return {
        "Threshold": f"{threshold:.4f}" if isinstance(threshold, float) else str(threshold),
        "Point-F1": round(f1_score(y_true, preds_raw, zero_division=0), 4),
        "Precision": f"{precision_score(y_true, preds_raw, zero_division=0) * 100:.2f}%",
        "Recall": f"{recall_score(y_true, preds_raw, zero_division=0) * 100:.2f}%",
        "PA-F1": round(f1_score(y_true, preds_pa, zero_division=0), 4),
        "ROC-AUC": round(auc, 4),
        "PR-AUC": round(pr_auc, 4),
        "Window Hits": f"{det}/{tot} ({pct:.1f}%)",
    }
