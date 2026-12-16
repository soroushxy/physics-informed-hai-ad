"""Evaluate per-window attack detection hits and list missed attacks for hai-test1."""

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import get_attack_intervals
from src.utils.paths import get_project_root, load_config


def main() -> None:
    cfg = load_config()
    root = get_project_root()
    window_size = cfg["model"]["window_size"]

    label_file = root / cfg["data"]["labels_dir"] / cfg["data"]["label1_file"]
    score_file = root / cfg["data"]["results_dir"] / "hybrid_t1_scores.npy"

    if not label_file.exists() or not score_file.exists():
        raise FileNotFoundError(f"Missing files. Label exists: {label_file.exists()}, Score exists: {score_file.exists()}")

    print(f"Loading labels from: {label_file}")
    print(f"Loading scores from: {score_file}")

    y_true = np.load(label_file).astype(int)[window_size - 1 :]
    scores = np.load(score_file)
    threshold = 1.9312  # Strategy A optimal threshold for Soft Fusion

    y_pred = (scores >= threshold).astype(int)
    windows = get_attack_intervals(y_true)

    print(f"\nTotal attack windows evaluated: {len(windows)}\n")
    missed = []

    for idx, (s, e) in enumerate(windows, 1):
        hits = int(np.sum(y_pred[s : e + 1]))
        dur = (e - s) + 1
        status = "DETECTED" if hits > 0 else "MISSED"
        if hits == 0:
            missed.append((idx, s, e, dur))
        print(f"Attack #{idx:02d} | Range: [{s:5d} - {e:5d}] | Duration: {dur:4d}s | Hits: {hits:4d} | Status: {status}")

    print("\n" + "=" * 45)
    print("             MISSED ATTACKS SUMMARY          ")
    print("=" * 45)
    for idx, s, e, dur in missed:
        print(f">> Missed Attack #{idx:02d} -> Indices: [{s} : {e}], Duration: {dur}s")


if __name__ == "__main__":
    main()
