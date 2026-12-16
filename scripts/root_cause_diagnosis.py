"""Root cause feature-drift diagnosis for missed attacks in hai-test1."""

import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.paths import get_project_root, load_config


def main() -> None:
    cfg = load_config()
    root = get_project_root()
    window_size = cfg["model"]["window_size"]

    scores_path = root / cfg["data"]["results_dir"] / "hybrid_t1_scores.npy"
    physics_path = root / cfg["data"]["physics_dir"] / cfg["data"]["test1_file"]

    scores = np.load(scores_path)
    x_phys = np.load(physics_path)[window_size - 1 :]
    threshold = 1.9312

    missed = [
        {"id": 8, "start": 27255, "end": 27351, "dur": 97},
        {"id": 12, "start": 41103, "end": 41181, "dur": 79},
    ]

    print("==================================================")
    print("       ROOT CAUSE ANALYSIS FOR MISSED ATTACKS     ")
    print("==================================================")

    for item in missed:
        s, e, a_id = item["start"], item["end"], item["id"]
        atk_scores = scores[s : e + 1]
        peak_score = float(np.max(atk_scores))
        mean_score = float(np.mean(atk_scores))

        base_s = max(0, s - 300)
        base_phys = x_phys[base_s:s]
        atk_phys = x_phys[s : e + 1]

        mean_base = np.mean(base_phys, axis=0)
        std_base = np.std(base_phys, axis=0) + 1e-6
        mean_atk = np.mean(atk_phys, axis=0)
        z_shifts = np.abs(mean_atk - mean_base) / std_base

        top_features = np.argsort(z_shifts)[::-1][:5]

        print(f"\n--- Attack #{a_id:02d} (Length: {item['dur']}s) ---")
        print(f"Threshold: {threshold:.4f}")
        print(f"Peak Anomaly Score : {peak_score:.4f}  ({(peak_score / threshold) * 100:.1f}% of threshold)")
        print(f"Mean Anomaly Score : {mean_score:.4f}")

        if peak_score >= 1.5:
            print("Verdict: [NEAR-MISS] -> The model noticed the disruption, but the threshold was too conservative.")
        else:
            print("Verdict: [INSIDIOUS / LOW EXPOSURE] -> The deviation was too subtle or masked by control feedback.")

        print("Top 5 Deviating Physical Features (Index & Z-Shift):")
        for rank, f_idx in enumerate(top_features, 1):
            print(f"  {rank}. Feature #{f_idx:02d} -> Shift: {z_shifts[f_idx]:.2f} sigma")

    print("\n==================================================")


if __name__ == "__main__":
    main()
