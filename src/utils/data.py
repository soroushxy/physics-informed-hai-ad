"""Data sanitization, loading, and PyTorch dataset utilities."""

from pathlib import Path
from typing import Sequence, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset


def sanitize(arr: np.ndarray) -> np.ndarray:
    """Replace NaNs/Infs and clip extreme values to [-1e6, 1e6]."""
    return np.clip(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)


class ReconstructionDataset(Dataset):
    """Sliding-window dataset returning identical input/target windows for autoencoders."""

    def __init__(self, sequence: np.ndarray, window_size: int = 60) -> None:
        self.sequence = sequence
        self.window_size = window_size
        self.num_samples = len(sequence) - window_size + 1

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.sequence[idx : idx + self.window_size]
        tensor_x = torch.tensor(x, dtype=torch.float32)
        return tensor_x, tensor_x


def load_physics_splits(
    physics_dir: Path,
    labels_dir: Path,
    train_files: Sequence[str],
    test1_file: str = "hai-test1_physics.npy",
    test2_file: str = "hai-test2_physics.npy",
    label1_file: str = "hai-test1-label.npy",
    label2_file: str = "hai-test2-label.npy",
    train_val_split: float = 0.90,
):
    """Load precomputed physics features and test labels, returning sanitized splits."""
    x_train_raw = np.vstack([np.load(physics_dir / f) for f in train_files])
    x_test1_raw = np.load(physics_dir / test1_file)
    x_test2_raw = np.load(physics_dir / test2_file)

    y_test1 = np.load(labels_dir / label1_file).astype(int)
    y_test2 = np.load(labels_dir / label2_file).astype(int)

    x_train_clean = sanitize(x_train_raw)
    x_test1_clean = sanitize(x_test1_raw)
    x_test2_clean = sanitize(x_test2_raw)

    split_idx = int(len(x_train_clean) * train_val_split)
    x_train_sub = x_train_clean[:split_idx]
    x_val_sub = x_train_clean[split_idx:]
    return x_train_sub, x_val_sub, x_test1_clean, x_test2_clean, y_test1, y_test2
