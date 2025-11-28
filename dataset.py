"""
dataset.py
PyTorch Dataset for MELD — loads pre-extracted cached features.

Supports two modes:
1. Cached features (fast): loads pre-computed .pt tensors from features/
2. Raw mode: loads text from CSV (audio/video features must be pre-extracted)

The dataset returns (text_feat, audio_feat, video_feat, label, idx).
Missing video features (e.g., no face detected) are zero-padded.
"""

import pickle
import torch  # type: ignore
from torch.utils.data import Dataset, DataLoader  # type: ignore
import pandas as pd  # type: ignore
import numpy as np  # type: ignore
from pathlib import Path
from typing import Optional

import sys
sys.path.insert(0, str(Path(__file__).parent))
import config as cfg


class MELDDataset(Dataset):
    """
    MELD dataset with cached feature loading.

    Args:
        split: 'train' | 'dev' | 'test'
        unified_dim: feature dimension (must match extract_features output)
    """

    def __init__(
        self,
        split: str,
        unified_dim: int = cfg.UNIFIED_DIM,
    ):
        assert split in ["train", "dev", "test"], f"Invalid split: {split}"
        self.split = split
        self.unified_dim = unified_dim

        # ── Load cached features ──────────────────────────────────────────
        text_path  = cfg.get_feature_path(split, "text")
        audio_path = cfg.get_feature_path(split, "audio")
        video_path = cfg.get_feature_path(split, "video")
        label_path = cfg.get_label_path(split)
        meta_path  = cfg.get_metadata_path(split)

        for p in [text_path, audio_path, label_path]:
            if not p.exists():
                raise FileNotFoundError(
                    f"Feature file not found: {p}\n"
                    "Run: python scripts/extract_features.py first."
                )

        self.text_features  = torch.load(text_path,  map_location="cpu")   # [N, D]
        self.audio_features = torch.load(audio_path, map_location="cpu")   # [N, D]
        self.labels         = torch.load(label_path, map_location="cpu")   # [N]

        # Video features — optional (some utterances may have no face)
        if video_path.exists():
            self.video_features = torch.load(video_path, map_location="cpu")  # [N, D]
        else:
            print(f"⚠  No video features for {split}. Using zeros.")
            self.video_features = torch.zeros(len(self.labels), unified_dim)

        # Load metadata (utterance IDs for debugging)
        if meta_path.exists():
            with open(meta_path, "rb") as f:
                self.metadata = pickle.load(f)
        else:
            self.metadata = [{"idx": i} for i in range(len(self.labels))]

        assert len(self.text_features) == len(self.labels), "Feature/label mismatch!"
        print(f"✓ Loaded {split}: {len(self.labels)} samples")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return {
            "text":  self.text_features[idx],   # [D]
            "audio": self.audio_features[idx],  # [D]
            "video": self.video_features[idx],  # [D]
            "label": self.labels[idx],           # scalar int
            "idx":   idx,
        }


def get_dataloader(
    split: str,
    batch_size: int = cfg.BATCH_SIZE,
    shuffle: bool = None,
    num_workers: int = cfg.NUM_WORKERS,
) -> DataLoader:
    """
    Build a DataLoader for the specified split.

    Args:
        split: 'train' | 'dev' | 'test'
        shuffle: defaults to True for train, False for others
    """
    if shuffle is None:
        shuffle = (split == "train")

    dataset = MELDDataset(split=split)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=cfg.PIN_MEMORY,
        drop_last=(split == "train"),  # avoid tiny last batch
    )


def get_class_weights(device: torch.device) -> torch.Tensor:
    """
    Returns class weight tensor for weighted CrossEntropy loss.
    Computed from MELD training split class frequencies.
    """
    weights = torch.tensor(cfg.CLASS_WEIGHTS, dtype=torch.float32)
    return weights.to(device)
