"""
scripts/extract_features.py
Pre-extract text, audio, and video features from MELD and cache to disk.

This script runs ONCE before training and saves:
    data/features/{split}_{modality}.pt  — [N, unified_dim] feature tensors
    data/features/{split}_labels.pt      — [N] label tensors
    data/features/{split}_metadata.pkl   — list of dicts with utterance info

Usage:
    python scripts/extract_features.py
    python scripts/extract_features.py --splits train dev test
    python scripts/extract_features.py --modalities text audio  # skip video
    python scripts/extract_features.py --dry-run               # shape check only
"""

import argparse
import os
import pickle
import sys
import warnings
from pathlib import Path

import cv2
import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import RobertaTokenizerFast, RobertaModel, Wav2Vec2Model, Wav2Vec2Processor
import torchvision.models as tvm
import torchvision.transforms as T

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Extraction device: {DEVICE}")

# ─── Frame sampling ───────────────────────────────────────────────────────────
VIDEO_TRANSFORM = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def sample_frames(video_path: Path, n_frames: int = cfg.VIDEO_FRAMES) -> torch.Tensor | None:
    """
    Sample n_frames uniformly from a video file.
    Returns [n_frames, C, H, W] or None if video can't be read.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None

    indices = np.linspace(0, max(total - 1, 0), n_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(VIDEO_TRANSFORM(frame_rgb))
        else:
            frames.append(torch.zeros(3, 224, 224))

    cap.release()
    if not frames:
        return None
    return torch.stack(frames)  # [N, C, H, W]


# ─── Audio loading ────────────────────────────────────────────────────────────

def load_audio(audio_path: Path, max_len: int = cfg.AUDIO_MAX_LEN) -> torch.Tensor | None:
    """
    Load audio file and return raw waveform tensor [max_len].
    Resamples to 16kHz if needed. Pads/truncates to max_len.
    """
    try:
        wav, sr = librosa.load(str(audio_path), sr=16000, mono=True)
        if len(wav) > max_len:
            wav = wav[:max_len]
        elif len(wav) < max_len:
            wav = np.pad(wav, (0, max_len - len(wav)))
        return torch.tensor(wav, dtype=torch.float32)
    except Exception:
        return None


# ─── CSV column names ─────────────────────────────────────────────────────────
# MELD CSVs: Sr No., Utterance, Speaker, Emotion, Sentiment, Dialogue_ID, Utterance_ID, ...

def load_split_df(split: str) -> pd.DataFrame:
    csv_map = {"train": cfg.TRAIN_CSV, "dev": cfg.DEV_CSV, "test": cfg.TEST_CSV}
    df = pd.read_csv(csv_map[split])
    # Normalize emotion labels to lowercase
    df["Emotion"] = df["Emotion"].str.lower().str.strip()
    df["label_id"] = df["Emotion"].map(cfg.EMOTION2ID)
    # Drop rows with unknown emotions
    df = df.dropna(subset=["label_id"])
    df["label_id"] = df["label_id"].astype(int)
    return df.reset_index(drop=True)


def get_media_paths(split: str, row: pd.Series):
    """Get audio and video file paths for a given utterance."""
    did = int(row["Dialogue_ID"])
    uid = int(row["Utterance_ID"])
    fname = f"dia{did}_utt{uid}"

    audio_dir = {"train": cfg.TRAIN_AUDIO_DIR, "dev": cfg.DEV_AUDIO_DIR, "test": cfg.TEST_AUDIO_DIR}[split]
    video_dir = {"train": cfg.TRAIN_VIDEO_DIR, "dev": cfg.DEV_VIDEO_DIR, "test": cfg.TEST_VIDEO_DIR}[split]

    audio_path = audio_dir / f"{fname}.wav"
    video_path = video_dir / f"{fname}.mp4"

    return audio_path, video_path


# ─── Text extraction ──────────────────────────────────────────────────────────

def extract_text_features(df: pd.DataFrame, split: str) -> torch.Tensor:
    """Extract RoBERTa CLS features for all utterances in df."""
    print(f"\n📝 Extracting text features for [{split}]...")

    tokenizer = RobertaTokenizerFast.from_pretrained(cfg.TEXT_MODEL_NAME)
    model = RobertaModel.from_pretrained(cfg.TEXT_MODEL_NAME).to(DEVICE)
    model.eval()

    # Project to unified dim
    projector = torch.nn.Sequential(
        torch.nn.LayerNorm(768),
        torch.nn.Linear(768, cfg.UNIFIED_DIM),
        torch.nn.GELU(),
        torch.nn.LayerNorm(cfg.UNIFIED_DIM),
    ).to(DEVICE)

    utterances = df["Utterance"].tolist()
    all_feats = []
    batch_size = 32

    with torch.no_grad():
        for i in tqdm(range(0, len(utterances), batch_size), desc="Text"):
            batch = utterances[i:i + batch_size]
            enc = tokenizer(
                batch, padding="max_length", truncation=True,
                max_length=cfg.TEXT_MAX_LEN, return_tensors="pt"
            ).to(DEVICE)
            out = model(**enc)
            cls = out.last_hidden_state[:, 0, :]  # [B, 768]
            feat = projector(cls)                  # [B, unified_dim]
            all_feats.append(feat.cpu())

    return torch.cat(all_feats, dim=0)  # [N, unified_dim]


# ─── Audio extraction ─────────────────────────────────────────────────────────

def extract_audio_features(df: pd.DataFrame, split: str) -> torch.Tensor:
    """Extract Wav2Vec2 features for all utterances."""
    print(f"\n🔊 Extracting audio features for [{split}]...")

    processor = Wav2Vec2Processor.from_pretrained(cfg.AUDIO_MODEL_NAME)
    model = Wav2Vec2Model.from_pretrained(cfg.AUDIO_MODEL_NAME).to(DEVICE)
    model.eval()

    projector = torch.nn.Sequential(
        torch.nn.LayerNorm(768),
        torch.nn.Linear(768, cfg.UNIFIED_DIM),
        torch.nn.GELU(),
        torch.nn.LayerNorm(cfg.UNIFIED_DIM),
    ).to(DEVICE)

    all_feats = []
    missing = 0
    batch_wavs = []
    batch_indices = []
    dummy = torch.zeros(cfg.AUDIO_MAX_LEN)

    def process_batch(wavs):
        enc = processor(
            [w.numpy() for w in wavs],
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        ).to(DEVICE)
        with torch.no_grad():
            out = model(**enc)
            hidden = out.last_hidden_state.mean(dim=1)  # [B, 768]
            feat = projector(hidden)                     # [B, unified_dim]
        return feat.cpu()

    results = [None] * len(df)
    BATCH = 8

    for i, row in enumerate(tqdm(df.itertuples(), total=len(df), desc="Audio")):
        audio_path, _ = get_media_paths(split, df.iloc[i])
        wav = load_audio(audio_path)
        if wav is None:
            wav = dummy
            missing += 1
        batch_wavs.append(wav)
        batch_indices.append(i)

        if len(batch_wavs) == BATCH:
            feats = process_batch(batch_wavs)
            for j, idx in enumerate(batch_indices):
                results[idx] = feats[j]
            batch_wavs, batch_indices = [], []

    if batch_wavs:
        feats = process_batch(batch_wavs)
        for j, idx in enumerate(batch_indices):
            results[idx] = feats[j]

    if missing > 0:
        print(f"  ⚠  {missing} audio files missing (zero-padded)")

    return torch.stack(results)  # [N, unified_dim]


# ─── Video extraction ─────────────────────────────────────────────────────────

def extract_video_features(df: pd.DataFrame, split: str) -> torch.Tensor:
    """Extract ResNet18 temporal features for all utterances."""
    print(f"\n🎬 Extracting video features for [{split}]...")

    resnet = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    backbone = torch.nn.Sequential(*list(resnet.children())[:-1]).to(DEVICE)
    backbone.eval()

    projector = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.LayerNorm(512),
        torch.nn.Linear(512, cfg.UNIFIED_DIM),
        torch.nn.GELU(),
        torch.nn.LayerNorm(cfg.UNIFIED_DIM),
    ).to(DEVICE)

    all_feats = []
    missing = 0
    dummy_frame = torch.zeros(cfg.VIDEO_FRAMES, 3, 224, 224)

    with torch.no_grad():
        for i in tqdm(range(len(df)), desc="Video"):
            _, video_path = get_media_paths(split, df.iloc[i])
            frames = sample_frames(video_path, cfg.VIDEO_FRAMES)

            if frames is None:
                frames = dummy_frame
                missing += 1

            # Process N frames through ResNet
            frames_gpu = frames.to(DEVICE)                        # [N, C, H, W]
            feats = backbone(frames_gpu)                           # [N, 512, 1, 1]
            feats = feats.view(cfg.VIDEO_FRAMES, 512)              # [N, 512]
            pooled = feats.mean(dim=0, keepdim=True)               # [1, 512]
            # Need 4D for backbone skip → use projector manually
            ln = torch.nn.LayerNorm(512).to(DEVICE)
            pooled_norm = ln(pooled.squeeze(0))                    # [512]
            linear = torch.nn.Linear(512, cfg.UNIFIED_DIM).to(DEVICE)
            # Use the projector that's already built
            proj_in = pooled.unsqueeze(-1).unsqueeze(-1)           # [1, 512, 1, 1]
            out = projector(proj_in)                               # [1, unified_dim]
            all_feats.append(out.squeeze(0).cpu())

    if missing > 0:
        print(f"  ⚠  {missing} video files missing (zero-padded)")

    return torch.stack(all_feats)  # [N, unified_dim]


# ─── Main extraction pipeline ─────────────────────────────────────────────────

def extract_split(split: str, modalities: list[str], dry_run: bool = False):
    print(f"\n{'='*60}")
    print(f"  Processing split: {split.upper()}")
    print(f"{'='*60}")

    df = load_split_df(split)
    print(f"Loaded {len(df)} utterances from CSV")

    if dry_run:
        print(f"  [DRY RUN] Would extract: {modalities}")
        print(f"  Shape: [{len(df)}, {cfg.UNIFIED_DIM}] per modality")
        return

    # Labels
    label_path = cfg.get_label_path(split)
    if not label_path.exists():
        labels = torch.tensor(df["label_id"].values, dtype=torch.long)
        torch.save(labels, label_path)
        print(f"  ✓ Saved labels: {label_path}")

    # Metadata
    meta_path = cfg.get_metadata_path(split)
    if not meta_path.exists():
        meta = df[["Dialogue_ID", "Utterance_ID", "Emotion", "Utterance"]].to_dict("records")
        with open(meta_path, "wb") as f:
            pickle.dump(meta, f)

    # Text
    if "text" in modalities:
        path = cfg.get_feature_path(split, "text")
        if not path.exists():
            feats = extract_text_features(df, split)
            torch.save(feats, path)
            print(f"  ✓ Saved text features: {path} {feats.shape}")
        else:
            print(f"  ✓ Text features already cached: {path}")

    # Audio
    if "audio" in modalities:
        path = cfg.get_feature_path(split, "audio")
        if not path.exists():
            feats = extract_audio_features(df, split)
            torch.save(feats, path)
            print(f"  ✓ Saved audio features: {path} {feats.shape}")
        else:
            print(f"  ✓ Audio features already cached: {path}")

    # Video
    if "video" in modalities:
        path = cfg.get_feature_path(split, "video")
        if not path.exists():
            feats = extract_video_features(df, split)
            torch.save(feats, path)
            print(f"  ✓ Saved video features: {path} {feats.shape}")
        else:
            print(f"  ✓ Video features already cached: {path}")


def main():
    parser = argparse.ArgumentParser(description="Extract MELD multimodal features")
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"],
                        choices=["train", "dev", "test"])
    parser.add_argument("--modalities", nargs="+", default=["text", "audio", "video"],
                        choices=["text", "audio", "video"])
    parser.add_argument("--dry-run", action="store_true",
                        help="Print shapes without extracting")
    args = parser.parse_args()

    print("=" * 60)
    print("  MELD Feature Extraction Pipeline")
    print(f"  Splits:     {args.splits}")
    print(f"  Modalities: {args.modalities}")
    print(f"  Device:     {DEVICE}")
    print("=" * 60)

    # Verify dataset exists
    if not cfg.TRAIN_CSV.exists() and not args.dry_run:
        print("✗ Dataset not found! Run: python scripts/download_data.py first.")
        sys.exit(1)

    for split in args.splits:
        extract_split(split, args.modalities, dry_run=args.dry_run)

    print("\n🎉 Feature extraction complete!")
    print(f"   Features saved to: {cfg.FEATURES_DIR}")


if __name__ == "__main__":
    main()
