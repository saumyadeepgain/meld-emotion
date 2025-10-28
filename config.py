"""
config.py — Centralized configuration for MELD Multimodal Emotion Recognition.
All hyperparameters, paths, and architecture settings live here.
"""

from pathlib import Path

# ─── Project Root ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()

# ─── Data Paths ──────────────────────────────────────────────────────────────
DATA_DIR        = PROJECT_ROOT / "data"
RAW_DATA_DIR    = DATA_DIR / "MELD.Raw"
FEATURES_DIR    = DATA_DIR / "features"
OUTPUTS_DIR     = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# MELD CSV paths (populated after download)
TRAIN_CSV = RAW_DATA_DIR / "train_sent_emo.csv"
DEV_CSV   = RAW_DATA_DIR / "dev_sent_emo.csv"
TEST_CSV  = RAW_DATA_DIR / "test_sent_emo.csv"

# MELD media directories
TRAIN_AUDIO_DIR = RAW_DATA_DIR / "train" / "train_audio"
DEV_AUDIO_DIR   = RAW_DATA_DIR / "dev" / "dev_audio"
TEST_AUDIO_DIR  = RAW_DATA_DIR / "test" / "test_audio"

TRAIN_VIDEO_DIR = RAW_DATA_DIR / "train" / "train_splits"
DEV_VIDEO_DIR   = RAW_DATA_DIR / "dev" / "dev_splits"
TEST_VIDEO_DIR  = RAW_DATA_DIR / "test" / "test_splits"

# ─── Dataset Download URL ────────────────────────────────────────────────────
MELD_DOWNLOAD_URL = (
    "https://huggingface.co/datasets/declare-lab/MELD/resolve/main/MELD.Raw.tar.gz"
)
MELD_FALLBACK_URL = (
    "https://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz"
)

# ─── Emotion Labels ──────────────────────────────────────────────────────────
EMOTIONS   = ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]
EMOTION2ID = {e: i for i, e in enumerate(EMOTIONS)}
ID2EMOTION = {i: e for i, e in enumerate(EMOTIONS)}
NUM_CLASSES = len(EMOTIONS)

# Class weights (inverse frequency from MELD train split)
# neutral ~4710, surprise ~1205, fear ~268, sadness ~683, joy ~1743, disgust ~268, anger ~1109
_raw_counts = [4710, 1205, 268, 683, 1743, 268, 1109]
_total = sum(_raw_counts)
CLASS_WEIGHTS = [_total / (NUM_CLASSES * c) for c in _raw_counts]

# ─── Model Architecture ──────────────────────────────────────────────────────
TEXT_MODEL_NAME  = "roberta-base"
AUDIO_MODEL_NAME = "facebook/wav2vec2-base"
VIDEO_BACKBONE   = "resnet18"

UNIFIED_DIM    = 256   # all modalities projected to this dimension
FUSION_HEADS   = 4     # cross-modal multi-head attention heads
FUSION_DROPOUT = 0.3
VIDEO_FRAMES   = 5     # frames sampled per video utterance
AUDIO_MAX_LEN  = 48000 # 3 seconds @ 16kHz max audio length
TEXT_MAX_LEN   = 128   # tokenizer max sequence length

# ─── Training Hyperparameters ────────────────────────────────────────────────
BATCH_SIZE     = 16
GRADIENT_ACCUM = 2     # effective batch size = 32
LABEL_SMOOTHING = 0.1

# Phase 1: Encoders frozen — train fusion layers only
PHASE1_EPOCHS = 5
PHASE1_LR     = 3e-4

# Phase 2: Unfreeze last 2 transformer encoder layers
PHASE2_EPOCHS = 10
PHASE2_LR     = 1e-4

# Phase 3: Full fine-tune with cosine annealing + early stopping
PHASE3_EPOCHS = 5
PHASE3_LR     = 5e-5

WARMUP_RATIO   = 0.1
WEIGHT_DECAY   = 0.01
MAX_GRAD_NORM  = 1.0
PATIENCE       = 5     # early stopping patience (epochs)

# ─── Compute ─────────────────────────────────────────────────────────────────
USE_AMP    = True   # mixed precision — essential for RTX 3060 6GB
NUM_WORKERS = 2     # Windows-safe (no fork)
PIN_MEMORY  = True

# ─── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42

# ─── Feature cache helpers ───────────────────────────────────────────────────
def get_feature_path(split: str, modality: str) -> Path:
    """Returns path to cached feature tensor for a given split + modality."""
    return FEATURES_DIR / f"{split}_{modality}.pt"

def get_label_path(split: str) -> Path:
    return FEATURES_DIR / f"{split}_labels.pt"

def get_metadata_path(split: str) -> Path:
    return FEATURES_DIR / f"{split}_metadata.pkl"

# ─── Ensure output dirs exist on import ──────────────────────────────────────
for _d in [DATA_DIR, FEATURES_DIR, OUTPUTS_DIR, CHECKPOINTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
