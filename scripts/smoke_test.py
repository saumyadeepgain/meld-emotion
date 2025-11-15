"""
scripts/smoke_test.py
Quick sanity check - verifies the full model forward pass without data.
Run this to confirm all imports and shapes work correctly.

Usage:
    <venv>/Scripts/python.exe scripts/smoke_test.py
"""

import sys
import io
import torch
from pathlib import Path

# Force UTF-8 output on Windows to avoid cp1252 encoding errors
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

sys.path.insert(0, str(Path(__file__).parent.parent))

print("=" * 60)
# ── 1. Imports ─────────────────────────────────────────────────────────────
print("\n[1/5] Testing imports...")
from config import UNIFIED_DIM, NUM_CLASSES, EMOTIONS
from models.text_encoder import TextEncoder
from models.audio_encoder import AudioEncoder
from models.video_encoder import VideoEncoder
from models.fusion_model import MultimodalFusionModel
print("  [OK] All imports OK")

# ── 2. Device ──────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n[2/5] Device: {device}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ── 3. Build model ─────────────────────────────────────────────────────────
print("\n[3/5] Building MultimodalFusionModel...")
model = MultimodalFusionModel(freeze_encoders=True).to(device)
total_params = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Total params:    {total_params:,}")
print(f"  Trainable (Ph1): {trainable:,}")
print("  [OK] Model built")

# ── 4. Dummy forward pass ──────────────────────────────────────────────────
print("\n[4/5] Running dummy forward pass (batch=4)...")
B = 4
D = UNIFIED_DIM

# Simulate pre-extracted cached features
text_feat  = torch.randn(B, D).to(device)
audio_feat = torch.randn(B, D).to(device)
video_feat = torch.randn(B, D).to(device)
labels = torch.randint(0, NUM_CLASSES, (B,)).to(device)

with torch.no_grad():
    logits = model(
        input_ids=None, attention_mask=None, audio_values=None,
        text_embed=text_feat, audio_embed=audio_feat, video_embed=video_feat,
    )

print(f"  Input shape: text/audio/video [{B}, {D}]")
print(f"  Output logits shape: {logits.shape}  (expected [{B}, {NUM_CLASSES}])")
assert logits.shape == (B, NUM_CLASSES), f"Shape mismatch: {logits.shape}"
preds = logits.argmax(-1)
print(f"  Predictions: {[EMOTIONS[p] for p in preds.tolist()]}")
print("  [OK] Forward pass OK")

# ── 5. Phase switching ─────────────────────────────────────────────────────
print("\n[5/5] Testing phase switching...")
for phase in [1, 2, 3]:
    model.set_phase(phase)
print("  [OK] Phase switching OK")

print("\n" + "="*60)
print("  ALL CHECKS PASSED - Ready to train!")
print("  Next: python scripts/download_data.py")
print("="*60)
