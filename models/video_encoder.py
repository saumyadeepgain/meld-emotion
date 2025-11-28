"""
models/video_encoder.py
ResNet18-based video frame encoder with temporal pooling.

Takes a batch of video frame tensors → outputs a [B, unified_dim] embedding.
Uses 5 sampled frames per utterance, extracts per-frame features, then mean-pools.
Face detection via MediaPipe to crop to facial region (falls back to full frame).
"""

import torch  # type: ignore
import torch.nn as nn  # type: ignore
import torchvision.models as tvm  # type: ignore
import torchvision.transforms as T  # type: ignore

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg


# ─── Frame preprocessing transform ───────────────────────────────────────────
VIDEO_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])


class VideoEncoder(nn.Module):
    """
    ResNet-18 video frame encoder with temporal mean pooling.

    Architecture:
        ResNet18 (pretrained) → remove FC layer → AdaptiveAvgPool → [B, 512]
        → temporal mean over N frames → LayerNorm → Linear(512 → unified_dim)
    """

    def __init__(
        self,
        backbone: str = cfg.VIDEO_BACKBONE,
        unified_dim: int = cfg.UNIFIED_DIM,
        dropout: float = cfg.FUSION_DROPOUT,
        freeze_encoder: bool = True,
    ):
        super().__init__()

        # Load pretrained ResNet-18, remove classification head
        resnet = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        # Output: [B, 512, 1, 1]
        self.cnn_out_dim = 512

        self.projection = nn.Sequential(
            nn.Flatten(),                           # [B, 512]
            nn.LayerNorm(self.cnn_out_dim),
            nn.Dropout(dropout),
            nn.Linear(self.cnn_out_dim, unified_dim),
            nn.GELU(),
            nn.LayerNorm(unified_dim),
        )

        if freeze_encoder:
            self.freeze_encoder()

    def freeze_encoder(self):
        """Freeze ResNet feature extractor."""
        for p in self.feature_extractor.parameters():
            p.requires_grad = False

    def unfreeze_last_n_layers(self, n: int = 1):
        """
        Unfreeze last n ResNet layer groups.
        ResNet18 layers: [layer1(idx 4), layer2(idx 5), layer3(idx 6), layer4(idx 7)]
        """
        # Freeze all first
        for p in self.feature_extractor.parameters():
            p.requires_grad = False

        children = list(self.feature_extractor.children())
        # Unfreeze last n children (layer groups)
        for child in children[-n:]:
            for p in child.parameters():
                p.requires_grad = True

    def unfreeze_all(self):
        for p in self.feature_extractor.parameters():
            p.requires_grad = True

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frames: [B, N_frames, C, H, W] — pre-normalized frame tensors
                    or [B, C, H, W] if N_frames=1
        Returns:
            embedding: [B, unified_dim]
        """
        if frames.dim() == 4:
            # Single frame per sample: [B, C, H, W]
            feats = self.feature_extractor(frames)  # [B, 512, 1, 1]
            return self.projection(feats)

        # Multiple frames: [B, N, C, H, W]
        B, N, C, H, W = frames.shape
        # Reshape to process all frames as a batch
        frames_flat = frames.view(B * N, C, H, W)          # [B*N, C, H, W]
        feats_flat = self.feature_extractor(frames_flat)    # [B*N, 512, 1, 1]
        feats_flat = feats_flat.view(B * N, -1)             # [B*N, 512]

        # Reshape back and mean-pool over temporal dimension
        feats = feats_flat.view(B, N, -1)                   # [B, N, 512]
        pooled = feats.mean(dim=1)                          # [B, 512]

        # Project through MLP (need to add fake spatial dims for LayerNorm compat)
        # Use a flat projection path
        x = pooled                                          # [B, 512]
        # Go through projection (skip Flatten since already flat)
        x = self.projection[1](x)   # LayerNorm
        x = self.projection[2](x)   # Dropout
        x = self.projection[3](x)   # Linear
        x = self.projection[4](x)   # GELU
        x = self.projection[5](x)   # LayerNorm
        return x                    # [B, unified_dim]
