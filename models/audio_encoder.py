"""
models/audio_encoder.py
Wav2Vec2-based audio encoder with projection to unified dimension.

Takes raw waveform tensors → outputs a [B, unified_dim] embedding.
Uses mean pooling over time dimension with attention masking.
"""

import torch  # type: ignore
import torch.nn as nn  # type: ignore
from transformers import Wav2Vec2Model  # type: ignore

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg


class AudioEncoder(nn.Module):
    """
    Wav2Vec2 audio encoder.

    Architecture:
        wav2vec2-base → attention-masked mean pooling → LayerNorm → Linear(768 → unified_dim)
    """

    def __init__(
        self,
        model_name: str = cfg.AUDIO_MODEL_NAME,
        unified_dim: int = cfg.UNIFIED_DIM,
        dropout: float = cfg.FUSION_DROPOUT,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)
        self.hidden_size = self.wav2vec2.config.hidden_size  # 768

        self.projection = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, unified_dim),
            nn.GELU(),
            nn.LayerNorm(unified_dim),
        )

        if freeze_encoder:
            self.freeze_encoder()

    def freeze_encoder(self):
        """Freeze all Wav2Vec2 parameters including feature extractor."""
        for p in self.wav2vec2.parameters():
            p.requires_grad = False

    def unfreeze_last_n_layers(self, n: int = 2):
        """Unfreeze last n transformer encoder layers for phase-2 training."""
        for p in self.wav2vec2.parameters():
            p.requires_grad = False

        encoder_layers = self.wav2vec2.encoder.layers
        for layer in encoder_layers[-n:]:
            for p in layer.parameters():
                p.requires_grad = True

    def unfreeze_all(self):
        """Unfreeze all Wav2Vec2 parameters for phase-3 fine-tuning."""
        for p in self.wav2vec2.parameters():
            p.requires_grad = True

    def _mean_pool(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Compute attention-masked mean pooling over time dimension.

        Args:
            hidden_states:  [B, T, H]
            attention_mask: [B, T] — 1 for valid, 0 for padded (or None)
        Returns:
            pooled: [B, H]
        """
        if attention_mask is None:
            return hidden_states.mean(dim=1)

        # Expand mask to match hidden dim
        mask = attention_mask.unsqueeze(-1).float()          # [B, T, 1]
        sum_hidden = (hidden_states * mask).sum(dim=1)       # [B, H]
        valid_counts = mask.sum(dim=1).clamp(min=1e-9)       # [B, 1]
        return sum_hidden / valid_counts

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            input_values:   [B, T] — raw waveform, 16kHz, values in [-1, 1]
            attention_mask: [B, T] — 1 for valid frames (optional)
        Returns:
            embedding: [B, unified_dim]
        """
        outputs = self.wav2vec2(
            input_values=input_values,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state  # [B, T', 768]

        # Build frame-level mask from wav2vec2 output length
        if attention_mask is not None:
            # Downsample mask to match output sequence length
            output_len = hidden_states.shape[1]
            # wav2vec2 reduces length by ~320x; recompute via subsampling
            frame_mask = self.wav2vec2._get_feature_vector_attention_mask(
                output_len, attention_mask
            )
        else:
            frame_mask = None

        pooled = self._mean_pool(hidden_states, frame_mask)  # [B, 768]
        return self.projection(pooled)                        # [B, unified_dim]
