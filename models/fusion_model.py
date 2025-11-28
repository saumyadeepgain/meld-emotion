"""
models/fusion_model.py
Cross-modal attention fusion model for multimodal emotion recognition.

Architecture:
  Text   ─────────────────┐
  Audio  ──► Cross-Modal   ├─► Gated Concat ─► MLP ─► 7-class logits
  Video  ─────────────────┘    Attention

Cross-modal attention: each modality attends to the other two (bidirectional).
Gated fusion: learnable sigmoid gates weight each modality's contribution.
"""

import torch  # type: ignore
import torch.nn as nn  # type: ignore
import torch.nn.functional as F  # type: ignore
from typing import Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg

from .text_encoder import TextEncoder
from .audio_encoder import AudioEncoder
from .video_encoder import VideoEncoder


# ─── Cross-Modal Attention Block ─────────────────────────────────────────────

class CrossModalAttention(nn.Module):
    """
    Bidirectional cross-modal multi-head attention.

    Query comes from the target modality; Key/Value from the source.
    Used to let each modality attend to contextual information from others.
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,     # [B, 1, D]  — the attending modality
        key_value: torch.Tensor, # [B, 2, D]  — context from other modalities
    ) -> torch.Tensor:
        """Returns attended representation for `query`, shape [B, D]."""
        attn_out, _ = self.attn(query, key_value, key_value)
        out = self.norm(query + self.dropout(attn_out))  # residual
        return out.squeeze(1)  # [B, D]


# ─── Gated Modality Fusion ───────────────────────────────────────────────────

class GatedFusion(nn.Module):
    """
    Learnable sigmoid gate per modality.
    Allows the model to dynamically weight each modality's contribution.
    """

    def __init__(self, dim: int, num_modalities: int = 3):
        super().__init__()
        # One gate MLP per modality: takes its embedding → scalar gate in (0,1)
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim // 4),
                nn.ReLU(),
                nn.Linear(dim // 4, 1),
                nn.Sigmoid(),
            )
            for _ in range(num_modalities)
        ])

    def forward(self, embeddings: list[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            embeddings: list of [B, D] tensors (one per modality)
        Returns:
            fused: [B, D * num_modalities] — gated and concatenated
        """
        gated = []
        for embed, gate_net in zip(embeddings, self.gates):
            gate = gate_net(embed)      # [B, 1]
            gated.append(embed * gate)  # [B, D]
        return torch.cat(gated, dim=-1) # [B, D * num_modalities]


# ─── Full Multimodal Fusion Model ─────────────────────────────────────────────

class MultimodalFusionModel(nn.Module):
    """
    Full multimodal emotion recognition model.

    Combines:
    - TextEncoder  (RoBERTa → 256-dim)
    - AudioEncoder (Wav2Vec2 → 256-dim)
    - VideoEncoder (ResNet18 → 256-dim)
    - CrossModalAttention (each attends to the other two)
    - GatedFusion  (learnable per-modality gates)
    - Classification MLP → 7 emotion classes
    """

    def __init__(
        self,
        num_classes: int = cfg.NUM_CLASSES,
        unified_dim: int = cfg.UNIFIED_DIM,
        fusion_heads: int = cfg.FUSION_HEADS,
        dropout: float = cfg.FUSION_DROPOUT,
        freeze_encoders: bool = True,
    ):
        super().__init__()
        self.unified_dim = unified_dim

        # ── Modality Encoders ──────────────────────────────────────────────
        self.text_encoder  = TextEncoder(unified_dim=unified_dim,
                                         freeze_encoder=freeze_encoders)
        self.audio_encoder = AudioEncoder(unified_dim=unified_dim,
                                          freeze_encoder=freeze_encoders)
        self.video_encoder = VideoEncoder(unified_dim=unified_dim,
                                          freeze_encoder=freeze_encoders)

        # ── Cross-Modal Attention ─────────────────────────────────────────
        # Each modality attends to the other two
        self.text_cross_attn  = CrossModalAttention(unified_dim, fusion_heads, dropout)
        self.audio_cross_attn = CrossModalAttention(unified_dim, fusion_heads, dropout)
        self.video_cross_attn = CrossModalAttention(unified_dim, fusion_heads, dropout)

        # ── Gated Fusion ──────────────────────────────────────────────────
        self.gated_fusion = GatedFusion(unified_dim, num_modalities=3)

        # ── Classification Head ───────────────────────────────────────────
        fusion_input_dim = unified_dim * 3
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_input_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_input_dim, unified_dim),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(unified_dim, num_classes),
        )

    # ── Freeze / Unfreeze API (called by trainer) ─────────────────────────

    def set_phase(self, phase: int):
        """
        Control which parts are trainable based on training phase.
        Phase 1: only fusion + classifier  (encoders frozen)
        Phase 2: unfreeze last 2 encoder layers + fusion + classifier
        Phase 3: unfreeze everything
        """
        if phase == 1:
            self.text_encoder.freeze_encoder()
            self.audio_encoder.freeze_encoder()
            self.video_encoder.freeze_encoder()
            print("  Phase 1: Encoders frozen. Training fusion + classifier only.")

        elif phase == 2:
            self.text_encoder.unfreeze_last_n_layers(2)
            self.audio_encoder.unfreeze_last_n_layers(2)
            self.video_encoder.unfreeze_last_n_layers(1)
            print("  Phase 2: Last 2 encoder layers unfrozen.")

        elif phase == 3:
            self.text_encoder.unfreeze_all()
            self.audio_encoder.unfreeze_all()
            self.video_encoder.unfreeze_all()
            print("  Phase 3: Full model unfrozen for fine-tuning.")

        self._print_trainable_params()

    def _print_trainable_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  Trainable: {trainable:,} / {total:,} params "
              f"({100*trainable/total:.1f}%)")

    # ── Forward Pass ──────────────────────────────────────────────────────

    def forward(
        self,
        # Text inputs
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        # Audio inputs
        audio_values: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        # Video inputs (pre-extracted frame features OR raw frames)
        video_frames: Optional[torch.Tensor] = None,
        # Pre-extracted embeddings (used when features are cached)
        text_embed: Optional[torch.Tensor] = None,
        audio_embed: Optional[torch.Tensor] = None,
        video_embed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Two modes:
        1. Raw inputs: pass input_ids, audio_values, video_frames
        2. Cached features: pass text_embed, audio_embed, video_embed directly
           (skips encoder forward pass — much faster during training on cached data)

        Returns:
            logits: [B, num_classes]
        """
        # ── Get modality embeddings ────────────────────────────────────────
        if text_embed is None:
            t = self.text_encoder(input_ids, attention_mask)   # [B, D]
        else:
            t = text_embed

        if audio_embed is None:
            a = self.audio_encoder(audio_values, audio_mask)   # [B, D]
        else:
            a = audio_embed

        if video_embed is None:
            v = self.video_encoder(video_frames)               # [B, D]
        else:
            v = video_embed

        # ── Cross-Modal Attention ─────────────────────────────────────────
        # Each modality uses the other two as context
        # Unsqueeze to [B, 1, D] for query; stack others to [B, 2, D] for KV
        t_q = t.unsqueeze(1)                          # [B, 1, D]
        a_q = a.unsqueeze(1)
        v_q = v.unsqueeze(1)

        a_v_ctx = torch.stack([a, v], dim=1)          # [B, 2, D]
        t_v_ctx = torch.stack([t, v], dim=1)
        t_a_ctx = torch.stack([t, a], dim=1)

        t_attended = self.text_cross_attn(t_q, a_v_ctx)   # [B, D]
        a_attended = self.audio_cross_attn(a_q, t_v_ctx)  # [B, D]
        v_attended = self.video_cross_attn(v_q, t_a_ctx)  # [B, D]

        # ── Gated Fusion ──────────────────────────────────────────────────
        fused = self.gated_fusion([t_attended, a_attended, v_attended])  # [B, 3D]

        # ── Classification ────────────────────────────────────────────────
        logits = self.classifier(fused)  # [B, num_classes]
        return logits
