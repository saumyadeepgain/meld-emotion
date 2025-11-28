"""
models/text_encoder.py
RoBERTa-based text encoder with projection to unified dimension.

Takes tokenized utterance text → outputs a [B, unified_dim] embedding.
Supports freezing/unfreezing specific transformer layers for staged training.
"""

import torch  # type: ignore
import torch.nn as nn  # type: ignore
from transformers import RobertaModel, RobertaTokenizerFast  # type: ignore
from typing import Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg


class TextEncoder(nn.Module):
    """
    RoBERTa text encoder.

    Architecture:
        roberta-base → CLS token pooling → LayerNorm → Linear(768 → unified_dim)
    """

    def __init__(
        self,
        model_name: str = cfg.TEXT_MODEL_NAME,
        unified_dim: int = cfg.UNIFIED_DIM,
        dropout: float = cfg.FUSION_DROPOUT,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained(model_name)
        self.hidden_size = self.roberta.config.hidden_size  # 768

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
        """Freeze all RoBERTa parameters."""
        for p in self.roberta.parameters():
            p.requires_grad = False

    def unfreeze_last_n_layers(self, n: int = 2):
        """Unfreeze the last n transformer layers + pooler for phase-2 training."""
        for p in self.roberta.parameters():
            p.requires_grad = False

        layers = self.roberta.encoder.layer
        for layer in layers[-n:]:
            for p in layer.parameters():
                p.requires_grad = True

        # Always keep pooler trainable
        if self.roberta.pooler is not None:
            for p in self.roberta.pooler.parameters():
                p.requires_grad = True

    def unfreeze_all(self):
        """Unfreeze all RoBERTa parameters for phase-3 fine-tuning."""
        for p in self.roberta.parameters():
            p.requires_grad = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids:      [B, seq_len]
            attention_mask: [B, seq_len]
        Returns:
            embedding: [B, unified_dim]
        """
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        # CLS token representation
        cls_output = outputs.last_hidden_state[:, 0, :]  # [B, 768]
        return self.projection(cls_output)                # [B, unified_dim]


class TextTokenizer:
    """
    Wrapper around RobertaTokenizerFast for easy batch tokenization.
    Supports offline caching.
    """

    def __init__(self, model_name: str = cfg.TEXT_MODEL_NAME):
        self.tokenizer = RobertaTokenizerFast.from_pretrained(model_name)
        self.max_len = cfg.TEXT_MAX_LEN

    def __call__(self, texts: list[str], device: Optional[torch.device] = None) -> dict:
        """
        Tokenize a batch of utterances.

        Returns:
            dict with 'input_ids' and 'attention_mask' tensors on `device`.
        """
        enc = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        if device is not None:
            enc = {k: v.to(device) for k, v in enc.items()}
        return enc
