"""
models/roberta_emotion.py
RoBERTa Emotion Model architecture for fine-grained emotion classification.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from transformers import RobertaModel

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg


class RobertaEmotionModel(nn.Module):
    """
    RoBERTa-based emotion classifier with multi-layer dropout and classification head.
    """
    def __init__(self, model_name: str = cfg.TEXT_MODEL_NAME, num_classes: int = cfg.NUM_CLASSES, dropout: float = 0.2):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained(model_name)  # type: ignore
        hidden_dim = self.roberta.config.hidden_size  # 768

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes)
        )

    def freeze_roberta(self):
        """Freeze entire RoBERTa backbone for initial warmup."""
        for p in self.roberta.parameters():
            p.requires_grad = False

    def unfreeze_top_layers(self, num_layers: int = 4):
        """Freeze bottom layers and unfreeze top N encoder layers + pooler."""
        for p in self.roberta.parameters():
            p.requires_grad = False
        for layer in self.roberta.encoder.layer[-num_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
        if self.roberta.pooler is not None:
            for p in self.roberta.pooler.parameters():
                p.requires_grad = True

    def unfreeze_all(self):
        """Unfreeze all parameters for end-to-end fine-tuning."""
        for p in self.roberta.parameters():
            p.requires_grad = True

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass using CLS token representation.
        """
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        cls_rep = outputs.last_hidden_state[:, 0, :]  # [B, 768]
        return self.classifier(cls_rep)               # [B, NUM_CLASSES]
