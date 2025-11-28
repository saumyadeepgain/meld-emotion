r"""
models/context_multitask_model.py
Context-Aware Deep Multi-Task Neural Network for MELD Emotion & Sentiment Recognition.
Includes:
- Multi-Task Shared Transformer Backbone with Dual Heads (Emotion 7-class + Sentiment 3-class)
- Multi-class Focal Loss with Dynamic Alpha Weighting
- Deep Residual Emotion Classifier
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg


class FocalLoss(nn.Module):
    r"""
    Multi-Class Focal Loss to heavily focus on hard-to-classify and rare samples.
    FL(p_t) = - \alpha_t * (1 - p_t)^\gamma * \log(p_t)
    """
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.05):
        super().__init__()
        self.gamma = gamma
        self.smoothing = label_smoothing
        if alpha is not None:
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None

    def forward(self, logits, targets):
        num_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        
        # Label smoothing
        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
            
        pt = (probs * smooth_targets).sum(dim=-1)  # [B]
        focal_weight = torch.pow(1.0 - pt, self.gamma)  # [B]
        
        loss = -(smooth_targets * log_probs).sum(dim=-1)  # [B]
        focal_loss = focal_weight * loss
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
            
        return focal_loss.mean()


class ContextMultiTaskModel(nn.Module):
    """
    Joint Multi-Task Architecture:
    Predicts 7-Class Fine-Grained Emotion AND 3-Class Sentiment.
    """
    def __init__(self, model_name=cfg.TEXT_MODEL_NAME, num_emotions=7, num_sentiments=3, dropout=0.25):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained(model_name)  # type: ignore
        hidden_dim = self.roberta.config.hidden_size  # 768
        
        # Shared dense representation
        self.shared_dense = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
        )
        
        # Head 1: Emotion Head (7-Class)
        self.emotion_head = nn.Sequential(
            nn.Dropout(dropout / 2),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_emotions)
        )
        
        # Head 2: Sentiment Auxiliary Head (3-Class)
        self.sentiment_head = nn.Sequential(
            nn.Dropout(dropout / 2),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, num_sentiments)
        )
        
    def freeze_backbone(self):
        for p in self.roberta.parameters():
            p.requires_grad = False
            
    def unfreeze_top_layers(self, num_layers=4):
        for p in self.roberta.parameters():
            p.requires_grad = False
        for layer in self.roberta.encoder.layer[-num_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
        if self.roberta.pooler is not None:
            for p in self.roberta.pooler.parameters():
                p.requires_grad = True

    def forward(self, input_ids, attention_mask):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        cls_rep = outputs.last_hidden_state[:, 0, :]  # [B, 768]
        shared_feat = self.shared_dense(cls_rep)      # [B, 512]
        
        emotion_logits = self.emotion_head(shared_feat)      # [B, 7]
        sentiment_logits = self.sentiment_head(shared_feat)  # [B, 3]
        
        return emotion_logits, sentiment_logits


class ContextDeepResidualModel(nn.Module):
    """
    Deep Residual Emotion Model with Skip Connections.
    """
    def __init__(self, model_name=cfg.TEXT_MODEL_NAME, num_emotions=7, dropout=0.25):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained(model_name)  # type: ignore
        hidden_dim = self.roberta.config.hidden_size  # 768
        
        self.input_proj = nn.Linear(hidden_dim, 384)
        
        # Residual Block 1
        self.block1 = nn.Sequential(
            nn.LayerNorm(384),
            nn.Dropout(dropout),
            nn.Linear(384, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, 384)
        )
        
        # Residual Block 2
        self.block2 = nn.Sequential(
            nn.LayerNorm(384),
            nn.Dropout(dropout),
            nn.Linear(384, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, 384)
        )
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(384),
            nn.Dropout(dropout / 2),
            nn.Linear(384, num_emotions)
        )
        
    def freeze_backbone(self):
        for p in self.roberta.parameters():
            p.requires_grad = False
            
    def unfreeze_top_layers(self, num_layers=4):
        for p in self.roberta.parameters():
            p.requires_grad = False
        for layer in self.roberta.encoder.layer[-num_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
        if self.roberta.pooler is not None:
            for p in self.roberta.pooler.parameters():
                p.requires_grad = True

    def forward(self, input_ids, attention_mask):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        cls_rep = outputs.last_hidden_state[:, 0, :]  # [B, 768]
        
        x = self.input_proj(cls_rep)
        x = x + self.block1(x)
        x = x + self.block2(x)
        logits = self.classifier(x)
        return logits
