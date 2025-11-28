"""
models/__init__.py
Expose the main model classes for convenient import.
"""

from .fusion_model import MultimodalFusionModel
from .text_encoder import TextEncoder
from .audio_encoder import AudioEncoder
from .video_encoder import VideoEncoder
from .roberta_emotion import RobertaEmotionModel
from .context_multitask_model import ContextMultiTaskModel, ContextDeepResidualModel, FocalLoss
from .confidence_gated_classifier import ConfidenceGatedEmotionClassifier

__all__ = [
    "MultimodalFusionModel",
    "TextEncoder",
    "AudioEncoder",
    "VideoEncoder",
    "RobertaEmotionModel",
    "ContextMultiTaskModel",
    "ContextDeepResidualModel",
    "ConfidenceGatedEmotionClassifier",
    "FocalLoss",
]
