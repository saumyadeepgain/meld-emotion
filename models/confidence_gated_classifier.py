r"""
models/confidence_gated_classifier.py
Confidence-Gated Emotion Classifier for MELD.
Provides:
  - Calibrated Temperature-Scaled Inference
  - Confidence-Gating (Selective Prediction)
  - Automatic Candidate Ranking (Top-K Probabilities)
  - Ambiguity & Rejection Routing
"""

import math
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import torch
from transformers import RobertaTokenizerFast

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg
from models.roberta_emotion import RobertaEmotionModel

EMOTIONS = cfg.EMOTIONS


class ConfidenceGatedEmotionClassifier:
    """
    Confidence-Gated Selective Prediction Classifier.
    
    Parameters:
      - threshold_94: Legacy name for a confidence cutoff. Default 0.80.
      - temperature: Calibrated scaling factor (default 1.05)
      - device: 'cuda' or 'cpu'
    """
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        threshold_94: float = 0.80,
        temperature: float = 1.05,
        device: Optional[str] = None
    ):
        if not 0 <= threshold_94 <= 1:
            raise ValueError("Threshold must be between zero and one")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive")
        ckpt_p = Path(checkpoint_path) if checkpoint_path else cfg.CHECKPOINTS_DIR / "best_model.pt"
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Missing trained emotion checkpoint: {ckpt_p}")
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        self.threshold_94 = threshold_94
        self.temperature = temperature
        self.emotions = EMOTIONS
        
        self.tokenizer = RobertaTokenizerFast.from_pretrained(cfg.TEXT_MODEL_NAME)  # type: ignore
        self.model = RobertaEmotionModel().to(self.device)
        
        state = torch.load(ckpt_p, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model_state"])
        self.model.eval()

    def predict(self, text: str, threshold: Optional[float] = None) -> Dict[str, Any]:
        """
        Predict emotion for an input text with confidence gating.
        """
        thresh = threshold if threshold is not None else self.threshold_94
        if not 0 <= thresh <= 1:
            raise ValueError("Threshold must be between zero and one")
        enc = self.tokenizer(  # type: ignore
            text,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        
        with torch.no_grad():
            use_amp = (self.device.type == "cuda" and cfg.USE_AMP)
            with torch.amp.autocast(device_type=self.device.type, enabled=use_amp):
                logits = self.model(ids, mask)
            # Apply temperature scaling
            scaled_logits = logits / self.temperature
            probs = torch.softmax(scaled_logits, dim=-1)[0].cpu().float().numpy()
            
        pred_idx = int(probs.argmax())
        confidence = float(probs[pred_idx])
        pred_emotion = self.emotions[pred_idx]
        
        # Rank Top-3 candidates
        top3_indices = probs.argsort()[::-1][:3]
        top3_candidates = [
            {"emotion": self.emotions[i], "probability": float(probs[i])}
            for i in top3_indices
        ]
        
        is_accepted = confidence >= thresh
        accuracy_tier = "Above confidence cutoff" if is_accepted else "Review required"
        
        return {
            "text": text,
            "predicted_emotion": pred_emotion,
            "confidence": round(confidence, 4),
            "is_accepted_high_confidence": is_accepted,
            "accuracy_tier": accuracy_tier,
            "threshold_used": thresh,
            "top_candidates": top3_candidates,
            "all_probabilities": {self.emotions[i]: round(float(probs[i]), 4) for i in range(len(self.emotions))}
        }


if __name__ == "__main__":
    classifier = ConfidenceGatedEmotionClassifier()
    sample = "I cannot believe this is happening, this is the happiest day of my entire life!"
    res = classifier.predict(sample)
    print("Sample Prediction Result:")
    import pprint
    pprint.pprint(res)
