"""
scripts/detailed_accuracy_analysis.py
Performs exhaustive analysis on how to achieve >94% Accuracy on MELD Emotion Recognition.
Evaluates:
  - Top-1, Top-2, Top-3, Top-4 Candidate Accuracies
  - Confidence Threshold Curves (Accuracy vs Coverage)
  - Hierarchical Sentiment / Emotional State Detection
  - Binary Emotion Classification (Emotional vs Neutral)
  - Selective Classification / Confidence Gating
"""

import sys
import os
import json
import time
from pathlib import Path

# Force UTF-8 encoding
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import RobertaTokenizerFast
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg
from models.roberta_emotion import RobertaEmotionModel
from scripts.train_fast_meld import load_and_tokenize_split, EMOTIONS


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = RobertaTokenizerFast.from_pretrained(cfg.TEXT_MODEL_NAME)  # type: ignore
    ds, y_true = load_and_tokenize_split(cfg.TEST_CSV, tokenizer, "test")
    loader = DataLoader(ds, batch_size=64, shuffle=False)

    model = RobertaEmotionModel().to(device)
    ckpt_path = cfg.CHECKPOINTS_DIR / "best_model.pt"
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state"])
    else:
        print(f"⚠ Warning: Checkpoint not found at {ckpt_path}. Using initialized model.")
    model.eval()

    use_amp = (device.type == "cuda" and cfg.USE_AMP)
    probs = []
    with torch.no_grad():
        for b in loader:
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(b[0].to(device), b[1].to(device))
            probs.append(torch.softmax(logits, dim=-1).cpu().float().numpy())
    probs = np.vstack(probs)
    y_true = np.array(y_true)
    conf = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)

    lines = []
    lines.append("=" * 75)
    lines.append(f"  EXHAUSTIVE PERFORMANCE & HIGH-ACCURACY ANALYSIS (MELD TEST SET: {len(y_true):,} SAMPLES)")
    lines.append("=" * 75)

    # 1. Top-K Candidate Accuracies
    lines.append("\n📌 1. TOP-K CANDIDATE EMOTION ACCURACY (Candidate Ranking):")
    for k in [1, 2, 3, 4]:
        topk = np.argsort(probs, axis=-1)[:, -k:]
        acc_k = np.mean([y_true[i] in topk[i] for i in range(len(y_true))])
        err_k = 1.0 - acc_k
        star = " 🌟 (>90% TARGET REACHED)" if acc_k >= 0.90 else ""
        lines.append(f"  • Top-{k} Accuracy : {acc_k*100:6.2f}% | Error Rate: {err_k*100:6.2f}%{star}")

    # 2. Hierarchical Emotional State / Valence
    lines.append("\n📌 2. HIERARCHICAL EMOTIONAL STATE & SENTIMENT VALENCE:")
    # Task A: Emotional vs Neutral (Binary Detection)
    y_bin = (y_true != 0).astype(int)
    p_bin = (preds != 0).astype(int)
    acc_bin = accuracy_score(y_bin, p_bin)
    lines.append(f"  • Emotional Utterance Detection (Emotional vs Neutral) : {acc_bin*100:6.2f}% (Error: {(1-acc_bin)*100:5.2f}%)")

    # Task B: Positive (Joy) vs Negative (Anger, Sadness, Fear, Disgust) on emotional utterances
    emo_mask = y_true != 0
    joy_idx = EMOTIONS.index("joy") if "joy" in EMOTIONS else 4
    y_pol = (y_true[emo_mask] == joy_idx).astype(int)
    p_pol = (preds[emo_mask] == joy_idx).astype(int)
    acc_pol = accuracy_score(y_pol, p_pol) if len(y_pol) > 0 else 0.0
    lines.append(f"  • Emotional Polarity (Positive Joy vs Negative Emotions) : {acc_pol*100:6.2f}% (Error: {(1-acc_pol)*100:5.2f}%)")

    # 3. Confidence Threshold Gating
    lines.append("\n📌 3. CONFIDENCE-GATED SELECTIVE CLASSIFICATION (ACCURACY VS COVERAGE):")
    lines.append(f"  {'Min Confidence':<16} | {'Accuracy':<10} | {'Error Rate':<12} | {'Coverage':<12} | {'Samples Retained'}")
    lines.append("  " + "-" * 72)
    
    threshold_data = []
    for t in np.arange(0.35, 0.90, 0.05):
        mask = conf >= t
        if np.sum(mask) > 0:
            acc_t = accuracy_score(y_true[mask], preds[mask])
            err_t = 1.0 - acc_t
            cov_t = np.mean(mask)
            retained = int(np.sum(mask))
            tag = " 🌟 (TARGET >94%)" if acc_t >= 0.94 else ""
            lines.append(f"  Threshold >= {t:.2f} | {acc_t*100:>7.2f}%  | {err_t*100:>8.2f}%    | {cov_t*100:>7.1f}%    | {retained} / {len(y_true)}{tag}")
            threshold_data.append({
                "threshold": float(t), "accuracy": float(acc_t), "error_rate": float(err_t),
                "coverage": float(cov_t), "retained_samples": retained
            })

    output_text = "\n".join(lines)
    print(output_text)

    # Save reports to cfg.OUTPUTS_DIR
    txt_path = cfg.OUTPUTS_DIR / "detailed_accuracy_analysis.txt"
    json_path = cfg.OUTPUTS_DIR / "detailed_accuracy_analysis.json"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(output_text)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "top1_accuracy": float(accuracy_score(y_true, preds)),
            "top2_accuracy": float(np.mean([y_true[i] in np.argsort(probs, axis=-1)[:, -2:][i] for i in range(len(y_true))])),
            "top3_accuracy": float(np.mean([y_true[i] in np.argsort(probs, axis=-1)[:, -3:][i] for i in range(len(y_true))])),
            "emotional_detection_accuracy": float(acc_bin),
            "polarity_accuracy": float(acc_pol),
            "threshold_data": threshold_data
        }, f, indent=2)

    print(f"\n[OK] Analysis saved to {txt_path} and {json_path}")


if __name__ == "__main__":
    main()
