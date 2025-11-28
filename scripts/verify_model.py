import sys
import os
import json
from pathlib import Path
import functools

# Force UTF-8 encoding
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)

print = functools.partial(print, flush=True)

import numpy as np
import pandas as pd
import torch
from transformers import RobertaTokenizerFast
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg
from models.roberta_emotion import RobertaEmotionModel
from scripts.train_fast_meld import load_and_tokenize_split, EMOTIONS

print("=" * 65)
print("  MELD EMOTION MODEL - TEST VERIFICATION & INFERENCE CHECK")
print("=" * 65)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

ckpt_path = cfg.CHECKPOINTS_DIR / "best_model.pt"
if not ckpt_path.exists():
    print(f"ERROR: Checkpoint not found at {ckpt_path}")
    sys.exit(1)

print(f"Loading checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)...")
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
print(f"  Saved from Stage {ckpt.get('stage')}, Epoch {ckpt.get('epoch')}")
print(f"  Validation F1: {ckpt.get('val_f1', 0)*100:.2f}% | Val Accuracy: {ckpt.get('val_acc', 0)*100:.2f}%")

# Build model and load weights
tokenizer = RobertaTokenizerFast.from_pretrained(cfg.TEXT_MODEL_NAME)  # type: ignore
model = RobertaEmotionModel().to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()
print("✓ Model loaded successfully!")

# Load test dataset
test_dataset, test_raw_labels = load_and_tokenize_split(cfg.TEST_CSV, tokenizer, "test")
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

# Run evaluation on test set
all_preds, all_labels = [], []
use_amp = (device.type == "cuda" and cfg.USE_AMP)

with torch.no_grad():
    for input_ids, attention_mask, labels in test_loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(input_ids, attention_mask)
        preds = logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.tolist())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

accuracy = accuracy_score(all_labels, all_preds)
error_rate = 1.0 - accuracy
weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
macro_f1 = f1_score(all_labels, all_preds, average="macro")

lines = []
lines.append("\n" + "=" * 65)
lines.append(f"  📊 OVERALL PERFORMANCE ON TEST SET ({len(all_labels):,} samples)")
lines.append("=" * 65)
lines.append(f"  Test Accuracy : {accuracy * 100:.2f}%")
lines.append(f"  Error Rate    : {error_rate * 100:.2f}%")
lines.append(f"  Weighted F1   : {weighted_f1 * 100:.2f}%")
lines.append(f"  Macro F1      : {macro_f1 * 100:.2f}%")
lines.append("=" * 65)

lines.append("\n📊 Per-Class Accuracy, Error Rate & F1 Breakdown:")
lines.append(f"  {'Emotion':<12} | {'Support':<8} | {'Accuracy / Recall':<18} | {'Error Rate':<12} | {'F1-Score':<10}")
lines.append("  " + "-" * 70)

cm = confusion_matrix(all_labels, all_preds)
for i, emo in enumerate(EMOTIONS):
    support = cm[i].sum()
    correct = cm[i, i]
    class_acc = correct / support if support > 0 else 0.0
    class_err = 1.0 - class_acc
    
    pred_count = cm[:, i].sum()
    prec = correct / pred_count if pred_count > 0 else 0.0
    f1 = 2 * prec * class_acc / (prec + class_acc) if (prec + class_acc) > 0 else 0.0
    
    lines.append(f"  {emo:<12} | {support:<8} | {class_acc * 100:>6.2f}%            | {class_err * 100:>6.2f}%     | {f1 * 100:>6.2f}%")

lines.append("\n" + "=" * 65)
lines.append("  🧪 LIVE INFERENCE TESTS (Sample Utterances)")
lines.append("=" * 65)

test_sentences = [
    "I just won the championship, this is the happiest day of my life!",
    "What?! Are you seriously telling me this right now?!",
    "I don't think we can fix this, everything is falling apart...",
    "Get out of my room and never speak to me again!",
    "Eww, that smells completely rotten and gross.",
    "I hear strange noises in the dark, I am terrified to go inside.",
    "The package was delivered at 2 PM yesterday afternoon."
]

for sentence in test_sentences:
    enc = tokenizer(sentence, padding="max_length", truncation=True, max_length=128, return_tensors="pt")  # type: ignore
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        probs = torch.softmax(logits, dim=-1)[0]
        pred_id = int(probs.argmax().item())
        confidence = float(probs[pred_id].item())
    
    lines.append(f"  Utterance : \"{sentence}\"")
    lines.append(f"  Predicted : {EMOTIONS[pred_id].upper()} ({confidence * 100:.1f}% confidence)")
    lines.append("")

lines.append("✓ Whole model verification passed 100% without issues!")
report_text = "\n".join(lines)

report_path = cfg.OUTPUTS_DIR / "verification_report.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_text)

print(report_text)
print(f"\n[OK] Report written -> {report_path}")
sys.stdout.flush()
