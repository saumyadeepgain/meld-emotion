"""
scripts/cross_validate.py
K-Fold Cross-Validation for MELD Multimodal Emotion Recognition.

Performs 5-Fold Stratified Cross-Validation on MELD:
- Computes out-of-fold predictions
- Evaluates per-fold accuracy, precision, recall, weighted F1, and aggregate macro metrics
- Generates overall cross-validation confusion matrix and report
- Saves results to outputs/cv_results.json and outputs/cv_confusion_matrix.png

Usage:
    python scripts/cross_validate.py
    python scripts/cross_validate.py --n-splits 5 --epochs 5
"""

import argparse
import io
import json
import os
import random
import sys
import time
from pathlib import Path

# Force UTF-8 encoding
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore
import seaborn as sns  # type: ignore
import torch  # type: ignore
import torch.nn as nn  # type: ignore
import torch.optim as optim  # type: ignore
from sklearn.metrics import (  # type: ignore
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold  # type: ignore
from torch.cuda.amp import GradScaler, autocast  # type: ignore
from torch.utils.data import DataLoader, Dataset, Subset  # type: ignore

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg  # type: ignore
from dataset import MELDDataset, get_class_weights  # type: ignore
from models import MultimodalFusionModel  # type: ignore
from scripts.train import SmoothedWeightedCrossEntropy  # type: ignore


def set_seed(seed: int = cfg.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CombinedMELDDataset(Dataset):
    """Combines train, dev, and test sets for full cross-validation."""
    def __init__(self, text_feats, audio_feats, video_feats, labels):
        self.text_feats = text_feats
        self.audio_feats = audio_feats
        self.video_feats = video_feats
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "text": self.text_feats[idx],
            "audio": self.audio_feats[idx],
            "video": self.video_feats[idx],
            "label": self.labels[idx],
            "idx": idx,
        }


def load_all_features():
    """Load and combine train, dev, and test features for cross-validation."""
    all_text, all_audio, all_video, all_labels = [], [], [], []

    for split in ["train", "dev", "test"]:
        tp = cfg.get_feature_path(split, "text")
        ap = cfg.get_feature_path(split, "audio")
        vp = cfg.get_feature_path(split, "video")
        lp = cfg.get_label_path(split)

        if not (tp.exists() and ap.exists() and lp.exists()):
            raise FileNotFoundError(f"Features for split '{split}' not found. Run extract_features.py first.")

        all_text.append(torch.load(tp, map_location="cpu"))
        all_audio.append(torch.load(ap, map_location="cpu"))
        all_labels.append(torch.load(lp, map_location="cpu"))
        if vp.exists():
            all_video.append(torch.load(vp, map_location="cpu"))
        else:
            all_video.append(torch.zeros(len(all_labels[-1]), cfg.UNIFIED_DIM))

    text_tensor = torch.cat(all_text, dim=0)
    audio_tensor = torch.cat(all_audio, dim=0)
    video_tensor = torch.cat(all_video, dim=0)
    label_tensor = torch.cat(all_labels, dim=0)

    print(f"[DATA] Combined dataset shape: {text_tensor.shape[0]} total utterances across 7 emotions")
    return text_tensor, audio_tensor, video_tensor, label_tensor


def run_cross_validation(n_splits: int = 5, epochs_per_fold: int = 5):
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 70)
    print(f"  MELD Multimodal Emotion Recognition - {n_splits}-Fold Cross-Validation")
    print(f"  Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 70)

    text_feats, audio_feats, video_feats, labels = load_all_features()
    y_numpy = labels.numpy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg.SEED)

    fold_accuracies = []
    fold_f1_scores = []
    oof_predictions = np.zeros(len(labels))
    oof_probabilities = np.zeros((len(labels), cfg.NUM_CLASSES))

    class_weights = get_class_weights(device)

    start_time = time.time()

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), y_numpy), 1):
        print(f"\n--- FOLD {fold}/{n_splits} [Train: {len(train_idx)}, Val: {len(val_idx)}] ---")

        train_ds = CombinedMELDDataset(
            text_feats[train_idx], audio_feats[train_idx], video_feats[train_idx], labels[train_idx]
        )
        val_ds = CombinedMELDDataset(
            text_feats[val_idx], audio_feats[val_idx], video_feats[val_idx], labels[val_idx]
        )

        train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, pin_memory=True)

        model = MultimodalFusionModel(freeze_encoders=True).to(device)
        model.set_phase(1)

        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg.PHASE1_LR, weight_decay=cfg.WEIGHT_DECAY
        )
        criterion = SmoothedWeightedCrossEntropy(class_weights).to(device)
        scaler = GradScaler(enabled=cfg.USE_AMP)

        best_val_acc = 0.0
        best_fold_preds = None

        for ep in range(1, epochs_per_fold + 1):
            model.train()
            train_loss = 0.0
            train_correct = 0

            for batch in train_loader:
                t = batch["text"].to(device)
                a = batch["audio"].to(device)
                v = batch["video"].to(device)
                lbl = batch["label"].to(device)

                optimizer.zero_grad()
                with autocast(enabled=cfg.USE_AMP):
                    logits = model(input_ids=None, attention_mask=None, audio_values=None,
                                   text_embed=t, audio_embed=a, video_embed=v)
                    loss = criterion(logits, lbl)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                preds = logits.argmax(dim=-1)
                train_correct += (preds == lbl).sum().item()
                train_loss += loss.item() * len(lbl)

            train_acc = train_correct / len(train_ds)

            # Validation
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_preds_list = []
            val_probs_list = []

            with torch.no_grad():
                for batch in val_loader:
                    t = batch["text"].to(device)
                    a = batch["audio"].to(device)
                    v = batch["video"].to(device)
                    lbl = batch["label"].to(device)

                    with autocast(enabled=cfg.USE_AMP):
                        logits = model(input_ids=None, attention_mask=None, audio_values=None,
                                       text_embed=t, audio_embed=a, video_embed=v)
                        loss = criterion(logits, lbl)

                    probs = torch.softmax(logits, dim=-1)
                    preds = logits.argmax(dim=-1)
                    val_correct += (preds == lbl).sum().item()
                    val_loss += loss.item() * len(lbl)
                    val_preds_list.extend(preds.cpu().numpy())
                    val_probs_list.extend(probs.cpu().numpy())

            val_acc = val_correct / len(val_ds)
            val_f1 = f1_score(y_numpy[val_idx], val_preds_list, average="weighted", zero_division=0)

            print(f"  Fold {fold} Ep {ep:02d}/{epochs_per_fold:02d} | Train Acc: {train_acc*100:.2f}% | Val Acc: {val_acc*100:.2f}% | Val W-F1: {val_f1*100:.2f}%")

            if val_acc > best_val_acc or best_fold_preds is None:
                best_val_acc = val_acc
                best_fold_preds = np.array(val_preds_list)
                best_fold_probs = np.array(val_probs_list)

        oof_predictions[val_idx] = best_fold_preds
        oof_probabilities[val_idx] = best_fold_probs
        fold_accuracies.append(best_val_acc)
        fold_f1_scores.append(f1_score(y_numpy[val_idx], best_fold_preds, average="weighted", zero_division=0))

    elapsed = time.time() - start_time
    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    mean_f1 = np.mean(fold_f1_scores)
    std_f1 = np.std(fold_f1_scores)

    oof_acc = accuracy_score(y_numpy, oof_predictions)
    oof_f1 = f1_score(y_numpy, oof_predictions, average="weighted", zero_division=0)

    print("\n" + "=" * 70)
    print("  5-FOLD CROSS-VALIDATION SUMMARY RESULTS")
    print("=" * 70)
    for i, (acc, f1) in enumerate(zip(fold_accuracies, fold_f1_scores), 1):
        print(f"  Fold {i}: Accuracy = {acc*100:.2f}% | Weighted F1 = {f1*100:.2f}%")
    print("-" * 70)
    print(f"  Mean Accuracy:   {mean_acc*100:.2f}% +/- {std_acc*100:.2f}%")
    print(f"  Mean Weighted F1: {mean_f1*100:.2f}% +/- {std_f1*100:.2f}%")
    print(f"  Overall OOF Acc: {oof_acc*100:.2f}%")
    print(f"  Overall OOF F1:  {oof_f1*100:.2f}%")
    print(f"  Total CV Time:   {elapsed:.1f}s")
    print("=" * 70)

    # Classification Report
    report = classification_report(y_numpy, oof_predictions, target_names=cfg.EMOTIONS, output_dict=True, zero_division=0)
    print("\n  Per-Class Performance (Out-of-Fold):")
    print(f"  {'Emotion':<12} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>10}")
    print(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*8} {'-'*10}")
    for emotion in cfg.EMOTIONS:
        r = report.get(emotion, {})
        print(f"  {emotion:<12} {r.get('precision', 0)*100:>9.1f}% {r.get('recall', 0)*100:>7.1f}% {r.get('f1-score', 0)*100:>7.1f}% {r.get('support', 0):>10}")

    # Plot Confusion Matrix
    cm = confusion_matrix(y_numpy, oof_predictions)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=cfg.EMOTIONS, yticklabels=cfg.EMOTIONS)
    plt.xlabel("Predicted Emotion")
    plt.ylabel("True Emotion")
    plt.title(f"MELD 5-Fold Cross-Validation Confusion Matrix (Acc: {oof_acc*100:.2f}%)")
    plt.tight_layout()
    cv_cm_path = cfg.OUTPUTS_DIR / "cv_confusion_matrix.png"
    plt.savefig(cv_cm_path, dpi=150)
    plt.close()
    print(f"\n[OK] Confusion matrix saved: {cv_cm_path}")

    # Save JSON results
    cv_results = {
        "n_splits": n_splits,
        "mean_accuracy": round(float(mean_acc * 100), 2),
        "std_accuracy": round(float(std_acc * 100), 2),
        "mean_weighted_f1": round(float(mean_f1 * 100), 2),
        "std_weighted_f1": round(float(std_f1 * 100), 2),
        "overall_oof_accuracy": round(float(oof_acc * 100), 2),
        "overall_oof_f1": round(float(oof_f1 * 100), 2),
        "fold_accuracies": [round(float(a * 100), 2) for a in fold_accuracies],
        "fold_f1_scores": [round(float(f * 100), 2) for f in fold_f1_scores],
        "classification_report": report,
        "elapsed_seconds": round(elapsed, 1),
    }

    cv_json_path = cfg.OUTPUTS_DIR / "cv_results.json"
    with open(cv_json_path, "w") as f:
        json.dump(cv_results, f, indent=2)
    print(f"[OK] CV results saved: {cv_json_path}")
    return cv_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-Validation for MELD")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of folds")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs per fold")
    args = parser.parse_args()
    run_cross_validation(n_splits=args.n_splits, epochs_per_fold=args.epochs)

