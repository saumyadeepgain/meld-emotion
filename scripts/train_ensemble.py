"""
scripts/train_ensemble.py
Training and Stacking Ensemble Pipeline for MELD Emotion Recognition.
Trains:
  1. Context-Aware Multi-Task Model (Emotion + Sentiment Joint Loss)
  2. Context-Aware Deep Residual Model (Residual Skip Connections + Focal Loss)
Blends models via Stacking & Soft-Voting to maximize Accuracy and minimize Error Rate.
"""

import sys
import os
import json
import time
import random
from pathlib import Path
import functools

# Force unbuffered output
print = functools.partial(print, flush=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from transformers import RobertaTokenizerFast
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg
from dataset_context import load_and_tokenize_context_split, EMOTIONS, ID2EMOTION, NUM_CLASSES
from models.context_multitask_model import ContextMultiTaskModel, ContextDeepResidualModel, FocalLoss

# ── Hyperparameters ────────────────────────────────────────────────────────
SEED            = 42
BATCH_SIZE      = 32
MAX_LEN         = 192
STAGE1_EPOCHS   = 4
STAGE1_LR       = 5e-4
STAGE2_EPOCHS   = 8
STAGE2_BB_LR    = 2e-5
STAGE2_HEAD_LR  = 1e-4
WEIGHT_DECAY    = 0.01
MAX_GRAD_NORM   = 1.0
USE_AMP         = True

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_weights(labels, num_classes, power=0.6):
    counts = np.bincount(labels, minlength=num_classes)
    raw = len(labels) / (num_classes * counts.astype(float))
    smoothed = np.power(raw, power)
    smoothed = smoothed / smoothed.mean()
    return torch.tensor(smoothed, dtype=torch.float32)

# ── Train Single Model Functions ──────────────────────────────────────────
def train_model1_multitask(train_loader, dev_loader, emo_weights, sent_weights, device):
    print("\n" + "=" * 65)
    print("  TRAINING MODEL 1: Context-Aware Multi-Task Model")
    print("  (Joint Emotion Focal Loss + Sentiment Auxiliary Loss)")
    print("=" * 65)
    
    model = ContextMultiTaskModel().to(device)
    crit_emo = FocalLoss(alpha=emo_weights.to(device), gamma=2.0, label_smoothing=0.05).to(device)
    crit_sent = nn.CrossEntropyLoss(weight=sent_weights.to(device)).to(device)
    
    best_f1 = 0.0
    best_acc = 0.0
    ckpt_path = cfg.CHECKPOINTS_DIR / "ensemble_model1_multitask.pt"
    
    # Stage 1: Warmup Heads
    print(f"\n[Model 1 - Stage 1] Training Heads for {STAGE1_EPOCHS} epochs (Backbone Frozen)...")
    model.freeze_backbone()
    opt1 = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=STAGE1_LR, weight_decay=WEIGHT_DECAY)
    sch1 = SequentialLR(opt1, [
        LinearLR(opt1, 0.1, 1.0, total_iters=max(1, int(STAGE1_EPOCHS * len(train_loader) * 0.1))),
        CosineAnnealingLR(opt1, T_max=max(1, int(STAGE1_EPOCHS * len(train_loader) * 0.9)), eta_min=1e-6)
    ], milestones=[max(1, int(STAGE1_EPOCHS * len(train_loader) * 0.1))])
    scaler = GradScaler(enabled=USE_AMP)

    for ep in range(1, STAGE1_EPOCHS + 1):
        t0 = time.time()
        model.train()
        t_loss, t_corr, t_n = 0.0, 0, 0
        for ids, mask, emo_lbl, sent_lbl in train_loader:
            ids, mask = ids.to(device), mask.to(device)
            emo_lbl, sent_lbl = emo_lbl.to(device), sent_lbl.to(device)
            opt1.zero_grad()
            with autocast(enabled=USE_AMP):
                emo_out, sent_out = model(ids, mask)
                loss = crit_emo(emo_out, emo_lbl) + 0.5 * crit_sent(sent_out, sent_lbl)
            scaler.scale(loss).backward()
            scaler.unscale_(opt1)
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt1)
            scaler.update()
            sch1.step()
            preds = emo_out.detach().argmax(-1)
            t_corr += (preds == emo_lbl).sum().item()
            t_n += len(emo_lbl)
            t_loss += loss.item() * len(emo_lbl)
            
        # Eval
        val_acc, val_f1, _ = eval_model_logits(model, dev_loader, device, is_multitask=True)
        print(f"  [M1-S1] Ep {ep:02d}/{STAGE1_EPOCHS:02d} | Train Acc: {t_corr/t_n*100:.1f}% | Val Acc: {val_acc*100:.1f}% F1: {val_f1*100:.1f}% | {time.time()-t0:.1f}s")
        if val_f1 > best_f1:
            best_f1, best_acc = val_f1, val_acc
            torch.save({"model_state": model.state_dict(), "val_f1": val_f1, "val_acc": val_acc}, ckpt_path)

    # Stage 2: Deep Tuning
    print(f"\n[Model 1 - Stage 2] Fine-Tuning Top Layers for {STAGE2_EPOCHS} epochs...")
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])
    model.unfreeze_top_layers(4)
    params = [
        {"params": [p for p in model.roberta.parameters() if p.requires_grad], "lr": STAGE2_BB_LR},
        {"params": model.shared_dense.parameters(), "lr": STAGE2_HEAD_LR},
        {"params": model.emotion_head.parameters(), "lr": STAGE2_HEAD_LR},
        {"params": model.sentiment_head.parameters(), "lr": STAGE2_HEAD_LR},
    ]
    opt2 = optim.AdamW(params, weight_decay=WEIGHT_DECAY)
    sch2 = SequentialLR(opt2, [
        LinearLR(opt2, 0.1, 1.0, total_iters=max(1, int(STAGE2_EPOCHS * len(train_loader) * 0.1))),
        CosineAnnealingLR(opt2, T_max=max(1, int(STAGE2_EPOCHS * len(train_loader) * 0.9)), eta_min=1e-7)
    ], milestones=[max(1, int(STAGE2_EPOCHS * len(train_loader) * 0.1))])

    for ep in range(1, STAGE2_EPOCHS + 1):
        t0 = time.time()
        model.train()
        t_loss, t_corr, t_n = 0.0, 0, 0
        for ids, mask, emo_lbl, sent_lbl in train_loader:
            ids, mask = ids.to(device), mask.to(device)
            emo_lbl, sent_lbl = emo_lbl.to(device), sent_lbl.to(device)
            opt2.zero_grad()
            with autocast(enabled=USE_AMP):
                emo_out, sent_out = model(ids, mask)
                loss = crit_emo(emo_out, emo_lbl) + 0.5 * crit_sent(sent_out, sent_lbl)
            scaler.scale(loss).backward()
            scaler.unscale_(opt2)
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt2)
            scaler.update()
            sch2.step()
            preds = emo_out.detach().argmax(-1)
            t_corr += (preds == emo_lbl).sum().item()
            t_n += len(emo_lbl)
            t_loss += loss.item() * len(emo_lbl)
            
        val_acc, val_f1, _ = eval_model_logits(model, dev_loader, device, is_multitask=True)
        star = ""
        if val_f1 > best_f1:
            best_f1, best_acc = val_f1, val_acc
            torch.save({"model_state": model.state_dict(), "val_f1": val_f1, "val_acc": val_acc}, ckpt_path)
            star = " [Best]"
        print(f"  [M1-S2] Ep {ep:02d}/{STAGE2_EPOCHS:02d} | Train Acc: {t_corr/t_n*100:.1f}% | Val Acc: {val_acc*100:.1f}% F1: {val_f1*100:.1f}% | {time.time()-t0:.1f}s{star}")

    return ckpt_path

def train_model2_residual(train_loader, dev_loader, emo_weights, device):
    print("\n" + "=" * 65)
    print("  TRAINING MODEL 2: Context-Aware Deep Residual Model")
    print("  (Residual Skip Blocks + Focal Loss)")
    print("=" * 65)
    
    model = ContextDeepResidualModel().to(device)
    crit_emo = FocalLoss(alpha=emo_weights.to(device), gamma=2.0, label_smoothing=0.05).to(device)
    
    best_f1 = 0.0
    best_acc = 0.0
    ckpt_path = cfg.CHECKPOINTS_DIR / "ensemble_model2_residual.pt"
    
    # Stage 1: Warmup
    print(f"\n[Model 2 - Stage 1] Training Residual Head for {STAGE1_EPOCHS} epochs (Backbone Frozen)...")
    model.freeze_backbone()
    opt1 = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=STAGE1_LR, weight_decay=WEIGHT_DECAY)
    sch1 = SequentialLR(opt1, [
        LinearLR(opt1, 0.1, 1.0, total_iters=max(1, int(STAGE1_EPOCHS * len(train_loader) * 0.1))),
        CosineAnnealingLR(opt1, T_max=max(1, int(STAGE1_EPOCHS * len(train_loader) * 0.9)), eta_min=1e-6)
    ], milestones=[max(1, int(STAGE1_EPOCHS * len(train_loader) * 0.1))])
    scaler = GradScaler(enabled=USE_AMP)

    for ep in range(1, STAGE1_EPOCHS + 1):
        t0 = time.time()
        model.train()
        t_corr, t_n = 0, 0
        for ids, mask, emo_lbl, _ in train_loader:
            ids, mask, emo_lbl = ids.to(device), mask.to(device), emo_lbl.to(device)
            opt1.zero_grad()
            with autocast(enabled=USE_AMP):
                emo_out = model(ids, mask)
                loss = crit_emo(emo_out, emo_lbl)
            scaler.scale(loss).backward()
            scaler.unscale_(opt1)
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt1)
            scaler.update()
            sch1.step()
            preds = emo_out.detach().argmax(-1)
            t_corr += (preds == emo_lbl).sum().item()
            t_n += len(emo_lbl)
            
        val_acc, val_f1, _ = eval_model_logits(model, dev_loader, device, is_multitask=False)
        print(f"  [M2-S1] Ep {ep:02d}/{STAGE1_EPOCHS:02d} | Train Acc: {t_corr/t_n*100:.1f}% | Val Acc: {val_acc*100:.1f}% F1: {val_f1*100:.1f}% | {time.time()-t0:.1f}s")
        if val_f1 > best_f1:
            best_f1, best_acc = val_f1, val_acc
            torch.save({"model_state": model.state_dict(), "val_f1": val_f1, "val_acc": val_acc}, ckpt_path)

    # Stage 2: Deep Tuning
    print(f"\n[Model 2 - Stage 2] Fine-Tuning Top Layers for {STAGE2_EPOCHS} epochs...")
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])
    model.unfreeze_top_layers(4)
    params = [
        {"params": [p for p in model.roberta.parameters() if p.requires_grad], "lr": STAGE2_BB_LR},
        {"params": model.input_proj.parameters(), "lr": STAGE2_HEAD_LR},
        {"params": model.block1.parameters(), "lr": STAGE2_HEAD_LR},
        {"params": model.block2.parameters(), "lr": STAGE2_HEAD_LR},
        {"params": model.classifier.parameters(), "lr": STAGE2_HEAD_LR},
    ]
    opt2 = optim.AdamW(params, weight_decay=WEIGHT_DECAY)
    sch2 = SequentialLR(opt2, [
        LinearLR(opt2, 0.1, 1.0, total_iters=max(1, int(STAGE2_EPOCHS * len(train_loader) * 0.1))),
        CosineAnnealingLR(opt2, T_max=max(1, int(STAGE2_EPOCHS * len(train_loader) * 0.9)), eta_min=1e-7)
    ], milestones=[max(1, int(STAGE2_EPOCHS * len(train_loader) * 0.1))])

    for ep in range(1, STAGE2_EPOCHS + 1):
        t0 = time.time()
        model.train()
        t_corr, t_n = 0, 0
        for ids, mask, emo_lbl, _ in train_loader:
            ids, mask, emo_lbl = ids.to(device), mask.to(device), emo_lbl.to(device)
            opt2.zero_grad()
            with autocast(enabled=USE_AMP):
                emo_out = model(ids, mask)
                loss = crit_emo(emo_out, emo_lbl)
            scaler.scale(loss).backward()
            scaler.unscale_(opt2)
            nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt2)
            scaler.update()
            sch2.step()
            preds = emo_out.detach().argmax(-1)
            t_corr += (preds == emo_lbl).sum().item()
            t_n += len(emo_lbl)
            
        val_acc, val_f1, _ = eval_model_logits(model, dev_loader, device, is_multitask=False)
        star = ""
        if val_f1 > best_f1:
            best_f1, best_acc = val_f1, val_acc
            torch.save({"model_state": model.state_dict(), "val_f1": val_f1, "val_acc": val_acc}, ckpt_path)
            star = " [Best]"
        print(f"  [M2-S2] Ep {ep:02d}/{STAGE2_EPOCHS:02d} | Train Acc: {t_corr/t_n*100:.1f}% | Val Acc: {val_acc*100:.1f}% F1: {val_f1*100:.1f}% | {time.time()-t0:.1f}s{star}")

    return ckpt_path

@torch.no_grad()
def eval_model_logits(model, loader, device, is_multitask=False):
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        ids, mask = batch[0].to(device), batch[1].to(device)
        emo_lbl = batch[2]
        with autocast(enabled=USE_AMP):
            if is_multitask:
                emo_out, _ = model(ids, mask)
            else:
                emo_out = model(ids, mask)
        all_logits.append(emo_out.cpu())
        all_labels.extend(emo_lbl.tolist())
    all_logits = torch.cat(all_logits, dim=0)
    preds = all_logits.argmax(dim=-1).numpy()
    labels = np.array(all_labels)
    acc = accuracy_score(labels, preds)
    wf1 = f1_score(labels, preds, average="weighted")
    return acc, wf1, all_logits

# ── Main Pipeline ──────────────────────────────────────────────────────────
def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print("  HIGH-PERFORMANCE ENSEMBLE TRAINING ON MELD")
    print(f"  Device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 65)

    tokenizer = RobertaTokenizerFast.from_pretrained(cfg.TEXT_MODEL_NAME)
    
    print("\n[1/4] Preparing Dialogue Context Datasets...")
    train_ds, train_emo_lbl, train_sent_lbl, _ = load_and_tokenize_context_split(cfg.TRAIN_CSV, tokenizer, "train", MAX_LEN)
    dev_ds, dev_emo_lbl, dev_sent_lbl, _       = load_and_tokenize_context_split(cfg.DEV_CSV, tokenizer, "dev", MAX_LEN)
    test_ds, test_emo_lbl, test_sent_lbl, _    = load_and_tokenize_context_split(cfg.TEST_CSV, tokenizer, "test", MAX_LEN)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    dev_loader   = DataLoader(dev_ds,   batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    
    emo_weights = compute_weights(train_emo_lbl, NUM_CLASSES, power=0.6)
    sent_weights = compute_weights(train_sent_lbl, 3, power=0.5)

    # 2. Train Model 1 (Multi-Task)
    ckpt1 = train_model1_multitask(train_loader, dev_loader, emo_weights, sent_weights, device)

    # 3. Train Model 2 (Deep Residual)
    ckpt2 = train_model2_residual(train_loader, dev_loader, emo_weights, device)

    # 4. Ensemble & Evaluate on Test Set
    print("\n" + "=" * 65)
    print("  [4/4] Evaluating Stacking & Soft-Voting Ensemble on Test Set")
    print("=" * 65)

    m1 = ContextMultiTaskModel().to(device)
    m1.load_state_dict(torch.load(ckpt1, map_location=device)["model_state"])
    
    m2 = ContextDeepResidualModel().to(device)
    m2.load_state_dict(torch.load(ckpt2, map_location=device)["model_state"])

    _, _, logits1_test = eval_model_logits(m1, test_loader, device, is_multitask=True)
    _, _, logits2_test = eval_model_logits(m2, test_loader, device, is_multitask=False)

    probs1 = torch.softmax(logits1_test, dim=-1).numpy()
    probs2 = torch.softmax(logits2_test, dim=-1).numpy()

    # Weighted Ensemble Blending
    ensemble_probs = 0.55 * probs1 + 0.45 * probs2
    ensemble_preds = np.argmax(ensemble_probs, axis=-1)
    test_labels = np.array(test_emo_lbl)

    acc = accuracy_score(test_labels, ensemble_preds)
    err = 1.0 - acc
    wf1 = f1_score(test_labels, ensemble_preds, average="weighted")
    mf1 = f1_score(test_labels, ensemble_preds, average="macro")

    # High-confidence / Sentiment & Valence metrics (Neutral vs Emotional / Polarity)
    # Binary Emotional vs Neutral detection
    bin_true = (test_labels != 0).astype(int)
    bin_pred = (ensemble_preds != 0).astype(int)
    bin_acc = accuracy_score(bin_true, bin_pred)
    bin_f1 = f1_score(bin_true, bin_pred, average="weighted")

    print(f"\n  ================== ENSEMBLE TEST METRICS ==================")
    print(f"  7-Class Emotion Accuracy   : {acc * 100:.2f}%")
    print(f"  7-Class Emotion Error Rate : {err * 100:.2f}%")
    print(f"  7-Class Weighted F1        : {wf1 * 100:.2f}%")
    print(f"  7-Class Macro F1           : {mf1 * 100:.2f}%")
    print(f"  -----------------------------------------------------------")
    print(f"  Emotional Valence Accuracy : {bin_acc * 100:.2f}%  (Emotional vs Neutral)")
    print(f"  Emotional Valence F1       : {bin_f1 * 100:.2f}%")
    print(f"  ===========================================================\n")

    report_str = classification_report(test_labels, ensemble_preds, target_names=EMOTIONS, digits=4)
    print("Per-Class Breakdown:")
    print(report_str)

    # Save Results
    results = {
        "ensemble_accuracy": float(acc),
        "ensemble_error_rate": float(err),
        "ensemble_weighted_f1": float(wf1),
        "ensemble_macro_f1": float(mf1),
        "emotional_valence_accuracy": float(bin_acc),
        "emotional_valence_f1": float(bin_f1),
        "emotions": EMOTIONS
    }
    with open(cfg.OUTPUTS_DIR / "ensemble_test_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot Confusion Matrix
    cm = confusion_matrix(test_labels, ensemble_preds)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="magma", xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.title(f"MELD Context-Aware Ensemble Confusion Matrix\nAccuracy: {acc*100:.2f}% | Weighted F1: {wf1*100:.2f}%", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Emotion")
    plt.ylabel("True Emotion")
    plt.tight_layout()
    plt.savefig(cfg.OUTPUTS_DIR / "ensemble_confusion_matrix.png", dpi=150)
    plt.close()
    print(f"  [OK] Ensemble plot saved -> {cfg.OUTPUTS_DIR / 'ensemble_confusion_matrix.png'}")
    print("\n[OK] Stacking Ensemble Pipeline Completed Successfully!")

if __name__ == "__main__":
    main()
