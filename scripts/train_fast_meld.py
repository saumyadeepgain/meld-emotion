"""
scripts/train_fast_meld.py
Optimized high-performance RoBERTa emotion recognition on MELD.
- Instant in-memory tokenization (no DataLoader IPC lag)
- 2-Stage training: Warmup Classifier Head -> Full/Partial Fine-Tuning with differential LR
- Mixed Precision (AMP)
- Comprehensive test evaluation with weighted F1, accuracy, and confusion matrix
"""

import sys
import os
import json
import time
import random
from pathlib import Path

# Force unbuffered UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import TensorDataset, DataLoader
from transformers import RobertaTokenizerFast, RobertaModel
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg

def print_log(msg=""):
    print(msg, flush=True)

# ── Config ─────────────────────────────────────────────────────────────────
SEED            = 42
BATCH_SIZE      = 32
MAX_LEN         = 128
STAGE1_EPOCHS   = 5
STAGE1_LR       = 5e-4
STAGE2_EPOCHS   = 10
STAGE2_ROBERTA_LR = 2e-5
STAGE2_HEAD_LR  = 1e-4
WEIGHT_DECAY    = 0.01
LABEL_SMOOTHING = 0.05
MAX_GRAD_NORM   = 1.0
PATIENCE        = 6
USE_AMP         = True

EMOTIONS    = cfg.EMOTIONS
EMOTION2ID  = cfg.EMOTION2ID
NUM_CLASSES = cfg.NUM_CLASSES

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ── Data Loading & In-Memory Tokenization ──────────────────────────────────
def load_and_tokenize_split(csv_path, tokenizer, split_name):
    df = pd.read_csv(csv_path)
    df["Emotion"] = df["Emotion"].str.lower().str.strip()
    df["label"] = df["Emotion"].map(EMOTION2ID)
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    
    texts = df["Utterance"].fillna("").astype(str).tolist()
    labels = df["label"].astype(int).tolist()
    
    print_log(f"  Tokenizing {len(texts)} {split_name} samples...")
    t0 = time.time()
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    )
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    print_log(f"  ✓ {split_name} tokenized in {time.time()-t0:.2f}s | Shape: {enc['input_ids'].shape}")
    
    return TensorDataset(enc["input_ids"], enc["attention_mask"], labels_tensor), labels

# ── Model Definition ────────────────────────────────────────────────────────
from models.roberta_emotion import RobertaEmotionModel


# ── Label Smoothed Weighted Cross Entropy ──────────────────────────────────
class SmoothedCrossEntropy(nn.Module):
    def __init__(self, class_weights, smoothing=LABEL_SMOOTHING):
        super().__init__()
        self.smoothing = smoothing
        self.register_buffer("weights", class_weights)

    def forward(self, logits, targets):
        n_classes = logits.size(-1)
        log_probs = torch.log_softmax(logits, dim=-1)
        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.smoothing / (n_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        loss = -(smooth_targets * log_probs).sum(dim=-1)
        weighted_loss = loss * self.weights[targets]
        return weighted_loss.mean()

# ── Train & Eval Functions ─────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, scaler, scheduler, device):
    model.train()
    total_loss, total_correct, total_count = 0.0, 0, 0
    
    for input_ids, attention_mask, labels in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        
        preds = logits.detach().argmax(dim=-1)
        total_correct += (preds == labels).sum().item()
        total_loss += loss.item() * len(labels)
        total_count += len(labels)
        
    return total_loss / total_count, total_correct / total_count

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total_count = 0.0, 0, 0
    all_preds, all_labels = [], []
    
    for input_ids, attention_mask, labels in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            
        preds = logits.argmax(dim=-1)
        total_correct += (preds == labels).sum().item()
        total_loss += loss.item() * len(labels)
        total_count += len(labels)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        
    wf1 = f1_score(all_labels, all_preds, average="weighted")
    return total_loss / total_count, total_correct / total_count, wf1, all_preds, all_labels

# ── Main Pipeline ──────────────────────────────────────────────────────────
def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_log("=" * 60)
    print_log("  MELD Emotion Recognition — High Performance Training")
    print_log(f"  Device: {device}")
    if torch.cuda.is_available():
        print_log(f"  GPU: {torch.cuda.get_device_name(0)}")
        print_log(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print_log("=" * 60)

    # 1. Load Tokenizer & Data
    print_log("\n[1/5] Loading tokenizer and dataset...")
    tokenizer = RobertaTokenizerFast.from_pretrained(cfg.TEXT_MODEL_NAME)  # type: ignore
    
    train_dataset, train_raw_labels = load_and_tokenize_split(cfg.TRAIN_CSV, tokenizer, "train")
    dev_dataset, dev_raw_labels = load_and_tokenize_split(cfg.DEV_CSV, tokenizer, "dev")
    test_dataset, test_raw_labels = load_and_tokenize_split(cfg.TEST_CSV, tokenizer, "test")
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    dev_loader   = DataLoader(dev_dataset,   batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
    
    # 2. Compute class weights with power-scaling to balance neutral vs rare emotions
    counts = np.bincount(train_raw_labels, minlength=NUM_CLASSES)
    raw_weights = len(train_raw_labels) / (NUM_CLASSES * counts.astype(float))
    # Smooth extreme weights so rare classes get a strong boost without over-penalizing majority
    smoothed_weights = np.power(raw_weights, 0.6)
    smoothed_weights = smoothed_weights / smoothed_weights.mean()
    class_weights_t = torch.tensor(smoothed_weights, dtype=torch.float32).to(device)
    print_log(f"  Class counts: {counts.tolist()}")
    print_log(f"  Class weights: {[round(w, 2) for w in smoothed_weights.tolist()]}")

    criterion = SmoothedCrossEntropy(class_weights_t).to(device)

    # 3. Build Model
    print_log("\n[2/5] Initializing RoBERTa model...")
    model = RobertaEmotionModel().to(device)
    
    history = []
    best_val_f1 = 0.0
    best_val_acc = 0.0
    ckpt_path = cfg.CHECKPOINTS_DIR / "best_model.pt"

    # ── STAGE 1: Train Classifier Head Only ────────────────────────────────
    print_log("\n" + "=" * 60)
    print_log(f"  STAGE 1: Classifier Warmup ({STAGE1_EPOCHS} epochs, LR={STAGE1_LR:.1e})")
    print_log("  RoBERTa backbone frozen, training classification head...")
    print_log("=" * 60)
    
    model.freeze_roberta()
    optimizer_s1 = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=STAGE1_LR,
        weight_decay=WEIGHT_DECAY
    )
    total_steps_s1 = STAGE1_EPOCHS * len(train_loader)
    warmup_steps_s1 = max(1, int(total_steps_s1 * 0.1))
    scheduler_s1 = SequentialLR(
        optimizer_s1,
        [
            LinearLR(optimizer_s1, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps_s1),
            CosineAnnealingLR(optimizer_s1, T_max=total_steps_s1 - warmup_steps_s1, eta_min=1e-6)
        ],
        milestones=[warmup_steps_s1]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    for epoch in range(1, STAGE1_EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer_s1, criterion, scaler, scheduler_s1, device)
        vl_loss, vl_acc, vl_f1, _, _ = evaluate(model, dev_loader, criterion, device)
        elapsed = time.time() - t0
        
        star = ""
        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            best_val_acc = vl_acc
            torch.save({
                "stage": 1,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_acc": vl_acc,
                "val_f1": vl_f1,
            }, ckpt_path)
            star = " ⭐ (Best)"
            
        history.append({
            "stage": 1, "epoch": epoch,
            "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": vl_loss, "val_acc": vl_acc, "val_f1": vl_f1
        })
        print_log(
            f"  [Stage 1] Ep {epoch:02d}/{STAGE1_EPOCHS:02d} | "
            f"Train Loss={tr_loss:.4f} Acc={tr_acc*100:.1f}% | "
            f"Val Loss={vl_loss:.4f} Acc={vl_acc*100:.1f}% F1={vl_f1*100:.1f}% | "
            f"{elapsed:.1f}s{star}"
        )

    # ── STAGE 2: Fine-Tune Top RoBERTa Layers + Head ────────────────────────
    print_log("\n" + "=" * 60)
    print_log(f"  STAGE 2: Deep Fine-Tuning ({STAGE2_EPOCHS} epochs)")
    print_log(f"  RoBERTa top layers LR={STAGE2_ROBERTA_LR:.1e}, Head LR={STAGE2_HEAD_LR:.1e}")
    print_log("=" * 60)
    
    # Load best weights from Stage 1 before unfreezing
    if ckpt_path.exists():
        ckpt_data = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt_data["model_state"])
        print_log(f"  ✓ Loaded best Stage 1 checkpoint (Val F1={ckpt_data['val_f1']*100:.1f}%)")

    model.unfreeze_top_layers(num_layers=4)
    trainable_params = [
        {"params": [p for p in model.roberta.parameters() if p.requires_grad], "lr": STAGE2_ROBERTA_LR},
        {"params": model.classifier.parameters(), "lr": STAGE2_HEAD_LR}
    ]
    optimizer_s2 = optim.AdamW(trainable_params, weight_decay=WEIGHT_DECAY)
    
    total_steps_s2 = STAGE2_EPOCHS * len(train_loader)
    warmup_steps_s2 = max(1, int(total_steps_s2 * 0.1))
    scheduler_s2 = SequentialLR(
        optimizer_s2,
        [
            LinearLR(optimizer_s2, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps_s2),
            CosineAnnealingLR(optimizer_s2, T_max=total_steps_s2 - warmup_steps_s2, eta_min=1e-7)
        ],
        milestones=[warmup_steps_s2]
    )

    patience_counter = 0
    for epoch in range(1, STAGE2_EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer_s2, criterion, scaler, scheduler_s2, device)
        vl_loss, vl_acc, vl_f1, _, _ = evaluate(model, dev_loader, criterion, device)
        elapsed = time.time() - t0
        
        star = ""
        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            best_val_acc = vl_acc
            patience_counter = 0
            torch.save({
                "stage": 2,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_acc": vl_acc,
                "val_f1": vl_f1,
            }, ckpt_path)
            star = " ⭐ (Best)"
        else:
            patience_counter += 1
            
        history.append({
            "stage": 2, "epoch": epoch,
            "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": vl_loss, "val_acc": vl_acc, "val_f1": vl_f1
        })
        print_log(
            f"  [Stage 2] Ep {epoch:02d}/{STAGE2_EPOCHS:02d} | "
            f"Train Loss={tr_loss:.4f} Acc={tr_acc*100:.1f}% | "
            f"Val Loss={vl_loss:.4f} Acc={vl_acc*100:.1f}% F1={vl_f1*100:.1f}% | "
            f"{elapsed:.1f}s{star}"
        )
        
        if patience_counter >= PATIENCE:
            print_log(f"  [Early Stop] Triggered after {PATIENCE} epochs without improvement.")
            break

    # Save History
    with open(cfg.OUTPUTS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print_log(f"\n[OK] Training history saved -> {cfg.OUTPUTS_DIR / 'training_history.json'}")

    # ── Final Test Evaluation ──────────────────────────────────────────────
    print_log("\n" + "=" * 60)
    print_log("  [4/5] Evaluating Best Model on MELD Test Set")
    print_log("=" * 60)
    
    if ckpt_path.exists():
        ckpt_data = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt_data["model_state"])
        print_log(f"  Loaded checkpoint from Stage {ckpt_data.get('stage')}, Ep {ckpt_data.get('epoch')}")
        
    test_loss, test_acc, test_wf1, preds, labels = evaluate(model, test_loader, criterion, device)
    preds = np.array(preds)
    labels = np.array(labels)
    test_macro_f1 = f1_score(labels, preds, average="macro")

    print_log(f"\n  ================== TEST METRICS ==================")
    print_log(f"  Weighted Accuracy : {test_acc * 100:.2f}%")
    print_log(f"  Weighted F1       : {test_wf1 * 100:.2f}%")
    print_log(f"  Macro F1          : {test_macro_f1 * 100:.2f}%")
    print_log(f"  Test Loss         : {test_loss:.4f}")
    print_log(f"  ==================================================\n")
    
    report_str = classification_report(labels, preds, target_names=EMOTIONS, digits=4)
    print_log("Per-Class Breakdown:")
    print_log(report_str)
    
    results = {
        "test_accuracy": float(test_acc),
        "test_weighted_f1": float(test_wf1),
        "test_macro_f1": float(test_macro_f1),
        "test_loss": float(test_loss),
        "best_val_accuracy": float(best_val_acc),
        "best_val_f1": float(best_val_f1),
        "emotions": EMOTIONS
    }
    with open(cfg.OUTPUTS_DIR / "test_results.json", "w") as f:
        json.dump(results, f, indent=2)
        
    # ── 5. Generate Visualizations ─────────────────────────────────────────
    print_log("\n[5/5] Generating Visualizations...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 1. Confusion Matrix
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=EMOTIONS, yticklabels=EMOTIONS,
        ax=axes[0], cbar=False
    )
    axes[0].set_title(f"MELD Test Confusion Matrix\nAcc={test_acc*100:.1f}% | Weighted F1={test_wf1*100:.1f}%", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")
    axes[0].tick_params(axis="x", rotation=45)
    
    # 2. Training Curves
    all_tr_acc = [h["train_acc"] * 100 for h in history]
    all_vl_acc = [h["val_acc"] * 100 for h in history]
    all_vl_f1  = [h["val_f1"] * 100 for h in history]
    epochs_x   = list(range(1, len(history) + 1))
    
    axes[1].plot(epochs_x, all_tr_acc, "b-o", markersize=4, label="Train Acc (%)")
    axes[1].plot(epochs_x, all_vl_acc, "g-s", markersize=4, label="Val Acc (%)")
    axes[1].plot(epochs_x, all_vl_f1,  "r-^", markersize=4, label="Val F1 (%)")
    axes[1].axvline(x=STAGE1_EPOCHS + 0.5, color="gray", linestyle="--", label="Stage 1 -> 2")
    axes[1].set_title("Training & Validation Progress", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Total Epoch")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = cfg.OUTPUTS_DIR / "confusion_matrix.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print_log(f"  ✓ Plots saved -> {plot_path}")
    
    print_log("\n" + "=" * 60)
    print_log("  🎉 ALL DONE! Training & Evaluation Completed Successfully.")
    print_log("=" * 60)

if __name__ == "__main__":
    main()
