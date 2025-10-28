"""
scripts/train.py
3-Phase training loop for MELD Multimodal Emotion Recognition.

Phase 1 (5 ep):  All encoders frozen → train fusion + classifier only
Phase 2 (10 ep): Unfreeze last 2 encoder layers → lower LR
Phase 3 (5 ep):  Full fine-tune with cosine annealing + early stopping

Usage:
    python scripts/train.py
    python scripts/train.py --smoke-test        # 1-batch sanity check
    python scripts/train.py --phase 2           # resume from phase 2
    python scripts/train.py --resume checkpoints/best_model.pt
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg
from dataset import get_dataloader, get_class_weights
from models import MultimodalFusionModel

# ─── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int = cfg.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─── Loss: Label-smoothed class-weighted CrossEntropy ─────────────────────────

class SmoothedWeightedCrossEntropy(nn.Module):
    def __init__(self, class_weights: torch.Tensor, smoothing: float = cfg.LABEL_SMOOTHING):
        super().__init__()
        self.smoothing = smoothing
        self.register_buffer("weights", class_weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        n_classes = logits.size(-1)
        # Compute log-softmax
        log_probs = torch.log_softmax(logits, dim=-1)

        # Label-smoothed targets
        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.smoothing / (n_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        # Weighted NLL
        loss = -(smooth_targets * log_probs).sum(dim=-1)  # [B]
        # Apply class weights
        sample_weights = self.weights[targets]            # [B]
        return (loss * sample_weights).mean()


# ─── Metrics ─────────────────────────────────────────────────────────────────

def compute_metrics(logits: torch.Tensor, labels: torch.Tensor):
    """Returns (accuracy, per-class correct counts, per-class totals)."""
    preds = logits.argmax(dim=-1)
    correct = (preds == labels).sum().item()
    total = len(labels)
    return correct, total, preds.cpu().numpy(), labels.cpu().numpy()


# ─── Training step ────────────────────────────────────────────────────────────

def train_one_epoch(
    model: MultimodalFusionModel,
    loader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    scaler: GradScaler,
    device: torch.device,
    grad_accum: int = cfg.GRADIENT_ACCUM,
    max_grad_norm: float = cfg.MAX_GRAD_NORM,
    smoke_test: bool = False,
) -> dict:
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        text  = batch["text"].to(device)
        audio = batch["audio"].to(device)
        video = batch["video"].to(device)
        labels = batch["label"].to(device)

        with autocast(enabled=cfg.USE_AMP):
            logits = model(
                input_ids=None,
                attention_mask=None,
                audio_values=None,
                text_embed=text,
                audio_embed=audio,
                video_embed=video,
            )
            loss = criterion(logits, labels)
            loss = loss / grad_accum

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        correct, n, _, _ = compute_metrics(logits.detach(), labels)
        total_loss += loss.item() * grad_accum * n
        total_correct += correct
        total_samples += n

        if smoke_test:
            break

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }


# ─── Validation step ──────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model: MultimodalFusionModel,
    loader,
    criterion: nn.Module,
    device: torch.device,
    smoke_test: bool = False,
) -> dict:
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    all_preds, all_labels = [], []

    for step, batch in enumerate(loader):
        text  = batch["text"].to(device)
        audio = batch["audio"].to(device)
        video = batch["video"].to(device)
        labels = batch["label"].to(device)

        with autocast(enabled=cfg.USE_AMP):
            logits = model(
                input_ids=None,
                attention_mask=None,
                audio_values=None,
                text_embed=text,
                audio_embed=audio,
                video_embed=video,
            )
            loss = criterion(logits, labels)

        correct, n, preds, lbls = compute_metrics(logits, labels)
        total_loss += loss.item() * n
        total_correct += correct
        total_samples += n
        all_preds.extend(preds.tolist())
        all_labels.extend(lbls.tolist())

        if smoke_test:
            break

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "preds": all_preds,
        "labels": all_labels,
    }


# ─── Phase training ───────────────────────────────────────────────────────────

def get_optimizer_for_phase(model: MultimodalFusionModel, phase: int) -> optim.AdamW:
    lr_map = {1: cfg.PHASE1_LR, 2: cfg.PHASE2_LR, 3: cfg.PHASE3_LR}
    lr = lr_map[phase]
    return optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=cfg.WEIGHT_DECAY,
    )


def get_scheduler(optimizer, n_epochs: int, n_steps_per_epoch: int):
    """Warmup + CosineAnnealingLR."""
    total_steps = n_epochs * n_steps_per_epoch
    warmup_steps = max(1, int(total_steps * cfg.WARMUP_RATIO))

    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6)
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


def run_phase(
    phase: int,
    model: MultimodalFusionModel,
    train_loader,
    dev_loader,
    device: torch.device,
    criterion: nn.Module,
    n_epochs: int,
    history: list,
    best_val_acc: float,
    patience_counter: int,
    smoke_test: bool = False,
) -> tuple[float, int]:
    """Run one training phase. Returns (best_val_acc, patience_counter)."""
    model.set_phase(phase)
    optimizer = get_optimizer_for_phase(model, phase)
    scheduler = get_scheduler(optimizer, n_epochs, len(train_loader))
    scaler = GradScaler(enabled=cfg.USE_AMP)

    print(f"\n{'─'*60}")
    print(f"  PHASE {phase} | {n_epochs} epochs | LR={optimizer.param_groups[0]['lr']:.1e}")
    print(f"{'─'*60}")

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device,
            smoke_test=smoke_test
        )
        scheduler.step()

        val_metrics = evaluate(model, dev_loader, criterion, device, smoke_test=smoke_test)
        elapsed = time.time() - t0

        record = {
            "phase": phase, "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc":  train_metrics["accuracy"],
            "val_loss":   val_metrics["loss"],
            "val_acc":    val_metrics["accuracy"],
        }
        history.append(record)

        print(
            f"  Ep {epoch:02d}/{n_epochs} | "
            f"Train loss={train_metrics['loss']:.4f} acc={train_metrics['accuracy']*100:.2f}% | "
            f"Val loss={val_metrics['loss']:.4f} acc={val_metrics['accuracy']*100:.2f}% | "
            f"{elapsed:.1f}s"
        )

        # Early stopping + checkpoint
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            patience_counter = 0
            ckpt_path = cfg.CHECKPOINTS_DIR / "best_model.pt"
            torch.save({
                "epoch": epoch,
                "phase": phase,
                "model_state": model.state_dict(),
                "val_acc": best_val_acc,
                "history": history,
            }, ckpt_path)
            print(f"  💾 Saved best model (val_acc={best_val_acc*100:.2f}%) → {ckpt_path}")
        else:
            patience_counter += 1
            if patience_counter >= cfg.PATIENCE and phase == 3:
                print(f"  ⚡ Early stopping triggered (patience={cfg.PATIENCE})")
                break

        if smoke_test:
            break

    return best_val_acc, patience_counter


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train MELD Multimodal Emotion Recognition")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run 1 batch through all phases (sanity check)")
    parser.add_argument("--phase", type=int, default=1, choices=[1, 2, 3],
                        help="Start from this phase (use with --resume)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  MELD Multimodal Emotion Recognition — Training")
    print(f"  Device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU:    {torch.cuda.get_device_name(0)}")
        print(f"  VRAM:   {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"{'='*60}")

    # ── Data ──────────────────────────────────────────────────────────────
    print("\n📦 Loading datasets...")
    train_loader = get_dataloader("train", shuffle=True)
    dev_loader   = get_dataloader("dev",   shuffle=False)
    print(f"  Train batches: {len(train_loader)} | Dev batches: {len(dev_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────
    print("\n🧠 Building model...")
    model = MultimodalFusionModel(freeze_encoders=True).to(device)

    # ── Loss ──────────────────────────────────────────────────────────────
    class_weights = get_class_weights(device)
    criterion = SmoothedWeightedCrossEntropy(class_weights).to(device)

    # ── Resume ────────────────────────────────────────────────────────────
    history = []
    best_val_acc = 0.0
    start_phase = args.phase

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        best_val_acc = ckpt.get("val_acc", 0.0)
        history = ckpt.get("history", [])
        print(f"✓ Resumed from {args.resume} (val_acc={best_val_acc*100:.2f}%)")

    patience_counter = 0

    # ── Phase 1 ───────────────────────────────────────────────────────────
    if start_phase <= 1:
        best_val_acc, patience_counter = run_phase(
            phase=1, model=model,
            train_loader=train_loader, dev_loader=dev_loader,
            device=device, criterion=criterion,
            n_epochs=1 if args.smoke_test else cfg.PHASE1_EPOCHS,
            history=history, best_val_acc=best_val_acc,
            patience_counter=patience_counter, smoke_test=args.smoke_test,
        )

    # ── Phase 2 ───────────────────────────────────────────────────────────
    if start_phase <= 2:
        best_val_acc, patience_counter = run_phase(
            phase=2, model=model,
            train_loader=train_loader, dev_loader=dev_loader,
            device=device, criterion=criterion,
            n_epochs=1 if args.smoke_test else cfg.PHASE2_EPOCHS,
            history=history, best_val_acc=best_val_acc,
            patience_counter=0, smoke_test=args.smoke_test,
        )

    # ── Phase 3 ───────────────────────────────────────────────────────────
    if start_phase <= 3:
        best_val_acc, patience_counter = run_phase(
            phase=3, model=model,
            train_loader=train_loader, dev_loader=dev_loader,
            device=device, criterion=criterion,
            n_epochs=1 if args.smoke_test else cfg.PHASE3_EPOCHS,
            history=history, best_val_acc=best_val_acc,
            patience_counter=patience_counter, smoke_test=args.smoke_test,
        )

    # ── Save history ──────────────────────────────────────────────────────
    hist_path = cfg.OUTPUTS_DIR / "training_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n📊 Training history saved → {hist_path}")
    print(f"\n🏆 Best val accuracy: {best_val_acc*100:.2f}%")
    print(f"\n✅ Training complete! Run evaluate.py for test set results.")


if __name__ == "__main__":
    main()
