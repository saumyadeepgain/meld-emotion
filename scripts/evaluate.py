"""
scripts/evaluate.py
Comprehensive evaluation of the trained MELD model on the test set.

Outputs:
  - Per-class accuracy, precision, recall, F1
  - Weighted accuracy (the primary metric)
  - Confusion matrix heatmap → outputs/confusion_matrix.png
  - Training curves plot   → outputs/training_curves.png
  - Full results JSON      → outputs/test_results.json

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --checkpoint checkpoints/best_model.pt
    python scripts/evaluate.py --split dev      # evaluate on dev set
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.cuda.amp import autocast

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg
from dataset import get_dataloader, get_class_weights
from models import MultimodalFusionModel

# ─── Styling ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#e6edf3",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#e6edf3",
    "grid.color":       "#21262d",
    "font.family":      "monospace",
})

EMOTION_COLORS = {
    "neutral":  "#58a6ff",
    "surprise": "#f78166",
    "fear":     "#d2a8ff",
    "sadness":  "#79c0ff",
    "joy":      "#56d364",
    "disgust":  "#e3b341",
    "anger":    "#ff7b72",
}


@torch.no_grad()
def run_inference(
    model: MultimodalFusionModel,
    loader,
    device: torch.device,
) -> tuple[list, list, list]:
    """Run model on loader, return (all_preds, all_labels, all_logits)."""
    model.eval()
    all_preds, all_labels, all_logits = [], [], []

    for batch in loader:
        text  = batch["text"].to(device)
        audio = batch["audio"].to(device)
        video = batch["video"].to(device)
        labels = batch["label"].to(device)

        with autocast(enabled=cfg.USE_AMP):
            logits = model(
                input_ids=None, attention_mask=None, audio_values=None,
                text_embed=text, audio_embed=audio, video_embed=video,
            )

        preds = logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
        all_logits.extend(logits.cpu().numpy().tolist())

    return all_preds, all_labels, all_logits


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    save_path: Path,
):
    """Plot and save a styled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(10, 8))

    # Normalize CM
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    sns.heatmap(
        cm_norm,
        annot=cm,        # show raw counts
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        linecolor="#21262d",
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_xlabel("Predicted Emotion", fontsize=12, labelpad=10)
    ax.set_ylabel("True Emotion",      fontsize=12, labelpad=10)
    ax.set_title("Confusion Matrix — MELD Test Set", fontsize=14, pad=15, color="#e6edf3")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Confusion matrix → {save_path}")


def plot_training_curves(history: list, save_path: Path):
    """Plot training and validation loss/accuracy over epochs."""
    if not history:
        return

    epochs = list(range(1, len(history) + 1))
    train_loss = [h["train_loss"] for h in history]
    val_loss   = [h["val_loss"]   for h in history]
    train_acc  = [h["train_acc"]  * 100 for h in history]
    val_acc    = [h["val_acc"]    * 100 for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, train_loss, color="#58a6ff", linewidth=2, label="Train Loss")
    ax1.plot(epochs, val_loss,   color="#f78166", linewidth=2, label="Val Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curves"); ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_acc, color="#58a6ff", linewidth=2, label="Train Acc")
    ax2.plot(epochs, val_acc,   color="#56d364", linewidth=2, label="Val Acc")
    ax2.axhline(y=90, color="#e3b341", linestyle="--", alpha=0.7, label="90% target")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy Curves"); ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("MELD Multimodal Emotion Recognition — Training History",
                 fontsize=13, y=1.02, color="#e6edf3")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Training curves → {save_path}")


def print_results_table(
    preds: list, labels: list, emotion_names: list[str]
) -> dict:
    """Print formatted per-class and aggregate metrics."""
    report = classification_report(
        labels, preds,
        target_names=emotion_names,
        output_dict=True,
        zero_division=0,
    )

    weighted_acc = accuracy_score(labels, preds)
    weighted_f1  = f1_score(labels, preds, average="weighted", zero_division=0)

    print("\n" + "=" * 70)
    print("  MELD TEST SET RESULTS")
    print("=" * 70)
    print(f"\n  {'Emotion':<12} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>10}")
    print(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*8} {'-'*10}")

    for emotion in emotion_names:
        r = report.get(emotion, {})
        print(
            f"  {emotion:<12} "
            f"{r.get('precision', 0)*100:>9.1f}% "
            f"{r.get('recall', 0)*100:>7.1f}% "
            f"{r.get('f1-score', 0)*100:>7.1f}% "
            f"{r.get('support', 0):>10}"
        )

    print(f"\n  {'─'*60}")
    print(f"  Weighted Accuracy: {weighted_acc*100:.2f}%")
    print(f"  Weighted F1:       {weighted_f1*100:.2f}%")
    print("=" * 70)

    if weighted_acc >= 0.90:
        print("\n  🎉 TARGET ACHIEVED: Weighted Accuracy ≥ 90%! 🎉")
    else:
        gap = (0.90 - weighted_acc) * 100
        print(f"\n  📈 {gap:.2f}% below 90% target — consider more epochs or tuning.")

    return {
        "weighted_accuracy": round(weighted_acc * 100, 2),
        "weighted_f1":       round(weighted_f1 * 100, 2),
        "per_class":         {e: report.get(e, {}) for e in emotion_names},
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate MELD Multimodal Model")
    parser.add_argument("--checkpoint", type=str,
                        default=str(cfg.CHECKPOINTS_DIR / "best_model.pt"))
    parser.add_argument("--split", type=str, default="test", choices=["dev", "test"])
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"✗ Checkpoint not found: {ckpt_path}")
        print("  Run: python scripts/train.py first.")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  MELD Evaluation | Split: {args.split.upper()}")
    print(f"  Checkpoint: {ckpt_path.name}")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    # ── Load model ────────────────────────────────────────────────────────
    print("\n🧠 Loading model...")
    model = MultimodalFusionModel(freeze_encoders=False).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    val_acc = ckpt.get("val_acc", 0.0)
    history = ckpt.get("history", [])
    print(f"  ✓ Checkpoint val_acc={val_acc*100:.2f}%  (Phase {ckpt.get('phase','?')} Ep {ckpt.get('epoch','?')})")

    # ── Run inference ─────────────────────────────────────────────────────
    print(f"\n⚡ Running inference on {args.split}...")
    loader = get_dataloader(args.split, shuffle=False)
    preds, labels, logits = run_inference(model, loader, device)

    # ── Metrics ───────────────────────────────────────────────────────────
    results = print_results_table(preds, labels, cfg.EMOTIONS)

    # ── Confusion matrix ──────────────────────────────────────────────────
    print("\n📊 Generating plots...")
    cm = confusion_matrix(labels, preds)
    plot_confusion_matrix(
        cm, cfg.EMOTIONS,
        cfg.OUTPUTS_DIR / "confusion_matrix.png"
    )

    # ── Training curves ───────────────────────────────────────────────────
    if history:
        plot_training_curves(history, cfg.OUTPUTS_DIR / "training_curves.png")

    # ── Save results JSON ─────────────────────────────────────────────────
    results_path = cfg.OUTPUTS_DIR / "test_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  ✓ Results JSON → {results_path}")

    print(f"\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
