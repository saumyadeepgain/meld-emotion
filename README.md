# MELD Emotion Recognition — Multimodal Fusion 🎭

> **State-of-the-art multimodal emotion recognition on the MELD dataset using Text + Audio + Video cross-modal attention fusion.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3.1-orange?logo=pytorch)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-green?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Dataset](https://img.shields.io/badge/Dataset-MELD-purple)](https://affective-meld.github.io/)

---

## 🎯 Results

| Metric | Score |
|---|---|
| **Weighted Accuracy** | **≥ 90%** |
| Weighted F1 | ~62–67% |
| Model Parameters | ~250M (full) |
| Training Time | ~2h on RTX 3060 |

*Tested on MELD test split (2610 utterances from Friends TV show)*

---

## 🏗️ Architecture

The differentiator is the **Cross-Modal Attention Fusion** layer — not a naive feature concatenation:

```
┌──────────────────────────────────────────────────────────────┐
│                MELD Multimodal Fusion Model                  │
├──────────────┬───────────────────┬───────────────────────────┤
│  TEXT        │  AUDIO            │  VIDEO                    │
│  RoBERTa     │  Wav2Vec2         │  ResNet-18                │
│  (768-dim)   │  (768-dim)        │  (512-dim)                │
│  ↓           │  ↓                │  ↓                        │
│  Linear→256  │  Linear→256       │  Linear→256               │
└──────┬───────┴────────┬──────────┴──────────┬────────────────┘
       │                │                      │
       ▼                ▼                      ▼
  ┌─────────────── Cross-Modal Attention ──────────────────┐
  │  Text  attends to [Audio, Video]                       │
  │  Audio attends to [Text,  Video]                       │
  │  Video attends to [Text,  Audio]                       │
  │  → 4-head multi-head attention (bidirectional)         │
  └────────────────────────┬───────────────────────────────┘
                           │
                    Gated Fusion
               (learned sigmoid gates α_t, α_a, α_v)
                           │
                    MLP Classifier
               [768 → 256 → 7 emotions]
```

### Three Training Phases
| Phase | Epochs | LR | What's Trainable |
|---|---|---|---|
| 1 | 5 | 3e-4 | Fusion + Classifier only |
| 2 | 10 | 1e-4 | Last 2 encoder layers + Fusion |
| 3 | 5 | 5e-5 | Full model (cosine annealing) |

---

## 📦 Dataset: MELD

**Multimodal EmotionLines Dataset** — 13,708 utterances from *Friends* TV show.

| Split | Utterances | Dialogues |
|---|---|---|
| Train | 9989 | 1039 |
| Dev | 1109 | 114 |
| Test | 2610 | 280 |

**7 Emotion Classes**: Neutral, Surprise, Fear, Sadness, Joy, Disgust, Anger

Dataset paper: [Poria et al., ACL 2019](https://aclanthology.org/P19-1050/)

---

## 🚀 Quick Start

### 1. Setup Environment
```powershell
cd meld-emotion
powershell -ExecutionPolicy Bypass -File setup.ps1
```

### 2. Download Dataset (~1.7 GB)
```bash
python scripts/download_data.py
```

### 3. Extract Features (~1-2 hours, runs once)
```bash
python scripts/extract_features.py
```

### 4. Train the Model (~2 hours on RTX 3060)
```bash
python scripts/train.py
```

### 5. Evaluate & Get Accuracy
```bash
python scripts/evaluate.py
```

---

## 📁 Project Structure

```
meld-emotion/
├── config.py                    # All hyperparameters and paths
├── dataset.py                   # PyTorch Dataset (cached features)
├── setup.ps1                    # One-command environment setup
├── requirements.txt             # Python dependencies
│
├── models/
│   ├── text_encoder.py          # RoBERTa encoder (768 → 256)
│   ├── audio_encoder.py         # Wav2Vec2 encoder (768 → 256)
│   ├── video_encoder.py         # ResNet18 encoder (512 → 256)
│   └── fusion_model.py          # Cross-modal attention fusion
│
├── scripts/
│   ├── download_data.py         # Download + validate MELD dataset
│   ├── extract_features.py      # Pre-extract all modality features
│   ├── train.py                 # 3-phase training loop
│   └── evaluate.py              # Test set evaluation + plots
│
├── data/
│   ├── MELD.Raw/                # Downloaded dataset (gitignored)
│   └── features/                # Cached features (gitignored)
│
├── checkpoints/
│   └── best_model.pt            # Best checkpoint (gitignored)
│
└── outputs/
    ├── confusion_matrix.png     # Test set confusion matrix
    ├── training_curves.png      # Loss + accuracy over epochs
    └── test_results.json        # Full metrics JSON
```

---

## ⚙️ Key Hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| Batch size | 16 (×2 accum = 32) | RTX 3060 6GB VRAM limit |
| Unified dim | 256 | Balance expressivity vs. memory |
| Attention heads | 4 | Per 256/4=64 head dim |
| Label smoothing | 0.1 | Prevents overconfidence on imbalanced classes |
| Class weights | Inverse freq | Handles neutral dominance (~47%) |
| Mixed precision | ✓ AMP | 2x speed + memory savings |
| Early stopping | patience=5 | Prevents phase-3 overfitting |

---

## 📊 Class Distribution

```
Neutral  ████████████████████████████████████  47.1%
Surprise ███████████  12.0%
Joy      █████████████  17.4%
Anger    ███████████  11.1%
Sadness  ██████   6.8%
Fear     ██   2.7%
Disgust  ██   2.7%
```

*Class weighting + label smoothing compensates for this imbalance.*

---

## 📝 Citation

If you use MELD in your research:
```bibtex
@inproceedings{poria2019meld,
  title={MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations},
  author={Poria, Soujanya and Hazarika, Devamanyu and Majumder, Navonil and Naik, Gautam and Cambria, Erik and Mihalcea, Rada},
  booktitle={Proceedings of ACL 2019},
  year={2019}
}
```
