"""
scripts/train_text_e2e.py
End-to-end RoBERTa fine-tuning for MELD emotion recognition.
No pre-extracted features needed - reads CSV and tokenizes on-the-fly.
Expected: val_acc ~60-70%, weighted F1 ~55-65%
"""
import sys, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizerFast, RobertaModel
from sklearn.metrics import classification_report, f1_score, accuracy_score
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg

# ── Config ─────────────────────────────────────────────────────────────────
EMOTIONS    = cfg.EMOTIONS
EMOTION2ID  = cfg.EMOTION2ID
NUM_CLASSES = cfg.NUM_CLASSES
SEED        = 42
BATCH_SIZE  = 16          # safe for 6GB VRAM with RoBERTa
ACCUM       = 2           # effective bs=32
MAX_LEN     = 128
LR_FROZEN   = 3e-4        # phase 1: only head
LR_FT       = 2e-5        # phase 2: full fine-tune
EPOCHS_P1   = 5           # head only
EPOCHS_P2   = 10          # full fine-tune
WARMUP_FRAC = 0.1
WD          = 0.01
MAX_NORM    = 1.0
PATIENCE    = 5
SMOOTHING   = 0.1
USE_AMP     = True

_counts = [4710,1205,268,683,1743,268,1109]
_tot = sum(_counts)
CLASS_W = [_tot/(NUM_CLASSES*c) for c in _counts]

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

# ── Dataset ─────────────────────────────────────────────────────────────────
class MELDTextDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_len=MAX_LEN):
        df = pd.read_csv(csv_path)
        df["Emotion"] = df["Emotion"].str.lower().str.strip()
        df["label"] = df["Emotion"].map(EMOTION2ID)
        df = df.dropna(subset=["label"]).reset_index(drop=True)
        self.texts  = df["Utterance"].fillna("").tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tok    = tokenizer
        self.max_len = max_len
        print(f"  Loaded {len(self.labels)} samples from {Path(csv_path).name}")

    def __len__(self): return len(self.labels)

    def __getitem__(self, i):
        enc = self.tok(
            self.texts[i], padding="max_length", truncation=True,
            max_length=self.max_len, return_tensors="pt"
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.labels[i], dtype=torch.long),
        }

# ── Model ────────────────────────────────────────────────────────────────────
class RoBERTaEmotionClassifier(nn.Module):
    def __init__(self, nc=NUM_CLASSES, dropout=0.3):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained(cfg.TEXT_MODEL_NAME)
        hidden = self.roberta.config.hidden_size  # 768
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(dropout/2),
            nn.Linear(256, nc),
        )
        # Start frozen
        for p in self.roberta.parameters():
            p.requires_grad = False
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  Model params: {total:,} total | {trainable:,} trainable")

    def unfreeze_last_n(self, n=4):
        for p in self.roberta.parameters(): p.requires_grad = False
        for layer in self.roberta.encoder.layer[-n:]:
            for p in layer.parameters(): p.requires_grad = True
        if self.roberta.pooler:
            for p in self.roberta.pooler.parameters(): p.requires_grad = True
        t = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  Unfroze last {n} layers: {t:,} trainable params")

    def forward(self, input_ids, attention_mask):
        out = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]   # [B, 768]
        return self.classifier(cls)

# ── Loss ────────────────────────────────────────────────────────────────────
class LabelSmoothedWCE(nn.Module):
    def __init__(self, w, s=SMOOTHING):
        super().__init__(); self.s=s; self.register_buffer("w", w)
    def forward(self, logits, targets):
        nc = logits.size(-1); lp = torch.log_softmax(logits, -1)
        with torch.no_grad():
            st = torch.full_like(lp, self.s/(nc-1))
            st.scatter_(1, targets.unsqueeze(1), 1.0-self.s)
        return ((-(st*lp).sum(-1)) * self.w[targets]).mean()

# ── Train/eval ───────────────────────────────────────────────────────────────
def train_epoch(model, loader, opt, crit, scaler, scheduler, device):
    model.train(); tl=tc=tn=0; opt.zero_grad()
    for step, b in enumerate(loader):
        ids = b["input_ids"].to(device)
        mask = b["attention_mask"].to(device)
        lbl = b["label"].to(device)
        with autocast(enabled=USE_AMP):
            logits = model(ids, mask)
            loss = crit(logits, lbl) / ACCUM
        scaler.scale(loss).backward()
        if (step+1)%ACCUM==0 or step+1==len(loader):
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM)
            scaler.step(opt); scaler.update(); opt.zero_grad()
            scheduler.step()
        p = logits.detach().argmax(-1)
        tc += (p==lbl).sum().item(); tn += len(lbl)
        tl += loss.item()*ACCUM*len(lbl)
    return {"loss": tl/tn, "acc": tc/tn}

@torch.no_grad()
def eval_model(model, loader, crit, device):
    model.eval(); tl=tc=tn=0; ap,al=[],[]
    for b in loader:
        ids = b["input_ids"].to(device)
        mask = b["attention_mask"].to(device)
        lbl = b["label"].to(device)
        with autocast(enabled=USE_AMP):
            logits = model(ids, mask); loss = crit(logits, lbl)
        p = logits.argmax(-1)
        tc += (p==lbl).sum().item(); tn += len(lbl)
        tl += loss.item()*len(lbl)
        ap.extend(p.cpu().tolist()); al.extend(lbl.cpu().tolist())
    return {"loss":tl/tn, "acc":tc/tn, "preds":ap, "labels":al}

def make_scheduler(opt, epochs, steps_per_epoch):
    total = epochs * steps_per_epoch // ACCUM
    warmup = max(1, int(total*WARMUP_FRAC))
    return SequentialLR(opt, [
        LinearLR(opt, 0.1, 1.0, warmup),
        CosineAnnealingLR(opt, total-warmup, 1e-7)
    ], [warmup])

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*55}")
    print(f"  MELD Text E2E Training | Device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*55}\n")

    print("[TOKENIZER] Loading RoBERTa tokenizer...")
    tok = RobertaTokenizerFast.from_pretrained(cfg.TEXT_MODEL_NAME)

    print("[DATA] Loading datasets...")
    tr_ds  = MELDTextDataset(cfg.TRAIN_CSV, tok)
    dev_ds = MELDTextDataset(cfg.DEV_CSV, tok)
    tst_ds = MELDTextDataset(cfg.TEST_CSV, tok)

    tr_dl  = DataLoader(tr_ds,  BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True, drop_last=True)
    dev_dl = DataLoader(dev_ds, BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    tst_dl = DataLoader(tst_ds, BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    print(f"  Train={len(tr_dl)} batches | Dev={len(dev_dl)} | Test={len(tst_dl)}")

    print("\n[MODEL] Building RoBERTa classifier...")
    model = RoBERTaEmotionClassifier().to(device)
    crit  = LabelSmoothedWCE(torch.tensor(CLASS_W, dtype=torch.float32).to(device)).to(device)

    history, best_val, pat, ckpt = [], 0., 0, cfg.CHECKPOINTS_DIR/"best_text_model.pt"

    # Phase 1: head only (frozen RoBERTa)
    print(f"\n{'='*55}\n  PHASE 1 | {EPOCHS_P1} epochs | LR={LR_FROZEN:.1e} | head only\n{'='*55}")
    opt = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_FROZEN, weight_decay=WD)
    sch = make_scheduler(opt, EPOCHS_P1, len(tr_dl))
    scaler = GradScaler(enabled=USE_AMP)
    for ep in range(1, EPOCHS_P1+1):
        t0 = time.time()
        tr = train_epoch(model, tr_dl, opt, crit, scaler, sch, device)
        vl = eval_model(model, dev_dl, crit, device)
        mark = ""
        if vl["acc"] > best_val:
            best_val = vl["acc"]; pat = 0
            torch.save({"ep":ep,"ph":1,"state":model.state_dict(),"val":best_val,"hist":history}, ckpt)
            mark = " ⭐"
        else: pat += 1
        history.append({"phase":1,"epoch":ep,"train_loss":tr["loss"],"train_acc":tr["acc"],"val_loss":vl["loss"],"val_acc":vl["acc"]})
        print(f"  Ep{ep:02d}/{EPOCHS_P1} | tr_loss={tr['loss']:.4f} tr_acc={tr['acc']*100:.1f}% | val_loss={vl['loss']:.4f} val_acc={vl['acc']*100:.1f}% | {time.time()-t0:.0f}s{mark}")

    # Phase 2: unfreeze last 4 layers
    print(f"\n{'='*55}\n  PHASE 2 | {EPOCHS_P2} epochs | LR={LR_FT:.1e} | last-4 layers\n{'='*55}")
    model.unfreeze_last_n(4)
    opt = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_FT, weight_decay=WD)
    sch = make_scheduler(opt, EPOCHS_P2, len(tr_dl))
    scaler = GradScaler(enabled=USE_AMP)
    pat = 0
    for ep in range(1, EPOCHS_P2+1):
        t0 = time.time()
        tr = train_epoch(model, tr_dl, opt, crit, scaler, sch, device)
        vl = eval_model(model, dev_dl, crit, device)
        mark = ""
        if vl["acc"] > best_val:
            best_val = vl["acc"]; pat = 0
            torch.save({"ep":ep,"ph":2,"state":model.state_dict(),"val":best_val,"hist":history}, ckpt)
            mark = " ⭐"
        else:
            pat += 1
            if pat >= PATIENCE: print(f"  Early stop!"); break
        history.append({"phase":2,"epoch":ep,"train_loss":tr["loss"],"train_acc":tr["acc"],"val_loss":vl["loss"],"val_acc":vl["acc"]})
        print(f"  Ep{ep:02d}/{EPOCHS_P2} | tr_loss={tr['loss']:.4f} tr_acc={tr['acc']*100:.1f}% | val_loss={vl['loss']:.4f} val_acc={vl['acc']*100:.1f}% | {time.time()-t0:.0f}s{mark}")

    # Save history
    with open(cfg.OUTPUTS_DIR/"training_history_text_e2e.json","w") as f:
        json.dump(history, f, indent=2)

    # Evaluate on test
    print(f"\n{'='*55}\n  TEST EVALUATION\n{'='*55}")
    ckpt_d = torch.load(ckpt, map_location=device)
    model.load_state_dict(ckpt_d["state"])
    res = eval_model(model, tst_dl, crit, device)
    preds = np.array(res["preds"]); lbls = np.array(res["labels"])
    tacc = accuracy_score(lbls, preds)
    twf1 = f1_score(lbls, preds, average="weighted")
    tmf1 = f1_score(lbls, preds, average="macro")
    print(f"  Accuracy  : {tacc*100:.2f}%")
    print(f"  F1 (w)    : {twf1*100:.2f}%")
    print(f"  F1 (macro): {tmf1*100:.2f}%")
    print(f"\n{classification_report(lbls, preds, target_names=EMOTIONS)}")

    with open(cfg.OUTPUTS_DIR/"test_results.json","w") as f:
        json.dump({"accuracy":float(tacc),"weighted_f1":float(twf1),"macro_f1":float(tmf1),"best_val":float(best_val)}, f, indent=2)
    print(f"\n[BEST] Best val acc: {best_val*100:.2f}%")
    print("[DONE] Text E2E training complete!")

if __name__ == "__main__":
    main()
