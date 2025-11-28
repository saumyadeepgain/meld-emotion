"""
dataset_context.py
Context-Aware Dialogue Dataset Builder for MELD.
Reconstructs conversational history turns (t-2, t-1, t) with speaker identifiers
and extracts both 7-class Emotion labels and 3-class Sentiment labels.
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg

EMOTION2ID = cfg.EMOTION2ID
ID2EMOTION = cfg.ID2EMOTION
EMOTIONS = cfg.EMOTIONS
NUM_CLASSES = cfg.NUM_CLASSES

SENTIMENT2ID = {"neutral": 0, "positive": 1, "negative": 2}
ID2SENTIMENT = {0: "neutral", 1: "positive", 2: "negative"}

def build_contextual_dialogues(csv_path, max_history=3):
    """
    Groups utterances by Dialogue_ID, sorts by Utterance_ID,
    and prepends up to `max_history` previous dialogue turns.
    
    Format:
    "[Speaker A]: Turn t-2 </s> [Speaker B]: Turn t-1 </s> [Speaker A]: Current Turn t"
    """
    df = pd.read_csv(csv_path)
    df["Emotion"] = df["Emotion"].str.lower().str.strip()
    df["Sentiment"] = df["Sentiment"].str.lower().str.strip()
    
    df["label_emotion"] = df["Emotion"].map(EMOTION2ID)
    df["label_sentiment"] = df["Sentiment"].map(SENTIMENT2ID)
    
    df = df.dropna(subset=["label_emotion", "label_sentiment"]).reset_index(drop=True)
    
    # Sort by Dialogue_ID and Utterance_ID
    if "Dialogue_ID" in df.columns and "Utterance_ID" in df.columns:
        df = df.sort_values(by=["Dialogue_ID", "Utterance_ID"]).reset_index(drop=True)
        
    contextual_texts = []
    emotion_labels = []
    sentiment_labels = []
    
    grouped = df.groupby("Dialogue_ID", sort=False)
    
    for _, group in grouped:
        history = []
        for _, row in group.iterrows():
            speaker = str(row.get("Speaker", "Speaker")).strip()
            utterance = str(row.get("Utterance", "")).strip()
            
            # Construct context with previous turns
            if len(history) == 0:
                full_text = f"[{speaker}]: {utterance}"
            else:
                context_str = " </s> ".join(history[-max_history:])
                full_text = f"{context_str} </s> [{speaker}]: {utterance}"
                
            contextual_texts.append(full_text)
            emotion_labels.append(int(row["label_emotion"]))
            sentiment_labels.append(int(row["label_sentiment"]))
            
            # Append current turn to history
            history.append(f"[{speaker}]: {utterance}")
            
    return contextual_texts, emotion_labels, sentiment_labels

def load_and_tokenize_context_split(csv_path, tokenizer, split_name, max_len=192, max_history=3):
    """
    Loads split, builds dialogue context strings, and tokenizes in-memory.
    """
    texts, emo_labels, sent_labels = build_contextual_dialogues(csv_path, max_history=max_history)
    t0 = time.time()
    enc = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt"
    )
    emo_tensor = torch.tensor(emo_labels, dtype=torch.long)
    sent_tensor = torch.tensor(sent_labels, dtype=torch.long)
    print(f"  [OK] Contextual {split_name} tokenized: {len(texts)} samples in {time.time()-t0:.2f}s | Shape: {enc['input_ids'].shape}")
    
    dataset = TensorDataset(enc["input_ids"], enc["attention_mask"], emo_tensor, sent_tensor)
    return dataset, emo_labels, sent_labels, texts

if __name__ == "__main__":
    from transformers import RobertaTokenizerFast
    tok = RobertaTokenizerFast.from_pretrained(cfg.TEXT_MODEL_NAME)
    ds, el, sl, tx = load_and_tokenize_context_split(cfg.DEV_CSV, tok, "dev")
    print("\nSample Contextual Input:")
    print(tx[1])
    print(f"Emotion: {ID2EMOTION[el[1]]} | Sentiment: {ID2SENTIMENT[sl[1]]}")
