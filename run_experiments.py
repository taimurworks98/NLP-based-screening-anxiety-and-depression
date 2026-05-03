from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def save_confusion_matrix(path: Path, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"]).to_csv(path)


def load_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    reddit_path = DATASET_DIR / "reddit_mental_health" / "data_to_be_cleansed.csv"
    students_path = DATASET_DIR / "students_anxiety_depression" / "dataset.csv"

    reddit = pd.read_csv(reddit_path)
    students = pd.read_csv(students_path)

    reddit["text"] = (reddit["title"].fillna("") + " " + reddit["text"].fillna("")).str.strip()
    reddit["target"] = pd.to_numeric(reddit["target"], errors="coerce")
    reddit = reddit.dropna(subset=["target"])
    # Convert original multi-class target to binary risk label:
    # 0 -> control, 1-4 -> risk-related mental health classes.
    reddit["label"] = (reddit["target"].astype(int) > 0).astype(int)
    reddit = reddit[["text", "label"]].dropna()

    students["text"] = students["text"].fillna("").astype(str)
    students["label"] = pd.to_numeric(students["label"], errors="coerce")
    students = students.dropna(subset=["label"])
    students["label"] = students["label"].astype(int)
    students = students[["text", "label"]].dropna()

    return reddit, students


def train_eval_logreg(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_name: str,
    prefix: str,
) -> Dict[str, float]:
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)
    X_train = vec.fit_transform(train_df["text"].values)
    y_train = train_df["label"].values
    X_test = vec.transform(test_df["text"].values)
    y_test = test_df["label"].values

    clf = LogisticRegression(max_iter=1200, class_weight="balanced", n_jobs=-1)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)

    m = compute_metrics(y_test, pred)
    m["model"] = "logreg"
    m["evaluation"] = test_name
    save_confusion_matrix(RESULTS_DIR / f"{prefix}_logreg_{test_name}_cm.csv", y_test, pred)
    return m


class TextSeqDataset(Dataset):
    def __init__(self, texts: List[List[int]], labels: List[int]):
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return torch.tensor(self.texts[idx], dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        emb = self.embedding(x)
        _, (h_n, _) = self.lstm(emb)
        h = self.dropout(h_n[-1])
        return self.fc(h)


def build_vocab(texts: List[str], vocab_size: int = 20000) -> Dict[str, int]:
    freq: Dict[str, int] = {}
    for t in texts:
        for tok in t.split():
            tok = tok.strip().lower()
            if tok:
                freq[tok] = freq.get(tok, 0) + 1
    items = sorted(freq.items(), key=lambda x: x[1], reverse=True)[: vocab_size - 2]
    vocab = {"<pad>": 0, "<unk>": 1}
    for i, (tok, _) in enumerate(items, start=2):
        vocab[tok] = i
    return vocab


def encode_text(text: str, vocab: Dict[str, int], max_len: int = 80) -> List[int]:
    toks = [vocab.get(tok.lower(), 1) for tok in text.split()]
    toks = toks[:max_len]
    if len(toks) < max_len:
        toks += [0] * (max_len - len(toks))
    return toks


def train_eval_lstm(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_name: str,
    prefix: str,
) -> Dict[str, float]:
    vocab = build_vocab(train_df["text"].tolist(), vocab_size=12000)
    x_train = [encode_text(t, vocab) for t in train_df["text"].tolist()]
    y_train = train_df["label"].astype(int).tolist()
    x_test = [encode_text(t, vocab) for t in test_df["text"].tolist()]
    y_test = np.array(test_df["label"].astype(int).tolist())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMClassifier(vocab_size=len(vocab)).to(device)

    train_loader = DataLoader(TextSeqDataset(x_train, y_train), batch_size=64, shuffle=True)
    test_loader = DataLoader(TextSeqDataset(x_test, y_test.tolist()), batch_size=128, shuffle=False)

    cls_weights = torch.tensor(
        [1.0 / max(1, y_train.count(0)), 1.0 / max(1, y_train.count(1))],
        dtype=torch.float32,
        device=device,
    )
    cls_weights = cls_weights / cls_weights.sum()
    loss_fn = nn.CrossEntropyLoss(weight=cls_weights)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for _ in range(3):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(device)
            out = model(xb)
            preds.extend(torch.argmax(out, dim=1).cpu().numpy().tolist())

    pred = np.array(preds)
    m = compute_metrics(y_test, pred)
    m["model"] = "lstm"
    m["evaluation"] = test_name
    save_confusion_matrix(RESULTS_DIR / f"{prefix}_lstm_{test_name}_cm.csv", y_test, pred)
    return m


@dataclass
class HFDataset(Dataset):
    encodings: Dict[str, List[List[int]]]
    labels: List[int]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train_eval_bert(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_name: str,
    prefix: str,
) -> Dict[str, float]:
    # Tiny BERT-like checkpoint for faster local training.
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # Limit training size for feasibility on local CPU.
    train_cap = min(len(train_df), 3000)
    train_df = train_df.sample(n=train_cap, random_state=SEED).reset_index(drop=True)

    train_enc = tokenizer(
        train_df["text"].tolist(),
        truncation=True,
        padding=True,
        max_length=96,
    )
    test_enc = tokenizer(
        test_df["text"].tolist(),
        truncation=True,
        padding=True,
        max_length=96,
    )

    train_ds = HFDataset(train_enc, train_df["label"].astype(int).tolist())
    test_ds = HFDataset(test_enc, test_df["label"].astype(int).tolist())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)

    model.train()
    for _ in range(1):
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            out = model(**batch)
            out.loss.backward()
            opt.step()

    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.no_grad():
        for batch in test_loader:
            labels = batch["labels"].numpy().tolist()
            y_true.extend(labels)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            y_pred.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    m = compute_metrics(y_true_arr, y_pred_arr)
    m["model"] = "bert"
    m["evaluation"] = test_name
    save_confusion_matrix(RESULTS_DIR / f"{prefix}_bert_{test_name}_cm.csv", y_true_arr, y_pred_arr)
    return m


def run_direction(source_name: str, source_df: pd.DataFrame, target_name: str, target_df: pd.DataFrame) -> List[Dict[str, float]]:
    train_df, source_test = train_test_split(
        source_df, test_size=0.2, random_state=SEED, stratify=source_df["label"]
    )
    prefix = f"{source_name}_to_{target_name}"

    metrics_rows: List[Dict[str, float]] = []
    metrics_rows.append(train_eval_logreg(train_df, source_test, f"{source_name}_in_domain", prefix))
    metrics_rows.append(train_eval_logreg(train_df, target_df, f"{target_name}_cross_domain", prefix))

    metrics_rows.append(train_eval_lstm(train_df, source_test, f"{source_name}_in_domain", prefix))
    metrics_rows.append(train_eval_lstm(train_df, target_df, f"{target_name}_cross_domain", prefix))

    metrics_rows.append(train_eval_bert(train_df, source_test, f"{source_name}_in_domain", prefix))
    metrics_rows.append(train_eval_bert(train_df, target_df, f"{target_name}_cross_domain", prefix))
    return metrics_rows


def main() -> None:
    set_seed(SEED)
    reddit, students = load_datasets()

    rows: List[Dict[str, float]] = []
    rows.extend(run_direction("reddit", reddit, "students", students))
    rows.extend(run_direction("students", students, "reddit", reddit))

    results_df = pd.DataFrame(rows)
    results_df = results_df[
        ["model", "evaluation", "accuracy", "precision", "recall", "f1"]
    ].sort_values(by=["model", "evaluation"])

    csv_path = RESULTS_DIR / "metrics_summary.csv"
    json_path = RESULTS_DIR / "metrics_summary.json"
    results_df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("Saved metrics:", csv_path)
    print("Saved metrics json:", json_path)
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()

