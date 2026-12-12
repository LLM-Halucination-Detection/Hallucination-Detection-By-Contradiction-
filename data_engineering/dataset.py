"""WS2 — PyTorch Dataset + MiniLM tokenization compatibility (AC-2.4).

Tokenization pairs (context, response) exactly as WS3/WS4 will consume
them: tokenizer(context, response, truncation=True, max_length=256).
"""
from __future__ import annotations

import pandas as pd

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # allows validation/splitting without torch installed
    torch = None
    Dataset = object

MODEL_NAME = "microsoft/MiniLM-L12-H384-uncased"
MAX_LENGTH = 256


class ContradictionDataset(Dataset):
    """Context-response pairs with binary labels for contradiction detection."""

    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = MAX_LENGTH):
        if torch is None:
            raise ImportError("PyTorch is required for ContradictionDataset")
        self.contexts = df["context"].astype(str).tolist()
        self.responses = df["response"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(
            self.contexts[idx],
            self.responses[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def check_tokenization(df: pd.DataFrame, tokenizer=None,
                       max_length: int = MAX_LENGTH) -> dict:
    """AC-2.4: prove the full dataset tokenizes with MiniLM, no errors."""
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    lengths, errors = [], 0
    for context, response in zip(df["context"], df["response"]):
        try:
            ids = tokenizer(str(context), str(response),
                            truncation=True, max_length=max_length)["input_ids"]
            lengths.append(len(ids))
        except Exception:
            errors += 1
    if errors:
        raise ValueError(f"{errors} rows failed MiniLM tokenization")
    return {
        "rows_tokenized": len(lengths),
        "errors": errors,
        "max_token_length": max(lengths) if lengths else 0,
        "truncated_at_256": sum(1 for n in lengths if n == max_length),
    }
