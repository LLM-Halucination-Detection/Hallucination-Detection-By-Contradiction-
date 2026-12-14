"""WS3 - Dataset: turn context/response pairs into MiniLM inputs."""
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from config import MAX_LENGTH

# data_engineering/ is next to minilm_training/, at the repo root
DATA_DIR = Path(__file__).resolve().parent.parent / "data_engineering"


def load_split(name: str) -> pd.DataFrame:
    """Load one WS2 split: 'train', 'validation' or 'test'."""
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    print(name, df.shape, df["label"].value_counts().to_dict())
    return df


class ContradictionDataset(Dataset):
    """One item = one context/response pair, tokenized."""

    def __init__(self, df: pd.DataFrame, tokenizer):
        self.contexts = df["context"].astype(str).tolist()
        self.responses = df["response"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.contexts[idx],
            self.responses[idx],
            truncation=True,
            max_length=MAX_LENGTH,
        )
        return {
            "input_ids": encoding["input_ids"],
            "token_type_ids": encoding["token_type_ids"],
            "attention_mask": encoding["attention_mask"],
            "labels": self.labels[idx],
        }


def collate_fn(batch, pad_token_id=0):
    """Pad every sequence in the batch to the longest one."""
    max_len = max(len(item["input_ids"]) for item in batch)

    def pad(values, pad_value):
        return values + [pad_value] * (max_len - len(values))

    return {
        "input_ids": torch.tensor(
            [pad(item["input_ids"], pad_token_id) for item in batch]),
        "token_type_ids": torch.tensor(
            [pad(item["token_type_ids"], 0) for item in batch]),
        "attention_mask": torch.tensor(
            [pad(item["attention_mask"], 0) for item in batch]),
        "labels": torch.tensor([item["labels"] for item in batch]),
    }