"""WS2 — loading entry points shared by MiniLM (WS3) and NLI baseline (WS4).

Both models read the exact same files through this module, so the test
examples are identical for both (AC-2.5, handover H2).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from data_validation import validate_dataframe

DEFAULT_DIR = Path(__file__).resolve().parent
SPLIT_FILES = {
    "train": "train.csv",
    "validation": "validation.csv",
    "test": "test.csv",
}


def load_split(split: str, data_dir: str | Path = DEFAULT_DIR) -> pd.DataFrame:
    if split not in SPLIT_FILES:
        raise ValueError(f"unknown split {split!r}, expected {list(SPLIT_FILES)}")
    df = pd.read_csv(Path(data_dir) / SPLIT_FILES[split])
    validate_dataframe(df, name=split)
    return df


def load_all_splits(
    data_dir: str | Path = DEFAULT_DIR,
) -> dict[str, pd.DataFrame]:
    return {name: load_split(name, data_dir) for name in SPLIT_FILES}


def load_selected_dataset(path: str | Path) -> pd.DataFrame:
    """Load Abdellah's H1 file and validate it against the schema."""
    df = pd.read_csv(path)
    validate_dataframe(df, name="selected_dataset")
    return df
