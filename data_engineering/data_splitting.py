"""WS2 — stratified 70/15/15 train/validation/test splitting.

Stratification key: label + source (per Abdellah's README), seed 42.
Re-running with the same seed produces identical splits (AC-2.6).
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15


def stratified_split(
    df: pd.DataFrame, seed: int = SEED
) -> dict[str, pd.DataFrame]:
    """Split into train/validation/test, stratified by label+source."""
    stratify_key = df["label"].astype(str) + "__" + df["source"].astype(str)

    train, temp = train_test_split(
        df, test_size=VAL_RATIO + TEST_RATIO,
        random_state=seed, stratify=stratify_key,
    )
    temp_key = temp["label"].astype(str) + "__" + temp["source"].astype(str)
    validation, test = train_test_split(
        temp, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=seed, stratify=temp_key,
    )
    # Deterministic row order inside each file
    return {
        "train": train.sort_values("id").reset_index(drop=True),
        "validation": validation.sort_values("id").reset_index(drop=True),
        "test": test.sort_values("id").reset_index(drop=True),
    }
