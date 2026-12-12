"""WS2 Data Engineering — schema definition and validation.

Owner: Salah Malih
Input (H1 from Abdellah): data/selected_dataset.csv
Standard schema: id, context, response, label, label_text, source
Label mapping (agreed, used by both models): 0 = non_contradiction, 1 = contradiction.
"""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = ["id", "context", "response", "label", "label_text", "source"]
LABEL_MAPPING = {0: "non_contradiction", 1: "contradiction"}
TEXT_COLUMNS = ["context", "response"]


class DataValidationError(ValueError):
    """Raised when the dataset does not match the standard schema."""


def validate_dataframe(df: pd.DataFrame, name: str = "dataset") -> dict:
    """Validate one dataframe against the standard schema. Returns a report."""
    errors: list[str] = []

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"missing columns: {missing_cols}")
        raise DataValidationError(f"{name}: " + "; ".join(errors))

    if df["id"].duplicated().any():
        errors.append(f"{int(df['id'].duplicated().sum())} duplicated ids")

    for col in REQUIRED_COLUMNS:
        n_missing = int(df[col].isna().sum())
        if n_missing:
            errors.append(f"{col}: {n_missing} missing values")

    for col in TEXT_COLUMNS:
        empty = int((df[col].astype(str).str.strip() == "").sum())
        if empty:
            errors.append(f"{col}: {empty} empty texts")

    labels = set(df["label"].dropna().unique().tolist())
    if not labels.issubset(set(LABEL_MAPPING)):
        errors.append(f"unexpected labels: {sorted(labels)} (expected 0/1)")

    # label and label_text must agree with the single agreed mapping
    expected_text = df["label"].map(LABEL_MAPPING)
    mismatch = int((expected_text != df["label_text"]).sum())
    if mismatch:
        errors.append(f"{mismatch} rows where label_text != mapping(label)")

    report = {
        "name": name,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "label_distribution": {
            str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()
        },
        "source_distribution": {
            str(k): int(v) for k, v in df["source"].value_counts().items()
        },
        "errors": errors,
        "valid": not errors,
    }
    if errors:
        raise DataValidationError(f"{name}: " + "; ".join(errors))
    return report


def check_no_overlap(splits: dict[str, pd.DataFrame]) -> dict:
    """AC-2.2: automated proof of zero id overlap between splits."""
    names = list(splits)
    overlaps = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = set(splits[a]["id"]) & set(splits[b]["id"])
            overlaps[f"{a}∩{b}"] = len(inter)
    total = sum(len(df) for df in splits.values())
    unique = len(set().union(*[set(df["id"]) for df in splits.values()]))
    result = {"overlaps": overlaps, "total_rows": total, "unique_ids": unique}
    if any(overlaps.values()) or total != unique:
        raise DataValidationError(f"split overlap detected: {result}")
    return result
