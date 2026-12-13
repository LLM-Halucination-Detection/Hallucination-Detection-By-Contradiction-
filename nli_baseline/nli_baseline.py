import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer
)

from tqdm import tqdm
MODEL_NAME = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

SEED = 42
BATCH_SIZE = 16
MAX_LENGTH = 256
THRESHOLD = 0.5
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data_engineering"
RESULTS_DIR = SCRIPT_DIR / "results"

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_dataset(path):
    df = pd.read_csv(path, dtype={"id": str})
    required = [
        "id",
        "context",
        "response",
        "label",
        "source"
    ]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df.empty:
        raise ValueError("Empty dataset")
    if df[required].isna().any().any():
        raise ValueError("Dataset contains missing values")
    if not df["label"].isin([0, 1]).all():
        raise ValueError("Labels must be 0 or 1")
    if df["id"].duplicated().any():
        raise ValueError("Duplicate IDs detected")
    for col in ["context", "response"]:
        if df[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty text in {col}")

    return df[required]
def load_model(model_name, device):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name
    )

    model.to(device)
    model.eval()

    label2id = {
        label.lower(): int(idx)
        for idx, label in model.config.id2label.items()
    }

    if "contradiction" not in label2id:
        raise ValueError(
            "Model does not support contradiction detection"
        )

    contradiction_id = label2id["contradiction"]

    return tokenizer, model, contradiction_id

@torch.inference_mode()
def predict(
    df,
    tokenizer,
    model,
    contradiction_id,
    device,
    batch_size,
    max_length
):

    rows = []
    for start in tqdm(
        range(0, len(df), batch_size),
        desc="Binary contradiction detection",
        unit="batch"
    ):

        batch = df.iloc[start:start + batch_size]

        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()

        inputs = tokenizer(
            batch["context"].tolist(),
            batch["response"].tolist(),
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt"
        ).to(device)

        logits = model(**inputs).logits

        probabilities = torch.softmax(
            logits,
            dim=-1
        ).cpu()

        if device.type == "cuda":
            torch.cuda.synchronize()

        latency_ms = (
            (time.perf_counter() - t0)
            * 1000 / len(batch)
        )

        for (_, row), p in zip(
            batch.iterrows(),
            probabilities
        ):

            p_contradiction = float(
                p[contradiction_id]
            )

            p_non_contradiction = (
                1.0 - p_contradiction
            )

            rows.append({

                "id": row["id"],

                "source": row["source"],

                "label": int(row["label"]),

                "p_contradiction": p_contradiction,

                "p_non_contradiction": p_non_contradiction,

                "latency_ms": round(latency_ms, 2)

            })

    return pd.DataFrame(rows)


# ==========================================
# 6. THRESHOLD OPTIMIZATION
# ==========================================

def tune_threshold(pred):

    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in np.arange(0.05, 1.0, 0.05):

        predictions = (
            pred["p_contradiction"] >= threshold
        ).astype(int)

        score = f1_score(
            pred["label"],
            predictions,
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score
            best_threshold = threshold

    print(
        f"Best validation threshold: "
        f"{best_threshold:.2f} | F1: {best_f1:.4f}"
    )

    return round(float(best_threshold), 2)


# ==========================================
# 7. BINARY EVALUATION
# ==========================================

def calculate_metrics(df):

    y_true = df["label"]
    y_pred = df["pred_binary"]

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) else None

    return {

        "total_samples": len(df),

        "accuracy": round(
            accuracy_score(y_true, y_pred), 4
        ),

        "precision": round(
            precision_score(
                y_true, y_pred, zero_division=0
            ), 4
        ),

        "recall": round(
            recall_score(
                y_true, y_pred, zero_division=0
            ), 4
        ),

        "f1_score": round(
            f1_score(
                y_true, y_pred, zero_division=0
            ), 4
        ),

        "false_positive_rate": (
            round(float(fpr), 4)
            if fpr is not None else None
        ),

        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp)
        },

        "mean_latency_ms": round(
            float(df["latency_ms"].mean()), 2
        )

    }


def main():

    parser = argparse.ArgumentParser(
        description="Binary contradiction detection using DeBERTa"
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="test"
    )

    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)

    parser.add_argument(
        "--model",
        default=MODEL_NAME
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD
    )

    parser.add_argument(
        "--tune-threshold",
        action="store_true"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=MAX_LENGTH
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED
    )

    args = parser.parse_args()

    # Validate arguments

    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1")

    if args.batch_size <= 0 or args.max_length <= 0:
        parser.error("Batch size and max length must be positive")

    # Prevent test data leakage

    if args.tune_threshold and (
        args.split != "validation" or args.input is not None
    ):
        parser.error(
            "Threshold tuning is allowed only "
            "on the frozen validation split."
        )

    set_seed(args.seed)

    # Dataset path

    input_path = (
        Path(args.input)
        if args.input
        else DATA_DIR / f"{args.split}.csv"
    )

    # Output path

    output_path = (
        Path(args.output)
        if args.output
        else RESULTS_DIR / f"{args.split}_predictions.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load dataset

    df = load_dataset(input_path)

    # Select device

    if args.device == "auto":

        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

    else:

        device = torch.device(args.device)

    print(f"Model: {args.model}")
    print(f"Device: {device}")
    print(f"Dataset: {input_path}")
    print(f"Samples: {len(df)}")

    # Load pretrained DeBERTa

    tokenizer, model, contradiction_id = load_model(
        args.model,
        device
    )

    # Run inference

    pred = predict(
        df,
        tokenizer,
        model,
        contradiction_id,
        device,
        args.batch_size,
        args.max_length
    )

    threshold = (
        tune_threshold(pred)
        if args.tune_threshold
        else args.threshold
    )

    pred["pred_binary"] = (
        pred["p_contradiction"] >= threshold
    ).astype(int)

    pred.to_csv(output_path, index=False)
    summary = {

        "model": args.model,

        "language": "english",

        "task": "binary_contradiction_detection",

        "classes": {
            "0": "non_contradiction",
            "1": "contradiction"
        },

        "input": str(input_path),

        "split": None if args.input else args.split,

        "threshold": threshold,

        "threshold_tuned_on_validation": args.tune_threshold,

        "seed": args.seed,

        "device": str(device),

        "batch_size": args.batch_size,

        "max_length": args.max_length,

        "test_metrics": calculate_metrics(pred)
    }

    summary_path = output_path.with_name(
        output_path.stem + "_summary.json"
    )

    with open(summary_path, "w", encoding="utf-8") as f:

        json.dump(summary, f, indent=4)

    print(json.dumps(summary, indent=4))

    print(f"Predictions saved: {output_path}")
    print(f"Metrics saved: {summary_path}")


if __name__ == "__main__":
    main()