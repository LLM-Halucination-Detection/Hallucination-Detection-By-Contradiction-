import argparse
import json
import random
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
from nli_model import NLIModel, DEFAULT_MODEL

SEED = 42
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_LENGTH = 256
DEFAULT_THRESHOLD = 0.5

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data_engineering"
RESULTS_DIR = SCRIPT_DIR / "results"

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_dataset(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path, dtype={"id": str})

    required_columns = [
        "id",
        "context",
        "response",
        "label",
        "source"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.isnull().any().any():
        raise ValueError(
            "Dataset contains missing values."
        )

    if df["id"].duplicated().any():
        raise ValueError(
            "Dataset contains duplicate IDs."
        )

    labels = pd.to_numeric(
        df["label"],
        errors="raise"
    )

    if not labels.isin([0, 1]).all():
        raise ValueError(
            "Labels must contain only 0 or 1."
        )

    df["label"] = labels.astype(int)

    for column in ["id", "context", "response", "source"]:

        df[column] = df[column].astype(str)

        if df[column].str.strip().eq("").any():
            raise ValueError(
                f"Empty values in column: {column}"
            )

    print(f"\nDataset: {path.name}")
    print(f"Total samples: {len(df)}")

    return df


def classify(predictions, threshold):

    predictions = predictions.copy()

    predictions["pred_binary"] = (
        predictions["p_contradiction"] >= threshold
    ).astype(int)

    return predictions

def tune_threshold(predictions):

    y_true = predictions["label"].to_numpy()

    probabilities = predictions[
        "p_contradiction"
    ].to_numpy()

    best_threshold = DEFAULT_THRESHOLD
    best_f1 = -1.0

    print("\nThreshold optimization:")

    for i in range(5, 96, 5):

        threshold = i / 100

        y_pred = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        print(
            f"Threshold: {threshold:.2f} | "
            f"F1-score: {score:.4f}"
        )

        if score > best_f1:

            best_f1 = score
            best_threshold = threshold

    print(f"\nBest threshold: {best_threshold:.2f}")
    print(f"Validation F1-score: {best_f1:.4f}")

    return best_threshold


# ==========================================
# EVALUATION METRICS
# ==========================================

def calculate_metrics(predictions):

    y_true = predictions["label"].to_numpy()

    y_pred = predictions[
        "pred_binary"
    ].to_numpy()

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else None
    )

    return {
        "total_samples": int(len(predictions)),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "false_positive_rate": (
            float(false_positive_rate)
            if false_positive_rate is not None
            else None
        ),

        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        },

        "mean_latency_ms": float(
            predictions["latency_ms"].mean()
        )
    }


def save_results(
    predictions,
    metrics,
    args,
    threshold,
    device
):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.split == "test":

        csv_path = (
            RESULTS_DIR / "nli_predictions.csv"
        )

        json_path = (
            RESULTS_DIR / "nli_metrics.json"
        )

    else:

        csv_path = (
            RESULTS_DIR / "validation_predictions.csv"
        )

        json_path = (
            RESULTS_DIR / "validation_metrics.json"
        )

    output_columns = [
        "id",
        "source",
        "label",
        "pred_binary",
        "p_contradiction",
        "p_non_contradiction",
        "latency_ms"
    ]

    predictions[output_columns].to_csv(
        csv_path,
        index=False
    )

    summary = {
        "model": args.model,
        "task": "binary_contradiction_detection",
        "language": "english",
        "split": args.split,

        "classes": {
            "0": "non_contradiction",
            "1": "contradiction"
        },

        "configuration": {
            "threshold": threshold,
            "seed": args.seed,
            "device": str(device),
            "batch_size": args.batch_size,
            "max_length": args.max_length
        },

        "metrics": metrics
    }

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nResults saved:")
    print(csv_path)
    print(json_path)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="DeBERTa binary NLI baseline"
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="test"
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD
    )

    parser.add_argument(
        "--tune-threshold",
        action="store_true"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED
    )

    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:

        parser.error(
            "Threshold must be between 0 and 1."
        )

    if args.batch_size <= 0:

        parser.error(
            "Batch size must be positive."
        )

    if args.max_length <= 0:

        parser.error(
            "Maximum length must be positive."
        )

    if (
        args.tune_threshold
        and args.split != "validation"
    ):

        parser.error(
            "Threshold tuning is allowed "
            "only on the validation dataset."
        )

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):

        parser.error("CUDA is not available.")

    return args

def main():

    args = parse_arguments()

    set_seed(args.seed)

    dataset_path = (
        DATA_DIR / f"{args.split}.csv"
    )

    dataset = load_dataset(dataset_path)

    model = NLIModel(
        model_name=args.model,
        device=args.device,
        max_length=args.max_length
    )

    predictions = model.predict(
        dataset,
        batch_size=args.batch_size
    )

    threshold = args.threshold

    if args.tune_threshold:

        threshold = tune_threshold(predictions)

    predictions = classify(
        predictions,
        threshold
    )
    metrics = calculate_metrics(predictions)
    print("\nEvaluation results:")

    print(
        json.dumps(metrics, indent=4)
    )

    save_results(
        predictions,
        metrics,
        args,
        threshold,
        model.device
    )


if __name__ == "__main__":

    main()
