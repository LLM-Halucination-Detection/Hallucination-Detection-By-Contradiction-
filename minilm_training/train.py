"""WS3 - Fine-tune MiniLM for contradiction detection.
Owner: Abderrahmane Laariqbat

Rules: model selection on VALIDATION F1 only.
The TEST set is never loaded here.
"""
import random
import time
from pathlib import Path
from xml.parsers.expat import model

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from config import BATCH_SIZE, EPOCHS, LEARNING_RATE, SEED
from dataset import ContradictionDataset, collate_fn, load_split
from model import build_model, build_tokenizer

PACKAGE_DIR = Path(__file__).resolve().parent
BEST_MODEL_DIR = PACKAGE_DIR / "checkpoints" / "best_model"
RESULTS_DIR = PACKAGE_DIR / "results"


def set_seed(seed=SEED):
    """Fix every random source so a run reproduces."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, y_pred):
    """Precision/recall/F1/FPR with contradiction (1) as positive."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    accuracy = (tp + tn) / len(y_true) if y_true else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall,
            "f1": f1, "fpr": fpr, "tp": tp, "fp": fp, "fn": fn, "tn": tn}



def evaluate(model, loader, device, loss_fn):
    """Run the model over a loader without learning. Returns metrics + loss."""
    model.eval()
    total_loss, seen, y_true, y_pred = 0.0, 0, [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(
                input_ids=batch["input_ids"],
                token_type_ids=batch["token_type_ids"],
                attention_mask=batch["attention_mask"],
            ).logits
            total_loss += loss_fn(logits, batch["labels"]).item() * len(batch["labels"])
            seen += len(batch["labels"])
            y_true.extend(batch["labels"].cpu().tolist())
            y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / seen if seen else 0.0
    return metrics



def train_one_run(train_df, val_df, run_name="main", save_best=True,
                  epochs=EPOCHS, learning_rate=LEARNING_RATE,freeze_layers=0):
    """Fine-tune a fresh MiniLM on train_df, select best epoch on val_df."""
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{run_name}] device={device} train={len(train_df)} val={len(val_df)}")

    tokenizer = build_tokenizer()
    model = build_model().to(device)

    if freeze_layers:
        for p in model.bert.embeddings.parameters():
            p.requires_grad = False
        for layer in model.bert.encoder.layer[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{run_name}] trainable parameters: {trainable:,}")

    train_ds = ContradictionDataset(train_df, tokenizer)
    val_ds = ContradictionDataset(val_df, tokenizer)
    collate = lambda batch: collate_fn(batch, pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE * 2, shuffle=False, collate_fn=collate
    )

    optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=learning_rate, weight_decay=0.01
    )
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    history, best_f1, best_epoch, no_improvement = [], -1.0, -1, 0
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, seen = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            logits = model(
                input_ids=batch["input_ids"],
                token_type_ids=batch["token_type_ids"],
                attention_mask=batch["attention_mask"],
            ).logits
            loss = loss_fn(logits, batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item() * len(batch["labels"])
            seen += len(batch["labels"])
        train_loss /= seen

        val = evaluate(model, val_loader, device, loss_fn)
        row = {"run": run_name, "epoch": epoch, "train_loss": train_loss,
            "val_loss": val["loss"], "val_accuracy": val["accuracy"],
            "val_precision": val["precision"], "val_recall": val["recall"],
            "val_f1": val["f1"], "val_fpr": val["fpr"]}
        history.append(row)
        print(f"[{run_name}] epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
            f"val_loss={val['loss']:.4f} val_F1={val['f1']:.4f} "
            f"P={val['precision']:.4f} R={val['recall']:.4f}")

        if val["f1"] > best_f1:
            best_f1, best_epoch, no_improvement = val["f1"], epoch, 0
            if save_best:
                BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(BEST_MODEL_DIR)
                tokenizer.save_pretrained(BEST_MODEL_DIR)
        else:
            no_improvement += 1
            if no_improvement >= 2:
                print(f"[{run_name}] early stopping at epoch {epoch}")
                break

    best_row = max(history, key=lambda r: r["val_f1"])
    summary = {"run": run_name, "train_examples": len(train_df),
            "epochs_run": len(history), "best_epoch": best_epoch,
            "best_val_f1": best_f1, "val_loss_at_best": best_row["val_loss"],
            "val_precision_at_best": best_row["val_precision"],
            "val_recall_at_best": best_row["val_recall"],
            "learning_rate": learning_rate,
            "freeze_layers": freeze_layers,
            "trainable_parameters": trainable,
            "duration_seconds": round(time.time() - start, 1)}
    return {"summary": summary, "history": history}



def save_curves(history):
    """Save loss_curves.png and f1_curves.png into results/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = [r["epoch"] for r in history]

    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, [r["train_loss"] for r in history], marker="o", label="train loss")
    plt.plot(epochs, [r["val_loss"] for r in history], marker="o", label="validation loss")
    plt.xlabel("epoch"); plt.ylabel("CrossEntropyLoss")
    plt.title("MiniLM fine-tuning - loss curves")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(RESULTS_DIR / "loss_curves.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for key, label in [("val_precision", "precision"),
                       ("val_recall", "recall"), ("val_f1", "F1")]:
        plt.plot(epochs, [r[key] for r in history], marker="o", label=label)
    plt.xlabel("epoch"); plt.ylabel("validation score"); plt.ylim(0, 1.02)
    plt.title("MiniLM fine-tuning - validation precision / recall / F1")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(RESULTS_DIR / "f1_curves.png", dpi=150)
    plt.close()


def save_summary(summary):
    """Append one row to results/experiment_comparison.csv."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "experiment_comparison.csv"
    row = pd.DataFrame([summary])
    if path.exists():
        row = pd.concat([pd.read_csv(path), row], ignore_index=True)
    row.to_csv(path, index=False)


def run_main():
    train_df = load_split("train")
    val_df = load_split("validation")
    result = train_one_run(train_df, val_df, run_name="main", save_best=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result["history"]).to_csv(
        RESULTS_DIR / "training_history.csv", index=False)
    save_curves(result["history"])
    save_summary(result["summary"])
    print(result["summary"])
    return result



def stratified_subsample(df, fraction, seed=SEED):
    """Take `fraction` of df, keeping label+source proportions."""
    if fraction == 1.0:
        return df.reset_index(drop=True)
    parts = []
    for _, group in df.groupby(["label", "source"]):
        n = max(1, round(len(group) * fraction))
        parts.append(group.sample(n=n, random_state=seed))
    return (pd.concat(parts)
              .sample(frac=1.0, random_state=seed)
              .reset_index(drop=True))


def run_ablation():
    """E1-E4: 25/50/75/100% of train, everything else identical."""
    train_df = load_split("train")
    val_df = load_split("validation")
    summaries = []
    for i, fraction in enumerate([0.25, 0.50, 0.75, 1.00], start=1):
        subset = stratified_subsample(train_df, fraction)
        result = train_one_run(
            subset, val_df,
            run_name=f"E{i}_{int(fraction * 100)}pct",
            save_best=(fraction == 1.0),
        )
        summaries.append({"experiment": f"E{i}",
                          "train_fraction": fraction, **result["summary"]})
        save_summary(result["summary"])
        if fraction == 1.0:
            pd.DataFrame(result["history"]).to_csv(
                RESULTS_DIR / "training_history.csv", index=False)
            save_curves(result["history"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(
        RESULTS_DIR / "ablation_results.csv", index=False)
    print(pd.DataFrame(summaries))
    return summaries

if __name__ == "__main__":
    run_main()