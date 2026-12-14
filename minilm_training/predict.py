"""WS3 - Inference with the fine-tuned MiniLM (handover to Salah)."""
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import LABEL_MAPPING, MAX_LENGTH
from dataset import load_split

PACKAGE_DIR = Path(__file__).resolve().parent
BEST_MODEL_DIR = PACKAGE_DIR / "checkpoints" / "final_model"
RESULTS_DIR = PACKAGE_DIR / "results"


class MiniLMPredictor:
    def __init__(self, model_dir=BEST_MODEL_DIR):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir).to(self.device)
        if hasattr(self.model, "set_use_kernels"):
            self.model.set_use_kernels(False)
        self.model.eval()

    def predict_pairs(self, pairs, batch_size=32):
        results = []
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start:start + batch_size]
            encoding = self.tokenizer(
                [c for c, _ in chunk], [r for _, r in chunk],
                truncation=True, max_length=MAX_LENGTH,
                padding=True, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**encoding).logits
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for prob_non, prob_contra in probs:
                prediction = int(prob_contra >= prob_non)
                results.append({
                    "prediction": prediction,
                    "prediction_text": LABEL_MAPPING[prediction],
                    "prob_non_contradiction": prob_non,
                    "prob_contradiction": prob_contra,
                })
        return results

    def predict_one(self, context, response):
        return self.predict_pairs([(context, response)])[0]

    def predict_dataframe(self, df):
        pairs = list(zip(df["context"].astype(str), df["response"].astype(str)))
        preds = pd.DataFrame(self.predict_pairs(pairs))
        out = pd.DataFrame({"id": df["id"].values, "label": df["label"].values})
        return pd.concat([out, preds], axis=1)