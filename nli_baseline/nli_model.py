
import time

import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from tqdm.auto import tqdm


DEFAULT_MODEL = (
    "MoritzLaurer/"
    "DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
)


class NLIModel:

    def __init__(
        self,
        model_name=DEFAULT_MODEL,
        device=None,
        max_length=256
    ):
        self.model_name = model_name
        self.max_length = max_length

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )
        )

        print(f"Loading model: {model_name}")
        print(f"Device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(model_name)
            .to(self.device)
        )

        self.model.eval()

        self.contradiction_id = self.get_contradiction_id()

    def get_contradiction_id(self):

        for index, label in self.model.config.id2label.items():

            if label.lower() == "contradiction":
                return int(index)

        raise ValueError(
            "Contradiction label not found in model config."
        )

    def synchronize(self):

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, dataset, batch_size=16):

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        results = []

        for start in tqdm(
            range(0, len(dataset), batch_size),
            desc="NLI inference"
        ):

            batch = dataset.iloc[
                start:start + batch_size
            ]

            contexts = batch["context"].tolist()
            responses = batch["response"].tolist()

            self.synchronize()
            start_time = time.perf_counter()

            inputs = self.tokenizer(
                contexts,
                responses,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            ).to(self.device)

            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits.float(),
                dim=-1
            )

            p_contradiction = (
                probabilities[:, self.contradiction_id]
                .cpu()
                .numpy()
            )

            self.synchronize()

            elapsed_ms = (
                time.perf_counter() - start_time
            ) * 1000

            latency_ms = elapsed_ms / len(batch)

            for i, (_, row) in enumerate(batch.iterrows()):

                probability = float(p_contradiction[i])

                results.append({
                    "id": row["id"],
                    "source": row["source"],
                    "label": int(row["label"]),
                    "p_contradiction": probability,
                    "p_non_contradiction": 1.0 - probability,
                    "latency_ms": latency_ms
                })

        return pd.DataFrame(results)
