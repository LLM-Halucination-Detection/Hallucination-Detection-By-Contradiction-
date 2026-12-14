"""WS3 - MiniLM model: pretrained encoder + binary classification head."""
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import LABEL_MAPPING, MODEL_NAME, NUM_LABELS


def build_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def build_model():
    """Load MiniLM-L12 with a fresh 2-class head on top."""
    model= AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=LABEL_MAPPING,
        label2id={v: k for k, v in LABEL_MAPPING.items()},
    )
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)
    return model


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}