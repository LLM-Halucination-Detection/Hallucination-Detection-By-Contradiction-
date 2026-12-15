# WS4 — DeBERTa NLI Baseline

Detection of Hallucinations by Contradiction.

## 1. Project Overview

This workstream implements a pretrained Natural Language Inference (NLI) baseline for detecting contradictions between a context and a generated response.

| Feature | WS3 — MiniLM | WS4 — DeBERTa NLI |
|---|---|---|
| Approach | Fine-tuned classifier | Pretrained NLI baseline |
| Additional training | Yes | No |
| Classification | Binary | Binary |
| Language | English | English |
| Output classes | 0 / 1 | 0 / 1 |

Both models use the same frozen test dataset. DeBERTa provides a reference for evaluating MiniLM's performance and computational efficiency.

## 2. Project Structure

```text
nli_baseline/
├── nli_model.py
├── predict.py
├── requirements.txt
├── README.md
├── .gitignore
└── results/
    ├── nli_metrics.json
    ├── nli_predictions.csv
    ├── threshold_results.csv
    └── validation_predictions.csv
```

| File | Description |
|---|---|
| `nli_model.py` | Model loading, tokenization and batch inference |
| `predict.py` | Dataset loading, threshold optimization, classification and evaluation |
| `requirements.txt` | Python dependencies |
| `README.md` | Technical documentation |
| `.gitignore` | Excludes unnecessary local files |
| `results/` | Validation and test experiment results |

## 3. Dataset

The data engineering workstream (WS2) provides the datasets in `../data_engineering/`.

| Source | Samples |
|---|---:|
| HaluEval Dialogue | 6,000 |
| SNLI | 6,000 |
| MultiNLI | 6,000 |
| **Total** | **18,000** |

| Split | Percentage | Samples |
|---|---:|---:|
| Training | 70% | 12,600 |
| Validation | 15% | 2,700 |
| Test | 15% | 2,700 |

The splits are stratified by label and source using seed 42. The baseline uses only validation and test data; no additional training or splitting is performed.

### Dataset Schema

| Column | Description |
|---|---|
| `id` | Unique sample identifier |
| `context` | Reference information |
| `response` | Generated response |
| `label` | Ground-truth binary label |
| `source` | Original dataset source |

## 4. Model Selection

**Model:** DeBERTa-v3-large

**Checkpoint:** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`

The model was selected for its semantic understanding and pretrained NLI capabilities. Its original fine-tuning datasets include MNLI, FEVER-NLI, ANLI, LingNLI and WANLI.

| Component | Configuration |
|---|---|
| Transformer layers | 24 |
| Hidden dimension | 1024 |
| Attention heads | 16 |
| Feed-forward dimension | 4096 |
| Parameters | Approximately 435 million |
| Attention mechanism | Disentangled Attention |

The pretrained model is used directly without updating its weights.

[Model card](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli)

## 5. Binary Classification

| Label | Class |
|---:|---|
| 0 | Non-contradiction |
| 1 | Contradiction |

The contradiction probability is extracted using the checkpoint's `id2label` configuration.

```text
P(non_contradiction) = 1 - P(contradiction)
pred_binary = 1 if P(contradiction) >= threshold else 0
```

Although the checkpoint internally supports three NLI classes, the pipeline exposes only binary predictions. All samples are included in evaluation. Non-contradiction does not necessarily imply factual correctness.

## 6. Inference Pipeline

```text
Context + Response
        |
        v
DeBERTa Tokenizer
        |
        v
Pretrained DeBERTa-v3-large
        |
        v
Softmax Probabilities
        |
        v
Binary Probability Extraction
        |
        v
Classification Threshold
        |
        v
0: Non-contradiction / 1: Contradiction
```

Inference is performed in batches with automatic GPU detection and gradient computation disabled.

## 7. Threshold Optimization

The default threshold is 0.5. Candidate thresholds range from 0.05 to 0.95 in steps of 0.05. The threshold maximizing contradiction-class F1 on validation is selected and frozen before test evaluation. Threshold optimization on the test dataset is prohibited.

## 8. Installation

```bash
cd nli_baseline
pip install -r requirements.txt
```

## 9. Execution

### Validation

```bash
python predict.py --split validation --tune-threshold
```

### Test

```bash
python predict.py --split test --threshold 0.5
```

Replace `0.5` with the actual optimized validation threshold.

### GPU Execution

```bash
python predict.py --split test --threshold 0.5 --device cuda
```

| Parameter | Default |
|---|---|
| Model | DeBERTa-v3-large |
| Split | test |
| Threshold | 0.5 |
| Batch size | 16 |
| Maximum sequence length | 256 |
| Device | Automatic |
| Random seed | 42 |

Datasets are loaded from `../data_engineering/` and results are stored inside `nli_baseline/results/`.

## 10. Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- False Positive Rate (FPR)
- Confusion matrix
- Mean inference latency per sample

The contradiction class (label 1) is the positive class. Both models must be evaluated on identical test samples.

## 11. Results

### nli_predictions.csv

Final binary predictions on the frozen test dataset.

| Column | Description |
|---|---|
| `id` | Sample identifier |
| `source` | Original dataset source |
| `label` | Ground-truth label |
| `pred_binary` | Predicted binary label |
| `p_contradiction` | Contradiction probability |
| `p_non_contradiction` | Non-contradiction probability |
| `latency_ms` | Batch-averaged inference latency per sample |

### nli_metrics.json

Final test evaluation metrics and experiment configuration: model, threshold, seed, device, batch size, maximum sequence length, accuracy, precision, recall, F1-score, FPR, confusion matrix and mean inference latency.

### threshold_results.csv

Validation threshold optimization results. Each row represents an evaluated threshold and its corresponding validation performance.

### validation_predictions.csv

Predictions generated on the validation dataset, used to optimize the classification threshold without updating model weights.

| File | Dataset | Purpose |
|---|---|---|
| `nli_predictions.csv` | Test | Final binary predictions |
| `nli_metrics.json` | Test | Final evaluation metrics |
| `threshold_results.csv` | Validation | Threshold optimization |
| `validation_predictions.csv` | Validation | Validation predictions |

Per-source evaluation can be performed using the `source` column. The existing threshold results file is retained; reproducing it requires the threshold CSV export to be implemented in `predict.py` if not already present.

## 12. Limitations

- No additional fine-tuning on the project dataset.
- Unsupported information is not necessarily an explicit contradiction.
- Long context-response pairs may be truncated.
- Higher computational cost compared with MiniLM.
- Performance may vary across dataset sources.
- Potential overlap between original model training data and project evaluation samples must be investigated.
- Latency comparisons require equivalent hardware and measurement conditions.
- Evaluation is restricted to English.

## 13. Reproducibility

The implementation uses a fixed random seed, frozen validation and test datasets, validation-only threshold optimization, a specified pretrained checkpoint, documented inference configuration, and exported predictions and threshold results.

No model weights are updated during inference.
