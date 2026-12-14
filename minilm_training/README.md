# WS3 — MiniLM Training and Optimization

**Owner:** Abderrahmane Laariqbat  
**Project:** Detection of Hallucinations by Contradiction  
**Workstream:** WS3 — MiniLM training and optimization

## Objective

Fine-tune `microsoft/MiniLM-L12-H384-uncased` as a binary contradiction classifier:

- `0 = non_contradiction`
- `1 = contradiction` (positive class)

The model receives a context–response pair and predicts whether the response contradicts the context. Its predictions on the shared test set are handed to WS5 for comparison with the pretrained NLI baseline.

## Data

The H2 dataset contains 18,000 balanced examples from HaluEval Dialogue, SNLI, and MultiNLI:

| Split | Examples |
|---|---:|
| Train | 12,600 |
| Validation | 2,700 |
| Test | 2,700 |

Splits are stratified by label and source with seed 42. Schema:

```text
id, context, response, label, label_text, source
```

The test set was never used for training or model selection.

## Model architecture

- MiniLM-L12-H384-uncased encoder: 12 layers, hidden size 384, 12 attention heads
- Pair tokenization: `[CLS] context [SEP] response [SEP]`
- Maximum sequence length: 256
- Pooler + dropout + linear classification head `384 → 2`
- Total parameters: 33,360,770
- Only the classification head is randomly initialized; the encoder is pretrained

## Final configuration

| Hyperparameter | Value |
|---|---|
| Learning rate | 2e-5 |
| Batch size | 16 |
| Epochs | 5 |
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Scheduler | Linear warmup (10%) and decay |
| Loss | CrossEntropy |
| Seed | 42 |
| Checkpoint selection | Best validation F1 |

## Results

### Data-size ablation

| Experiment | Train fraction | Examples | Best val F1 | Precision | Recall | Val loss |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 25% | 3,150 | 0.837 | 0.806 | 0.872 | 0.511 |
| E2 | 50% | 6,300 | 0.850 | 0.835 | 0.865 | 0.480 |
| E3 | 75% | 9,450 | 0.874 | 0.852 | 0.897 | 0.455 |
| E4 | 100% | 12,600 | 0.885 | 0.863 | 0.908 | 0.447 |

Validation F1 increased monotonically with training-set size. The ablation was run twice; the table shows the second run, which is the one the final checkpoint was backed up from (first-run E4: F1 0.8845). Both runs are recorded in `results/experiment_comparison.csv` and land within 0.001 F1 of each other.

### Optimization experiments

Validation loss rose after epoch 2 in the baseline while train loss continued to fall, indicating overfitting and overconfidence. Four controlled experiments investigated this:

| Model | Change | Trainable params | Val F1 | Precision | Recall | Val loss |
|---|---|---:|---:|---:|---:|---:|
| Champion | LR 2e-5, full fine-tuning, 5 epochs | 33.36M | **0.885** | 0.863 | **0.908** | 0.447 |
| A | LR 1e-5 | 33.36M | 0.870 | 0.838 | 0.904 | 0.405 |
| B | Freeze embeddings + layers 1–6 | 10.80M | 0.878 | 0.861 | 0.896 | **0.343** |
| C | Freeze 6 layers, 8 epochs | 10.80M | 0.878 | 0.868 | 0.887 | 0.375 |
| D | Freeze embeddings + layers 1–4 | 14.34M | 0.880 | 0.858 | 0.904 | 0.365 |

Conclusions:

- Halving the learning rate reduced memorization and improved validation loss, but lowered F1.
- Freezing lower layers strongly improved calibration, showing capacity was the main driver of overconfidence.
- Training for 8 epochs reintroduced overfitting even with frozen layers.
- Freeze-4 was the best frozen alternative; freeze-6 was the best calibrated.
- By the pre-declared primary criterion, validation F1, the full fine-tuning champion remained the final model.

### Test performance

The final model was evaluated once on the shared test set:

| Accuracy | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|
| 0.8774 | 0.8565 | 0.9067 | **0.8809** | 0.1519 |

Confusion counts: TP=1224, FP=205, FN=126, TN=1145.

Test predictions are saved in `results/minilm_predictions.csv` with probabilities for WS5 evaluation.

## Repository structure

```text
minilm_training/
├── config.py
├── dataset.py
├── model.py
├── train.py
├── predict.py
├── training.ipynb
├── checkpoints/
│   ├── best_model/        # champion (restored)
│   ├── final_model/       # champion copy used by predict.py
│   └── exp*_model/        # preserved experiment checkpoints (A–D)
└── results/
    ├── training_history.csv
    ├── ablation_results.csv
    ├── experiment_comparison.csv
    ├── history_expA_lr1e-5.csv
    ├── history_expB_freeze6.csv
    ├── history_expC_freeze6_8ep.csv
    ├── history_expD_freeze4.csv
    ├── loss_curves.png
    ├── f1_curves.png
    ├── all_experiments_final.png
    └── minilm_predictions.csv
```

## How to run

Install dependencies, then from `minilm_training/`:

```python
from train import run_ablation
summaries = run_ablation()
```

For inference with the final checkpoint:

```python
from predict import MiniLMPredictor

predictor = MiniLMPredictor()
result = predictor.predict_one(
    "The Eiffel Tower is located in Paris.",
    "The Eiffel Tower is located in Rome.",
)
print(result)
```

## Limitations

- Validation loss indicates overconfidence after epoch 2, even though F1 improves.
- Mixed-source binary labels contain ambiguity, limiting achievable performance.
- MiniLM is intentionally small; larger encoders may perform better but are outside WS3 scope.
- Additional clean training data is the most promising improvement direction, supported by the ablation.

## Compute and reproducibility

Training was performed locally on an NVIDIA GeForce RTX 4070 Laptop GPU with PyTorch and CUDA. Seeds are fixed in `config.py`. Checkpoint weights are approximately 133 MB and should be shared through an agreed large-file route rather than normal Git commits.
