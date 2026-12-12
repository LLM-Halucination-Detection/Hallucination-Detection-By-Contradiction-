# WS2 — Data Engineering Pipeline Documentation

Owner: **Salah Malih** · Project: Detection of Hallucinations by Contradiction (PRD v1.1)
Input (H1, Abdellah): `data/selected_dataset.csv` from branch `data_selection`
Output (H2, for Abderrahmane WS3 MiniLM + Rida WS4 NLI baseline): this folder.

## Standard schema

| Column | Type | Meaning |
|---|---|---|
| `id` | string (`pair_00000`…) | unique pair identifier |
| `context` | text | knowledge / premise |
| `response` | text | response / hypothesis to check |
| `label` | int | **0 = non_contradiction, 1 = contradiction** |
| `label_text` | string | text form of `label`, must match the mapping |
| `source` | string | `halueval_dialogue` / `snli` / `multinli` |

One numeric label mapping, used by both models (AC-2.3):
`{0: "non_contradiction", 1: "contradiction"}` — defined once in
`data_validation.py` (`LABEL_MAPPING`).

## Verified input

- 18,000 rows × 6 columns, 0 missing values, 0 duplicated ids
- Labels balanced: 9,000 non_contradiction / 9,000 contradiction
- Sources balanced: 6,000 HaluEval Dialogue / 6,000 SNLI / 6,000 MultiNLI

## Splitting (AC-2.1, AC-2.2, AC-2.6)

- Ratios: **train 70% / validation 15% / test 15%**
  → 12,600 / 2,700 / 2,700 rows
- Stratified on **label + source** (Abdellah's README instruction):
  every split keeps 50/50 labels and equal source shares
  (train: 6,300 per label, 4,200 per source;
   validation & test: 1,350 per label, 900 per source)
- Fixed seed **42** (`random_state=42`): re-running produces identical
  splits (verified)
- Automated overlap check (`check_no_overlap`): train∩validation = 0,
  train∩test = 0, validation∩test = 0; 18,000 unique ids — no leakage
- Test set is shared by both models and never used for training or
  model selection

## Files

| File | Role |
|---|---|
| `data_validation.py` | schema, label mapping, validation + overlap proof |
| `data_splitting.py` | stratified 70/15/15 split, seed 42 |
| `data_loader.py` | `load_split()` / `load_all_splits()` — same interface for WS3 and WS4 (AC-2.5) |
| `dataset.py` | PyTorch `ContradictionDataset`, MiniLM tokenization check |
| `run_pipeline.py` | CLI: regenerate splits + reports from `selected_dataset.csv` |
| `train.csv` / `validation.csv` / `test.csv` | generated splits |

## MiniLM tokenization (AC-2.4)

Checked with `microsoft/MiniLM-L12-H384-uncased`,
`tokenizer(context, response, truncation=True, max_length=256)`:
**18,000 / 18,000 rows tokenized, 0 errors**, 11 rows truncated at 256 tokens.

## Reproduce

```bash
pip install pandas scikit-learn transformers torch
python run_pipeline.py --input ../data/selected_dataset.csv --output . --check-tokenizer
```

## How WS3 / WS4 consume this

```python
from data_loader import load_split
from dataset import ContradictionDataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("microsoft/MiniLM-L12-H384-uncased")
train_ds = ContradictionDataset(load_split("train"), tokenizer)
test_ds = ContradictionDataset(load_split("test"), tokenizer)  # same test for NLI
```
