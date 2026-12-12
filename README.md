# Detection of Hallucinations by Contradiction

Master 2 Data Science & AI, Group 1.

The goal of the project is to detect hallucinations in LLM responses by checking whether a response **contradicts** the context it is based on. A small encoder (`microsoft/MiniLM-L12-H384-uncased`) is fine-tuned as a binary contradiction classifier and compared with a pretrained NLI baseline.

This part of the repository contains the **data selection and preprocessing**: the final dataset, its documentation, and the notebooks that produced it.

## Repository structure

```
.
├── README.md
├── data/
│   ├── selected_dataset.csv          # final dataset (18,000 rows x 6 columns)
│   └── dataset_statistics.json       # shapes, distributions, removal log
├── docs/
│   └── dataset_documentation.pdf     # choices, cleaning steps, limitations
└── notebooks/
    ├── dataset_research.ipynb        # candidate sources and selection
    └── dataset_preprocessing.ipynb   # cleaning pipeline (seed = 42)
```

## Dataset overview

Each row is a **(context, response)** pair. The task is to decide whether the response contradicts the context.

| Column | Type | Description |
|---|---|---|
| `id` | string | Unique identifier (`pair_00000` to `pair_17999`) |
| `context` | string | Reference passage (Knowledge + Dialogue for HaluEval, premise for SNLI and MultiNLI) |
| `response` | string | Response or hypothesis evaluated against the context |
| `label` | int | Target: `1` = contradiction (positive class), `0` = non_contradiction |
| `label_text` | string | Text version of the label |
| `source` | string | `halueval_dialogue`, `snli` or `multinli` |

### Key figures

- **18,000 rows**, no missing values, no duplicate pairs, 18,000 distinct contexts
- **Balanced labels**: 9,000 contradiction / 9,000 non_contradiction
- **Balanced sources**: 6,000 pairs each, with 3,000 / 3,000 per label in every source
- **Language**: English only
- **Length** (words): context median 21 (p95 = 93), response median 9 (p95 = 26), combined median 31 (p95 = 113, max = 217)

### Sources

| Source | Selected | Role |
|---|---|---|
| HaluEval Dialogue | 6,000 | Real LLM-generated hallucinations vs. valid responses |
| SNLI (validation + test) | 6,000 | Human-validated entailment / contradiction pairs |
| MultiNLI (validation matched + mismatched) | 6,000 | Same task across 10 genres |

HaluEval QA, Summarization and General were reviewed and excluded (length artifact, texts too long for the model, or no source context). See `docs/dataset_documentation.pdf` for the details.

## Preprocessing summary

Starting from 59,647 candidate pairs, the pipeline:

1. removes unlabeled and neutral examples from SNLI and MultiNLI;
2. removes empty, too-short and exact-duplicate pairs;
3. keeps **one pair per unique context** to prevent leakage between train, validation and test;
4. checks that no context appears in more than one source;
5. samples exactly 3,000 pairs per (source, label) with `seed = 42`.

No synthetic data was generated with an LLM. Only public benchmarks are used.

Label mapping: SNLI / MultiNLI entailment becomes `0` and contradiction becomes `1`. For HaluEval, the valid response is `0` and the hallucinated response is `1`.

## Usage

```python
import pandas as pd

df = pd.read_csv("data/selected_dataset.csv")
print(df.shape)                    # (18000, 6)
print(df["label"].value_counts())  # 9000 / 9000
```

The file is not split yet. Use a stratified split on `label` and `source` with `random_state=42` so that everyone evaluates on the same data:

```python
from sklearn.model_selection import train_test_split

train, temp = train_test_split(
    df, test_size=0.2, stratify=df[["label", "source"]], random_state=42
)
val, test = train_test_split(
    temp, test_size=0.5, stratify=temp[["label", "source"]], random_state=42
)
```

## Known limitations

- In HaluEval Dialogue, some hallucinations are fabricated facts rather than direct negations, so an NLI model may label them as neutral.
- HaluEval Dialogue hallucinated responses are longer on average (20.15 vs. 13.65 words). Error analysis should check that the classifier does not rely on length.
- English only. Results will not directly transfer to other languages or to specialized domains such as medical or legal texts.
- Fewer than 5% of HaluEval Dialogue pairs may be slightly truncated at `max_seq_length = 256`.

## Reproducibility

All sampling uses `seed = 42`. To reproduce the dataset, run `notebooks/dataset_preprocessing.ipynb`.
