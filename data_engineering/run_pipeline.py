"""WS2 pipeline entry point.

Usage:
    python run_pipeline.py --input ../data/selected_dataset.csv --output .
Produces train.csv / validation.csv / test.csv and prints validation,
overlap and distribution reports. Add --check-tokenizer for AC-2.4.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_loader import load_selected_dataset
from data_splitting import SEED, stratified_split
from data_validation import check_no_overlap, validate_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="selected_dataset.csv (H1)")
    parser.add_argument("--output", default=".", help="output directory")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--check-tokenizer", action="store_true")
    args = parser.parse_args()

    df = load_selected_dataset(args.input)
    print(json.dumps(validate_dataframe(df, "selected_dataset"), indent=2))

    splits = stratified_split(df, seed=args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for name, split_df in splits.items():
        split_df.to_csv(out / f"{name}.csv", index=False)
        print(json.dumps(validate_dataframe(split_df, name), indent=2))

    print("overlap check:", json.dumps(check_no_overlap(splits), indent=2))

    if args.check_tokenizer:
        from dataset import check_tokenization
        print("tokenization:", json.dumps(check_tokenization(df), indent=2))


if __name__ == "__main__":
    main()
