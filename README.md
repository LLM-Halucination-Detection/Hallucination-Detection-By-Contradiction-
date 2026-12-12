# WS2 — Data Engineering (Salah Malih)

Detection of Hallucinations by Contradiction · PRD v1.1 · Group 1

Private working repository for Salah's WS2 task: turn Abdellah's
`selected_dataset.csv` (18,000 rows, branch `data_selection` of the team
repo) into standardized, reproducible splits for the MiniLM model (WS3)
and the NLI baseline (WS4).

- `data_engineering/` — pipeline code, train/validation/test CSVs,
  and `pipeline_documentation.md`
- Splits: 70/15/15 stratified on label+source, seed 42, zero overlap
- Labels: 0 = non_contradiction, 1 = contradiction
