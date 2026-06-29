# Dataset quality (`kirby eval`)

`kirby eval` grades a built dataset's training-readiness and quality, writing
`eval/report/{report.json,report.md}`. It reads `train/valid/test.jsonl` + `stats.json` from
`[eval].dataset_dir` (default `[paths].dataset_dir`).

## Metrics (SFT)

- **readiness / malformed_rate** — every row is valid SFT (`messages`, proper roles, non-empty turns)
- **duplicate_rate** — exact + normalized duplicate answers within train
- **leakage_rate** — valid/test answers that also appear in train
- **short_rate / length** — assistant-content length distribution + too-short fraction
- **degenerate_rate** — empty / echo / too-short rows
- **distinct2** — answer bigram diversity (templated-corpus floor)
- **max_source_share** — largest source's fraction of rows (from `stats.json`)

## Verdict & gate

Each metric is checked against `[eval.thresholds]`. **Overall PASS iff every gated metric is ok**;
`quality_score = 100 × ok / total`. Run with `--strict` to exit nonzero on FAIL so CI/automation can
block a bad dataset:

```bash
kirby eval            # report only
kirby eval --strict   # exit 1 if the dataset fails the gate
```

```toml
[eval]
dataset_dir = "data/datasets/unsloth"
method      = "sft"
[eval.thresholds]
max_duplicate_rate = 0.02
max_leakage_rate   = 0.0
max_short_rate     = 0.10
max_source_share   = 0.60
min_distinct2      = 0.30
```

Active curation that *fixes* a failing dataset (dedup/filter/rebalance in `build`), and DPO/
pretraining formats + fuzzy near-dup, are tracked as follow-ups.
