# Model benchmarks (`kirby bench`)

`kirby bench [--strict]` runs a served model (OpenAI-compatible endpoint) against the configured
benchmark suite, scoring quality + latency and writing `bench/report/{report.json,report.md}`.
`--strict` exits nonzero on FAIL so CI can gate a model.

## Config

```toml
[bench]
out = "bench/report"
[bench.model]
base_url = "http://hack-mini:8000/v1"   # your vLLM / any OpenAI-compatible server
model    = "style-lora"
temperature = 0.0
max_tokens  = 512
# [bench.judge]  base_url/model  — only needed for method = "judge"

[[bench.benchmark]]
name = "knowledge"
path = "benchmarks/knowledge.jsonl"
method = "contains"      # contains | mcq | judge
threshold = 0.7          # min score to pass; optional: min_tokens_per_sec, system_prompt
```

## Methods & case formats
- **contains** — `{prompt, expected:[strings]}`; passes if the output contains any expected substring.
- **mcq** — `{prompt, choices:[...], answer:"B"}`; the letter is appended and parsed back.
- **judge** — `{prompt, rubric}`; a judge model returns `{"score":0..1}` (1–5 auto-normalized).

Add a benchmark = add a `[[bench.benchmark]]` + a `cases.jsonl`. Keys from env
(`BENCH_API_KEY`/`OPENAI_API_KEY`, `JUDGE_API_KEY`). Web-research / tool-execution ("beat-Perplexity")
benchmarks are a planned follow-up.
