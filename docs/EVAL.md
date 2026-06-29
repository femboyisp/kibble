# Evaluating a trained adapter

`kirby eval` produces a voice-fidelity report (`report.json` + `report.md`) by scoring model
completions against your real writing. Two modes:

- **generate** — `kirby eval` calls an OpenAI-compatible endpoint serving your adapter to produce
  completions for the eval prompts, then scores them. Use this when the adapter is served.
- **consume** — `kirby eval` loads pre-generated completions from a JSONL file and scores them.
  Use this when you generated outputs elsewhere (e.g. a Kaggle inference cell).

Each sample gets a blended score: a deterministic **heuristic voice profile** (z-score distance
from your reference style) blended with a configurable **LLM judge** (Anthropic or
OpenAI-compatible), weighted by `judge_weight`.

## Quick start (consume mode)

```toml
# kirby.toml
[eval]
prompts      = "eval/prompts.json"        # only read in generate mode
samples      = "eval/samples.jsonl"       # {id, prompt, completion} per line
reference    = "data/datasets/mlx/valid.jsonl"   # your real writing ({messages:[...]})
anchors      = 5
judge_weight = 0.6
reference_max = 2000

[eval.judge]
backend = "anthropic"            # or "openai"
model   = "claude-opus-4-8"
# base_url = "..."               # for an OpenAI-compatible judge
```

```bash
export ANTHROPIC_API_KEY=...     # judge key; OPENAI_API_KEY for the openai backend
kirby eval                       # writes eval/report/{report.json,report.md}
```

## Generate mode (serve the adapter)

Add a `[eval.generate]` block and point it at your served adapter:

```toml
[eval.generate]
base_url = "http://localhost:8000/v1"   # OpenAI-compatible server hosting base+adapter
model    = "my-voice-lora"
```

Then `kirby eval` will generate completions for `eval/prompts.json` and score them. Adapters in
`kaggle/downloads/outputs/phase*/` can be served this way (e.g. vLLM/llama.cpp with the LoRA).

## Important: the heuristic alone is a weak signal

A measured check (heuristic-only, no judge) scored hand-written **corporate filler** *within the
same range* as real in-voice text:

```
in-voice:  0.634, 0.688, 0.776     off-voice (filler): 0.715, 0.711
```

So **the heuristic profile is a crude prior, not a reliable voice-fidelity metric on its own** —
run with a judge key (set `judge_weight` ≥ 0.6) for a meaningful number. Strengthening the signal
(loss/perplexity tracking, a held-out benchmark with error bars, near-duplicate-aware reference
selection) is tracked as future work on the eval/understand layers.
