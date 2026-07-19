# hack-mini backends (KIRBY runtime)

KIRBY talks to model backends served on **hack-mini** = **10.0.0.16** (Apple M4 Pro,
24 GB unified, macOS). Use the **IP** (not `hack-mini.lan`) in `kirby.toml` `base_url`s.
SSH: `ssh zoa@hack-mini.lan`.

All four services run as **launchd user agents** (`~/Library/LaunchAgents/com.kirby.*.plist`,
`RunAtLoad` + `KeepAlive` → survive reboot, auto-restart on crash). Plist sources are
version-controlled under [`deploy/launchd/`](../deploy/launchd).

## Services

| Port | launchd label | Model / binary | Role | Log |
|------|---------------|----------------|------|-----|
| **8000** | `com.kirby.llm` | `~/models/kuro-v0.2-mlx-4bit` (Qwythos-9B 4-bit) via `mlx_lm.server` | main LLM — chat, `kirby ask` RAG, `--web` | `~/Library/Logs/kirby-llm.log` |
| **8001** | `com.kirby.llm4b` | `janxin/Huihui-Qwen3.5-4B-Claude-4.6-Opus-abliterated-mlx-oQ4e` via `mlx_lm.server` | fast bulk helper — cluster labels / classify on dataset rebuilds | `~/Library/Logs/kirby-llm4b.log` |
| **8090** | `com.kirby.embed` | `nomic-embed-text-v1.5.f16.gguf` via `llama-server --embedding` | RAG retrieval (`[understand.embed]`) | `~/Library/Logs/kirby-embed.log` |
| **8091** | `com.kirby.ocr` | `LoJexLLM/Unlimited-OCR-MLX` via `~/unlimited-ocr/ocr_server.py` | document OCR (`[extract.ocr]`) | (service log) |

Also: SearXNG at `https://xng.castletcp.com` powers `kirby ask --web` (`[web].base_url`).

## Managing an agent

```bash
UID=$(id -u)                                   # run on hack-mini
launchctl print   gui/$UID/com.kirby.llm       # status (state = running, pid = …)
launchctl kickstart -k gui/$UID/com.kirby.llm  # restart (e.g. after swapping the model)
launchctl bootout   gui/$UID/com.kirby.llm     # stop + unload
launchctl bootstrap gui/$UID ~/Library/LaunchAgents/com.kirby.llm.plist   # load (after edit)
```

To deploy/update a plist from this repo:
```bash
scp deploy/launchd/com.kirby.llm.plist zoa@hack-mini.lan:Library/LaunchAgents/
ssh zoa@hack-mini.lan 'launchctl bootout gui/$(id -u)/com.kirby.llm 2>/dev/null; \
  launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.kirby.llm.plist'
```
(macOS has **no `setsid`**; `mv`/`cp` are shell-aliased and broken on the dev box — use
`/bin/mv` / `/bin/cp` there. Deploy writes via `scp` + `cat >`, so neither bites here.)

## Serving kuro-v0.2

**kuro-v0.2 = `empero-ai/Qwythos-9B-v2` + the kuro LoRA (phase1-capability → phase2-personality),
fused, then quantized to 4-bit.** It is a `Qwen3_5ForConditionalGeneration` model, 32 layers,
`max_position_embeddings = 1_048_576` (1 M context preserved).

- **bf16 fused** (canonical): `~/kuro-v0.2-lora/kuro-v0.2-mlx` (17 GB)
- **4-bit served** (what `:8000` loads): `~/models/kuro-v0.2-mlx-4bit` (4.7 GB, 4.5 bits/wt)

Quantize (bf16 → 4-bit) — stop `:8000` first so the 17 GB base + load don't OOM:
```bash
launchctl bootout gui/$(id -u)/com.kirby.llm
mlx_lm.convert --hf-path ~/kuro-v0.2-lora/kuro-v0.2-mlx -q --q-bits 4 \
  --mlx-path ~/models/kuro-v0.2-mlx-4bit
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.kirby.llm.plist
```

### Sampling recipe (REQUIRED)

kuro is a **thinking model**: plain temperature sampling degenerates into hard repetition
loops. Always send nucleus + top-k + a light repetition penalty (its designed operating point):

```
temperature 0.6 · top_p 0.95 · top_k 20 · repetition_penalty 1.05 · max_tokens ≥ 700
```

KIRBY sends these automatically on every LLM call (`llm::Sampling`, PR #58); they're also the
`[ask]` config defaults (`top_p` / `top_k` / `repetition_penalty`, overridable). When calling
`:8000` by hand (curl), pass them yourself. Budget `max_tokens ≥ 700` so the reasoning block
doesn't eat the whole budget before the answer.

> **Note:** `mlx_lm.server`'s `/v1/models` lists the **entire HF cache** (you'll see
> `OBLITERATUS`, `Gemma`, etc.) — that is **not** the loaded model. The served model is the
> `--model` arg; confirm with `ps aux | grep mlx_lm.server`.

## Which model does the pipeline use?

`[ask].base_url` selects the LLM for **`kirby ask`, cluster labels, and classify** — there is one
endpoint for all three. Both models run, so switch instantly (no restart):

- **`http://10.0.0.16:8000/v1`** → **kuro** (default) — best quality; use for interactive
  chat / RAG / `--web`.
- **`http://10.0.0.16:8001/v1`** → **4B** — ~2× faster, "good enough" for bulk labeling.
  Point here only while **rebuilding a dataset** (tens of thousands of classify/label calls,
  where 9B thinking-model latency compounds into hours); flip back to `:8000` after.

kuro decode speed: **~37 tok/s** (4-bit, M4 Pro) — smooth for interactive use.

## Memory budget

24 GB unified, roughly: kuro 4.7 + 4B 2.5 + embed ~0.5 + OCR ~2 + macOS wired ~2.5 ≈ **~12 GB
resident**, the rest KV caches + file cache. Running all four is **tight** — under heavy
concurrent load or a long-context 9B request, macOS starts compressing/swapping. Relief valves:
stop OCR (`com.kirby.ocr`, ~2 GB, unused by chat/RAG) or the idle 4B (`com.kirby.llm4b`).

## Storage note

Serve models from **hack-mini LOCAL disk** (`~/models/`), never the SMB mount — llama-server /
mlx stall loading a model over SMB. NAS `archive/models` is the canonical copy; local is served.
