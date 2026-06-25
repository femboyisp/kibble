# kirby

A fast Rust toolkit for building style-tuning datasets from your own writing.

`kirby` ingests local sources (a Twitter/X GDPR archive, a tree of `.txt`/`.md`
files) and runs them through one tested cleaning pass before they become training
data. It's the data half of a style-tuning pipeline; model training stays in
Python (Unsloth/QLoRA).

## Install

```bash
cargo build --release
```

The binary is `target/release/kirby`.

## Usage

```bash
# Clean text from stdin (strip rules below) and print to stdout
echo "hi @bob see https://x.com/p #cool" | kirby clean
# -> hi see

# Ingest the local Twitter GDPR archive (twitter/data/tweets.js)
#   -> writes one cleaned tweet_<id>.txt per tweet into data/raw/me/twitter/
kirby ingest twitter

# Ingest a tree of .txt / .md files (textfiles/)
#   -> writes cleaned, flattened files into data/raw/me/textfiles/
kirby ingest textfiles
```

## Cleaning rules

The `clean` module strips, in order:

- zero-width and replacement characters
- `@mentions` (email addresses like `me@example.com` are preserved)
- `http(s)://` URLs
- `#hashtags`, `$TICKERS`, `r/subreddits`
- Discord invites (`discord.gg/…`, `discord.com/invite/…`)
- brackets left empty after stripping — `()`, `[]`, `{}`

then normalizes whitespace and blank-line runs.

## Development

```bash
cargo test      # unit tests (clean rules + ingest)
cargo clippy
```

## Status

Phase 1: CLI scaffold, cleaning module, and Twitter + textfiles ingest.
Planned next: GitHub ingest, role/topic catalog, chat-JSONL build stage, and a
voice-fidelity eval harness.
