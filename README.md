# Starseed

A small language model built from scratch: its own tokenizer, its own transformer, its own training loop. The long-term goal is a model personalized to its owner. It runs as the personality layer, with a larger local model behind it for heavy reasoning.

## What's in v0.1.0

- **Tokenizer:** byte-level BPE written from scratch (`starseed/tokenizer.py`). It can encode any text, and the default vocabulary is 8,192 tokens.
- **Model:** a decoder-only transformer with RoPE, RMSNorm, SwiGLU and tied embeddings (`starseed/model.py`).
- **Presets:**

  | Preset | Size | Use |
  |---|---|---|
  | spark | ~1.9M | Quick tests |
  | ember | ~30M | TinyStories (stage 1) |
  | nova | ~91M | Later stages |

- **Training:**
  - Picks the precision automatically: bf16 on Ampere and Ada cards (RTX A2000, RTX 2000 Ada, RTX 30xx/40xx), fp16 on Turing cards (RTX 2060, GTX 1650, T4), and fp32 on CPU.
  - Resumes automatically, and checkpoints are written safely so a crash can't corrupt them.
  - If the GPU runs out of memory, it halves the batch size automatically.
  - Saves a separate best checkpoint based on validation loss.
- **CI:** every push to `main` runs the tokenizer tests and a CPU smoke test. If they pass, it publishes a release named `vX.Y.Z`.

## Setup

Linux (RTX 2060, or the server):

```bash
scripts/setup_linux.sh
scripts/train_linux.sh ember
```

Windows (GTX 1650):

```bat
scripts\setup_windows.bat
scripts\train_windows.bat ember
```

The first run downloads TinyStories (about 2 GB), trains the tokenizer, and encodes the data. Later runs skip all of that. You can stop training at any time; running the script again resumes it.

## Commands

```bash
python -m starseed sync                              # Stella's chats, from StellAI
python -m starseed ladder show                       # how the models compare
python -m starseed info                              # version, GPU, bf16 support
python -m starseed prepare --out data/tinystories    # or: --source file --train-file my.txt
python -m starseed train --preset ember --steps 20000
python -m starseed sample --checkpoint runs/ember/best.pt --prompt "Once upon a time"
```

### Batch sizes for `--batch-size` (approximate)

| Card | Preset | Batch size |
|---|---|---|
| GTX 1650 (4 GB) | spark | 32 |
| GTX 1650 (4 GB) | ember | 4–8 |
| RTX 2060 (6 GB) | ember | 16 |
| RTX 2000 Ada (16 GB) | ember | 32–48 |
| RTX 2000 Ada (16 GB) | nova | 16 |

If a value is too high, Starseed lowers it automatically.

## v0.2: Stella, big datasets, the ladder

### Stella sync (no files to move)

Pull Stella's training set straight from your StellAI server (v0.57 or newer). The address is the same one you use for the web chat:

```bash
python -m starseed sync --hub http://SERVER:8092 --key YOUR_API_KEY --save   # first time
python -m starseed sync                                                     # after that
```

Each sync merges new chats into `data/stella/stella.txt`, and tone pairs into `data/stella/pairs.jsonl`, with no duplicates. Dated copies go in `data/stella/raw/`. To sync every night:

- Linux: add `0 3 * * * cd ~/Starseed && .venv/bin/python -m starseed sync` to `crontab -e`.
- Windows: create a Task Scheduler task that runs `.venv\Scripts\python -m starseed sync` in the Starseed folder.

### Big datasets (Parquet and Hugging Face)

```bash
# A Hugging Face dataset, downloaded one Parquet file at a time (each deleted after use):
python -m starseed prepare --out data/fineweb-edu --source hf --dataset HuggingFaceFW/fineweb-edu \
    --hf-path sample/10BT --max-mb 2000 --tokenizer data/tinystories/tokenizer.json
# Parquet files you already have:
python -m starseed prepare --out data/mine --source parquet --train-file "downloads/*.parquet" --text-column text
```

`--tokenizer` reuses an existing vocabulary so models stay comparable. Gated datasets need `HF_TOKEN` set. Check each dataset's licence before training on it.

### The model ladder

Every model takes the same exam and the best one is kept as champion.

```bash
python -m starseed ladder init --exam data/tinystories/raw/val.txt   # once
python -m starseed ladder show --samples 2                           # scores, growth, what each one writes
python -m starseed ladder judge --url http://SERVER:8080             # optional: Stella's Qwen grades the samples
```

- **Automatic scoring:** after `train`, the best checkpoint is scored and added by itself (skip it with `--no-ladder`).
- **The score:** bits per byte, where lower is better. It's measured per byte of text, so models with different tokenizers compare fairly.
- **The champion:** always sits at `ladder/champion/model.pt`. Older models stay in `ladder/models/` for rollback until you run `ladder prune --keep 5`.
- **Choosing by the judge:** `ladder rule --by judge` makes the judge's grades pick the champion.

### Sharing the card with Stella, and saving memory

| Option | What it does | Cost |
|---|---|---|
| `--polite` | Pauses training while something else (Stella answering) is using the GPU | Only waits when the card is busy |
| `--grad-checkpoint` | Recomputes activations during backward instead of keeping them | About 30% slower, much less memory |
| `--loss-chunk 2048` | Computes the loss in pieces, never holding all the scores at once | Small |

### Run settings in a file

`configs/` holds ready-made runs: `ember-2060.toml`, `nova-ada.toml` (polite, for the server) and `nova-1650.toml` (memory savers on). Run one with:

```bash
python -m starseed train --config configs/nova-ada.toml
```

Flags given on the command line win over the file. Each run also writes the exact settings it used to `run.json`.

## Roadmap

- **v0.1 (done):** TinyStories (simple English)
- **v0.2 (done):** Stella sync, Parquet and Hugging Face datasets, the model ladder, idle-aware training, memory savers, config files
- **v0.3:** general knowledge (FineWeb-Edu / SmolLM-Corpus) and distillation from Qwen
- **v0.4:** chat training (SmolTalk, Alpaca/ShareGPT formats), Stella's personality, tone pairs (ORPO/SimPO)
- **v0.5:** multi-GPU training, and the router in StellAI
- **v0.6:** the graft track (a pruned small Qwen) racing the pure track on the ladder
