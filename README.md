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

## Roadmap

- **v0.1:** TinyStories (simple English)
- **v0.2:** general knowledge (FineWeb-Edu / SmolLM-Corpus)
- **v0.3:** personal fine-tuning on your own writing and chats
- **v0.4:** chat-format training (SmolTalk)
- **v0.5:** a router that decides when Starseed answers itself and when it hands off to a larger Ollama model
