# Starseed guide

Everything Starseed does, step by step. The [README](../README.md) is the short version.

- [The basics: tokenizer, model, training](#the-basics-tokenizer-model-training)
- [Setting up](#setting-up)
- [Every command](#every-command)
- [Stella sync, big datasets and the ladder](#stella-sync-big-datasets-and-the-ladder)
- [The knowledge stage](#the-knowledge-stage)
- [Chat, personality and tone](#chat-personality-and-tone)
- [Serving Stella, and two graphics cards](#serving-stella-and-two-graphics-cards)
- [Starseed's own page](#starseeds-own-page)
- [Faster learning, the multiple-choice exam and the graft track](#faster-learning-the-multiple-choice-exam-and-the-graft-track)

## The basics: tokenizer, model, training

- **Tokenizer:** byte-level BPE written from scratch (`starseed/tokenizer.py`). It can encode any text, and the default vocabulary is 8,192 tokens.
- **Model:** a decoder-only transformer with RoPE, RMSNorm, SwiGLU and tied embeddings (`starseed/model.py`).
- **Presets:**

  | Preset | Size | Use |
  |---|---|---|
  | spark | ~1.9M | Quick tests |
  | ember | ~30M | TinyStories (stage 1) |
  | nova | ~91M | Later stages |
  | comet | ~320M | Two cards (16k vocab) |

- **Training:**
  - Picks the precision automatically: bf16 on Ampere and Ada cards (RTX A2000, RTX 2000 Ada, RTX 30xx/40xx), fp16 on Turing cards (RTX 2060, GTX 1650, T4), and fp32 on CPU.
  - Resumes automatically, and checkpoints are written safely so a crash can't corrupt them.
  - If the GPU runs out of memory, it halves the batch size automatically.
  - Saves a separate best checkpoint based on validation loss.
- **CI:** every push to `main` runs the tests and a CPU smoke test. If they pass, it publishes a release named `vX.Y.Z` with the project attached.

## Setting up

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

## Every command

```bash
python -m starseed chat                              # talk to the champion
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

## Stella sync, big datasets and the ladder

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

## The knowledge stage

Starseed learns general knowledge from educational web text, plus text Qwen writes for it (distillation).

```bash
# 1. Qwen writes teaching text (resumable: stop it any time and run it again; one request at a time):
python -m starseed distill generate --url http://SERVER:8080 --n 20000
python -m starseed distill export

# 2. Educational web text. Its tokenizer becomes the shared one:
python -m starseed prepare --out data/fineweb-edu --source hf --dataset HuggingFaceFW/fineweb-edu \
    --hf-path sample/10BT --max-mb 3000 --vocab 16384

# 3. Everything else uses the same tokenizer, so it can be mixed:
python -m starseed prepare --out data/distill --source file --train-file data/distill/train.txt \
    --tokenizer data/fineweb-edu/tokenizer.json
python -m starseed sync
python -m starseed prepare --out data/stella --source file --train-file data/stella/stella.txt \
    --tokenizer data/fineweb-edu/tokenizer.json

# 4. Train on the mix (configs/knowledge-ada.toml: 75% web, 22% Qwen, 3% Stella):
python -m starseed train --config configs/knowledge-ada.toml
```

- **Distillation:** Qwen writes on about 235 topics in five styles (explanations, stories, Q&A, how-tos, Stella conversations). Use your own list with `--topics my_topics.txt`, or limit the styles with `--styles explain,qa`. Qwen's thinking blocks are removed automatically.
- **Two kinds of distillation:** this is sequence-level ("Qwen writes, Starseed learns"). Token-level distillation would need the same tokenizer as Qwen, so it waits for the graft track.
- **`--mix DIR:WEIGHT`:** trains on several prepared datasets at once (`data_mix` in a config file). Every part must share a tokenizer, and Starseed checks this.
- **`--init-from CHECKPOINT`:** starts a new run from an earlier model's weights (same tokenizer), for example `--init-from ladder/champion/model.pt` to keep teaching the champion something new.
- **`python -m starseed tokenizer FILE… --vocab 16384`:** trains one tokenizer from a sample of several files, when you'd rather not use FineWeb's.

The ladder compares the TinyStories models and the knowledge models fairly, even though their tokenizers differ, because it scores in bits per byte. For a fair knowledge exam, start a second ladder on general text: `ladder init --ladder-dir ladder-knowledge --exam data/fineweb-edu/raw/val_split.txt`.

## Chat, personality and tone

Starseed becomes a chat model with Stella's voice. It learns only from her replies, never from what the user typed.

```bash
# 1. Conversations, written with the knowledge model's tokenizer:
python -m starseed prepare-chat --out data/smoltalk --source hf --dataset HuggingFaceTB/smoltalk \
    --hf-config all --max-examples 200000 --tokenizer data/fineweb-edu/tokenizer.json
python -m starseed sync
python -m starseed prepare-chat --out data/stella-chat --source file --train-file data/stella/stella.txt \
    --tokenizer data/fineweb-edu/tokenizer.json

# 2. Chat training from the knowledge champion (configs/stella-ada.toml):
python -m starseed train --config configs/stella-ada.toml

# 3. Talk to her:
python -m starseed chat --checkpoint runs/stella/best.pt

# 4. Her tone, from your corrections in StellAI (the tone pairs that sync collects):
python -m starseed tone --init-from runs/stella/best.pt --method simpo --ladder
```

- **`prepare-chat` formats:**
  - OpenAI/SmolTalk `messages`
  - ShareGPT `conversations`
  - Alpaca `instruction`/`input`/`output`
  - Stella's own text export

  It reads JSON lines, JSON, Parquet or a Hugging Face dataset. Conversations go in as `User: …` / `Stella: …`, and only her replies (and where she stops) are learned.
- **Chat data mixes with text data:** the config keeps 10% FineWeb-Edu, so the knowledge stage isn't forgotten.
- **`chat`:** talk in the terminal (`/reset` starts over), or send one message with `--once "…"`.
- **`tone`:** SimPO (the default) or ORPO. Neither needs a second copy of the model in memory, unlike DPO. A tenth of the pairs are held back, and it reports how often she prefers the answer you wanted, before and after. The result is `runs/tone/tone.pt`, and `--ladder` scores it too.

## Serving Stella, and two graphics cards

### Starseed as Stella's voice

```bash
python -m starseed serve      # the ladder's champion, on the CPU, at http://127.0.0.1:8093
```

- **How StellAI uses it:** StellAI v0.59+ talks to it the same way it talks to llama-server, so it can start it by itself. In Settings → Starseed, give it this folder, then pick Shadow (it answers quietly beside Qwen so you can compare) or Router (it answers what it's good at).
- **Confidence:** every reply carries a confidence score (the average log-probability of the words she chose). StellAI hands anything she's unsure of to Qwen.
- **A new champion loads by itself:** when the checkpoint changes, the next request picks it up with no restart.
- **CPU by default:** a model this size answers in a second or two on the CPU, which leaves the graphics card to Qwen. Use `--device cuda` to run it on the card.
- **Faster replies:** generation keeps a cache of what she has already read, so each new word costs one word's work instead of the whole conversation's.
- **By hand:** `scripts/serve_linux.sh` and `scripts/serve_windows.bat`. Use `--host 0.0.0.0 --key SECRET` to let other computers reach it.

### Two graphics cards

```bash
python -m starseed train --config configs/comet-2ada.toml --gpus 2
```

- **How it splits:** one training copy runs per card. Each trains on its own batches, and they average their gradients every step, so it's about 1.8× faster. Only the first copy logs, saves and scores on the ladder.
- **comet (~320M) preset:** sized for two 16 GB cards, with the memory savers on.
- **Platform:** multi-card training is for Linux (it uses NVIDIA's NCCL library). The smoke test also checks it with two CPU processes.
- **Out of memory:** with several cards, the batch size can't shrink by itself, so it stops with advice instead.

## Starseed's own page

`starseed serve` also serves a web page on the same port, in the Stellar theme.

| Tab | What's there |
|---|---|
| Overview | What's being served, the champion, Stella sync (with Sync now), what's running |
| Ladder | Growth chart, every model's scores and samples, the champion rule, pruning |
| Training | Start a run from `configs/` (polite by default), stop it, live loss chart and log |
| Data | Prepared datasets, distillation progress, Write more, Export |
| Chat | Talk to the champion or any model on the ladder, with how sure it was |
| Settings | Nightly sync time, the ladder's exam, the judge |

- **Server or PC, no screen needed:** `serve --network --key SECRET` makes the page reachable from your home network and Tailscale, at `http://SERVER:8093/`. Addresses from the open internet are always refused, even if a port is forwarded by mistake. Without `--network` it answers only the computer it runs on.
- **The key:** the browser asks once. StellAI's Open Starseed button carries it, so that's one click.
- **Started by StellAI (v0.60+):** StellAI starts it with `--network` and its own key, and passes its address and a dedicated key for Stella sync. Starseed saves those and **syncs every night** by itself (at 3:00 by default; change it in Settings).
- **Before a model exists:** the page still works. Replies to StellAI start as soon as the ladder has a champion.
- **Only Starseed's own commands run:** the page can start training (a config from `configs/`), distillation, export, sync and judging, nothing else.

## Faster learning, the multiple-choice exam and the graft track

**Optimizers** (`--optimizer`, or `optimizer = "..."` in a config):

- `adamw`: the default, as before.
- `adamw8`: bitsandbytes' paged 8-bit AdamW. The optimizer's memory takes about a quarter of the room, and it's paged out to RAM when the card is full. Good for the GTX 1650 and the 2060, or for leaving Stella more of a shared card.
- `muon`: Muon for the big matrices inside the blocks, AdamW for the rest. Each update is made "orthogonal" (every direction moves by a similar amount), which learns noticeably more per step on small transformers. It has its own learning rate (`--muon-lr`, default 0.02) that follows the same warmup and decay. Our own implementation of the published method (Keller Jordan's Muon, as used in nanochat).
- Switching optimizer on a run that's resuming keeps the weights and starts the optimizer fresh (it says so).

**The multiple-choice exam** (the ladder's `core` score, in the spirit of nanochat's CORE):

```bash
python -m starseed ladder tasks                       # fetch HellaSwag, ARC-Easy and OpenBookQA (300 questions each)
python -m starseed ladder tasks --add my-questions.jsonl   # or your own: {"context", "choices": [...], "answer": 0}
python -m starseed ladder rule --by core              # optional: let it choose the champion
```

- Every model added to the ladder from then on is asked the same questions. Each answer is scored by how likely the model finds it (per token, so long answers aren't punished), and its pick is the likeliest.
- **core** is accuracy above chance averaged over the tasks: 0 is guessing, 1 is all right. Small models sit near 0 for a long time, so any rise is real. It shows beside bits per byte in `ladder show`, the export and the web page. Also on the page: Settings → *Multiple-choice exam*.

**The graft track:** start from a small open model instead of from nothing, cut it down, and retrain it as Starseed. It races the from-scratch models on the same ladder.

```bash
python -m starseed graft fetch HuggingFaceTB/SmolLM2-360M          # graft/smollm2-360m/: teacher.pt, tokenizer.json
python -m starseed prepare --source hf --hf-dataset HuggingFaceFW/fineweb-edu --hf-path sample/10BT \
    --tokenizer graft/smollm2-360m/tokenizer.json --out data/graft-edu --max-mb 2000
python -m starseed graft prune graft/smollm2-360m --calib data/graft-edu --layers 24 --ffn 0.6
python -m starseed train --config configs/graft-ada.toml
```

- **fetch** downloads the model and turns it into a Starseed checkpoint (same layers: rotary positions, RMSNorm, SwiGLU, tied embeddings, plus grouped key/value heads, new in 0.7). It fits Llama-style models with tied embeddings, no biases and at most 65,535 words in the vocabulary: SmolLM2 135M, 360M and 1.7B (Apache 2.0).
- **prune** measures on a few batches of your data how much each layer changes what passes through it, and how active each feed-forward channel is. It keeps the layers that matter most and the most active share of channels (NVIDIA's Minitron recipe, our own code). `graft/<model>/prune.json` says what was kept.
- **train** starts from the cut model (`init_from = start.pt`) and also learns from the uncut original (`teacher = teacher.pt`, `distill_weight = 0.5`): half from the text, half from matching the original's guesses. That recovers most of what the cut lost. `--teacher` works for any two models with the same tokenizer.
- A grafted model **keeps its source's tokenizer and licence** (it says so in `graft/<model>/SOURCE.txt`); the from-scratch track stays entirely yours. Data for it must be prepared with its `tokenizer.json`, and every other command (chat, serve, the ladder, tone) works with it unchanged.
- From the web page: Settings → *Graft track* fetches SmolLM2 135M or 360M and cuts it down; Training runs `graft-ada`.

## The self-test

```bash
python -m starseed selftest            # the graphics card if there is one
python -m starseed selftest --device cpu
```

- Every part, tiny, on this machine, in a minute or two: a training step, gradient checkpointing, grouped heads and the cache, Muon, 8-bit AdamW, learning from a teacher, cutting a model down, the multiple-choice exam. Each line says ok, skip or FAIL, what went wrong, and how much of the card it used.
- It builds its models from random numbers (no data, no downloads), so a failure points at this machine (driver, PyTorch, bitsandbytes), not at your data. Run it after installing, after a driver or PyTorch update, or before a long run. On the web page: Settings → *Self-test*.

