# Starseed changelog

## 0.8.0

**Added**
- **`starseed selftest`:** every part (a training step, gradient checkpointing, grouped heads with the cache, Muon, 8-bit AdamW, learning from a teacher, cutting a model down, the multiple-choice exam) on tiny random models, on the real card, in a minute or two, with the memory each used. Also a button on the web page (Settings → Self-test), and run on the processor by the GitHub smoke test.

## 0.7.2

**Changed**
- The ladder's judge asks Stella's model through `distill.ask`, the same function distillation uses, instead of its own copy of that request (it also asks Qwen to answer without a thinking block now).

## 0.7.1

**Changed**
- **Tests:** the Hugging Face tokenizer check builds its test file with the `tokenizers` library itself (a hand-written one was missing fields the library requires, which failed the v0.7 tests on GitHub). Starseed's own code is unchanged.

## 0.7.0

**Added**
- **The graft track:** `starseed graft fetch` turns a small open Llama-style model (SmolLM2 135M/360M/1.7B) into a Starseed checkpoint, and `graft prune` cuts it down by measured importance (layers that change least, quietest feed-forward channels; Minitron-style, our own code). `configs/graft-ada.toml` retrains it as Starseed.
- **Learning from a teacher:** `--teacher` (and `distill_weight`, `distill_temp`) adds matching a bigger model's guesses to the loss, for any two models with the same tokenizer.
- **Optimizers:** `--optimizer muon` (Muon for the block matrices + AdamW for the rest, with its own `--muon-lr`) and `--optimizer adamw8` (bitsandbytes' paged 8-bit AdamW).
- **Multiple-choice exam:** `ladder tasks` fetches HellaSwag, ARC and OpenBookQA questions (or `--add` your own); every model added gets a `core` score (0 = guessing, 1 = all right), and `ladder rule --by core` can choose the champion by it.
- **Grouped key/value heads** and configurable feed-forward width in the model (needed by the graft track).
- **Hugging Face tokenizers** load behind the same interface (`tokenizers` library), so a grafted model keeps its own.
- The web page: Settings → *Multiple-choice exam* and *Graft track* (fetch, cut down); new jobs, still only fixed commands.
- v0.7 tests, and smoke checks: Muon learns, the 8-bit optimizer, the teacher, pruning, the exam, and a tiny Transformers Llama model giving the same predictions once converted.

**Changed**
- Saved model settings load tolerantly (`ModelConfig.from_dict`), so newer settings never break older code paths.
- A grafted model may have a few spare vocabulary rows beyond its tokenizer.
- Config files mention the new optimizer choices; `requirements.txt` adds `tokenizers` and `bitsandbytes`.
- GitHub Actions: checkout v5 and setup-python v6 (Node 24).

## 0.6.1

**Added**
- **`docs/guide.md`:** the full step-by-step guide (every command and stage), organized by topic instead of by version.

**Changed**
- **New README** in StellAI's style: what Starseed is, what it does, private by design, one-click install from StellAI or by hand, a hardware table, a how-it-works diagram, the roadmap and the docs.

## 0.6.0

**Added**
- **Starseed's own web page** on `serve`'s port, in the Stellar theme:
  - **Overview:** what's being served, the champion, sync and running jobs.
  - **Ladder:** growth chart, scores, samples, champion rule and pruning.
  - **Training:** start runs from `configs/`, stop them, with a live loss chart and log.
  - **Data:** prepared datasets, plus distillation (write more, export).
  - **Chat:** with any model on the ladder.
  - **Settings:** sync time, the ladder's exam and the judge.
- **`serve --network`:** reachable from your home network and Tailscale. The open internet is always refused. It needs a key, which the browser asks for once (or takes from StellAI's link).
- **Nightly Stella sync built in:** at 3:00 by default. When StellAI starts Starseed, it passes its address and a dedicated key, which Starseed keeps.
- v0.6 tests (who may connect, the page's API, jobs, the nightly sync).

**Changed**
- `serve` starts even before a model exists. The page works, and replies begin once the ladder has a champion (a newly trained one loads by itself).
- Jobs started from the page can only be Starseed's own commands.

**Removed**
- Nothing.

## 0.5.0

**Added**
- **`serve`:** an OpenAI-compatible model server (the same language as llama-server) for StellAI's router.
  - Each reply carries a confidence score.
  - A new champion loads by itself, with no restart.
  - It runs on the CPU by default, which leaves the GPU to Qwen.
  - An API key is optional.
  - `scripts/serve_linux.sh` and `scripts/serve_windows.bat` run it by hand.
- **Generation cache (KV cache):** replies are several times faster, and give exactly the same words. When a conversation outgrows her memory, she keeps the last three quarters and carries on.
- **Multi-GPU training:** `train --gpus N` starts one copy per card. They share gradients each step, and only the first copy logs, saves and scores. This is for Linux.
- **comet preset:** about 320M parameters, with `configs/comet-2ada.toml` for two cards.
- **Smoke test:** checks that the cache gives the same words, that the server works, and that two-process training works.

**Changed**
- `generate` can report how sure she was of each word.

**Removed**
- Nothing.

## 0.4.0

**Added**
- **Chat training:** `prepare-chat` turns conversations into chat data that learns only from her replies (and where she stops), never from what the user typed.
  - Formats: OpenAI/SmolTalk `messages`, ShareGPT, Alpaca and Stella's own export.
  - Sources: JSON lines, JSON, Parquet or Hugging Face.
  - Several short conversations are packed into one training window.
- **Chat and text data mix:** chat data works with `train`, `--mix` and `--init-from` like any dataset, so chat data and text data can be mixed in one run.
- **`chat`:** talk to Starseed in the terminal (or `--once`). The oldest turns drop off when the conversation outgrows her memory.
- **`tone`:** learns her tone from your corrections in StellAI, using SimPO or ORPO (no second model in memory). It reports how often she prefers the answer you wanted, before and after, and `--ladder` scores the result.
- `configs/stella-ada.toml` sets up the personality stage: 65% SmolTalk, 25% Stella's chats and 10% FineWeb-Edu, starting from the champion, in polite mode.
- v0.4 tests, and a smoke test extended to chat training, the chat command and both tone methods.

**Changed**
- The loss is averaged only over the tokens she learns from. A window with nothing to learn counts as 0 instead of breaking training.

**Removed**
- Nothing.

## 0.3.0

**Added**
- **Distillation from Qwen:** `distill generate` has StellAI's model write teaching text, using about 235 topics in five styles (explanations, stories, Q&A, how-tos, Stella conversations). It's resumable, sends one request at a time so Stella stays responsive, removes thinking blocks, and skips pieces that are too short or repeated. `distill status` and `distill export` turn the pieces into a text file ready for `prepare`.
- **Data mixes:** `train --mix DIR:WEIGHT` (or `data_mix` in a config file) trains on several prepared datasets at once, and checks that they share one tokenizer.
- **Starting from a checkpoint:** `train --init-from` starts a new run from an earlier model's weights.
- **Shared tokenizer:** `python -m starseed tokenizer FILE… --vocab 16384` learns one vocabulary from a sample of several files.
- `configs/knowledge-ada.toml` sets up the knowledge stage: 75% FineWeb-Edu, 22% Qwen's text and 3% Stella's chats, on nova, in polite mode.
- Each release now has the project attached as `Starseed-vX.Y.Z.zip`.
- v0.3 tests, and a smoke test extended to data mixes and starting from a checkpoint.

**Changed**
- A vocabulary over 65,535 tokens is refused up front, since the token files are 16-bit.

**Removed**
- Nothing.

## 0.2.0

**Added**
- **Stella sync:** `python -m starseed sync` pulls Stella's chats and tone pairs from the StellAI server and merges them without duplicates. The address and key are remembered, privately, with `--save`.
- **Big datasets:** `prepare --source parquet`, for local Parquet files, and `--source hf`, for Hugging Face datasets downloaded one file at a time. `--tokenizer` reuses a vocabulary across datasets.
- **The model ladder:**
  - A fixed exam scored in bits per byte, plus fixed prompts whose samples are kept.
  - An optional judge (Stella's Qwen) grades quality and voice.
  - The champion is kept in `ladder/champion/`, with every model archived for rollback.
  - After training, the best checkpoint is scored automatically.
- **Idle-aware training:** with `--polite`, training pauses while something else is using the graphics card.
- **Memory savers:** `--grad-checkpoint` and `--loss-chunk`.
- **Run settings files:** `train --config configs/*.toml`, with ready-made configs for the 2060, the RTX 2000 Ada and the 1650. Each run records its settings in `run.json`.
- v0.2 tests (sync, dataset listings, the ladder, idle-aware waiting), and a smoke test extended to the ladder, the judge, config files, the memory savers and Parquet.

**Changed**
- The validation split is streamed: large text files are no longer read into memory whole.
- `sample` uses the ladder's champion by default.
- The setup scripts install pyarrow.
- Errors show as one plain line instead of a traceback.

**Removed**
- Nothing.

## 0.1.0

- First version: its own tokenizer and transformer, TinyStories, auto-resume, CI.
