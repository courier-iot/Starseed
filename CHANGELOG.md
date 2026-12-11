# Starseed changelog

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
