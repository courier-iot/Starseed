# Starseed changelog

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
