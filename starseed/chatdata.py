"""Chat training data: conversations in the common formats, turned into tokens plus a mask that says which tokens
Starseed learns from (only Stella's replies, never what the user typed).

    python -m starseed prepare-chat --out data/smoltalk --source hf --dataset HuggingFaceTB/smoltalk \\
        --hf-config all --max-examples 200000 --tokenizer data/fineweb-edu/tokenizer.json
    python -m starseed prepare-chat --out data/stella-chat --source file --train-file data/stella/stella.txt \\
        --tokenizer data/fineweb-edu/tokenizer.json

Formats read (one conversation per JSON line, a JSON array, Parquet rows, or Starseed text):
  · messages:  {"messages": [{"role": "user", "content": "…"}, {"role": "assistant", "content": "…"}]}  (SmolTalk)
  · ShareGPT:  {"conversations": [{"from": "human", "value": "…"}, {"from": "gpt", "value": "…"}]}
  · Alpaca:    {"instruction": "…", "input": "…", "output": "…"}
  · Starseed text (.txt): "User: …" / "Stella: …" lines, conversations split by <|endoftext|> (Stella's export)

Every conversation is written the way Starseed talks:
    User: <what you said>
    Stella: <her reply>
    …<|endoftext|>
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from .tokenizer import EOT, Tokenizer

ROLE_ALIASES = {"user": "user", "human": "user", "prompter": "user", "assistant": "assistant", "gpt": "assistant",
                "bot": "assistant", "model": "assistant", "chatgpt": "assistant", "system": "system"}
IGNORE = -100


def normalize(row: dict) -> list[dict] | None:
    """Any supported format -> [{"role": user|assistant|system, "content": str}], or None if it isn't a chat."""
    if not isinstance(row, dict):
        return None
    msgs = None
    if isinstance(row.get("messages"), list):
        msgs = [(m.get("role"), m.get("content")) for m in row["messages"] if isinstance(m, dict)]
    elif isinstance(row.get("conversations"), list):
        msgs = [(m.get("from") or m.get("role"), m.get("value") or m.get("content"))
                for m in row["conversations"] if isinstance(m, dict)]
    elif "instruction" in row and "output" in row:
        q = str(row.get("instruction") or "").strip()
        extra = str(row.get("input") or "").strip()
        msgs = [("user", q + ("\n\n" + extra if extra else "")), ("assistant", row.get("output"))]
    if not msgs:
        return None
    out = []
    for role, content in msgs:
        role = ROLE_ALIASES.get(str(role or "").lower())
        text = str(content or "").replace(EOT, "").strip()
        if role and text:
            out.append({"role": role, "content": text})
    if not any(m["role"] == "assistant" for m in out) or not any(m["role"] == "user" for m in out):
        return None
    return out


def parse_starseed_text(text: str, assistant: str = "Stella") -> list[list[dict]]:
    """Stella's export (User: / Stella: lines) -> conversations. A line without a prefix continues the last turn."""
    convs = []
    for block in text.split(EOT):
        msgs = []
        for line in block.strip().splitlines():
            if line.startswith("User:"):
                msgs.append({"role": "user", "content": line[5:].strip()})
            elif line.startswith(assistant + ":"):
                msgs.append({"role": "assistant", "content": line[len(assistant) + 1:].strip()})
            elif msgs:
                msgs[-1]["content"] += "\n" + line
        msgs = [m for m in msgs if m["content"].strip()]
        if any(m["role"] == "assistant" for m in msgs) and any(m["role"] == "user" for m in msgs):
            convs.append(msgs)
    return convs


def render(msgs: list[dict], assistant: str = "Stella") -> list[tuple[str, bool]]:
    """[(text, learn?)]: only the assistant's words (and the end marker) are learned."""
    parts = []
    for m in msgs:
        if m["role"] == "assistant":
            parts.append((f"{assistant}:", False))
            parts.append((" " + m["content"] + "\n", True))
        elif m["role"] == "user":
            parts.append((f"User: {m['content']}\n", False))
        else:
            parts.append((f"System: {m['content']}\n", False))
    parts.append((EOT, True))      # she learns to stop
    return parts


def prompt_text(msgs: list[dict], assistant: str = "Stella") -> str:
    """The conversation so far, ending where Stella's next reply starts (for chatting and tone pairs)."""
    return "".join(t for t, _ in render(msgs, assistant)[:-1]) + f"{assistant}:"


def encode_chat(tok: Tokenizer, msgs: list[dict], assistant: str = "Stella") -> tuple[list[int], list[int]]:
    ids, mask = [], []
    for text, learn in render(msgs, assistant):
        piece = tok.encode(text)
        ids.extend(piece)
        mask.extend([1 if learn else 0] * len(piece))
    return ids, mask


# ---- reading conversations from files ---------------------------------------------------------------------------
def iter_rows(path: str):
    """JSON lines, a JSON array, or Parquet rows (any of the files matching a pattern or in a folder)."""
    files = sorted(glob.glob(os.path.join(path, "*"))) if os.path.isdir(path) else sorted(glob.glob(path)) or [path]
    for f in files:
        if f.endswith(".parquet"):
            from .sources import _need_pyarrow
            pq = _need_pyarrow()
            for batch in pq.ParquetFile(f).iter_batches(batch_size=1024):
                yield from batch.to_pylist()
        elif f.endswith(".json"):
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            yield from (data if isinstance(data, list) else [data])
        elif f.endswith(".jsonl") or f.endswith(".ndjson"):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            yield json.loads(line)
                        except ValueError:
                            continue


def iter_conversations(source: str, train_file: str | None = None, dataset: str | None = None,
                       hf_config: str | None = None, hf_split: str = "train", hf_path: str | None = None,
                       assistant: str = "Stella", cache_dir: str = "data/_downloads"):
    if source == "file":
        if not train_file:
            raise ValueError("--train-file is required when --source file")
        if train_file.endswith(".txt"):
            with open(train_file, encoding="utf-8") as f:
                yield from parse_starseed_text(f.read(), assistant)
            return
        for row in iter_rows(train_file):
            c = normalize(row)
            if c:
                yield c
    elif source == "hf":
        from .data import download
        from .sources import hf_parquet_urls
        import urllib.parse
        if not dataset:
            raise ValueError("--dataset is required when --source hf")
        os.makedirs(cache_dir, exist_ok=True)
        for url in hf_parquet_urls(dataset, hf_config, hf_split, hf_path):
            local = os.path.join(cache_dir, urllib.parse.unquote(url.rsplit("/", 1)[-1].split("?")[0]))
            download(url, local)
            try:
                for row in iter_rows(local):
                    c = normalize(row)
                    if c:
                        yield c
            finally:
                try:
                    os.remove(local)
                except OSError:
                    pass
    else:
        raise ValueError(f"unknown source '{source}' (file or hf)")


def prepare_chat(out_dir: str, tokenizer: str, source: str = "file", train_file: str | None = None,
                 dataset: str | None = None, hf_config: str | None = None, hf_split: str = "train",
                 hf_path: str | None = None, max_examples: int | None = None, assistant: str = "Stella",
                 val_every: int = 50, max_tokens_each: int = 4096) -> dict:
    """Writes out_dir/{train,val}.bin (tokens), .mask (learn or not), .starts (where each chat begins), meta.json."""
    os.makedirs(out_dir, exist_ok=True)
    import shutil
    shutil.copy(tokenizer, os.path.join(out_dir, "tokenizer.json"))
    tok = Tokenizer.load(tokenizer)
    files = {}
    for split in ("train", "val"):
        files[split] = {"bin": open(os.path.join(out_dir, f"{split}.bin.part"), "wb"),
                        "mask": open(os.path.join(out_dir, f"{split}.mask.part"), "wb"),
                        "starts": [], "pos": 0, "chats": 0, "learn": 0}
    n = skipped = 0
    try:
        for conv in iter_conversations(source, train_file, dataset, hf_config, hf_split, hf_path, assistant,
                                       os.path.join(out_dir, "_downloads")):
            ids, mask = encode_chat(tok, conv, assistant)
            if len(ids) > max_tokens_each or not any(mask):
                skipped += 1
                continue
            f = files["val" if val_every and n % val_every == val_every - 1 else "train"]
            f["starts"].append(f["pos"])
            np.asarray(ids, dtype=np.uint16).tofile(f["bin"])
            np.asarray(mask, dtype=np.uint8).tofile(f["mask"])
            f["pos"] += len(ids)
            f["chats"] += 1
            f["learn"] += sum(mask)
            n += 1
            if n % 1000 == 0:
                print(f"\r  {n:,} conversations", end="", flush=True)
            if max_examples and n >= max_examples:
                break
    finally:
        for f in files.values():
            f["bin"].close()
            f["mask"].close()
    print()
    if files["train"]["chats"] == 0:
        raise ValueError("no conversations were found (check the format and --source)")
    if files["val"]["chats"] == 0:      # a tiny set: its last chat is also used to check progress
        files["val"]["starts"] = [0]
        shutil.copy(os.path.join(out_dir, "train.bin.part"), os.path.join(out_dir, "val.bin.part"))
        shutil.copy(os.path.join(out_dir, "train.mask.part"), os.path.join(out_dir, "val.mask.part"))
        files["val"].update(pos=files["train"]["pos"], chats=files["train"]["chats"])
    for split, f in files.items():
        for ext in ("bin", "mask"):
            os.replace(os.path.join(out_dir, f"{split}.{ext}.part"), os.path.join(out_dir, f"{split}.{ext}"))
        np.asarray(f["starts"], dtype=np.int64).tofile(os.path.join(out_dir, f"{split}.starts"))
    meta = {"kind": "chat", "vocab_size": tok.vocab_size, "eot_id": tok.eot_id, "assistant": assistant,
            "train_chats": files["train"]["chats"], "val_chats": files["val"]["chats"],
            "train_tokens": files["train"]["pos"], "val_tokens": files["val"]["pos"],
            "learned_tokens": files["train"]["learn"], "skipped": skipped, "source": source}
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"  {meta['train_chats']:,} chats to train on, {meta['val_chats']:,} to check with; "
          f"{meta['learned_tokens']:,} of {meta['train_tokens']:,} tokens are her replies")
    return meta


class ChatData:
    """Windows that start at the beginning of a conversation (several short chats packed into one window);
    targets are IGNORE wherever she shouldn't learn (the user's words, the 'Stella:' label)."""

    def __init__(self, data_dir: str, split: str = "train"):
        self.tokens = np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16, mode="r")
        self.mask = np.memmap(os.path.join(data_dir, f"{split}.mask"), dtype=np.uint8, mode="r")
        self.starts = np.fromfile(os.path.join(data_dir, f"{split}.starts"), dtype=np.int64)

    def __len__(self):
        return len(self.tokens)

    def batch(self, batch_size: int, context: int, rng: np.random.Generator):
        n = len(self.tokens)
        x = np.zeros((batch_size, context), dtype=np.int64)
        y = np.full((batch_size, context), IGNORE, dtype=np.int64)
        for b, s in enumerate(rng.choice(self.starts, size=batch_size)):
            s = int(min(s, max(0, n - context - 1)))
            seq = np.asarray(self.tokens[s:s + context + 1], dtype=np.int64)
            m = np.asarray(self.mask[s:s + context + 1])
            k = len(seq) - 1
            if k <= 0:
                continue
            x[b, :k] = seq[:-1]
            y[b, :k] = np.where(m[1:] == 1, seq[1:], IGNORE)
        return x, y


def open_part(data_dir: str, split: str):
    """A prepared dataset of either kind: plain text (TokenData) or chats (ChatData)."""
    from .data import TokenData
    try:
        with open(os.path.join(data_dir, "meta.json")) as f:
            kind = json.load(f).get("kind", "text")
    except (OSError, ValueError):
        kind = "text"
    return ChatData(data_dir, split) if kind == "chat" else TokenData(os.path.join(data_dir, f"{split}.bin"))
