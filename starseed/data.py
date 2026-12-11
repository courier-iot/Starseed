"""Dataset download, tokenizer training, and encoding to token files."""
from __future__ import annotations

import json
import os
import urllib.request
from multiprocessing import Pool

import numpy as np

from .tokenizer import EOT, Tokenizer

TINYSTORIES = {
    "train": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
    "val": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
}


def download(url: str, dest: str) -> str:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  already downloaded: {dest}")
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
            done += len(block)
            if total:
                print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()
    os.replace(tmp, dest)
    return dest


def read_text(path: str, max_mb: float | None = None) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        if max_mb:
            return f.read(int(max_mb * 1e6))
        return f.read()


def iter_docs(path: str, max_mb: float | None = None, batch_chars: int = 2_000_000):
    """Yield text blocks that end on a document boundary (EOT) where possible."""
    limit = int(max_mb * 1e6) if max_mb else None
    read = 0
    carry = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            want = batch_chars if limit is None else min(batch_chars, limit - read)
            block = f.read(want) if want > 0 else ""
            read += len(block)
            if not block:
                if carry:
                    yield carry
                return
            block = carry + block
            cut = block.rfind(EOT)
            if cut == -1:
                carry = block
                continue
            cut += len(EOT)
            yield block[:cut]
            carry = block[cut:]


# Worker state for multiprocessing (loaded once per process)
_TOK: Tokenizer | None = None


def _init_worker(tok_path: str):
    global _TOK
    _TOK = Tokenizer.load(tok_path)


def _encode_block(text: str) -> np.ndarray:
    return np.asarray(_TOK.encode(text), dtype=np.uint16)


def encode_file(src: str, dst: str, tok_path: str, max_mb: float | None, workers: int) -> int:
    total = 0
    tmp = dst + ".part"
    with open(tmp, "wb") as out:
        if workers <= 1:
            _init_worker(tok_path)
            for block in iter_docs(src, max_mb):
                arr = _encode_block(block)
                arr.tofile(out)
                total += arr.size
                print(f"\r  {total:,} tokens", end="", flush=True)
        else:
            with Pool(workers, initializer=_init_worker, initargs=(tok_path,)) as pool:
                for arr in pool.imap(_encode_block, iter_docs(src, max_mb), chunksize=1):
                    arr.tofile(out)
                    total += arr.size
                    print(f"\r  {total:,} tokens", end="", flush=True)
    print()
    os.replace(tmp, dst)
    return total


def prepare(out_dir: str, source: str = "tinystories", train_file: str | None = None,
            val_file: str | None = None, vocab_size: int = 8192, tok_sample_mb: float = 20,
            max_mb: float | None = None, workers: int | None = None, text_column: str = "text",
            dataset: str | None = None, hf_config: str | None = None, hf_split: str = "train",
            hf_path: str | None = None, tokenizer: str | None = None) -> dict:
    """Build out_dir/{tokenizer.json, train.bin, val.bin, meta.json}.

    source: tinystories | file (plain text) | parquet (local files) | hf (a Hugging Face dataset).
    tokenizer: reuse another dataset's tokenizer.json, so models trained on both share one vocabulary."""
    os.makedirs(out_dir, exist_ok=True)
    raw = os.path.join(out_dir, "raw")
    os.makedirs(raw, exist_ok=True)
    if source == "tinystories":
        train_file = download(TINYSTORIES["train"], os.path.join(raw, "train.txt"))
        val_file = download(TINYSTORIES["val"], os.path.join(raw, "val.txt"))
    elif source == "file":
        if not train_file:
            raise ValueError("--train-file is required when --source file")
    elif source == "parquet":
        from .sources import local_parquet, parquet_to_text
        if not train_file:
            raise ValueError("--train-file (a Parquet file, folder or pattern) is required when --source parquet")
        r = parquet_to_text(local_parquet(train_file), os.path.join(raw, "train.txt"), text_column, max_mb)
        print(f"  {r['mb']} MB of text from {r['files']} Parquet file(s)")
        train_file, max_mb = r["path"], None
    elif source == "hf":
        from .sources import hf_to_text
        if not dataset:
            raise ValueError("--dataset (e.g. HuggingFaceFW/fineweb-edu) is required when --source hf")
        out = os.path.join(raw, "train.txt")
        if os.path.exists(out) and os.path.getsize(out) > 0:
            print("  already downloaded: " + out)
        else:
            r = hf_to_text(dataset, out, hf_config, hf_split, hf_path, text_column, max_mb or 2000,
                           cache_dir=os.path.join(raw, "_downloads"))
            print(f"  {r['mb']} MB of text from {r['files']} Parquet file(s)")
        train_file, max_mb = out, None
    else:
        raise ValueError(f"Unknown source '{source}'")

    if not val_file:  # the first documents (about 1%, at most 5 MB) become the validation split, streamed
        val_file = os.path.join(raw, "val_split.txt")
        train_copy = os.path.join(raw, "train_split.txt")
        size = os.path.getsize(train_file)
        if max_mb:
            size = min(size, int(max_mb * 1e6))
        want = max(1, min(size // 100, 5_000_000))
        got = 0
        with open(val_file, "w", encoding="utf-8") as vf, open(train_copy, "w", encoding="utf-8") as tf:
            for block in iter_docs(train_file, max_mb, batch_chars=1_000_000):
                if got < want:
                    docs = block.split(EOT)
                    for i, d in enumerate(docs):
                        piece = d + (EOT if i < len(docs) - 1 else "")
                        if got < want:
                            vf.write(piece)
                            got += len(piece)
                        else:
                            tf.write(piece)
                else:
                    tf.write(block)
        train_file, max_mb = train_copy, None

    if not 257 <= vocab_size <= 65535:
        raise ValueError("the vocabulary must be between 257 and 65,535 tokens (token files are 16-bit)")
    tok_path = os.path.join(out_dir, "tokenizer.json")
    if tokenizer and not os.path.exists(tok_path):
        import shutil
        shutil.copy(tokenizer, tok_path)
        print(f"  using the tokenizer from {tokenizer}")
    if os.path.exists(tok_path):
        print("  tokenizer exists, reusing it")
        tok = Tokenizer.load(tok_path)
    else:
        print(f"  training tokenizer on {tok_sample_mb} MB (vocab {vocab_size})")
        tok = Tokenizer.train(read_text(train_file, tok_sample_mb), vocab_size, verbose=True)
        tok.save(tok_path)

    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    print("  encoding train split")
    n_train = encode_file(train_file, os.path.join(out_dir, "train.bin"), tok_path, max_mb, workers)
    print("  encoding val split")
    n_val = encode_file(val_file, os.path.join(out_dir, "val.bin"), tok_path, None, workers)

    meta = {"vocab_size": tok.vocab_size, "eot_id": tok.eot_id,
            "train_tokens": n_train, "val_tokens": n_val, "dtype": "uint16", "source": source}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  done: {n_train:,} train / {n_val:,} val tokens")
    return meta


class TokenData:
    """Random fixed-length windows from a uint16 token file."""

    def __init__(self, path: str):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")

    def __len__(self):
        return len(self.data)

    def batch(self, batch_size: int, context: int, rng: np.random.Generator):
        hi = len(self.data) - context - 1
        if hi <= 0:
            raise ValueError("Token file is shorter than the context length")
        starts = rng.integers(0, hi, size=batch_size)
        x = np.stack([self.data[s:s + context] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1:s + 1 + context] for s in starts]).astype(np.int64)
        return x, y


def parse_mix(items) -> list[tuple[str, float]]:
    """["data/fineweb-edu:0.7", "data/distill:0.3"] -> [(dir, weight)]. A part without a weight counts 1."""
    out = []
    for it in items:
        it = str(it).strip()
        path, _, w = it.rpartition(":") if ":" in it and it.rsplit(":", 1)[1].replace(".", "", 1).isdigit() else (it, "", "1")
        weight = float(w)
        if weight <= 0:
            raise ValueError(f"{it}: the weight must be above 0")
        out.append((path, weight))
    if not out:
        raise ValueError("the data mix is empty")
    return out


def tokenizer_fingerprint(data_dir: str) -> str:
    import hashlib
    with open(os.path.join(data_dir, "tokenizer.json"), "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


class TokenMix:
    """Batches drawn from several token files at once, each sequence picked by the parts' weights."""

    def __init__(self, parts: list[tuple[str, float]], split: str = "train"):
        fps = {tokenizer_fingerprint(d) for d, _ in parts}
        if len(fps) > 1:
            raise ValueError("every dataset in a mix needs the same tokenizer: prepare them with "
                             "--tokenizer <the same tokenizer.json>")
        from .chatdata import open_part
        self.parts = [open_part(d, split) for d, _ in parts]        # text and chat datasets can be mixed
        total = sum(w for _, w in parts)
        self.probs = np.array([w / total for _, w in parts])

    def __len__(self):
        return sum(len(p) for p in self.parts)

    def batch(self, batch_size: int, context: int, rng: np.random.Generator):
        counts = rng.multinomial(batch_size, self.probs)
        xs, ys = [], []
        for part, n in zip(self.parts, counts):
            if n:
                x, y = part.batch(int(n), context, rng)
                xs.append(x)
                ys.append(y)
        return np.concatenate(xs), np.concatenate(ys)


def train_shared_tokenizer(inputs: list[str], out: str, vocab_size: int = 16384, mb_each: float = 10) -> dict:
    """One tokenizer from a sample of several text files, so every dataset prepared with it can be mixed."""
    if not 257 <= vocab_size <= 65535:
        raise ValueError("the vocabulary must be between 257 and 65,535 tokens (token files are 16-bit)")
    parts = []
    for path in inputs:
        text = read_text(path, mb_each)
        if not text.strip():
            raise ValueError(f"{path} is empty")
        parts.append(text)
        print(f"  {path}: {len(text) / 1e6:.1f} MB")
    tok = Tokenizer.train(EOT.join(parts), vocab_size, verbose=True)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tok.save(out)
    return {"vocab": tok.vocab_size, "path": out}
