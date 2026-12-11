"""Byte-level BPE tokenizer, written from scratch (no external tokenizer libraries).

Text is split into word-like chunks, each chunk is turned into UTF-8 bytes,
and frequent byte pairs are merged into new tokens. Any text can be encoded,
because every single byte (0-255) is always in the vocabulary.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

# Splits text into chunks: contractions, words with an optional leading space,
# short number runs, punctuation runs, and whitespace.
SPLIT_PATTERN = re.compile(
    r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|\s+(?!\S)|\s+"
)

EOT = "<|endoftext|>"


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None, special: list[str] | None = None):
        self.merges: list[tuple[int, int]] = list(merges or [])
        self.ranks: dict[tuple[int, int], int] = {p: i for i, p in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        self.special: dict[str, int] = {}
        for tok in (special or [EOT]):
            self.special[tok] = 256 + len(self.merges) + len(self.special)
        self.special_inv = {v: k for k, v in self.special.items()}
        self._cache: dict[str, list[int]] = {}

    # ---------------------------------------------------------------- info
    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special)

    @property
    def eot_id(self) -> int:
        return self.special[EOT]

    # ------------------------------------------------------------ training
    @classmethod
    def train(cls, text: str, vocab_size: int = 8192, verbose: bool = False) -> "Tokenizer":
        """Learn merges from `text` until the vocab reaches `vocab_size`."""
        n_special = 1
        n_merges = vocab_size - 256 - n_special
        if n_merges < 0:
            raise ValueError("vocab_size must be at least 257")

        # Count each distinct chunk once; merges then work on unique chunks only.
        chunk_counts: Counter[str] = Counter()
        for part in text.split(EOT):
            chunk_counts.update(SPLIT_PATTERN.findall(part))

        words: list[list[int]] = []
        freqs: list[int] = []
        for chunk, f in chunk_counts.items():
            words.append(list(chunk.encode("utf-8")))
            freqs.append(f)

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            f = freqs[wi]
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                where[p].add(wi)

        merges: list[tuple[int, int]] = []
        for m in range(n_merges):
            if not pair_counts:
                break
            best = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            pair, count = best
            if count < 2:
                break
            new_id = 256 + m
            merges.append(pair)
            for wi in list(where.get(pair, ())):
                w = words[wi]
                f = freqs[wi]
                # remove this word's old pairs
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                    where[p].discard(wi)
                # merge
                out, i = [], 0
                while i < len(w):
                    if i < len(w) - 1 and w[i] == pair[0] and w[i + 1] == pair[1]:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(w[i])
                        i += 1
                words[wi] = out
                for p in zip(out, out[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
            where.pop(pair, None)
            if verbose and (m + 1) % 500 == 0:
                print(f"  merges {m + 1}/{n_merges}")
        return cls(merges)

    # ------------------------------------------------------------ encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            best_rank, best_i = None, -1
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_rank is None:
                break
            ids = ids[:best_i] + [256 + best_rank] + ids[best_i + 2:]
        if len(self._cache) < 500_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        out: list[int] = []
        parts = text.split(EOT) if allow_special else [text]
        for n, part in enumerate(parts):
            if n > 0:
                out.append(self.eot_id)
            for chunk in SPLIT_PATTERN.findall(part):
                out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: list[int]) -> str:
        buf = bytearray()
        pieces: list[str] = []
        for i in ids:
            if i in self.special_inv:
                pieces.append(buf.decode("utf-8", errors="replace"))
                buf = bytearray()
                pieces.append(self.special_inv[i])
            else:
                buf.extend(self.vocab.get(i, b""))
        pieces.append(buf.decode("utf-8", errors="replace"))
        return "".join(pieces)

    # ---------------------------------------------------------- save/load
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "starseed-bpe", "version": 1,
                       "merges": self.merges, "special": list(self.special)}, f)

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls([tuple(m) for m in d["merges"]], d.get("special"))
