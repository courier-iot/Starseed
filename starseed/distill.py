"""Distillation from Qwen: the bigger model on your server writes teaching text, and Starseed learns from it.

    python -m starseed distill generate --url http://SERVER:8080 --n 5000      # resumable: run it again to go on
    python -m starseed distill status
    python -m starseed distill export --out data/distill/train.txt             # then: prepare --source file …

Each piece is a topic (from starseed/distill_topics.txt or your own --topics file) written in one of several styles:
an explanation for a curious reader, a short story, questions and answers, step-by-step instructions, a Stella-style
conversation. Mixing topics and styles keeps the text varied, the way TinyStories and Cosmopedia were made.

This is sequence-level distillation (Qwen's text, not Qwen's probabilities): Starseed has its own tokenizer, so it
can't copy Qwen's per-token probabilities directly. It works over any OpenAI-compatible server, such as StellAI's
llama-server, and goes one request at a time so Stella stays responsive.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request

from .tokenizer import EOT

TOPICS_FILE = os.path.join(os.path.dirname(__file__), "distill_topics.txt")
STYLES = {
    "explain": "Explain {topic} to a curious 14-year-old in about {words} words. Use plain language, one concrete "
               "example, and no headings or lists.",
    "story": "Write a short story of about {words} words for children that teaches something true about {topic}. "
             "Simple words, a clear beginning, middle and end.",
    "qa": "Write {n} questions a curious person might ask about {topic}, each followed by a clear, correct answer of "
          "two or three sentences. Format: 'Q: …' then 'A: …'.",
    "howto": "Explain step by step how {topic} works or how to do it, in about {words} words of plain prose (numbered "
             "steps are fine). Mention one common mistake.",
    "chat": "Write a short conversation (6 to 10 lines) where a user asks Stella, a warm and capable assistant with a "
            "light space-explorer touch, about {topic}. Format each line as 'User: …' or 'Stella: …'. Stella is "
            "concise, accurate and friendly.",
}
THINK = re.compile(r"<think>.*?</think>", re.S)


def load_topics(path: str | None = None) -> list[str]:
    with open(path or TOPICS_FILE, encoding="utf-8") as f:
        topics = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    if not topics:
        raise ValueError("the topics file is empty")
    return topics


def make_job(i: int, topics: list[str], styles: list[str], seed: int = 7) -> dict:
    """The i-th piece of work, always the same for the same i (so a run can stop and resume)."""
    rng = random.Random(f"{seed}-{i}")
    topic, style = rng.choice(topics), rng.choice(styles)
    prompt = STYLES[style].format(topic=topic, words=rng.choice([150, 250, 350]), n=rng.choice([3, 4, 5]))
    return {"i": i, "topic": topic, "style": style, "prompt": prompt}


def clean(text: str) -> str:
    text = THINK.sub("", text or "")
    text = text.replace(EOT, "").replace("<|im_end|>", "").strip()
    return re.sub(r"\n{3,}", "\n\n", text)


def ask(url: str, prompt: str, key: str = "", model: str = "", max_tokens: int = 700, temperature: float = 0.8,
        timeout: float = 600) -> str:
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}       # Qwen3: answer directly, no thinking block
    if model:
        body["model"] = model
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def _done(path: str) -> tuple[set[int], set[str]]:
    ids, hashes = set(), set()
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue      # a line cut off by a stop: that piece is simply made again
                ids.add(row["i"])
                hashes.add(row.get("hash", ""))
    except OSError:
        pass
    return ids, hashes


def generate(url: str, n: int, out: str = "data/distill/pieces.jsonl", topics_file: str | None = None,
             styles: list[str] | None = None, key: str = "", model: str = "", max_tokens: int = 700,
             min_chars: int = 200, seed: int = 7, pause: float = 0.0, say=print, asker=ask) -> dict:
    """Makes pieces 0..n-1 that aren't done yet, appending each to `out` (JSONL) as soon as it's written."""
    topics = load_topics(topics_file)
    styles = styles or list(STYLES)
    unknown = [s for s in styles if s not in STYLES]
    if unknown:
        raise ValueError(f"unknown style(s): {', '.join(unknown)}; choose from {', '.join(STYLES)}")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done_ids, hashes = _done(out)
    made = skipped = failed = 0
    t0 = time.time()
    if os.path.isfile(out) and os.path.getsize(out):
        with open(out, "rb") as f:       # a run stopped mid-line: start the next piece on a line of its own
            f.seek(-1, os.SEEK_END)
            ends_clean = f.read(1) == b"\n"
        if not ends_clean:
            with open(out, "a", encoding="utf-8") as f:
                f.write("\n")
    with open(out, "a", encoding="utf-8") as f:
        for i in range(n):
            if i in done_ids:
                continue
            job = make_job(i, topics, styles, seed)
            try:
                text = clean(asker(url, job["prompt"], key=key, model=model, max_tokens=max_tokens))
            except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
                failed += 1
                say(f"  piece {i}: the server didn't answer ({e}); it'll be tried again next run")
                if failed >= 5 and made == 0:
                    raise RuntimeError(f"couldn't get any text from {url}: {e}") from None
                continue
            h = hashlib.sha1(text.encode("utf-8")).hexdigest()
            if len(text) < min_chars or h in hashes:
                skipped += 1
                text = ""          # too short or a repeat: kept as done (empty) so it isn't asked again
            hashes.add(h)
            f.write(json.dumps({"i": i, "topic": job["topic"], "style": job["style"], "hash": h, "text": text},
                               ensure_ascii=False) + "\n")
            f.flush()
            made += 1
            if made % 10 == 0:
                rate = made / max(1e-9, time.time() - t0)
                say(f"  {len(done_ids) + made}/{n} pieces ({rate * 60:.1f} a minute)")
            if pause:
                time.sleep(pause)
    return {"made": made, "skipped": skipped, "failed": failed, "total_done": len(done_ids) + made, "target": n}


def status(path: str = "data/distill/pieces.jsonl") -> dict:
    rows, chars, by_style = 0, 0, {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if not r.get("text"):
                    continue
                rows += 1
                chars += len(r["text"])
                by_style[r["style"]] = by_style.get(r["style"], 0) + 1
    except OSError:
        pass
    return {"pieces": rows, "mb": round(chars / 1e6, 2), "by_style": by_style}


def export(src: str = "data/distill/pieces.jsonl", out: str = "data/distill/train.txt") -> dict:
    """The pieces as one text file, one per <|endoftext|>, ready for prepare --source file."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    n = 0
    with open(src, encoding="utf-8") as f, open(out + ".part", "w", encoding="utf-8") as o:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("text"):
                o.write(r["text"] + "\n" + EOT + "\n")
                n += 1
    os.replace(out + ".part", out)
    return {"pieces": n, "path": out}
