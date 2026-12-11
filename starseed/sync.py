"""Stella sync: pull Stella's training set straight from the StellAI server, no files to move by hand.

    python -m starseed sync --hub http://SERVER:PORT --key YOUR_API_KEY --save   # first time (remembers both)
    python -m starseed sync                                                     # every night after that

Each sync downloads the Starseed text and the tone pairs, keeps a dated copy, and merges them into
data/stella/stella.txt and data/stella/pairs.jsonl without duplicates, so the set only grows.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request

from .tokenizer import EOT

HUB_FILE = os.path.join(".starseed", "hub.json")


def save_hub(hub: str, key: str, path: str = HUB_FILE) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # the key stays private
    with os.fdopen(fd, "w") as f:
        json.dump({"hub": hub.rstrip("/"), "key": key}, f)
    os.replace(path + ".tmp", path)


def load_hub(path: str = HUB_FILE) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def fetch_export(hub: str, key: str, fmt: str, timeout: float = 120) -> bytes:
    req = urllib.request.Request(f"{hub.rstrip('/')}/training/export?format={fmt}",
                                 headers={"Authorization": "Bearer " + key, "User-Agent": "Starseed"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        if e.code == 401:
            raise RuntimeError("the StellAI server refused the API key") from None
        if e.code == 404:
            raise RuntimeError("this StellAI server has no export yet (it needs StellAI v0.56.0 or newer)") from None
        raise RuntimeError(f"the StellAI server answered {e.code}: {detail}") from None
    except (urllib.error.URLError, OSError) as e:
        raise RuntimeError(f"couldn't reach the StellAI server at {hub} ({e})") from None


def _docs(text: str) -> list[str]:
    return [d.strip() for d in text.split(EOT) if d.strip()]


def _key(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def merge_text(existing: str, new: str) -> tuple[str, int]:
    """(merged text, documents added). Order is kept: old ones first, new ones after."""
    docs = _docs(existing)
    seen = {_key(d) for d in docs}
    added = 0
    for d in _docs(new):
        k = _key(d)
        if k not in seen:
            seen.add(k)
            docs.append(d)
            added += 1
    return "".join(d + "\n" + EOT + "\n" for d in docs), added


def merge_lines(existing: str, new: str) -> tuple[str, int]:
    lines = [ln for ln in existing.splitlines() if ln.strip()]
    seen = set(lines)
    added = 0
    for ln in new.splitlines():
        if ln.strip() and ln not in seen:
            seen.add(ln)
            lines.append(ln)
            added += 1
    return "".join(ln + "\n" for ln in lines), added


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def _write(path: str, text: str) -> None:
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def sync(hub: str | None = None, key: str | None = None, out_dir: str = "data/stella") -> dict:
    saved = load_hub()
    hub = hub or saved.get("hub")
    key = key or saved.get("key")
    if not hub or not key:
        raise RuntimeError("give --hub and --key the first time (add --save to remember them)")
    os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M")
    text = fetch_export(hub, key, "starseed").decode("utf-8", "replace")
    _write(os.path.join(out_dir, "raw", f"stella-starseed-{stamp}.txt"), text)
    merged, added = merge_text(_read(os.path.join(out_dir, "stella.txt")), text)
    _write(os.path.join(out_dir, "stella.txt"), merged)
    result = {"hub": hub, "new_chats": added, "total_chats": len(_docs(merged)), "new_pairs": 0, "total_pairs": 0}
    try:
        pairs = fetch_export(hub, key, "pairs").decode("utf-8", "replace")
    except RuntimeError as e:     # an older StellAI (before 0.57) has no tone pairs: the text still synced
        result["pairs_note"] = str(e)
        pairs = ""
    if pairs.strip():
        _write(os.path.join(out_dir, "raw", f"stella-pairs-{stamp}.jsonl"), pairs)
    merged_p, added_p = merge_lines(_read(os.path.join(out_dir, "pairs.jsonl")), pairs)
    _write(os.path.join(out_dir, "pairs.jsonl"), merged_p)
    result.update(new_pairs=added_p, total_pairs=len(merged_p.splitlines()))
    with open(os.path.join(out_dir, "sync-log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": stamp, **{k: v for k, v in result.items() if k != "hub"}}) + "\n")
    return result
