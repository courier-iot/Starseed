"""The ladder's second exam (v0.7): multiple-choice questions, in the spirit of nanochat's CORE score.

Bits per byte says how well a model predicts text. These say whether it *understands* a little: for each question
the model scores every answer by how likely it finds it, and its pick is the most likely one. No generation, no
judge, the same for every model whatever its tokenizer.

    python -m starseed ladder tasks                    # fetch the default tasks once (300 questions each)
    python -m starseed ladder tasks --add my.jsonl     # or your own: {"context", "choices": [...], "answer": 0}

The score (`core`) is the average over tasks of accuracy above chance, from 0 (guessing) to 1 (every one right):
a 4-choice task where a model gets 40% counts (0.40 - 0.25) / 0.75 = 0.20. Small models sit near 0 for a long time;
any rise is real progress. Datasets (all on Hugging Face, check their licences): HellaSwag (MIT), ARC (CC BY-SA 4.0),
OpenBookQA (Apache 2.0).
"""
from __future__ import annotations

import json
import os
import random
import urllib.parse

TASKS = {
    "hellaswag": {"dataset": "Rowan/hellaswag", "config": None, "split": "validation"},
    "arc-easy": {"dataset": "allenai/ai2_arc", "config": "ARC-Easy", "split": "test"},
    "arc-challenge": {"dataset": "allenai/ai2_arc", "config": "ARC-Challenge", "split": "test"},
    "openbookqa": {"dataset": "allenai/openbookqa", "config": "main", "split": "test"},
}
DEFAULT_TASKS = ("hellaswag", "arc-easy", "openbookqa")
PER_TASK = 300


def _clean(t) -> str:
    return " ".join(str(t or "").replace(" [title]", ". ").split())


def parse_row(task: str, row: dict) -> dict | None:
    """One dataset row as {"context", "choices", "answer"}; None if it can't be used."""
    try:
        if task == "hellaswag":
            ctx = _clean(row.get("ctx") or (str(row.get("ctx_a", "")) + " " + str(row.get("ctx_b", ""))))
            endings = [" " + _clean(e) for e in row["endings"]]
            ans = int(row["label"])
        elif task in ("arc-easy", "arc-challenge", "openbookqa"):
            q = row.get("question_stem") if task == "openbookqa" else row.get("question")
            ch = row["choices"]
            labels, texts = list(ch["label"]), list(ch["text"])
            ctx = f"Question: {_clean(q)}\nAnswer:"
            endings = [" " + _clean(t) for t in texts]
            ans = labels.index(str(row["answerKey"]))
        else:
            ctx, endings, ans = str(row["context"]), [str(c) for c in row["choices"]], int(row["answer"])
    except (KeyError, ValueError, TypeError, IndexError):
        return None
    if not ctx or len(endings) < 2 or not 0 <= ans < len(endings) or any(not e.strip() for e in endings):
        return None
    return {"context": ctx, "choices": endings, "answer": ans}


def tasks_dir(ladder_dir: str = "ladder") -> str:
    return os.path.join(ladder_dir, "tasks")


def save_task(name: str, items: list[dict], ladder_dir: str = "ladder") -> str:
    os.makedirs(tasks_dir(ladder_dir), exist_ok=True)
    path = os.path.join(tasks_dir(ladder_dir), f"{name}.jsonl")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)
    return path


def load_tasks(ladder_dir: str = "ladder") -> dict[str, list[dict]]:
    out = {}
    d = tasks_dir(ladder_dir)
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        if f.endswith(".jsonl"):
            items = []
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        it = parse_row("own", json.loads(line))
                        if it:
                            items.append(it)
            if items:
                out[f[:-6]] = items
    return out


def add_own(path: str, ladder_dir: str = "ladder") -> dict:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                it = parse_row("own", json.loads(line))
                if it:
                    items.append(it)
    if len(items) < 10:
        raise ValueError(f"{path}: only {len(items)} usable questions (at least 10; each "
                         '{"context": ..., "choices": [...], "answer": <index>})')
    name = os.path.splitext(os.path.basename(path))[0]
    save_task(name, items, ladder_dir)
    return {"task": name, "questions": len(items)}


def fetch(names=DEFAULT_TASKS, per_task: int = PER_TASK, ladder_dir: str = "ladder", seed: int = 7) -> dict:
    """Downloads each task's questions from Hugging Face once (Parquet), keeps a fixed random `per_task` of them.
    The same questions forever after, so every model on the ladder is asked the same things."""
    from .data import download
    from .sources import _need_pyarrow, hf_parquet_urls
    pq = _need_pyarrow()
    done = {}
    for name in names:
        if name not in TASKS:
            raise ValueError(f"unknown task '{name}': choose from {', '.join(TASKS)}")
        t = TASKS[name]
        urls = hf_parquet_urls(t["dataset"], t["config"], t["split"])
        if not urls:
            raise RuntimeError(f"{t['dataset']} has no Parquet files for {t['split']}")
        cache = os.path.join(ladder_dir, "_downloads")
        os.makedirs(cache, exist_ok=True)
        local = os.path.join(cache, name + "-" + urllib.parse.unquote(urls[0].rsplit("/", 1)[-1].split("?")[0]))
        download(urls[0], local)
        rows = pq.read_table(local).to_pylist()
        items = [it for it in (parse_row(name, r) for r in rows) if it]
        random.Random(seed).shuffle(items)
        save_task(name, items[:per_task], ladder_dir)
        os.remove(local)
        done[name] = min(per_task, len(items))
        print(f"  {name}: {done[name]} questions")
    return done


def centered(acc: float, n_choices: float) -> float:
    """Accuracy above chance: 0 = guessing, 1 = all right (can dip below 0 by bad luck)."""
    chance = 1.0 / n_choices
    return (acc - chance) / (1 - chance)


def core_from(results: dict) -> float:
    if not results:
        return 0.0
    return round(sum(r["centered"] for r in results.values()) / len(results), 4)


def score(model, tok, tasks: dict[str, list[dict]], device, limit: int = 0) -> dict:
    """Asks the model every question. Each answer is scored by its average log-probability per token (so long
    answers aren't punished for being long); the model's pick is the highest."""
    import torch
    import torch.nn.functional as F
    ctx_len = model.cfg.context
    results = {}
    model.eval()
    with torch.no_grad():
        for name, items in tasks.items():
            right, n_choices = 0, 0
            use = items[:limit] if limit else items
            for it in use:
                c_ids = tok.encode(it["context"], allow_special=False) or [tok.eot_id]
                best, pick = None, -1
                for i, ch in enumerate(it["choices"]):
                    a_ids = tok.encode(ch, allow_special=False) or [tok.eot_id]
                    seq = (c_ids + a_ids)[-ctx_len:]
                    n_ans = max(1, min(len(a_ids), len(seq) - 1))
                    x = torch.tensor([seq[:-1]], device=device)
                    logits, _ = model(x)
                    lp = F.log_softmax(logits[0, -n_ans:].float(), -1)
                    tgt = torch.tensor(seq[-n_ans:], device=device)
                    s = float(lp.gather(-1, tgt[:, None]).mean())
                    if best is None or s > best:
                        best, pick = s, i
                right += pick == it["answer"]
                n_choices += len(it["choices"])
            acc = right / max(1, len(use))
            results[name] = {"accuracy": round(acc, 4), "questions": len(use),
                             "centered": round(centered(acc, n_choices / max(1, len(use))), 4)}
    return {"core": core_from(results), "tasks": results}
