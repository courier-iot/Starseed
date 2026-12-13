"""The model ladder: every saved model takes the same exam, scores are kept over time, and the best one is champion.

    python -m starseed ladder init --exam data/tinystories/raw/val.txt   # once: picks the fixed exam text
    python -m starseed ladder add runs/ember/best.pt --name "ember week 1"
    python -m starseed ladder show                                      # table + growth over time
    python -m starseed ladder judge --url http://SERVER:8080            # optional: Qwen grades the samples

Scores:
  · bits per byte (bpb) on the exam text: how well it predicts text it never trained on. Lower is better. It is
    counted per byte of text, not per token, so models with different tokenizers are compared fairly.
  · samples: what it writes for the same fixed prompts, kept so you can read how it changed.
  · judge (optional): a bigger model on your server grades the samples 1-10 for quality and for sounding like Stella.
  · core (v0.7, once `ladder tasks` has fetched them): multiple-choice questions (HellaSwag, ARC, OpenBookQA, or your
    own), scored from 0 = guessing to 1 = all right. Higher is better. See starseed/tasks.py.

The champion is the model with the lowest bpb (or the best judge score with --by judge, or the best core score with
--by core). Every model added is kept
under ladder/models/ until you prune it, so you can always roll back.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
import urllib.request
import uuid

LADDER_DIR = "ladder"
DEFAULT_PROMPTS = [
    "Once upon a time",
    "The best way to learn something new is",
    "User: Can you help me fix my code?\nStella:",
    "User: What's your favourite thing about space?\nStella:",
    "Today I learned that",
]
EXAM_MAX_MB = 1.0


def _path(*p):
    return os.path.join(LADDER_DIR, *p)


def load() -> dict:
    try:
        with open(_path("ladder.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"entries": [], "champion": None, "by": "bpb"}


def save(state: dict) -> None:
    os.makedirs(LADDER_DIR, exist_ok=True)
    with open(_path("ladder.json.tmp"), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)
    os.replace(_path("ladder.json.tmp"), _path("ladder.json"))


def ready() -> bool:
    return os.path.isfile(_path("exam.txt"))


def init(exam: str, prompts: list[str] | None = None, mb: float = EXAM_MAX_MB) -> dict:
    """Fixes the exam: the first `mb` of a text the models never train on (a validation split)."""
    os.makedirs(_path("models"), exist_ok=True)
    with open(exam, encoding="utf-8", errors="replace") as f:
        text = f.read(int(mb * 1e6))
    if len(text) < 1000:
        raise ValueError("the exam text is too short (at least 1,000 characters)")
    if os.path.isfile(_path("exam.txt")) and load()["entries"]:
        raise ValueError("this ladder already has models scored on its exam; a new exam would make old scores "
                         "meaningless (use a new folder with --ladder-dir)")
    with open(_path("exam.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(_path("prompts.json"), "w", encoding="utf-8") as f:
        json.dump(prompts or DEFAULT_PROMPTS, f, indent=1)
    state = load()
    save(state)
    return {"exam_chars": len(text), "prompts": len(prompts or DEFAULT_PROMPTS)}


def prompts() -> list[str]:
    try:
        with open(_path("prompts.json"), encoding="utf-8") as f:
            return list(json.load(f))
    except (OSError, ValueError):
        return DEFAULT_PROMPTS


def bits_per_byte(total_nats: float, n_bytes: int) -> float:
    return total_nats / math.log(2) / max(1, n_bytes)


def score_checkpoint(ckpt_path: str, device: str = "auto", max_new_tokens: int = 120) -> dict:
    """Bits per byte on the exam, plus samples for the fixed prompts."""
    import torch
    from .model import ModelConfig, Starseed
    from .tokenizer import Tokenizer
    from .train import pick_device
    device = pick_device(device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict(ck["model_config"])
    model = Starseed(mcfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tok = Tokenizer.load(os.path.join(os.path.dirname(ckpt_path), "tokenizer.json"))
    with open(_path("exam.txt"), encoding="utf-8") as f:
        exam = f.read()
    ids = tok.encode(exam)
    ctx = mcfg.context
    total, counted = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - 1, ctx):
            chunk = ids[i:i + ctx + 1]
            if len(chunk) < 2:
                break
            x = torch.tensor([chunk[:-1]], device=device)
            y = torch.tensor([chunk[1:]], device=device)
            _, loss = model(x, y, reduction="sum")
            total += float(loss)
            counted += len(chunk) - 1
    # the first token of the exam has nothing to predict it from; its bytes are tiny next to 1 MB
    bpb = bits_per_byte(total, len(exam.encode("utf-8")))
    torch.manual_seed(1234)
    samples = []
    for p in prompts():
        start = tok.encode(p) or [tok.eot_id]
        out = model.generate(torch.tensor([start], device=device), max_new_tokens, temperature=0.7, top_k=40,
                             stop_id=tok.eot_id)
        samples.append({"prompt": p, "text": tok.decode(out[0].tolist()[len(start):]).replace("<|endoftext|>", "")})
    from . import tasks as mc
    qs = mc.load_tasks(LADDER_DIR)
    core = mc.score(model, tok, qs, device) if qs else {"core": None, "tasks": {}}
    return {"bpb": round(bpb, 4), "core": core["core"], "tasks": core["tasks"], "exam_tokens": counted, "params": sum(p.numel() for p in model.parameters()),
            "context": ctx, "step": ck.get("step"), "samples": samples}


def _champion(entries: list[dict], by: str) -> str | None:
    if not entries:
        return None
    if by == "judge":
        judged = [e for e in entries if e.get("judge") is not None]
        if judged:
            return max(judged, key=lambda e: (e["judge"], -e["bpb"]))["id"]
    if by == "core":
        asked = [e for e in entries if e.get("core") is not None]
        if asked:
            return max(asked, key=lambda e: (e["core"], -e["bpb"]))["id"]
    return min(entries, key=lambda e: e["bpb"])["id"]


def add(ckpt_path: str, name: str = "", device: str = "auto", score: dict | None = None) -> dict:
    """Scores a checkpoint, keeps a copy under ladder/models/, and updates the champion."""
    if not ready():
        raise RuntimeError("set the exam first: python -m starseed ladder init --exam <validation text>")
    state = load()
    score = score or score_checkpoint(ckpt_path, device)
    eid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    mdir = _path("models", eid)
    os.makedirs(mdir, exist_ok=True)
    shutil.copy(ckpt_path, os.path.join(mdir, "model.pt"))
    tok = os.path.join(os.path.dirname(ckpt_path), "tokenizer.json")
    if os.path.isfile(tok):
        shutil.copy(tok, os.path.join(mdir, "tokenizer.json"))
    entry = {"id": eid, "name": name or os.path.basename(os.path.dirname(os.path.abspath(ckpt_path))),
             "source": os.path.abspath(ckpt_path), "added": time.strftime("%Y-%m-%d %H:%M"),
             "bpb": score["bpb"], "params": score["params"], "step": score.get("step"), "judge": None,
             "core": score.get("core"), "tasks": score.get("tasks") or {},
             "samples": score["samples"]}
    state["entries"].append(entry)
    before = state.get("champion")
    state["champion"] = _champion(state["entries"], state.get("by", "bpb"))
    save(state)
    _write_champion(state)
    entry["is_champion"] = state["champion"] == eid
    entry["was_champion"] = before
    return entry


def _write_champion(state: dict) -> None:
    """ladder/champion/ always holds the current champion (model.pt + tokenizer.json), ready to use."""
    cid = state.get("champion")
    if not cid:
        return
    src = _path("models", cid)
    dst = _path("champion")
    os.makedirs(dst, exist_ok=True)
    for f in ("model.pt", "tokenizer.json"):
        if os.path.isfile(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f + ".tmp"))
            os.replace(os.path.join(dst, f + ".tmp"), os.path.join(dst, f))
    with open(os.path.join(dst, "CHAMPION.txt"), "w", encoding="utf-8") as fh:
        fh.write(cid + "\n")


def set_rule(by: str) -> dict:
    if by not in ("bpb", "judge", "core"):
        raise ValueError("the champion rule is bpb, judge or core")
    state = load()
    state["by"] = by
    state["champion"] = _champion(state["entries"], by)
    save(state)
    _write_champion(state)
    return state


def prune(keep: int = 5) -> list[str]:
    """Deletes all but the best `keep` models (the champion always stays). Returns the removed ids."""
    state = load()
    ranked = sorted(state["entries"], key=lambda e: e["bpb"])
    keep_ids = {e["id"] for e in ranked[:max(1, keep)]} | {state.get("champion")}
    removed = [e["id"] for e in state["entries"] if e["id"] not in keep_ids]
    for eid in removed:
        shutil.rmtree(_path("models", eid), ignore_errors=True)
    state["entries"] = [e for e in state["entries"] if e["id"] in keep_ids]
    save(state)
    return removed


def judge(url: str, persona: str = "", key: str = "", model: str = "", only_missing: bool = True,
          timeout: float = 300) -> list[dict]:
    """Asks an OpenAI-compatible server (StellAI's llama-server) to grade each model's samples 1-10."""
    state = load()
    persona = persona or "Stella: warm, capable, a light space-explorer touch, concise and practical."
    done = []
    for e in state["entries"]:
        if only_missing and e.get("judge") is not None:
            continue
        shown = "\n\n".join(f"PROMPT: {s['prompt']}\nCONTINUATION: {s['text'][:600]}" for s in e["samples"])
        msg = ("You grade a small language model's writing. For the continuations below give two scores from 1 to 10: "
               "'quality' (fluent, sensible, on-topic) and 'voice' (sounds like this character: " + persona + "). "
               'Answer with JSON only, like {"quality": 5, "voice": 4}.\n\n' + shown)
        body = {"messages": [{"role": "user", "content": msg}], "temperature": 0, "max_tokens": 60}
        if model:
            body["model"] = model
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            text = json.load(r)["choices"][0]["message"]["content"]
        g = _parse_grades(text)
        e["judge_detail"] = g
        e["judge"] = round((g["quality"] + g["voice"]) / 2, 2)
        done.append({"id": e["id"], "name": e["name"], **g})
    state["champion"] = _champion(state["entries"], state.get("by", "bpb"))
    save(state)
    _write_champion(state)
    return done


def _parse_grades(text: str) -> dict:
    import re
    m = re.search(r"\{[^{}]*\}", text)
    if not m:
        raise ValueError(f"the judge didn't answer with scores: {text[:200]}")
    d = json.loads(m.group(0))
    q, v = float(d.get("quality", 0)), float(d.get("voice", 0))
    if not (1 <= q <= 10 and 1 <= v <= 10):
        raise ValueError(f"the judge's scores are out of range: {d}")
    return {"quality": q, "voice": v}


def table(state: dict | None = None) -> str:
    """The ladder as text: newest last, with a growth bar (shorter = lower bpb = better)."""
    state = state or load()
    rows = state["entries"]
    if not rows:
        return "The ladder is empty. Add a model: python -m starseed ladder add runs/ember/best.pt"
    worst = max(e["bpb"] for e in rows)
    best = min(e["bpb"] for e in rows)
    out = [f"{'':2}{'added':16}  {'name':22} {'params':>8} {'bpb':>7} {'core':>6} {'judge':>6}  growth",
           "-" * 87]
    for e in rows:
        span = max(1e-9, worst - best)
        bar = "#" * (1 + round(19 * (e["bpb"] - best) / span)) if span > 1e-9 else "#"
        mark = "★ " if e["id"] == state.get("champion") else "  "
        judge_s = f"{e['judge']:.1f}" if e.get("judge") is not None else "-"
        core_s = f"{e['core']:.3f}" if e.get("core") is not None else "-"
        out.append(f"{mark}{e['added']:16}  {e['name'][:22]:22} {e['params'] / 1e6:7.1f}M {e['bpb']:7.4f} "
                   f"{core_s:>6} {judge_s:>6}  {bar}")
    out.append("")
    rule = {"bpb": "lowest bpb", "judge": "best judge score", "core": "best core score"}[state.get("by", "bpb")]
    out.append(f"★ champion ({rule}): "
               f"ladder/champion/model.pt")
    return "\n".join(out)
