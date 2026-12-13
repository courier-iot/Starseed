"""Tone training: teach Starseed to prefer the answer you wanted over the one you corrected.

    python -m starseed tone --pairs data/stella/pairs.jsonl --init-from ladder/champion/model.pt --method simpo

The pairs come from StellAI (each of your corrections: her first answer is "rejected", her answer after your
correction is "chosen"); `starseed sync` collects them. Two methods, neither needs a second copy of the model in
memory (unlike DPO), which matters on a small card:

  · SimPO: pushes the average log-probability of the chosen answer above the rejected one by a margin.
  · ORPO: learns the chosen answer as usual, plus a push on the odds of chosen over rejected.

A tenth of the pairs are held back to check: "accuracy" is how often she now prefers the chosen answer.
The result is a normal checkpoint (out_dir/tone.pt); add it to the ladder to compare.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import time

from .chatdata import prompt_text


def load_pairs(path: str, assistant: str = "Stella") -> list[dict]:
    """Rows from StellAI's tone-pairs export: {"prompt": [messages], "chosen": str, "rejected": str}."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            msgs = [m for m in r.get("prompt", []) if m.get("role") in ("user", "assistant") and m.get("content")]
            c, rj = str(r.get("chosen", "")).strip(), str(r.get("rejected", "")).strip()
            if msgs and c and rj and c != rj:
                out.append({"prompt": prompt_text(msgs, assistant), "chosen": " " + c + "\n", "rejected": " " + rj + "\n"})
    return out


def train_tone(pairs_path: str, init_from: str, out_dir: str, method: str = "simpo", epochs: int = 3,
               lr: float = 1e-5, beta: float = 2.0, gamma: float = 1.0, orpo_lambda: float = 0.1,
               device: str = "auto", assistant: str = "Stella", seed: int = 7, say=print) -> dict:
    import torch
    import torch.nn.functional as F
    from .model import ModelConfig, Starseed
    from .tokenizer import Tokenizer
    from .train import pick_device, pick_dtype
    if method not in ("simpo", "orpo"):
        raise ValueError("the method is simpo or orpo")
    pairs = load_pairs(pairs_path, assistant)
    if len(pairs) < 2:
        raise ValueError(f"only {len(pairs)} usable tone pair(s) in {pairs_path}; correct Stella a few more times")
    random.Random(seed).shuffle(pairs)
    n_check = max(1, len(pairs) // 10)
    check, train_set = pairs[:n_check], pairs[n_check:] or pairs
    device = pick_device(device)
    dtype = pick_dtype("auto", device)
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype)
    ck = torch.load(init_from, map_location="cpu", weights_only=False)
    model = Starseed(ModelConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["model"])
    model.to(device)
    tok_src = os.path.join(os.path.dirname(init_from), "tokenizer.json")
    tok = Tokenizer.load(tok_src)
    ctx = model.cfg.context

    def ids_for(prompt: str, reply: str):
        p, r = tok.encode(prompt), tok.encode(reply)[: ctx // 2] + [tok.eot_id]
        return p[-(ctx + 1 - len(r)):], r

    def avg_logp(prompt: str, reply: str):
        p, r = ids_for(prompt, reply)
        ids = torch.tensor([p + r], device=device)
        ctxm = torch.autocast("cuda", dtype=amp) if amp is not None else torch.autocast("cpu", enabled=False)
        with ctxm:
            logits, _ = model(ids[:, :-1])
        lp = torch.log_softmax(logits.float(), -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        return lp[0, len(p) - 1:].mean()

    def accuracy():
        model.eval()
        with torch.no_grad():
            wins = sum(float(avg_logp(x["prompt"], x["chosen"]) > avg_logp(x["prompt"], x["rejected"])) for x in check)
        model.train()
        return wins / len(check)

    before = accuracy()
    say(f"Tone training ({method}) on {len(train_set)} pair(s), checking with {len(check)}: "
        f"she prefers the chosen answer {before:.0%} of the time now")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == "fp16") if device.startswith("cuda") else None
    model.train()
    t0, step = time.time(), 0
    for epoch in range(epochs):
        random.Random(seed + epoch).shuffle(train_set)
        total = 0.0
        for x in train_set:
            c, r = avg_logp(x["prompt"], x["chosen"]), avg_logp(x["prompt"], x["rejected"])
            if method == "simpo":
                loss = -F.logsigmoid(beta * (c - r) - gamma)
            else:
                log_odds = lambda a: a - torch.log1p(-torch.exp(a).clamp(max=1 - 1e-6))  # noqa: E731
                loss = -c + orpo_lambda * -F.logsigmoid(log_odds(c) - log_odds(r))
            opt.zero_grad(set_to_none=True)
            (scaler.scale(loss) if scaler else loss).backward()
            if scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            total += float(loss)
            step += 1
        say(f"  pass {epoch + 1}/{epochs}: loss {total / len(train_set):.4f}, prefers chosen {accuracy():.0%}")
    after = accuracy()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "tone.pt")
    torch.save({"model": model.state_dict(), "model_config": model.cfg.to_dict(), "step": ck.get("step"),
                "tone": {"method": method, "pairs": len(pairs), "before": before, "after": after,
                         "from": os.path.abspath(init_from)}}, path + ".tmp")
    os.replace(path + ".tmp", path)
    shutil.copy(tok_src, os.path.join(out_dir, "tokenizer.json"))
    say(f"Saved {path}: prefers the chosen answer {after:.0%} of the time (was {before:.0%}), "
        f"{time.time() - t0:.0f} s")
    return {"path": path, "before": before, "after": after, "pairs": len(pairs), "steps": step}
