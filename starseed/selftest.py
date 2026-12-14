"""`starseed selftest`: every moving part, tiny, on the real card, in a minute or two (v0.8).

Run it once after installing, after a driver or PyTorch update, or before a long run. Each check builds a tiny model
from random numbers (no data and no downloads), so a failure points at this machine, not at your data:

    python -m starseed selftest                 # the graphics card if there is one
    python -m starseed selftest --device cpu
"""
from __future__ import annotations

import json
import math
import time
import traceback


def run(device: str = "auto", say=print) -> dict:
    import torch
    from . import graft as gr, tasks as mc
    from .model import ModelConfig, Starseed
    from .optim import make_optimizer, newton_schulz
    from .tokenizer import Tokenizer
    from .train import TrainConfig, distill_loss, pick_device, pick_dtype

    device = pick_device(device)
    dtype = pick_dtype("auto", device)
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype)
    cuda = device.startswith("cuda")
    results = []

    def autocast():
        return torch.autocast("cuda", dtype=amp) if cuda and amp else torch.autocast("cpu", enabled=False)

    def tiny(**kw):
        torch.manual_seed(0)
        cfg = dict(vocab_size=512, d_model=128, n_layers=4, n_heads=4, context=128)
        cfg.update(kw)
        return Starseed(ModelConfig(**cfg)).to(device)

    def batch(vocab=512, b=4, t=64):
        x = torch.randint(0, vocab, (b, t), device=device)
        return x, torch.roll(x, -1, 1)

    def learns(model, opt, steps=25):
        x, y = batch()
        scaler = torch.amp.GradScaler("cuda", enabled=cuda and amp == torch.float16)
        with autocast():
            l0 = float(model(x, y)[1])
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            with autocast():
                loss = model(x, y)[1]
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        l1 = float(loss)
        if not (math.isfinite(l1) and l1 < 0.9 * l0):
            raise RuntimeError(f"loss {l0:.2f} → {l1:.2f}: it didn't learn")
        return f"loss {l0:.2f} → {l1:.2f}"

    def check(name, fn):
        t0 = time.time()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        try:
            detail, ok = fn() or "", True
        except SystemExit as e:
            detail, ok = f"skipped: {e}", None
        except Exception as e:   # noqa: BLE001 - one failure mustn't hide the rest
            detail, ok = f"{type(e).__name__}: {e}"[:300], False
            tb = traceback.extract_tb(e.__traceback__)
            if tb:
                detail += f" (at {tb[-1].filename.split('/')[-1]}:{tb[-1].lineno})"
        mem = round(torch.cuda.max_memory_allocated() / 1048576) if cuda else None
        r = {"check": name, "ok": ok, "detail": detail, "seconds": round(time.time() - t0, 2), "peak_mb": mem}
        results.append(r)
        mark = {True: "ok  ", False: "FAIL", None: "skip"}[ok]
        say(f"{mark} {name}: {detail}" + (f" ({mem} MB)" if mem else "") + f" [{r['seconds']}s]")

    def info():
        if cuda:
            p = torch.cuda.get_device_properties(device)
            return f"{p.name}, {p.total_memory // 1048576} MB, compute {p.major}.{p.minor}, training in {dtype}"
        return f"processor, PyTorch {torch.__version__}"

    def train_step():
        m = tiny()
        return learns(m, make_optimizer(m, TrainConfig(lr=3e-3), device))

    def grouped():
        m = tiny(n_kv_heads=2, ffn_hidden=192).eval()
        start = torch.randint(0, 512, (1, 6), device=device)
        with autocast():
            a = m.generate(start, 16, temperature=0, use_cache=True)
            b = m.generate(start, 16, temperature=0, use_cache=False)
        if not torch.equal(a, b):
            raise RuntimeError("the cache and a full pass disagree")
        return "the cache matches a full pass"

    def muon():
        sv = torch.linalg.svdvals(newton_schulz(torch.randn(96, 64, device=device)).float())
        if not (0.5 < float(sv.min()) and float(sv.max()) < 1.5):
            raise RuntimeError(f"orthogonalization off: {float(sv.min()):.2f}..{float(sv.max()):.2f}")
        m = tiny()
        return learns(m, make_optimizer(m, TrainConfig(optimizer="muon", lr=3e-3, muon_lr=0.02), device))

    def adamw8():
        if not cuda:
            raise SystemExit("needs a graphics card")
        m = tiny()
        return learns(m, make_optimizer(m, TrainConfig(optimizer="adamw8", lr=3e-3), device))

    def checkpointing():
        m = tiny()
        m.grad_checkpoint = True
        x, y = batch()
        with autocast():
            loss = m(x, y)[1]
        loss.backward()
        if m.embed.weight.grad is None:
            raise RuntimeError("no gradients came through")
        return "gradients flow with checkpointing on"

    def teacher():
        t, s = tiny().eval(), tiny(d_model=64, n_heads=2)
        x, y = batch()
        opt = make_optimizer(s, TrainConfig(lr=3e-3), device)
        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            with autocast():
                logits, ce = s(x, y)
                with torch.no_grad():
                    tl, _ = t(x)
                loss = 0.5 * ce + 0.5 * distill_loss(logits, tl, y)
            loss.backward()
            opt.step()
        if not math.isfinite(float(loss)):
            raise RuntimeError("the loss isn't a number")
        return f"student matched the teacher for 10 steps (loss {float(loss):.2f})"

    def prune():
        m = tiny()
        state = {k: v.detach().float().cpu().numpy() for k, v in m.state_dict().items()}
        cfg = m.cfg.__dict__.copy()
        import numpy as np
        out, ncfg, rep = gr.prune(state, cfg, [1.0, 0.1, 0.5, 0.8], [np.random.rand(384) for _ in range(4)], 3, 0.5)
        p = Starseed(ModelConfig.from_dict(ncfg)).to(device)
        p.load_state_dict({k: torch.from_numpy(v) for k, v in out.items()})
        x, y = batch()
        with autocast():
            loss = float(p(x, y)[1])
        if not math.isfinite(loss):
            raise RuntimeError("the cut model gives no number")
        return f"{rep['params'][0]:,} → {rep['params'][1]:,} params, runs"

    def exam():
        tok = Tokenizer.train("Once upon a time there was a small star. It was bright. " * 40, 300)
        m = tiny(vocab_size=tok.vocab_size)
        items = [{"context": "Once upon a time there was a", "choices": [" small star.", " big boat."], "answer": 0}] * 3
        r = mc.score(m, tok, {"check": items}, device)
        return f"answered {r['tasks']['check']['questions']} questions (core {r['core']})"

    check("the card", info)
    check("a training step", train_step)
    check("gradient checkpointing", checkpointing)
    check("grouped heads and the cache", grouped)
    check("Muon", muon)
    check("8-bit AdamW (bitsandbytes)", adamw8)
    check("learning from a teacher", teacher)
    check("cutting a model down", prune)
    check("the multiple-choice exam", exam)
    failed = [r["check"] for r in results if r["ok"] is False]
    say(f"\n{sum(1 for r in results if r['ok'])} ok, {len(failed)} failed, "
        f"{sum(1 for r in results if r['ok'] is None)} skipped" + (f": {', '.join(failed)}" if failed else ""))
    return {"device": device, "dtype": dtype, "results": results, "failed": failed}


def main(device: str = "auto", as_json: bool = False) -> int:
    r = run(device, say=(lambda *_: None) if as_json else print)
    if as_json:
        print(json.dumps(r))
    return 1 if r["failed"] else 0
