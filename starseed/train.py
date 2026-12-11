"""Training loop with mixed precision, auto-resume, and out-of-memory backoff."""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import torch

from .data import TokenData, TokenMix, parse_mix
from .model import ModelConfig, Starseed, preset_config


@dataclass
class TrainConfig:
    data_dir: str = "data/tinystories"
    out_dir: str = "runs/ember"
    preset: str = "ember"
    batch_size: int = 16          # sequences per micro-batch (halved automatically on OOM)
    accum: int = 4                # micro-batches per optimizer step
    max_steps: int = 20000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 500
    eval_batches: int = 20
    save_every: int = 500
    log_every: int = 20
    device: str = "auto"
    dtype: str = "auto"           # auto | bf16 | fp16 | fp32
    seed: int = 1337
    fresh: bool = False           # ignore an existing checkpoint
    # v0.2
    grad_checkpoint: bool = False  # recompute activations in backward: much less memory, ~30% slower
    loss_chunk: int = 0            # >0: compute the loss this many tokens at a time (big vocab, small card)
    polite: bool = False           # pause while something else (Stella) is using the graphics card
    polite_every: int = 200        # steps between checks
    polite_threshold: int = 30     # % utilization that counts as busy
    ladder: bool = True            # when training ends, score best.pt on the ladder (if it has an exam)
    name: str = ""                 # a name for this run on the ladder
    # v0.3
    data_mix: list = field(default_factory=list)   # ["data/fineweb-edu:0.7", "data/distill:0.3"]: overrides data_dir
    init_from: str = ""            # start from this checkpoint's weights (a new run, same tokenizer)


def load_config(path: str, **overrides) -> TrainConfig:
    """A run's settings from a TOML file (configs/*.toml); keys are TrainConfig's fields. Command-line values
    that were given explicitly win over the file."""
    import tomllib
    with open(path, "rb") as f:
        d = tomllib.load(f)
    d = d.get("train", d)
    known = set(TrainConfig.__dataclass_fields__)
    unknown = sorted(set(d) - known)
    if unknown:
        raise ValueError(f"{path}: unknown setting(s): {', '.join(unknown)}")
    d.update({k: v for k, v in overrides.items() if v is not None})
    return TrainConfig(**d)


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype(name: str, device: str) -> str:
    """bf16 on Ampere/Ada and newer, fp16 on Turing (RTX 20xx, GTX 16xx, T4), fp32 on CPU."""
    if name != "auto":
        return name
    if device.startswith("cuda"):
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return "fp32"


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    if step >= cfg.max_steps:
        return cfg.min_lr
    p = (step - cfg.warmup) / max(1, cfg.max_steps - cfg.warmup)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * p))


def make_optimizer(model, cfg: TrainConfig, device: str):
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    kwargs = {"fused": True} if device.startswith("cuda") else {}
    try:
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95), **kwargs)
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95))


def save_checkpoint(path: str, model, opt, scaler, step: int, mcfg: ModelConfig,
                    tcfg: TrainConfig, batch_size: int, accum: int, best_val: float):
    tmp = path + ".tmp"
    torch.save({
        "model": model.state_dict(), "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step, "model_config": mcfg.to_dict(), "train_config": asdict(tcfg),
        "batch_size": batch_size, "accum": accum, "best_val": best_val,
    }, tmp)
    os.replace(tmp, path)  # never leaves a half-written checkpoint


@torch.no_grad()
def evaluate(model, data: TokenData, bs: int, ctx: int, n: int, device, autocast, rng):
    model.eval()
    losses = []
    for _ in range(n):
        x, y = data.batch(bs, ctx, rng)
        x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        with autocast():
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def train(cfg: TrainConfig) -> dict:
    device = pick_device(cfg.device)
    dtype = pick_dtype(cfg.dtype, device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    if cfg.data_mix:
        mix = parse_mix(cfg.data_mix)
        first = mix[0][0]
        train_data, val_data = TokenMix(mix, "train"), TokenMix(mix, "val")
        print("Data mix: " + ", ".join(f"{d} {w / sum(x for _, x in mix):.0%}" for d, w in mix))
    else:
        first = cfg.data_dir
        train_data = TokenData(os.path.join(cfg.data_dir, "train.bin"))
        val_data = TokenData(os.path.join(cfg.data_dir, "val.bin"))
    with open(os.path.join(first, "meta.json")) as f:
        meta = json.load(f)

    os.makedirs(cfg.out_dir, exist_ok=True)
    ckpt_path = os.path.join(cfg.out_dir, "ckpt.pt")
    best_path = os.path.join(cfg.out_dir, "best.pt")
    tok_src = os.path.join(first, "tokenizer.json")
    if os.path.exists(tok_src):
        import shutil
        shutil.copy(tok_src, os.path.join(cfg.out_dir, "tokenizer.json"))

    ckpt = None
    if os.path.exists(ckpt_path) and not cfg.fresh:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mcfg = ModelConfig(**ckpt["model_config"])
        print(f"Resuming from step {ckpt['step']}")
    elif cfg.init_from:
        init = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        mcfg = ModelConfig(**init["model_config"])
        if mcfg.vocab_size != meta["vocab_size"]:
            raise ValueError(f"{cfg.init_from} uses a {mcfg.vocab_size}-token vocabulary but this data uses "
                             f"{meta['vocab_size']}: prepare the data with that model's tokenizer.json")
        print(f"Starting from {cfg.init_from} (step {init.get('step')}); the preset is ignored")
    else:
        mcfg = preset_config(cfg.preset, meta["vocab_size"])

    model = Starseed(mcfg).to(device)
    if ckpt is None and cfg.init_from:
        model.load_state_dict(init["model"])
        del init
    model.grad_checkpoint = cfg.grad_checkpoint
    model.loss_chunk = max(0, int(cfg.loss_chunk))
    opt = make_optimizer(model, cfg, device)
    use_scaler = dtype == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None
    step, best_val = 0, float("inf")
    batch_size, accum = cfg.batch_size, cfg.accum
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        step = ckpt["step"]
        best_val = ckpt.get("best_val", best_val)
        batch_size, accum = ckpt.get("batch_size", batch_size), ckpt.get("accum", accum)
        rng = np.random.default_rng(cfg.seed + step)
        del ckpt

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype)
    def autocast():
        if amp_dtype is None:
            return torch.autocast(device_type="cpu", enabled=False)
        return torch.autocast(device_type="cuda", dtype=amp_dtype)

    ctx = mcfg.context
    extras = [x for x, on in (("grad checkpointing", cfg.grad_checkpoint), (f"loss chunks {cfg.loss_chunk}",
              cfg.loss_chunk), ("polite", cfg.polite and device.startswith("cuda"))) if on]
    print(f"Starseed | {model.num_params() / 1e6:.1f}M params | device {device} | {dtype} | "
          f"batch {batch_size} x accum {accum} x ctx {ctx}" + (" | " + ", ".join(extras) if extras else ""))
    with open(os.path.join(cfg.out_dir, "run.json"), "w") as f:     # what this run used, for the ladder and you
        json.dump({"train": asdict(cfg), "model": mcfg.to_dict(), "device": device, "dtype": dtype}, f, indent=1)
    waited = 0.0

    model.train()
    t0 = time.time()
    last_loss = float("nan")
    while step < cfg.max_steps:
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        try:
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for _ in range(accum):
                x, y = train_data.batch(batch_size, ctx, rng)
                x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
                with autocast():
                    _, loss = model(x, y)
                loss = loss / accum
                total += loss.item()
                (scaler.scale(loss) if scaler else loss).backward()
            if scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            if batch_size <= 1:
                raise RuntimeError("Out of memory even at batch size 1; try a smaller preset.")
            batch_size //= 2
            accum *= 2  # keep the same effective batch
            print(f"Out of memory: batch size now {batch_size}, accum {accum}")
            continue

        step += 1
        last_loss = total
        if cfg.polite and device.startswith("cuda") and step % max(1, cfg.polite_every) == 0:
            from .polite import wait_until_quiet
            w = wait_until_quiet(cfg.polite_threshold)
            waited += w
            if w:
                t0 = time.time()
        if step % cfg.log_every == 0 or step == 1:
            dt = time.time() - t0
            t0 = time.time()
            tok_s = cfg.log_every * batch_size * accum * ctx / max(dt, 1e-9) if step > 1 else 0
            print(f"step {step:>6} | loss {total:.4f} | lr {lr:.2e} | {tok_s:,.0f} tok/s")
        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            vb = max(1, min(batch_size, 16))
            val = evaluate(model, val_data, vb, ctx, cfg.eval_batches, device, autocast, rng)
            print(f"  val loss {val:.4f}")
            if val < best_val:
                best_val = val
                save_checkpoint(best_path, model, opt, scaler, step, mcfg, cfg, batch_size, accum, best_val)
        if step % cfg.save_every == 0 or step == cfg.max_steps:
            save_checkpoint(ckpt_path, model, opt, scaler, step, mcfg, cfg, batch_size, accum, best_val)

    result = {"step": step, "loss": last_loss, "best_val": best_val,
              "batch_size": batch_size, "accum": accum, "waited_s": round(waited)}
    if cfg.ladder and os.path.isfile(best_path):
        from . import ladder
        if ladder.ready():
            del model, opt
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            print("Scoring the best checkpoint on the ladder…")
            entry = ladder.add(best_path, cfg.name or os.path.basename(os.path.normpath(cfg.out_dir)), device)
            print(f"  bits per byte {entry['bpb']:.4f}" + ("  ★ new champion" if entry["is_champion"] else ""))
            result["ladder"] = {"bpb": entry["bpb"], "champion": entry["is_champion"]}
    return result
