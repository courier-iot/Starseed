"""Optimizers (v0.7).

- adamw:  plain AdamW (fused on graphics cards), what every version before 0.7 used.
- adamw8: bitsandbytes' paged 8-bit AdamW. The optimizer's memory (two numbers per weight) is kept in 8 bits and
          paged out to RAM when the card is full: about 75% less optimizer memory, the same results in practice.
          Needs `pip install bitsandbytes` (in requirements.txt; cards from the GTX 10xx series on).
- muon:   Muon for the big weight matrices inside the blocks, AdamW for everything else (the embedding, which is also
          the output head here, and the norms). Muon makes each update "orthogonal" (all directions move by a similar
          amount) with a few Newton-Schulz steps, which trains small transformers noticeably faster per step. The
          approach follows Keller Jordan's Muon and nanochat (both MIT); this is our own implementation.
"""
from __future__ import annotations

import torch

OPTIMIZERS = ("adamw", "adamw8", "muon")


def newton_schulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """An approximately orthogonal matrix with G's row and column spaces (U V^T of G's SVD), from 5 cheap matrix
    products instead of an SVD. The quintic coefficients are the published ones (they converge fast from any start)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16 if G.is_cuda else torch.float32)
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    if tall:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """One optimizer with two kinds of groups: {"muon": True} groups get Muon updates, the rest get AdamW. Being a
    single optimizer keeps everything else simple (the float16 loss scaler, saving and resuming, several cards)."""

    def __init__(self, groups, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, betas=(0.9, 0.95), eps=1e-8):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, betas=betas, eps=eps,
                        weight_decay=0.0, muon=False)
        super().__init__(groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            lr, wd = g["lr"], g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad, st = p.grad, self.state[p]
                if g["muon"]:
                    buf = st.setdefault("momentum", torch.zeros_like(grad))
                    buf.lerp_(grad, 1 - g["momentum"])
                    upd = grad.lerp(buf, g["momentum"]) if g["nesterov"] else buf
                    upd = newton_schulz(upd, g["ns_steps"])
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5     # same step size whatever the matrix's shape
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.add_(upd, alpha=-lr * scale)
                else:
                    b1, b2 = g["betas"]
                    if not st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(p, dtype=torch.float32)
                        st["v"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    gf = grad.float()
                    st["m"].lerp_(gf, 1 - b1)
                    st["v"].lerp_(gf.square(), 1 - b2)
                    mh = st["m"] / (1 - b1 ** st["step"])
                    vh = st["v"] / (1 - b2 ** st["step"])
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.add_((mh / (vh.sqrt() + g["eps"])).to(p.dtype), alpha=-lr)
        return loss


def is_muon_param(name: str, p: torch.Tensor) -> bool:
    """The 2-D weights inside the blocks (attention and feed-forward). Not the embedding/head, not the norms."""
    return p.dim() == 2 and ".blocks." in "." + name      # (a wrapper for several cards adds "module.")


def make_optimizer(model, cfg, device: str):
    """The optimizer a run asked for (cfg.optimizer). Every group carries "lr_mult": the trainer's schedule sets each
    group's learning rate to (scheduled lr) x lr_mult, so Muon's much larger rate follows the same warmup and decay."""
    kind = getattr(cfg, "optimizer", "adamw") or "adamw"
    if kind not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer '{kind}': choose {', '.join(OPTIMIZERS)}")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if kind == "muon":
        mats = [p for n, p in named if is_muon_param(n, p)]
        rest2d = [p for n, p in named if not is_muon_param(n, p) and p.dim() >= 2]
        rest1d = [p for n, p in named if p.dim() < 2]
        mult = cfg.muon_lr / cfg.lr
        groups = [{"params": mats, "muon": True, "lr": cfg.muon_lr, "lr_mult": mult, "weight_decay": 0.0},
                  {"params": rest2d, "lr": cfg.lr, "lr_mult": 1.0, "weight_decay": cfg.weight_decay},
                  {"params": rest1d, "lr": cfg.lr, "lr_mult": 1.0, "weight_decay": 0.0}]
        return Muon([g for g in groups if g["params"]])
    decay = [p for n, p in named if p.dim() >= 2]
    no_decay = [p for n, p in named if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay, "lr_mult": 1.0},
              {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0}]
    if kind == "adamw8":
        try:
            import bitsandbytes as bnb
        except ImportError as e:
            raise SystemExit("the 8-bit optimizer needs bitsandbytes: pip install bitsandbytes") from e
        return bnb.optim.PagedAdamW8bit(groups, lr=cfg.lr, betas=(0.9, 0.95))
    kwargs = {"fused": True} if device.startswith("cuda") else {}
    try:
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95), **kwargs)
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95))
