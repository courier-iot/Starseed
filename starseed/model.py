"""Decoder-only transformer: RoPE, RMSNorm, SwiGLU, tied embeddings."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    context: int = 512
    rope_base: float = 10000.0
    dropout: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# Size presets. Parameter counts assume an 8192-token vocab.
PRESETS: dict[str, dict] = {
    "spark": dict(d_model=128, n_layers=4, n_heads=4, context=256),    # ~1.9M, for testing
    "ember": dict(d_model=512, n_layers=8, n_heads=8, context=512),    # ~30M, TinyStories
    "nova": dict(d_model=768, n_layers=12, n_heads=12, context=1024),  # ~91M, later stages
}


def preset_config(name: str, vocab_size: int) -> ModelConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Choose from: {', '.join(PRESETS)}")
    return ModelConfig(vocab_size=vocab_size, **PRESETS[name])


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def rope_tables(head_dim: int, length: int, base: float):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(length).float()
    freqs = torch.outer(t, inv)  # (T, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, D); rotate the two halves of each head
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos = cos[: x.shape[2]].to(x.dtype)
    sin = sin[: x.shape[2]].to(x.dtype)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(8 * cfg.d_model / 3)
        hidden = 64 * ((hidden + 63) // 64)
        self.w1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w3 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.mlp(self.n2(x))


class Starseed(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must divide evenly by n_heads"
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight  # tied embeddings
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.context, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():  # scaled init for residual outputs
            if name.endswith("proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # v0.2: memory savers (both off by default, switched on by the trainer)
    grad_checkpoint = False   # recompute each block during backward instead of keeping its activations
    loss_chunk = 0            # >0: compute the loss this many tokens at a time (no full float32 logits copy)

    def _chunk_loss(self, h, t):
        return F.cross_entropy(self.head(h).float(), t, reduction="sum")

    def forward(self, idx, targets=None, reduction: str = "mean"):
        """With targets: (None, loss) when loss_chunk is on, else (logits, loss). reduction: mean | sum."""
        T = idx.shape[1]
        if T > self.cfg.context:
            raise ValueError(f"Sequence length {T} exceeds context {self.cfg.context}")
        x = self.embed(idx)
        for blk in self.blocks:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(blk, x, self.rope_cos, self.rope_sin, use_reentrant=False)
            else:
                x = blk(x, self.rope_cos, self.rope_sin)
        h = self.norm(x)
        if targets is None:
            return self.head(h), None
        if self.loss_chunk:
            hf, tf = h.reshape(-1, h.size(-1)), targets.reshape(-1)
            total = h.new_zeros((), dtype=torch.float32)
            keep_nothing = self.training and torch.is_grad_enabled()
            for i in range(0, hf.size(0), self.loss_chunk):
                hc, tc = hf[i:i + self.loss_chunk], tf[i:i + self.loss_chunk]
                if keep_nothing:   # recomputed in backward, so no chunk's logits stay in memory
                    total = total + torch.utils.checkpoint.checkpoint(self._chunk_loss, hc, tc, use_reentrant=False)
                else:
                    total = total + self._chunk_loss(hc, tc)
            counted = (tf != -100).sum().clamp(min=1)        # chat data: the user's words aren't counted
            return None, total if reduction == "sum" else total / counted
        logits = self.head(h)
        total = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1), reduction="sum")
        if reduction == "sum":
            return logits, total
        # a mean over the tokens that count (a window of only the user's words gives 0, not NaN)
        return logits, total / (targets != -100).sum().clamp(min=1)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 0.8,
                 top_k: int | None = 50, stop_id: int | None = None):
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.context:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :].float()
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                nxt = torch.multinomial(F.softmax(logits, -1), 1)
            idx = torch.cat((idx, nxt), dim=1)
            if stop_id is not None and int(nxt[0, 0]) == stop_id:
                break
        return idx
