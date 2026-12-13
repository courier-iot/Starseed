"""The graft track (v0.7): instead of starting from nothing, start from a small open model, cut it down to the size
you want, and let it keep learning from the uncut original while it trains on Starseed's data. It then races the
from-scratch track on the same ladder, and the better one wins.

    python -m starseed graft fetch HuggingFaceTB/SmolLM2-360M      # into graft/smollm2-360m/ (teacher.pt + tokenizer)
    python -m starseed prepare --source hf --hf-dataset HuggingFaceFW/fineweb-edu --hf-path sample/10BT \\
        --tokenizer graft/smollm2-360m/tokenizer.json --out data/graft-edu --max-mb 2000
    python -m starseed graft prune graft/smollm2-360m --calib data/graft-edu --layers 24 --ffn 0.6
    python -m starseed train --config configs/graft-ada.toml

Cutting it down (after NVIDIA's Minitron recipe, our own code): a few batches of real text go through the model while
it measures (1) how much each layer changes what passes through it (a layer that barely changes it is the first to
go) and (2) how active each feed-forward channel is (the quietest go). The cut model then trains with the original
as its teacher (it learns the original's guesses as well as the text), which recovers most of what the cut lost.

What fits: Llama-style models (LlamaForCausalLM) with tied embeddings, no biases, and a vocabulary of at most 65,535
tokens (Starseed's token files are 16-bit). SmolLM2 135M / 360M / 1.7B (Apache 2.0) fit. A grafted model keeps its
source's tokenizer and licence; the from-scratch track stays entirely yours.
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np

GRAFT_DIR = "graft"
MAX_VOCAB = 65535
DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": "bf16", "F64": np.float64}


# ---- safetensors, read and written without the library (a JSON header, then raw little-endian numbers) -----------
def read_safetensors(path: str) -> dict[str, np.ndarray]:
    """Every tensor in the file as float32 numpy arrays (bfloat16 is widened by hand: numpy has no bfloat16)."""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dt = DTYPES.get(info["dtype"])
            if dt is None:
                raise ValueError(f"{path}: {name} is {info['dtype']}, which isn't supported")
            a, b = info["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if dt == "bf16":
                arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=np.dtype(dt).newbyteorder("<")).astype(np.float32)
            out[name] = arr.reshape(info["shape"])
    return out


def write_safetensors(path: str, tensors: dict[str, np.ndarray]) -> None:
    """float32 safetensors (for tests and for handing a model back to other tools)."""
    header, blobs, off = {}, [], 0
    for name in sorted(tensors):
        b = np.ascontiguousarray(tensors[name], dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(tensors[name].shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)


# ---- a Hugging Face Llama model → Starseed -----------------------------------------------------------------------
def check_config(c: dict, context_cap: int = 2048) -> dict:
    """The Starseed ModelConfig for a Hugging Face config.json, or a ValueError saying why it doesn't fit."""
    arch = (c.get("architectures") or [""])[0]
    if c.get("model_type") != "llama" and arch != "LlamaForCausalLM":
        raise ValueError(f"only Llama-style models fit (this is {arch or c.get('model_type')}); SmolLM2 does")
    if not c.get("tie_word_embeddings", False):
        raise ValueError("the model needs tied embeddings (its input and output words share one table), like SmolLM2")
    if c.get("attention_bias") or c.get("mlp_bias"):
        raise ValueError("the model has biases, which Starseed's layers don't")
    rope = c.get("rope_scaling") or c.get("rope_parameters") or {}
    if rope.get("rope_type", rope.get("type", "default")) not in ("default", None):
        raise ValueError("the model uses stretched positions (rope_scaling), which Starseed doesn't")
    if int(c["vocab_size"]) > MAX_VOCAB:
        raise ValueError(f"its vocabulary has {c['vocab_size']} tokens; Starseed's token files hold up to {MAX_VOCAB:,}")
    d, h = int(c["hidden_size"]), int(c["num_attention_heads"])
    if c.get("head_dim") and int(c["head_dim"]) * h != d:
        raise ValueError("its head size isn't hidden_size / heads")
    if c.get("hidden_act", "silu") != "silu":
        raise ValueError(f"its activation is {c['hidden_act']}, Starseed's is SiLU")
    return {"vocab_size": int(c["vocab_size"]), "d_model": d, "n_layers": int(c["num_hidden_layers"]), "n_heads": h,
            "n_kv_heads": int(c.get("num_key_value_heads") or h), "ffn_hidden": int(c["intermediate_size"]),
            "context": min(int(c.get("max_position_embeddings", 2048)), context_cap),
            "rope_base": float(c.get("rope_theta") or rope.get("rope_theta") or 10000.0), "norm_eps": float(c.get("rms_norm_eps", 1e-6)),
            "dropout": 0.0}


def convert(hf: dict[str, np.ndarray], cfg: dict) -> dict[str, np.ndarray]:
    """Hugging Face Llama weight names → Starseed's (q, k and v stacked into one matrix; the head shares the
    embedding). Both use the same rotary layout (the two halves of each head), so nothing is permuted."""
    def g(k):
        for name in ("model." + k, k):
            if name in hf:
                return hf[name]
        raise ValueError(f"the model has no weight called model.{k}")
    out = {"embed.weight": g("embed_tokens.weight"), "norm.weight": g("norm.weight")}
    for i in range(cfg["n_layers"]):
        p, q = f"layers.{i}.", f"blocks.{i}."
        out[q + "n1.weight"] = g(p + "input_layernorm.weight")
        out[q + "n2.weight"] = g(p + "post_attention_layernorm.weight")
        out[q + "attn.qkv.weight"] = np.concatenate([g(p + "self_attn.q_proj.weight"), g(p + "self_attn.k_proj.weight"),
                                                     g(p + "self_attn.v_proj.weight")], axis=0)
        out[q + "attn.proj.weight"] = g(p + "self_attn.o_proj.weight")
        out[q + "mlp.w1.weight"] = g(p + "mlp.gate_proj.weight")
        out[q + "mlp.w3.weight"] = g(p + "mlp.up_proj.weight")
        out[q + "mlp.w2.weight"] = g(p + "mlp.down_proj.weight")
    out["head.weight"] = out["embed.weight"]
    d, kv = cfg["d_model"], cfg["n_kv_heads"] * cfg["d_model"] // cfg["n_heads"]
    assert out["blocks.0.attn.qkv.weight"].shape == (d + 2 * kv, d), "unexpected attention shapes"
    return out


def param_count(state: dict[str, np.ndarray]) -> int:
    return int(sum(v.size for k, v in state.items() if k != "head.weight"))


# ---- cutting it down ---------------------------------------------------------------------------------------------
def prune(state: dict[str, np.ndarray], cfg: dict, layer_scores: list[float], ffn_scores: list[np.ndarray],
          keep_layers: int, ffn_keep: float) -> tuple[dict, dict, dict]:
    """Keeps the `keep_layers` layers that change their input most (in their original order) and, in each, the
    `ffn_keep` share of feed-forward channels that are most active (rounded to a multiple of 64, the same number in
    every layer). Returns (state, config, report)."""
    L = cfg["n_layers"]
    if not 1 <= keep_layers <= L:
        raise ValueError(f"keep between 1 and {L} layers")
    if not 0.05 <= ffn_keep <= 1.0:
        raise ValueError("keep between 5% and 100% of the feed-forward width")
    if len(layer_scores) != L or len(ffn_scores) != L:
        raise ValueError("the importance scores don't match the model")
    keep = sorted(sorted(range(L), key=lambda i: -layer_scores[i])[:keep_layers])
    H = state["blocks.0.mlp.w1.weight"].shape[0]      # (Starseed's own models leave ffn_hidden at 0: the default)
    h_new = H if ffn_keep >= 1.0 else max(64, int(round(H * ffn_keep / 64)) * 64)
    h_new = min(h_new, H)
    out = {k: v for k, v in state.items() if not k.startswith("blocks.")}
    for new, old in enumerate(keep):
        src, dst = f"blocks.{old}.", f"blocks.{new}."
        for k, v in state.items():
            if k.startswith(src):
                out[dst + k[len(src):]] = v
        if h_new < H:
            ch = np.sort(np.argsort(-np.asarray(ffn_scores[old]))[:h_new])
            out[dst + "mlp.w1.weight"] = state[src + "mlp.w1.weight"][ch]
            out[dst + "mlp.w3.weight"] = state[src + "mlp.w3.weight"][ch]
            out[dst + "mlp.w2.weight"] = state[src + "mlp.w2.weight"][:, ch]
    out["head.weight"] = out["embed.weight"]
    new_cfg = dict(cfg, n_layers=len(keep), ffn_hidden=h_new)
    report = {"layers_kept": keep, "layers_dropped": [i for i in range(L) if i not in keep], "ffn": [H, h_new],
              "params": [param_count(state), param_count(out)]}
    return out, new_cfg, report


def importance(ckpt_path: str, data_dir: str, batches: int = 32, batch_size: int = 4, device: str = "auto"):
    """(layer scores, feed-forward channel scores), measured on real text. A layer's score is how much it changes
    what passes through it (1 - cosine similarity of its input and output, averaged); a channel's is its average
    absolute activation."""
    import torch
    from .chatdata import open_part
    from .model import ModelConfig, Starseed
    from .train import pick_device
    device = pick_device(device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = Starseed(ModelConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    L = len(model.blocks)
    lay = [0.0] * L
    ffn = [None] * L
    hooks = []
    for i, blk in enumerate(model.blocks):
        def block_hook(mod, inp, out, i=i):
            x, y = inp[0].float(), out.float()
            lay[i] += float(1 - torch.nn.functional.cosine_similarity(x, y, dim=-1).mean())

        def ffn_hook(mod, inp, i=i):
            a = inp[0].float().abs().mean(dim=(0, 1)).cpu().numpy()
            ffn[i] = a if ffn[i] is None else ffn[i] + a
        hooks += [blk.register_forward_hook(block_hook), blk.mlp.w2.register_forward_pre_hook(ffn_hook)]
    data = open_part(data_dir, "val")
    rng = np.random.default_rng(0)
    ctx = min(model.cfg.context, 512)
    with torch.no_grad():
        for _ in range(batches):
            x, _ = data.batch(batch_size, ctx, rng)
            model(torch.from_numpy(x).to(device))
    for h in hooks:
        h.remove()
    return [v / batches for v in lay], [v / batches for v in ffn]


# ---- saving as Starseed checkpoints -----------------------------------------------------------------------------
def save_checkpoint(path: str, state: dict[str, np.ndarray], cfg: dict, info: dict) -> None:
    import torch
    sd = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in state.items() if k != "head.weight"}
    sd["head.weight"] = sd["embed.weight"]
    torch.save({"model": sd, "model_config": cfg, "step": 0, "train_config": {}, "graft": info}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_checkpoint(path: str) -> tuple[dict, dict, dict]:
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    state = {k: v.float().numpy() for k, v in ck["model"].items()}
    return state, dict(ck["model_config"]), ck.get("graft") or {}


def slug(repo: str) -> str:
    return repo.split("/")[-1].lower().replace("_", "-")


def fetch(repo: str, out_dir: str = "", context_cap: int = 2048, base: str = "") -> dict:
    """Downloads a model from Hugging Face and saves it as Starseed's teacher.pt, with its tokenizer.json."""
    from .data import download
    from .sources import HF, _get
    base = base or HF
    out_dir = out_dir or os.path.join(GRAFT_DIR, slug(repo))
    os.makedirs(out_dir, exist_ok=True)
    url = lambda f: f"{base}/{repo}/resolve/main/{f}"
    with _get(url("config.json")) as r:
        hf_cfg = json.load(r)
    cfg = check_config(hf_cfg, context_cap)       # before the big download
    download(url("tokenizer.json"), os.path.join(out_dir, "tokenizer.json"))
    files = ["model.safetensors"]
    try:
        with _get(url("model.safetensors.index.json")) as r:
            files = sorted(set(json.load(r)["weight_map"].values()))
    except Exception:   # noqa: BLE001 - a single file is the usual case for small models
        pass
    hf = {}
    for f in files:
        local = os.path.join(out_dir, "_download", f)
        download(url(f), local)
        hf.update(read_safetensors(local))
    state = convert(hf, cfg)
    info = {"source": repo, "kind": "teacher", "params": param_count(state)}
    save_checkpoint(os.path.join(out_dir, "teacher.pt"), state, cfg, info)
    with open(os.path.join(out_dir, "SOURCE.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Started from {repo} ({base}/{repo}).\nIt keeps that model's licence and tokenizer: check its "
                 "model card before sharing anything made from it.\n")
    for f in files:
        os.remove(os.path.join(out_dir, "_download", f))
    return {"dir": out_dir, "params": info["params"], "config": cfg}


def prune_dir(graft_dir: str, calib: str, keep_layers: int, ffn_keep: float, batches: int = 32,
              device: str = "auto") -> dict:
    """graft/<model>/teacher.pt → start.pt: measured, cut down, ready to train from (--init-from)."""
    from .data import tokenizer_fingerprint
    teacher = os.path.join(graft_dir, "teacher.pt")
    if not os.path.isfile(teacher):
        raise ValueError(f"no {teacher}: run `starseed graft fetch` first")
    if not os.path.isfile(os.path.join(calib, "tokenizer.json")) or \
            tokenizer_fingerprint(calib) != tokenizer_fingerprint(graft_dir):
        raise ValueError(f"{calib} must be prepared with {graft_dir}/tokenizer.json (prepare --tokenizer …)")
    print(f"  measuring what matters on {batches} batches of {calib}")
    layer_scores, ffn_scores = importance(teacher, calib, batches, device=device)
    state, cfg, info = load_checkpoint(teacher)
    out, new_cfg, report = prune(state, cfg, layer_scores, ffn_scores, keep_layers, ffn_keep)
    report["layer_scores"] = [round(x, 5) for x in layer_scores]
    save_checkpoint(os.path.join(graft_dir, "start.pt"), out, new_cfg,
                    {**info, "kind": "pruned", "report": {k: v for k, v in report.items() if k != "layer_scores"}})
    with open(os.path.join(graft_dir, "prune.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    return report
