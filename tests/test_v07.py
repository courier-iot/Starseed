"""v0.7 tests that need no PyTorch: safetensors read by hand, a Hugging Face Llama config and weights turned into
Starseed's, cutting a model down, the multiple-choice exam, the ladder's core score, Hugging Face tokenizers, and
the web page's new jobs. (tests/smoke_test.py runs the PyTorch side: Muon, the 8-bit optimizer, the teacher, and a
real Llama model converted and compared.)"""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from starseed import graft, ladder, tasks, web  # noqa: E402
from starseed.tokenizer import Tokenizer  # noqa: E402

FAILS = []


def check(cond, what, detail=None):
    print(("ok   " if cond else "FAIL ") + what + ("" if cond or detail is None else f": {detail}"))
    if not cond:
        FAILS.append(what)


def raises(fn, text=""):
    try:
        fn()
    except (ValueError, SystemExit) as e:
        return text in str(e)
    return False


tmp = tempfile.mkdtemp()
rng = np.random.default_rng(0)

# ---- safetensors, by hand --------------------------------------------------------------------------------------------
t = {"a": rng.standard_normal((3, 4)).astype(np.float32), "b.c": np.arange(5, dtype=np.float32)}
graft.write_safetensors(os.path.join(tmp, "x.safetensors"), t)
back = graft.read_safetensors(os.path.join(tmp, "x.safetensors"))
check(set(back) == {"a", "b.c"} and np.array_equal(back["a"], t["a"]) and np.array_equal(back["b.c"], t["b.c"]),
      "safetensors written and read back exactly")
vals = np.array([1.0, -2.5, 0.15625, 3e8], dtype=np.float32)
bf = (vals.view(np.uint32) >> 16).astype("<u2").tobytes()
h = json.dumps({"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, len(bf)]}}).encode()
with open(os.path.join(tmp, "bf.safetensors"), "wb") as f:
    f.write(len(h).to_bytes(8, "little") + h + bf)
got = graft.read_safetensors(os.path.join(tmp, "bf.safetensors"))["w"].ravel()
check(np.allclose(got, vals, rtol=1e-2) and got[0] == 1.0 and got[1] == -2.5, "bfloat16 weights are widened to float32",
      got)

# ---- a Hugging Face config: what fits --------------------------------------------------------------------------------
SMOL = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 64, "num_hidden_layers": 4,
        "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 192, "vocab_size": 300,
        "max_position_embeddings": 8192, "rope_theta": 100000.0, "rms_norm_eps": 1e-5, "tie_word_embeddings": True,
        "hidden_act": "silu"}
cfg = graft.check_config(SMOL)
check(cfg == {"vocab_size": 300, "d_model": 64, "n_layers": 4, "n_heads": 4, "n_kv_heads": 2, "ffn_hidden": 192,
              "context": 2048, "rope_base": 100000.0, "norm_eps": 1e-5, "dropout": 0.0},
      "a SmolLM2-style config becomes Starseed's (context capped at 2048)", cfg)
for change, why in (({"tie_word_embeddings": False}, "tied"), ({"attention_bias": True}, "biases"),
                    ({"vocab_size": 151936}, "65,535"), ({"rope_scaling": {"type": "yarn"}}, "rope_scaling"),
                    ({"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2"}, "Llama-style"),
                    ({"hidden_act": "gelu"}, "SiLU")):
    check(raises(lambda: graft.check_config({**SMOL, **change}), why), f"refused: {why}")

# ---- its weights: names, q/k/v stacked, head shared ----------------------------------------------------------------
d, kv, H = 64, 32, 192
hf = {"model.embed_tokens.weight": rng.standard_normal((300, d)), "model.norm.weight": np.ones(d)}
for i in range(4):
    p = f"model.layers.{i}."
    hf.update({p + "input_layernorm.weight": np.full(d, i + 1.0), p + "post_attention_layernorm.weight": np.ones(d),
               p + "self_attn.q_proj.weight": np.full((d, d), 1.0), p + "self_attn.k_proj.weight": np.full((kv, d), 2.0),
               p + "self_attn.v_proj.weight": np.full((kv, d), 3.0), p + "self_attn.o_proj.weight": np.zeros((d, d)),
               p + "mlp.gate_proj.weight": rng.standard_normal((H, d)), p + "mlp.up_proj.weight": rng.standard_normal((H, d)),
               p + "mlp.down_proj.weight": rng.standard_normal((d, H))})
st = graft.convert(hf, cfg)
qkv = st["blocks.2.attn.qkv.weight"]
check(qkv.shape == (d + 2 * kv, d) and qkv[0, 0] == 1 and qkv[d, 0] == 2 and qkv[d + kv, 0] == 3,
      "q, k and v are stacked in that order (grouped: k and v are smaller)", qkv.shape)
check(st["head.weight"] is st["embed.weight"] and st["blocks.3.n1.weight"][0] == 4.0
      and st["blocks.1.mlp.w1.weight"] is hf["model.layers.1.mlp.gate_proj.weight"], "names map across, head shared")
check(graft.param_count(st) == sum(v.size for v in hf.values()), "parameters counted once (the shared head isn't "
      "counted twice)")
check(raises(lambda: graft.convert({k: v for k, v in hf.items() if "down_proj" not in k}, cfg), "down_proj"),
      "a missing weight is named")

# ---- cutting it down ----------------------------------------------------------------------------------------------
layer_scores = [0.9, 0.1, 0.5, 0.8]
ffn_scores = [np.arange(H, dtype=float)[::-1] if i == 0 else rng.random(H) for i in range(4)]
out, ncfg, rep = graft.prune(st, cfg, layer_scores, ffn_scores, 3, 0.5)
check(rep["layers_kept"] == [0, 2, 3] and rep["layers_dropped"] == [1] and ncfg["n_layers"] == 3,
      "the layer that changes its input least is dropped; the order stays", rep)
check(ncfg["ffn_hidden"] == 128 and out["blocks.0.mlp.w1.weight"].shape == (128, d)
      and out["blocks.0.mlp.w2.weight"].shape == (d, 128), "feed-forward width rounds to a multiple of 64 (96 → 128)",
      ncfg["ffn_hidden"])
check(np.array_equal(out["blocks.0.mlp.w1.weight"], st["blocks.0.mlp.w1.weight"][:128]),
      "the most active channels are the ones kept (layer 0: the first ones)")
check(np.array_equal(out["blocks.1.n1.weight"], st["blocks.2.n1.weight"]), "old layer 2 is now layer 1")
check(not any(k.startswith("blocks.3.") for k in out) and out["head.weight"] is out["embed.weight"],
      "nothing left over, head still shared")
check(rep["params"][1] < rep["params"][0], "it's smaller", rep["params"])
same, scfg, _ = graft.prune(st, cfg, layer_scores, ffn_scores, 4, 1.0)
check(scfg == cfg and all(np.array_equal(same[k], st[k]) for k in st), "keeping everything changes nothing")
check(raises(lambda: graft.prune(st, cfg, layer_scores, ffn_scores, 9, 0.5), "layers"), "too many layers refused")
check(raises(lambda: graft.prune(st, cfg, layer_scores, ffn_scores, 2, 0.01), "5%"), "too thin refused")
new_style = {k: v for k, v in SMOL.items() if k != "rope_theta"}
new_style["rope_parameters"] = {"rope_type": "default", "rope_theta": 500000.0}
check(graft.check_config(new_style)["rope_base"] == 500000.0, "newer configs (rope_parameters) are read too")
check(graft.check_config({**SMOL, "rope_scaling": {"rope_type": "default"}})["rope_base"] == 100000.0,
      "a 'default' rope_scaling is fine")
check(graft.slug("HuggingFaceTB/SmolLM2-360M") == "smollm2-360m", "a graft folder's name")

# ---- the multiple-choice exam -------------------------------------------------------------------------------------
hs = tasks.parse_row("hellaswag", {"ctx": "A man is sitting on a roof. he", "endings": ["starts pulling up roofing.",
                                   "is ripping level tiles off.", "is holding a rubik's cube.", "starts sweeping."],
                                   "label": "0"})
check(hs and hs["answer"] == 0 and hs["choices"][0] == " starts pulling up roofing." and hs["context"].endswith(" he"),
      "HellaSwag rows: context, four endings, the right one", hs)
arc = tasks.parse_row("arc-easy", {"question": "Which is a planet?", "choices": {"label": ["A", "B", "C"],
                      "text": ["Mars", "Moon", "Sun"]}, "answerKey": "A"})
check(arc == {"context": "Question: Which is a planet?\nAnswer:", "choices": [" Mars", " Moon", " Sun"], "answer": 0},
      "ARC rows", arc)
ob = tasks.parse_row("openbookqa", {"question_stem": "Plants need", "choices": {"label": ["A", "B"], "text":
                     ["light", "rocks"]}, "answerKey": "A"})
check(ob and ob["answer"] == 0, "OpenBookQA rows")
check(tasks.parse_row("arc-easy", {"question": "q", "choices": {"label": ["A"], "text": ["x"]}, "answerKey": "Z"})
      is None, "a broken row is skipped")
check(abs(tasks.centered(0.25, 4)) < 1e-9 and abs(tasks.centered(1.0, 4) - 1) < 1e-9 and
      abs(tasks.centered(0.4, 4) - 0.2) < 1e-9, "accuracy above chance: 0 is guessing, 1 is all right")
check(tasks.core_from({"a": {"centered": 0.2}, "b": {"centered": 0.4}}) == 0.3 and tasks.core_from({}) == 0.0,
      "core is the average over tasks")
ld = os.path.join(tmp, "ladder")
own = os.path.join(tmp, "stars.jsonl")
with open(own, "w") as f:
    for i in range(12):
        f.write(json.dumps({"context": f"Star {i} is", "choices": [" bright", " a fish"], "answer": 0}) + "\n")
    f.write("{\"context\": \"broken\"}\n")
r = tasks.add_own(own, ld)
check(r == {"task": "stars", "questions": 12} and list(tasks.load_tasks(ld)) == ["stars"], "your own questions", r)
small = os.path.join(tmp, "tiny.jsonl")
open(small, "w").write(json.dumps({"context": "x", "choices": ["a", "b"], "answer": 1}) + "\n")
check(raises(lambda: tasks.add_own(small, ld), "at least 10"), "too few own questions refused")
check(set(tasks.DEFAULT_TASKS) <= set(tasks.TASKS), "the default tasks exist")

# ---- the ladder's core score ------------------------------------------------------------------------------------------
E = [{"id": "a", "bpb": 1.2, "core": 0.05}, {"id": "b", "bpb": 1.1, "core": 0.02}, {"id": "c", "bpb": 1.3, "core": None}]
check(ladder._champion(E, "core") == "a" and ladder._champion(E, "bpb") == "b", "the champion by core, or by bpb")
check(ladder._champion([{"id": "x", "bpb": 1.0}], "core") == "x", "no core scores yet: bpb decides")
ladder.LADDER_DIR = os.path.join(tmp, "ladder2")
os.makedirs(ladder.LADDER_DIR)
ladder.save({"entries": [{"id": "a", "name": "one", "added": "2026-12-13 10:00", "bpb": 1.2, "params": 3e7,
                          "core": 0.051, "judge": None, "samples": []}], "champion": "a", "by": "bpb"})
check(" 0.051" in ladder.table() and "core" in ladder.table().splitlines()[0], "the table shows core")
st2 = ladder.set_rule("core")
check(st2["by"] == "core" and "best core score" in ladder.table(), "the champion rule can be core")
check(raises(lambda: ladder.set_rule("vibes"), "core"), "an unknown rule is refused")

# ---- Hugging Face tokenizers -----------------------------------------------------------------------------------------
p = os.path.join(tmp, "hf-tokenizer.json")
try:
    from tokenizers import Tokenizer as HT, decoders, models
    have_tok = True
except ImportError:
    have_tok = False
if have_tok:
    # made by the library itself, so the file is exactly what Hugging Face writes
    ht = HT(models.BPE(vocab={"<|endoftext|>": 0, "a": 1, "b": 2, "ab": 3}, merges=[("a", "b")]))
    ht.add_special_tokens(["<|endoftext|>"])
    ht.decoder = decoders.Fuse()
    ht.save(p)
    tk = Tokenizer.load(p)
    ids = tk.encode("ab<|endoftext|>ba")
    check(type(tk).__name__ == "HFTokenizer" and tk.vocab_size == 4 and tk.eot_id == 0, "a Hugging Face tokenizer.json "
          "loads behind the same interface", (type(tk).__name__, tk.vocab_size, tk.eot_id))
    check(ids == [3, 0, 2, 1] and tk.decode(ids) == "ab<|endoftext|>ba", "it splits on the end-of-text marker",
          (ids, tk.decode(ids)))
else:
    # (the shape of a Hugging Face file is enough to tell it apart; without the library it says what to install)
    json.dump({"version": "1.0", "added_tokens": [], "model": {"type": "BPE", "vocab": {}, "merges": []}}, open(p, "w"))
    check(raises(lambda: Tokenizer.load(p), "pip install tokenizers"), "without the library it says what to install")
own_tok = Tokenizer.train("hello world " * 50, 300)
own_tok.save(os.path.join(tmp, "own.json"))
check(type(Tokenizer.load(os.path.join(tmp, "own.json"))).__name__ == "Tokenizer", "Starseed's own still loads as its own")

# ---- the web page's new jobs (only fixed commands) ---------------------------------------------------------------
base = os.path.join(tmp, "site")
os.makedirs(os.path.join(base, "graft", "smollm2-360m"))
open(os.path.join(base, "graft", "smollm2-360m", "teacher.pt"), "w").close()
os.makedirs(os.path.join(base, "data", "graft-edu"))
json.dump({"vocab_size": 49152}, open(os.path.join(base, "data", "graft-edu", "meta.json"), "w"))
j = web.Jobs(base=base)
cmd, _ = j.command("selftest", {})
check(cmd[-1] == "selftest", "the self-test is a job")
cmd, _ = j.command("tasks", {})
check(cmd[-2:] == ["ladder", "tasks"], "fetching questions is a job")
cmd, _ = j.command("graft_fetch", {"source": "HuggingFaceTB/SmolLM2-360M"})
check(cmd[-3:] == ["graft", "fetch", "HuggingFaceTB/SmolLM2-360M"], "fetching a listed model is a job")
check(raises(lambda: j.command("graft_fetch", {"source": "evil/model; rm -rf /"}), "listed"),
      "a model that isn't listed is refused")
cmd, _ = j.command("graft_prune", {"graft": "graft/smollm2-360m", "calib": "data/graft-edu", "layers": 24, "ffn": 0.6})
check(cmd[-9:] == ["graft", "prune", "graft/smollm2-360m", "--calib", "data/graft-edu", "--layers", "24", "--ffn", "0.6"],
      "cutting down is a job", cmd)
for bad, why in (({"graft": "../etc", "calib": "data/graft-edu", "layers": 24}, "fetch"),
                 ({"graft": "graft/smollm2-360m", "calib": "/etc", "layers": 24}, "prepared"),
                 ({"graft": "graft/smollm2-360m", "calib": "data/graft-edu", "layers": 999}, "layers")):
    check(raises(lambda: j.command("graft_prune", bad), why), f"cutting down refuses: {why}")
check(web.grafts(base) == [{"name": "smollm2-360m", "path": os.path.join("graft", "smollm2-360m"), "pruned": False,
                            "params": None, "layers_kept": None}], "the page lists graft-track models")

# ---- configs ------------------------------------------------------------------------------------------------------
import tomllib  # noqa: E402
g = tomllib.load(open(os.path.join(ROOT, "configs", "graft-ada.toml"), "rb"))["train"]
check(g["teacher"].endswith("teacher.pt") and g["init_from"].endswith("start.pt") and g["optimizer"] == "adamw8"
      and not g.get("loss_chunk"), "the graft config learns from the teacher, 8-bit, without loss chunks")

print()
if FAILS:
    print(f"{len(FAILS)} check(s) failed")
    sys.exit(1)
print("all v0.7 checks passed")
