"""End-to-end CPU smoke test: prepare -> train -> resume -> sample, plus v0.2: memory savers, config files, Parquet,
the ladder and the judge; v0.3: data mixes and starting from a checkpoint. Needs PyTorch (and pyarrow for the Parquet part)."""
import json
import os
import subprocess
import sys
import time
import urllib.error
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from starseed import ladder  # noqa: E402
from starseed.data import prepare  # noqa: E402
from starseed.model import Starseed, preset_config  # noqa: E402
from starseed.train import TrainConfig, load_config, train  # noqa: E402

STORY = ("Once upon a time there was a small star. The star wanted to learn. "
         "Every night it read one more story and grew a little brighter.\n<|endoftext|>\n")


class Judge(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps({"choices": [{"message": {"content": '{"quality": 6, "voice": 5}'}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    torch.set_num_threads(2)
    # model shapes and tied weights
    m = Starseed(preset_config("spark", 300))
    assert m.head.weight is m.embed.weight
    x, y = torch.randint(0, 300, (2, 16)), torch.randint(0, 300, (2, 16))
    logits, loss = m(x, y)
    assert logits.shape == (2, 16, 300) and loss.item() > 0
    for name in ("ember", "nova"):
        n = sum(p.numel() for p in Starseed(preset_config(name, 8192)).parameters()) / 1e6
        print(f"{name}: {n:.1f}M params")

    # v0.2 memory savers give the same loss and gradients as the plain path
    m.train()
    ref_loss = m(x, y)[1]
    ref_loss.backward()
    ref_grad = m.embed.weight.grad.clone()
    m.zero_grad()
    m.grad_checkpoint, m.loss_chunk = True, 7
    _, chunk_loss = m(x, y)
    chunk_loss.backward()
    assert abs(float(chunk_loss) - float(ref_loss)) < 1e-5, (float(chunk_loss), float(ref_loss))
    assert torch.allclose(m.embed.weight.grad, ref_grad, atol=1e-6), "gradients match with the memory savers on"
    m.grad_checkpoint, m.loss_chunk = False, 0
    s_sum = m(x, y, reduction="sum")[1]
    assert abs(float(s_sum) / y.numel() - float(ref_loss)) < 1e-4
    print("memory savers: same loss and gradients")

    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "stories.txt")
        with open(src, "w", encoding="utf-8") as f:
            f.write(STORY * 2000)
        data = os.path.join(d, "data")
        meta = prepare(data, source="file", train_file=src, vocab_size=320, workers=1)
        assert meta["train_tokens"] > 1000

        # the ladder: an exam the models never train on
        ladder.LADDER_DIR = os.path.join(d, "ladder")
        ladder.init(os.path.join(data, "raw", "val_split.txt"))

        out = os.path.join(d, "run")
        cfg = TrainConfig(data_dir=data, out_dir=out, preset="spark", batch_size=4, accum=1,
                          max_steps=30, warmup=5, eval_every=15, eval_batches=2,
                          save_every=15, log_every=10, device="cpu", lr=3e-3, name="first")
        r1 = train(cfg)
        assert r1["step"] == 30 and os.path.exists(os.path.join(out, "ckpt.pt"))
        assert r1["ladder"]["champion"], "the first model on the ladder is champion"
        assert json.load(open(os.path.join(out, "run.json")))["train"]["preset"] == "spark"

        cfg.max_steps = 40  # resume
        r2 = train(cfg)
        assert r2["step"] == 40 and r2["loss"] < 5.0, r2
        st = ladder.load()
        assert len(st["entries"]) == 2 and all(e["bpb"] > 0 for e in st["entries"]), st["entries"]
        print(ladder.table())

        # a run from a config file, with the memory savers on
        toml = os.path.join(d, "run.toml")
        with open(toml, "w") as f:
            f.write(f'[train]\npreset = "spark"\ndata_dir = "{data}"\nout_dir = "{os.path.join(d, "run2")}"\n'
                    'batch_size = 4\naccum = 1\nmax_steps = 12\nwarmup = 2\neval_every = 6\neval_batches = 1\n'
                    'save_every = 6\nlog_every = 6\ndevice = "cpu"\ngrad_checkpoint = true\nloss_chunk = 64\n'
                    'name = "saver"\n')
        c2 = load_config(toml, max_steps=14)
        assert c2.max_steps == 14 and c2.grad_checkpoint and c2.loss_chunk == 64, "command-line values win"
        try:
            with open(os.path.join(d, "bad.toml"), "w") as f:
                f.write('preset = "spark"\nbatchsize = 4\n')
            load_config(os.path.join(d, "bad.toml"))
            raise AssertionError("a misspelled setting should be refused")
        except ValueError as e:
            assert "batchsize" in str(e)
        r3 = train(c2)
        assert r3["step"] == 14 and len(ladder.load()["entries"]) == 3

        # the judge (a fake OpenAI-compatible server)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Judge)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        graded = ladder.judge(f"http://127.0.0.1:{srv.server_address[1]}")
        assert len(graded) == 3 and all(e["judge"] == 5.5 for e in ladder.load()["entries"])
        srv.shutdown()

        res = subprocess.run([sys.executable, "-m", "starseed", "sample", "--checkpoint",
                              os.path.join(out, "ckpt.pt"), "--tokens", "20", "--device", "cpu"],
                             cwd=ROOT, capture_output=True, text=True)
        print(res.stdout)
        assert res.returncode == 0, res.stderr
        res = subprocess.run([sys.executable, "-m", "starseed", "ladder", "show", "--ladder-dir",
                              ladder.LADDER_DIR, "--samples", "1"], cwd=ROOT, capture_output=True, text=True)
        assert res.returncode == 0 and "★" in res.stdout, res.stdout + res.stderr

        # v0.3: a mix of two datasets with one tokenizer, starting from the first run's weights
        src2 = os.path.join(d, "facts.txt")
        with open(src2, "w", encoding="utf-8") as f:
            f.write(("Stars are made of hot gas. The Sun is a star.\n<|endoftext|>\n") * 4000)
        data2 = os.path.join(d, "data2")
        prepare(data2, source="file", train_file=src2, workers=1, tokenizer=os.path.join(data, "tokenizer.json"))
        cmix = TrainConfig(data_mix=[f"{data}:0.5", f"{data2}:0.5"], out_dir=os.path.join(d, "mixrun"),
                           init_from=os.path.join(out, "ckpt.pt"), batch_size=4, accum=1, max_steps=8, warmup=2,
                           eval_every=4, eval_batches=1, save_every=4, log_every=4, device="cpu", ladder=False)
        rm = train(cmix)
        assert rm["step"] == 8 and rm["loss"] < 6.0, rm
        print("mix + init-from: ok")

        # v0.4: chat training (only her replies are learned), the chat command, tone training
        from starseed.chatdata import prepare_chat
        from starseed.tone import train_tone
        chats = os.path.join(d, "chats.jsonl")
        with open(chats, "w", encoding="utf-8") as f:
            for i in range(300):
                f.write(json.dumps({"messages": [{"role": "user", "content": "Tell me about the star."},
                                                 {"role": "assistant", "content": "The star read a story."}]}) + "\n")
        chat_dir = os.path.join(d, "chatdata")
        prepare_chat(chat_dir, os.path.join(data, "tokenizer.json"), "file", chats)
        csft = TrainConfig(data_dir=chat_dir, out_dir=os.path.join(d, "sft"), init_from=os.path.join(out, "ckpt.pt"),
                           batch_size=4, accum=1, max_steps=10, warmup=2, eval_every=5, eval_batches=1,
                           save_every=5, log_every=5, device="cpu", ladder=False, lr=3e-3)
        rs = train(csft)
        assert rs["step"] == 10 and 0 < rs["loss"] < 6.0, rs
        res = subprocess.run([sys.executable, "-m", "starseed", "chat", "--checkpoint",
                              os.path.join(d, "sft", "ckpt.pt"), "--once", "Tell me about the star.", "--device",
                              "cpu", "--tokens", "20"], cwd=ROOT, capture_output=True, text=True)
        assert res.returncode == 0 and "User:" not in res.stdout, res.stdout + res.stderr
        print("chat:", res.stdout.strip()[:80])
        pairs = os.path.join(d, "pairs.jsonl")
        with open(pairs, "w", encoding="utf-8") as f:
            for i in range(12):
                f.write(json.dumps({"prompt": [{"role": "user", "content": f"Is the star bright {i}?"}],
                                    "chosen": "Yes, the star grew brighter.", "rejected": "No."}) + "\n")
        for method in ("simpo", "orpo"):
            rt = train_tone(pairs, os.path.join(d, "sft", "ckpt.pt"), os.path.join(d, "tone-" + method), method,
                            epochs=2, lr=1e-3, device="cpu")
            assert os.path.isfile(rt["path"]) and rt["after"] >= rt["before"], rt
        print("chat training, chat and tone: ok")

        # v0.5: the generation cache gives exactly the same words, only faster
        from starseed.model import ModelConfig
        ckm = torch.load(os.path.join(out, "ckpt.pt"), map_location="cpu", weights_only=False)
        gm = Starseed(ModelConfig(**ckm["model_config"]))
        gm.load_state_dict(ckm["model"])
        gm.eval()
        start = torch.randint(0, 300, (1, 12))
        plain = gm.generate(start, 80, temperature=0, use_cache=False)
        cached = gm.generate(start, 80, temperature=0, use_cache=True)
        assert torch.equal(plain, cached), "the cache changes nothing but speed"
        lps = []
        long = gm.generate(start, 300, temperature=0.8, use_cache=True, logprobs=lps)   # past her 256-token memory
        assert long.shape[1] == 312 and len(lps) == 300 and all(lp <= 0 for lp in lps)
        print("generation cache: same words, and it keeps going past the context")

        # v0.5: the model server StellAI talks to
        from starseed.serve import serve as start_server
        import urllib.request
        holder = {}
        th = threading.Thread(target=start_server, kwargs=dict(checkpoint=os.path.join(d, "sft", "ckpt.pt"),
                              port=0, device="cpu", key="k", ready=lambda srv: holder.setdefault("srv", srv)),
                              daemon=True)
        th.start()
        for _ in range(100):
            if "srv" in holder:
                break
            time.sleep(0.1)
        base = f"http://127.0.0.1:{holder['srv'].server_address[1]}"
        health = json.load(urllib.request.urlopen(base + "/health"))
        assert health["ok"] and health["params"] > 0
        req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(
            {"messages": [{"role": "system", "content": "be kind"}, {"role": "user", "content": "Tell me about the star."}],
             "max_tokens": 30}).encode(), headers={"Authorization": "Bearer k", "Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req))
        assert r["choices"][0]["message"]["role"] == "assistant" and r["starseed"]["confidence"] <= 0, r
        try:
            urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", data=b"{}"))
            raise AssertionError("a wrong key should be refused")
        except urllib.error.HTTPError as e:
            assert e.code == 401
        holder["srv"].shutdown()
        print("serve: ok,", r["choices"][0]["message"]["content"][:60])

        # v0.5: two training copies sharing gradients (two CPU processes here; two cards on the server)
        ddp_out = os.path.join(d, "ddp")
        res = subprocess.run([sys.executable, "-m", "starseed", "train", "--gpus", "2", "--device", "cpu", "--preset",
                              "spark", "--data", data, "--out", ddp_out, "--steps", "6", "--batch-size", "2",
                              "--accum", "2", "--eval-every", "3", "--save-every", "3", "--log-every", "3",
                              "--warmup", "2", "--no-ladder"], cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
        assert torch.load(os.path.join(ddp_out, "ckpt.pt"), weights_only=False)["step"] == 6
        assert json.load(open(os.path.join(ddp_out, "run.json")))["gpus"] == 2
        print("two-copy training: ok")

        # Parquet in, text out (sharing the first dataset's tokenizer)
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            print("pyarrow not installed: Parquet part skipped")
        else:
            pdir = os.path.join(d, "pq")
            os.makedirs(pdir)
            for i in range(2):
                pq.write_table(pa.table({"id": list(range(300)), "text": [STORY.split("\n")[0] + f" {i}"] * 300}),
                               os.path.join(pdir, f"part-{i}.parquet"))
            meta2 = prepare(os.path.join(d, "pqdata"), source="parquet", train_file=pdir, workers=1,
                            tokenizer=os.path.join(data, "tokenizer.json"))
            assert meta2["train_tokens"] > 1000 and meta2["vocab_size"] == meta["vocab_size"]
            print("parquet: ok")
        v07(d, data, out)
        ladder.LADDER_DIR = "ladder"
    print("smoke test passed")


def v07(d, data, out):
    """v0.7: grouped heads, Muon, the 8-bit optimizer, learning from a teacher, cutting a model down, the
    multiple-choice exam, Hugging Face tokenizers, and a real Llama model converted and compared."""
    from starseed import graft as gr, tasks as mc
    from starseed.model import ModelConfig
    from starseed.optim import make_optimizer, newton_schulz
    from starseed.tokenizer import Tokenizer
    from starseed.train import distill_loss
    from starseed import selftest

    st = selftest.run("cpu")
    assert not st["failed"], st["failed"]
    print("selftest on the processor: ok")

    # grouped key/value heads: the cache gives the same text as without it
    torch.manual_seed(0)
    gq = Starseed(ModelConfig(vocab_size=300, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, context=64,
                              ffn_hidden=96)).eval()
    assert gq.blocks[0].attn.qkv.weight.shape == (64 + 2 * 32, 64)
    start = torch.randint(0, 300, (1, 5))
    assert torch.equal(gq.generate(start, 12, temperature=0, use_cache=True),
                       gq.generate(start, 12, temperature=0, use_cache=False)), "grouped heads: cache agrees"
    print("grouped key/value heads: ok")

    # Muon: its updates are (nearly) orthogonal, and it learns
    sv = torch.linalg.svdvals(newton_schulz(torch.randn(48, 32)))
    assert 0.5 < float(sv.min()) and float(sv.max()) < 1.5, sv
    torch.manual_seed(1)
    m2 = Starseed(preset_config("spark", 300))
    opt = make_optimizer(m2, TrainConfig(optimizer="muon", lr=3e-3, muon_lr=0.02), "cpu")
    assert any(g.get("muon") for g in opt.param_groups) and any(not g.get("muon") for g in opt.param_groups)
    x = torch.randint(0, 300, (4, 32))
    y = torch.roll(x, -1, 1)
    l0 = float(m2(x, y)[1])
    for _ in range(30):
        opt.zero_grad()
        loss = m2(x, y)[1]
        loss.backward()
        opt.step()
    assert float(loss) < 0.9 * l0, (l0, float(loss))
    mout = os.path.join(d, "muon")
    cm = TrainConfig(data_dir=data, out_dir=mout, preset="spark", batch_size=4, accum=1, max_steps=12, warmup=2,
                     eval_every=6, eval_batches=1, save_every=6, log_every=6, device="cpu", lr=3e-3,
                     optimizer="muon", ladder=False)
    rm = train(cm)
    assert rm["step"] == 12 and rm["loss"] == rm["loss"], rm
    assert torch.load(os.path.join(mout, "ckpt.pt"), weights_only=False)["train_config"]["optimizer"] == "muon"
    cm.max_steps, cm.optimizer = 14, "adamw"
    assert train(cm)["step"] == 14
    print(f"muon: loss {l0:.2f} → {float(loss):.2f} on one batch; trains and resumes with another optimizer")

    # the 8-bit optimizer (bitsandbytes), where this machine can run it
    try:
        m3 = Starseed(preset_config("spark", 300))
        o3 = make_optimizer(m3, TrainConfig(optimizer="adamw8"), "cpu")
        m3(x, y)[1].backward()
        o3.step()
        print("8-bit optimizer: ok")
    except (Exception, SystemExit) as e:   # noqa: BLE001 - CPU-only runners may not have its kernels
        print(f"8-bit optimizer not available here ({str(e)[:120]}): skipped")

    # learning from a teacher
    lg = torch.randn(2, 5, 300)
    tgt = torch.randint(0, 300, (2, 5))
    assert float(distill_loss(lg, lg, tgt).abs()) < 1e-5 and float(distill_loss(lg, torch.randn(2, 5, 300), tgt)) > 0
    assert float(distill_loss(lg, torch.randn(2, 5, 300), torch.full((2, 5), -100))) == 0
    best = os.path.join(out, "best.pt")

    # cutting a model down: measured on real text, then trained with the uncut one as teacher
    ls, fs = gr.importance(best, data, batches=2, batch_size=2, device="cpu")
    state, cfg, _ = gr.load_checkpoint(best)
    small, scfg, rep = gr.prune(state, cfg, ls, fs, cfg["n_layers"] - 1, 0.5)
    assert len(ls) == cfg["n_layers"] and rep["params"][1] < rep["params"][0], rep
    start_pt = os.path.join(d, "start.pt")
    gr.save_checkpoint(start_pt, small, scfg, {"kind": "pruned"})
    ct = TrainConfig(data_dir=data, out_dir=os.path.join(d, "student"), batch_size=2, accum=1, max_steps=6,
                     warmup=1, eval_every=3, eval_batches=1, save_every=3, log_every=3, device="cpu",
                     init_from=start_pt, teacher=best, ladder=False)
    assert train(ct)["step"] == 6
    print(f"graft: cut {rep['params'][0]:,} → {rep['params'][1]:,} params, trained with its teacher")

    # the multiple-choice exam, and the ladder's core score
    tok = Tokenizer.load(os.path.join(out, "tokenizer.json"))
    mdl = Starseed(ModelConfig.from_dict(torch.load(best, weights_only=False)["model_config"]))
    mdl.load_state_dict(torch.load(best, weights_only=False)["model"])
    items = [{"context": "Once upon a time there was a", "choices": [" small star.", " qqq zzz."], "answer": 0}] * 4
    r = mc.score(mdl, tok, {"own": items}, "cpu")
    assert 0 <= r["tasks"]["own"]["accuracy"] <= 1 and r["core"] is not None, r
    mc.save_task("own", items * 3, ladder.LADDER_DIR)
    e = ladder.add(best, "with core", "cpu")
    assert e.get("core") is not None and "own" in e["tasks"], e.get("tasks")
    print(f"multiple-choice exam: core {e['core']}")

    # a Hugging Face tokenizer behind Starseed's interface, and data prepared with it
    try:
        from tokenizers import Tokenizer as HT, decoders, models, pre_tokenizers, trainers
    except ImportError:
        print("tokenizers not installed: skipped")
    else:
        ht = HT(models.BPE())
        ht.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        ht.decoder = decoders.ByteLevel()
        ht.train_from_iterator([STORY] * 50, trainers.BpeTrainer(vocab_size=300, special_tokens=["<|endoftext|>"],
                                                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        hp = os.path.join(d, "hf-tokenizer.json")
        ht.save(hp)
        hk = Tokenizer.load(hp)
        text = "Once upon a time<|endoftext|>The star"
        assert type(hk).__name__ == "HFTokenizer" and hk.decode(hk.encode(text)) == text
        src = os.path.join(d, "stories.txt")
        meta = prepare(os.path.join(d, "hfdata"), source="file", train_file=src, workers=1, tokenizer=hp)
        assert meta["vocab_size"] == hk.vocab_size and meta["train_tokens"] > 1000, meta
        print("Hugging Face tokenizer: ok")

    # a real (tiny, random) Llama model from Transformers gives the same predictions once converted
    try:
        from transformers import LlamaConfig, LlamaForCausalLM
    except ImportError:
        print("transformers not installed: conversion check skipped")
        return
    torch.manual_seed(2)
    hc = LlamaConfig(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                     num_key_value_heads=2, max_position_embeddings=128, rms_norm_eps=1e-5, rope_theta=10000.0,
                     tie_word_embeddings=True)
    ref = LlamaForCausalLM(hc).eval()
    hdir = os.path.join(d, "hf-llama")
    ref.save_pretrained(hdir, safe_serialization=True)
    ccfg = gr.check_config(json.load(open(os.path.join(hdir, "config.json"))))
    sd = gr.convert(gr.read_safetensors(os.path.join(hdir, "model.safetensors")), ccfg)
    gr.save_checkpoint(os.path.join(d, "llama.pt"), sd, ccfg, {"source": "test"})
    ck = torch.load(os.path.join(d, "llama.pt"), weights_only=False)
    sm = Starseed(ModelConfig.from_dict(ck["model_config"]))
    sm.load_state_dict(ck["model"])
    sm.eval()
    xx = torch.randint(0, 300, (2, 20))
    with torch.no_grad():
        a, b = ref(xx).logits, sm(xx)[0]
    assert torch.allclose(a, b, atol=1e-3), float((a - b).abs().max())
    print(f"Llama → Starseed: same predictions (largest difference {float((a - b).abs().max()):.1e})")


if __name__ == "__main__":
    main()
