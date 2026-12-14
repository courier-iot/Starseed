"""Command line: python -m starseed {prepare,train,sample,sync,ladder,info}"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

from . import __version__


def cmd_prepare(a):
    from .data import prepare
    prepare(a.out, source=a.source, train_file=a.train_file, val_file=a.val_file, vocab_size=a.vocab,
            tok_sample_mb=a.tok_sample_mb, max_mb=a.max_mb, workers=a.workers, text_column=a.text_column,
            dataset=a.dataset, hf_config=a.hf_config, hf_split=a.hf_split, hf_path=a.hf_path,
            tokenizer=a.tokenizer)


# train options that map one-to-one onto TrainConfig fields (None = not given on the command line)
TRAIN_FLAGS = {
    "data": "data_dir", "out": "out_dir", "preset": "preset", "batch_size": "batch_size", "accum": "accum",
    "steps": "max_steps", "lr": "lr", "warmup": "warmup", "eval_every": "eval_every", "save_every": "save_every",
    "log_every": "log_every", "device": "device", "dtype": "dtype", "loss_chunk": "loss_chunk",
    "polite_every": "polite_every", "polite_threshold": "polite_threshold", "name": "name",
    "init_from": "init_from", "mix": "data_mix", "optimizer": "optimizer", "muon_lr": "muon_lr",
    "teacher": "teacher", "distill_weight": "distill_weight",
}


def build_train_config(a):
    from .train import TrainConfig, load_config
    given = {field: getattr(a, flag) for flag, field in TRAIN_FLAGS.items() if getattr(a, flag) is not None}
    for flag in ("fresh", "grad_checkpoint", "polite"):
        if getattr(a, flag):
            given[flag] = True
    if a.no_ladder:
        given["ladder"] = False
    cfg = load_config(a.config, **given) if a.config else TrainConfig(**given)
    if "out_dir" not in given and not (a.config and _config_sets(a.config, "out_dir")):
        cfg = dataclasses.replace(cfg, out_dir=os.path.join("runs", cfg.preset))
    return cfg


def _config_sets(path, key):
    import tomllib
    with open(path, "rb") as f:
        d = tomllib.load(f)
    return key in d.get("train", d)


def cmd_train(a):
    if a.gpus and a.gpus > 1 and "WORLD_SIZE" not in os.environ:
        # one copy per card, started by PyTorch's own launcher; each finds its card from LOCAL_RANK
        argv, skip = [], False
        for x in sys.argv[1:]:
            if skip:
                skip = False
                continue
            if x == "--gpus":
                skip = True
                continue
            if x.startswith("--gpus="):
                continue
            argv.append(x)
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={a.gpus}",
               "-m", "starseed"] + argv
        print(f"Starting {a.gpus} training copies (one per {'process' if a.device == 'cpu' else 'card'})…")
        import subprocess
        sys.exit(subprocess.call(cmd))
    from .train import train
    train(build_train_config(a))


def cmd_sample(a):
    import torch
    from .model import ModelConfig, Starseed
    from .tokenizer import Tokenizer
    from .train import pick_device
    device = pick_device(a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = Starseed(ModelConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tok_path = a.tokenizer or os.path.join(os.path.dirname(a.checkpoint), "tokenizer.json")
    tok = Tokenizer.load(tok_path)
    ids = tok.encode(a.prompt) or [tok.eot_id]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for i in range(a.n):
        out = model.generate(x, a.tokens, temperature=a.temperature, top_k=a.top_k, stop_id=tok.eot_id)
        text = tok.decode(out[0].tolist()).replace("<|endoftext|>", "").strip()
        print(f"--- sample {i + 1} ---\n{text}\n")


def cmd_sync(a):
    from .sync import save_hub, sync
    if a.save:
        if not a.hub or not a.key:
            sys.exit("--save needs --hub and --key")
        save_hub(a.hub, a.key)
    r = sync(a.hub, a.key, a.out)
    print(f"Synced from {r['hub']}: {r['new_chats']} new chat(s), {r['total_chats']} in all; "
          f"{r['new_pairs']} new tone pair(s), {r['total_pairs']} in all.")
    if r.get("pairs_note"):
        print("  (tone pairs: " + r["pairs_note"] + ")")
    print(f"  Stella's text: {os.path.join(a.out, 'stella.txt')}")


def cmd_ladder(a):
    from . import ladder
    if a.ladder_dir:
        ladder.LADDER_DIR = a.ladder_dir
    if a.action == "init":
        if not a.exam:
            sys.exit("give the exam text: --exam data/tinystories/raw/val.txt")
        r = ladder.init(a.exam, mb=a.mb)
        print(f"Exam set: {r['exam_chars']:,} characters, {r['prompts']} fixed prompts (ladder/prompts.json).")
    elif a.action == "add":
        if not a.checkpoint:
            sys.exit("which checkpoint? e.g. python -m starseed ladder add runs/ember/best.pt")
        e = ladder.add(a.checkpoint, a.name or "", a.device)
        print(f"Added {e['name']}: {e['bpb']:.4f} bits per byte" + ("  ★ new champion" if e["is_champion"] else ""))
        print()
        print(ladder.table())
    elif a.action == "show":
        print(ladder.table())
        if a.samples:
            st = ladder.load()
            for e in st["entries"][-a.samples:]:
                print(f"\n=== {e['name']} ({e['added']}) ===")
                for s in e["samples"]:
                    print(f"> {s['prompt']}\n{s['text'].strip()[:400]}\n")
    elif a.action == "judge":
        if not a.url:
            sys.exit("give the judge's address: --url http://SERVER:8080 (StellAI's model server)")
        for g in ladder.judge(a.url, a.persona or "", a.key or "", a.model or "", only_missing=not a.all):
            print(f"{g['name']}: quality {g['quality']:.0f}, voice {g['voice']:.0f}")
        print()
        print(ladder.table())
    elif a.action == "rule":
        st = ladder.set_rule(a.by)
        print("The champion is now chosen by " + {"bpb": "lowest bits per byte", "judge": "best judge score",
                                                 "core": "best core score (multiple choice)"}[a.by] + ".")
        print(ladder.table(st))
    elif a.action == "tasks":
        from . import tasks
        if a.add:
            r = tasks.add_own(a.add, ladder.LADDER_DIR)
            print(f"Added {r['task']}: {r['questions']} questions.")
        else:
            names = [t.strip() for t in (a.tasks or ",".join(tasks.DEFAULT_TASKS)).split(",") if t.strip()]
            tasks.fetch(names, a.per_task, ladder.LADDER_DIR)
        have = tasks.load_tasks(ladder.LADDER_DIR)
        print(f"The ladder asks {sum(len(v) for v in have.values())} questions from: {', '.join(have)}. "
              "Models added from now on get a core score; `ladder add` an older one again to score it.")
    elif a.action == "prune":
        removed = ladder.prune(a.keep)
        print(f"Removed {len(removed)} model(s); kept the best {a.keep} and the champion.")
    elif a.action == "export":
        st = ladder.load()
        print("added,name,params,bpb,core,judge,champion")
        for e in st["entries"]:
            print(f"{e['added']},{json.dumps(e['name'])},{e['params']},{e['bpb']},"
                  f"{'' if e.get('core') is None else e['core']},"
                  f"{'' if e.get('judge') is None else e['judge']},{int(e['id'] == st.get('champion'))}")


def cmd_tokenizer(a):
    from .data import train_shared_tokenizer
    r = train_shared_tokenizer(a.inputs, a.out, a.vocab, a.mb_each)
    print(f"Tokenizer with {r['vocab']:,} tokens: {r['path']}")
    print(f"Prepare each dataset with --tokenizer {r['path']} so they can be mixed.")


def cmd_distill(a):
    from . import distill
    if a.action == "generate":
        if not a.url:
            sys.exit("give the model server: --url http://SERVER:8080 (StellAI's llama-server)")
        styles = [x.strip() for x in a.styles.split(",")] if a.styles else None
        r = distill.generate(a.url, a.n, a.pieces, a.topics, styles, a.key or "", a.model or "", a.max_tokens,
                             pause=a.pause)
        print(f"Made {r['made']} piece(s) ({r['skipped']} too short or repeated, {r['failed']} to retry); "
              f"{r['total_done']} of {r['target']} done.")
    elif a.action == "status":
        r = distill.status(a.pieces)
        print(f"{r['pieces']} pieces, {r['mb']} MB of text: " + ", ".join(f"{k} {v}" for k, v in r["by_style"].items()))
    elif a.action == "export":
        r = distill.export(a.pieces, a.out)
        print(f"{r['pieces']} pieces written to {r['path']}")
        print(f"Next: python -m starseed prepare --out data/distill --source file --train-file {r['path']} "
              "--tokenizer <your shared tokenizer.json>")


def cmd_prepare_chat(a):
    from .chatdata import prepare_chat
    if not a.tokenizer:
        sys.exit("give the tokenizer to use: --tokenizer data/fineweb-edu/tokenizer.json (the same as the model's)")
    prepare_chat(a.out, a.tokenizer, a.source, a.train_file, a.dataset, a.hf_config, a.hf_split, a.hf_path,
                 a.max_examples, a.assistant)


def cmd_chat(a):
    from .chat import Chatter, repl
    repl(Chatter(a.checkpoint, a.tokenizer, a.device, a.assistant, a.temperature, a.top_k, a.tokens), a.once)


def cmd_tone(a):
    from .tone import train_tone
    r = train_tone(a.pairs, a.init_from, a.out, a.method, a.epochs, a.lr, device=a.device, assistant=a.assistant)
    if a.ladder:
        from . import ladder
        if ladder.ready():
            e = ladder.add(r["path"], a.name or f"tone ({a.method})", a.device)
            print(f"On the ladder: {e['bpb']:.4f} bits per byte" + ("  ★ new champion" if e["is_champion"] else ""))


def cmd_serve(a):
    from .serve import serve
    key = a.key or os.environ.get("STARSEED_KEY", "")
    host = "0.0.0.0" if a.network else a.host
    if host not in ("127.0.0.1", "localhost", "::1") and not key:
        sys.exit("reachable from your network, Starseed needs a key: add --key SECRET (or set STARSEED_KEY)")
    serve(a.checkpoint, host, a.port, a.device, a.tokenizer, key, a.threads, a.assistant)


def cmd_graft(a):
    from . import graft
    if a.action == "fetch":
        if not a.target:
            sys.exit("which model? e.g. python -m starseed graft fetch HuggingFaceTB/SmolLM2-360M")
        r = graft.fetch(a.target, a.out or "", a.context)
        c = r["config"]
        print(f"Saved {r['dir']}/teacher.pt: {r['params'] / 1e6:.0f}M params, {c['n_layers']} layers, "
              f"feed-forward {c['ffn_hidden']}, vocabulary {c['vocab_size']}.")
        print(f"Next: prepare data with --tokenizer {r['dir']}/tokenizer.json, then `starseed graft prune {r['dir']} "
              "--calib <that data> --layers N --ffn 0.6`.")
    elif a.action == "prune":
        if not a.target or not a.calib or not a.layers:
            sys.exit("e.g. python -m starseed graft prune graft/smollm2-360m --calib data/graft-edu --layers 24 --ffn 0.6")
        r = graft.prune_dir(a.target, a.calib, a.layers, a.ffn, a.batches, a.device)
        print(f"Kept layers {r['layers_kept']} (dropped {r['layers_dropped'] or 'none'}), feed-forward "
              f"{r['ffn'][0]} → {r['ffn'][1]}: {r['params'][0] / 1e6:.0f}M → {r['params'][1] / 1e6:.0f}M params.")
        print(f"Saved {a.target}/start.pt. Train it with --init-from {a.target}/start.pt --teacher "
              f"{a.target}/teacher.pt (configs/graft-ada.toml does both).")


def cmd_selftest(a):
    from . import selftest
    sys.exit(selftest.main(a.device, a.json))


def cmd_info(a):
    print(f"Starseed v{__version__}")
    try:
        import torch
        print(f"PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                print(f"GPU {i}: {p.name} | {p.total_memory / 2**30:.1f} GB | "
                      f"compute {p.major}.{p.minor} | bf16 {'yes' if torch.cuda.is_bf16_supported() else 'no'}")
        else:
            print("No CUDA GPU found; training will run on CPU (slow).")
        from .model import PRESETS
        print("Presets: " + ", ".join(PRESETS))
    except ImportError:
        print("PyTorch is not installed. Run the setup script first.")
    try:
        import pyarrow
        print(f"pyarrow {pyarrow.__version__} (Parquet and Hugging Face datasets)")
    except ImportError:
        print("pyarrow is not installed (only needed for Parquet and Hugging Face datasets)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="starseed", description=f"Starseed v{__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="get the data, train the tokenizer, encode tokens")
    s.add_argument("--out", default="data/tinystories")
    s.add_argument("--source", choices=["tinystories", "file", "parquet", "hf"], default="tinystories")
    s.add_argument("--train-file", help="text file (file), or Parquet file/folder/pattern (parquet)")
    s.add_argument("--val-file")
    s.add_argument("--dataset", help="Hugging Face dataset, e.g. HuggingFaceFW/fineweb-edu (source hf)")
    s.add_argument("--hf-config", help="dataset config, e.g. sample-10BT")
    s.add_argument("--hf-split", default="train")
    s.add_argument("--hf-path", help="folder in the dataset repo holding Parquet files, e.g. sample/10BT")
    s.add_argument("--text-column", default="text")
    s.add_argument("--tokenizer", help="reuse this tokenizer.json (keeps one vocabulary across datasets)")
    s.add_argument("--vocab", type=int, default=8192)
    s.add_argument("--tok-sample-mb", type=float, default=20)
    s.add_argument("--max-mb", type=float, help="only use this many MB of text")
    s.add_argument("--workers", type=int)
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("train", help="train a model (resumes automatically)")
    s.add_argument("--config", help="a TOML file of settings (configs/*.toml); flags given here win")
    s.add_argument("--data")
    s.add_argument("--out")
    s.add_argument("--preset", choices=["spark", "ember", "nova", "comet"])
    s.add_argument("--gpus", type=int, help="train on this many cards at once (Linux; e.g. 2 with two RTX 2000 Ada)")
    s.add_argument("--name", help="this run's name on the ladder")
    s.add_argument("--batch-size", type=int)
    s.add_argument("--accum", type=int)
    s.add_argument("--steps", type=int)
    s.add_argument("--lr", type=float)
    s.add_argument("--warmup", type=int)
    s.add_argument("--eval-every", type=int)
    s.add_argument("--save-every", type=int)
    s.add_argument("--log-every", type=int)
    s.add_argument("--device")
    s.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"])
    s.add_argument("--grad-checkpoint", action="store_true", help="much less memory, about 30%% slower")
    s.add_argument("--loss-chunk", type=int, help="compute the loss N tokens at a time (e.g. 2048)")
    s.add_argument("--polite", action="store_true", help="pause while Stella (or anything) is using the GPU")
    s.add_argument("--polite-every", type=int)
    s.add_argument("--polite-threshold", type=int)
    s.add_argument("--no-ladder", action="store_true", help="don't score the result on the ladder")
    s.add_argument("--mix", action="append", metavar="DIR:WEIGHT",
                   help="train on several prepared datasets at once, e.g. --mix data/fineweb-edu:0.7 --mix data/distill:0.3")
    s.add_argument("--init-from", help="start from this checkpoint's weights, e.g. ladder/champion/model.pt")
    s.add_argument("--fresh", action="store_true", help="start over instead of resuming")
    s.add_argument("--optimizer", choices=["adamw", "adamw8", "muon"],
                   help="adamw (default), adamw8 (bitsandbytes, ~75%% less optimizer memory), muon (faster learning)")
    s.add_argument("--muon-lr", type=float, help="(muon) its own learning rate, default 0.02")
    s.add_argument("--teacher", help="also learn from this model's guesses (same tokenizer), e.g. graft/smollm2-360m/teacher.pt")
    s.add_argument("--distill-weight", type=float, help="(teacher) how much of the loss is matching it, default 0.5")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("sample", help="generate text from a checkpoint")
    s.add_argument("--checkpoint", default="ladder/champion/model.pt")
    s.add_argument("--tokenizer")
    s.add_argument("--prompt", default="Once upon a time")
    s.add_argument("--tokens", type=int, default=200)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=50)
    s.add_argument("--n", type=int, default=1)
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_sample)

    s = sub.add_parser("sync", help="pull Stella's training set from the StellAI server")
    s.add_argument("--hub", help="StellAI server address, e.g. http://SERVER:8092 (the same address as the web chat)")
    s.add_argument("--key", help="StellAI API key")
    s.add_argument("--save", action="store_true", help="remember --hub and --key for next time")
    s.add_argument("--out", default="data/stella")
    s.set_defaults(fn=cmd_sync)

    s = sub.add_parser("ladder", help="compare models on a fixed exam and keep the best")
    s.add_argument("action", choices=["init", "add", "show", "judge", "rule", "prune", "export", "tasks"])
    s.add_argument("checkpoint", nargs="?")
    s.add_argument("--ladder-dir")
    s.add_argument("--exam", help="(init) text the models never train on, e.g. a validation file")
    s.add_argument("--mb", type=float, default=1.0, help="(init) how much of it to use")
    s.add_argument("--name")
    s.add_argument("--device", default="auto")
    s.add_argument("--samples", type=int, default=0, help="(show) also print the last N models' samples")
    s.add_argument("--url", help="(judge) OpenAI-compatible server, e.g. http://SERVER:8080")
    s.add_argument("--key", help="(judge) its API key, if it has one")
    s.add_argument("--model", help="(judge) model name, if the server needs one")
    s.add_argument("--persona", help="(judge) who she should sound like")
    s.add_argument("--all", action="store_true", help="(judge) grade every model again")
    s.add_argument("--by", choices=["bpb", "judge", "core"], default="bpb", help="(rule) how the champion is chosen")
    s.add_argument("--tasks", help="(tasks) which, comma-separated: hellaswag,arc-easy,arc-challenge,openbookqa")
    s.add_argument("--per-task", type=int, default=300, help="(tasks) questions kept from each")
    s.add_argument("--add", help="(tasks) your own questions: a .jsonl of {context, choices, answer}")
    s.add_argument("--keep", type=int, default=5, help="(prune) how many of the best to keep")
    s.set_defaults(fn=cmd_ladder)

    s = sub.add_parser("tokenizer", help="train one tokenizer from several text files, to mix datasets")
    s.add_argument("inputs", nargs="+", help="text files to learn from")
    s.add_argument("--out", default="data/tokenizer.json")
    s.add_argument("--vocab", type=int, default=16384)
    s.add_argument("--mb-each", type=float, default=10, help="how much of each file to learn from")
    s.set_defaults(fn=cmd_tokenizer)

    s = sub.add_parser("distill", help="have Qwen write teaching text for Starseed")
    s.add_argument("action", choices=["generate", "status", "export"])
    s.add_argument("--url", help="(generate) OpenAI-compatible server, e.g. http://SERVER:8080")
    s.add_argument("--key", help="(generate) its API key, if it has one")
    s.add_argument("--model", help="(generate) model name, if the server needs one")
    s.add_argument("--n", type=int, default=1000, help="(generate) how many pieces in all")
    s.add_argument("--topics", help="(generate) your own topics file, one per line")
    s.add_argument("--styles", help="(generate) e.g. explain,story,qa,howto,chat (default: all)")
    s.add_argument("--max-tokens", type=int, default=700)
    s.add_argument("--pause", type=float, default=0.0, help="(generate) seconds between requests")
    s.add_argument("--pieces", default="data/distill/pieces.jsonl")
    s.add_argument("--out", default="data/distill/train.txt", help="(export) the text file to write")
    s.set_defaults(fn=cmd_distill)

    s = sub.add_parser("prepare-chat", help="conversations -> chat training data (learns only her replies)")
    s.add_argument("--out", required=True)
    s.add_argument("--tokenizer", help="the tokenizer.json of the model you'll train (required)")
    s.add_argument("--source", choices=["file", "hf"], default="file")
    s.add_argument("--train-file", help=".jsonl / .json / .parquet (messages, ShareGPT, Alpaca) or Stella's .txt")
    s.add_argument("--dataset", help="(hf) e.g. HuggingFaceTB/smoltalk")
    s.add_argument("--hf-config", help="(hf) e.g. all")
    s.add_argument("--hf-split", default="train")
    s.add_argument("--hf-path")
    s.add_argument("--max-examples", type=int, help="stop after this many conversations")
    s.add_argument("--assistant", default="Stella", help="the name her replies are written under")
    s.set_defaults(fn=cmd_prepare_chat)

    s = sub.add_parser("chat", help="talk to Starseed")
    s.add_argument("--checkpoint", default="ladder/champion/model.pt")
    s.add_argument("--tokenizer")
    s.add_argument("--once", help="send one message, print the reply, and stop")
    s.add_argument("--assistant", default="Stella")
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--top-k", type=int, default=40)
    s.add_argument("--tokens", type=int, default=200, help="longest reply, in tokens")
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_chat)

    s = sub.add_parser("tone", help="teach her tone from your corrections (SimPO or ORPO)")
    s.add_argument("--pairs", default="data/stella/pairs.jsonl")
    s.add_argument("--init-from", default="ladder/champion/model.pt")
    s.add_argument("--out", default="runs/tone")
    s.add_argument("--method", choices=["simpo", "orpo"], default="simpo")
    s.add_argument("--epochs", type=int, default=3)
    s.add_argument("--lr", type=float, default=1e-5)
    s.add_argument("--assistant", default="Stella")
    s.add_argument("--device", default="auto")
    s.add_argument("--name")
    s.add_argument("--ladder", action="store_true", help="score the result on the ladder")
    s.set_defaults(fn=cmd_tone)

    s = sub.add_parser("serve", help="answer StellAI (or anything OpenAI-compatible) as a model server")
    s.add_argument("--checkpoint", default="ladder/champion/model.pt", help="reloaded by itself when it changes")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--network", action="store_true",
                   help="reachable from your own network and Tailscale (never the open internet); needs --key")
    s.add_argument("--port", type=int, default=8093)
    s.add_argument("--device", default="cpu", help="cpu (default: leaves the GPU to Stella's main model) or cuda")
    s.add_argument("--threads", type=int, default=0, help="CPU threads to use (0 = PyTorch's choice)")
    s.add_argument("--tokenizer")
    s.add_argument("--key", help="require this API key (or set STARSEED_KEY)")
    s.add_argument("--assistant", default="Stella")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("graft", help="the graft track: start from a small open model, cut it down, retrain it")
    s.add_argument("action", choices=["fetch", "prune"])
    s.add_argument("target", nargs="?", help="(fetch) a Hugging Face model like HuggingFaceTB/SmolLM2-360M; "
                                              "(prune) its folder, like graft/smollm2-360m")
    s.add_argument("--out", help="(fetch) where to save it (default graft/<name>)")
    s.add_argument("--context", type=int, default=2048, help="(fetch) the longest text it trains on")
    s.add_argument("--calib", help="(prune) data prepared with its tokenizer, to measure what matters")
    s.add_argument("--layers", type=int, help="(prune) how many layers to keep")
    s.add_argument("--ffn", type=float, default=1.0, help="(prune) the share of feed-forward width to keep, e.g. 0.6")
    s.add_argument("--batches", type=int, default=32, help="(prune) how much text to measure on")
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_graft)

    s = sub.add_parser("selftest", help="check every part on this machine's card, tiny, in a minute or two")
    s.add_argument("--device", default="auto")
    s.add_argument("--json", action="store_true", help="print the results as JSON")
    s.set_defaults(fn=cmd_selftest)

    s = sub.add_parser("info", help="show version, GPU and presets")
    s.set_defaults(fn=cmd_info)

    a = p.parse_args(argv)
    try:
        a.fn(a)
    except (RuntimeError, ValueError) as e:
        sys.exit(f"starseed: {e}")


if __name__ == "__main__":
    main()
