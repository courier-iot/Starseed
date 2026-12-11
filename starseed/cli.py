"""Command line: python -m starseed {prepare,train,sample,info}"""
from __future__ import annotations

import argparse
import os
import sys

from . import __version__


def cmd_prepare(a):
    from .data import prepare
    prepare(a.out, source=a.source, train_file=a.train_file, val_file=a.val_file,
            vocab_size=a.vocab, tok_sample_mb=a.tok_sample_mb, max_mb=a.max_mb, workers=a.workers)


def cmd_train(a):
    from .train import TrainConfig, train
    cfg = TrainConfig(data_dir=a.data, out_dir=a.out or os.path.join("runs", a.preset),
                      preset=a.preset, batch_size=a.batch_size, accum=a.accum,
                      max_steps=a.steps, lr=a.lr, warmup=a.warmup, eval_every=a.eval_every,
                      save_every=a.save_every, log_every=a.log_every, device=a.device,
                      dtype=a.dtype, fresh=a.fresh)
    train(cfg)


def cmd_sample(a):
    import torch
    from .model import ModelConfig, Starseed
    from .tokenizer import Tokenizer
    from .train import pick_device
    device = pick_device(a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model = Starseed(ModelConfig(**ck["model_config"]))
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


def main(argv=None):
    p = argparse.ArgumentParser(prog="starseed", description=f"Starseed v{__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="download data, train the tokenizer, encode tokens")
    s.add_argument("--out", default="data/tinystories")
    s.add_argument("--source", choices=["tinystories", "file"], default="tinystories")
    s.add_argument("--train-file")
    s.add_argument("--val-file")
    s.add_argument("--vocab", type=int, default=8192)
    s.add_argument("--tok-sample-mb", type=float, default=20)
    s.add_argument("--max-mb", type=float, help="only encode this many MB of the train text")
    s.add_argument("--workers", type=int)
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("train", help="train a model (resumes automatically)")
    s.add_argument("--data", default="data/tinystories")
    s.add_argument("--out")
    s.add_argument("--preset", default="ember", choices=["spark", "ember", "nova"])
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--accum", type=int, default=4)
    s.add_argument("--steps", type=int, default=20000)
    s.add_argument("--lr", type=float, default=6e-4)
    s.add_argument("--warmup", type=int, default=500)
    s.add_argument("--eval-every", type=int, default=500)
    s.add_argument("--save-every", type=int, default=500)
    s.add_argument("--log-every", type=int, default=20)
    s.add_argument("--device", default="auto")
    s.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    s.add_argument("--fresh", action="store_true", help="start over instead of resuming")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("sample", help="generate text from a checkpoint")
    s.add_argument("--checkpoint", default="runs/ember/best.pt")
    s.add_argument("--tokenizer")
    s.add_argument("--prompt", default="Once upon a time")
    s.add_argument("--tokens", type=int, default=200)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=50)
    s.add_argument("--n", type=int, default=1)
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_sample)

    s = sub.add_parser("info", help="show version, GPU and presets")
    s.set_defaults(fn=cmd_info)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
