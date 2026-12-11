"""End-to-end CPU smoke test: prepare -> train -> resume -> sample. Needs PyTorch."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from starseed.data import prepare  # noqa: E402
from starseed.model import Starseed, preset_config  # noqa: E402
from starseed.train import TrainConfig, train  # noqa: E402

STORY = ("Once upon a time there was a small star. The star wanted to learn. "
         "Every night it read one more story and grew a little brighter.\n<|endoftext|>\n")


def main():
    torch.set_num_threads(2)
    # model shapes and tied weights
    m = Starseed(preset_config("spark", 300))
    assert m.head.weight is m.embed.weight
    logits, loss = m(torch.randint(0, 300, (2, 16)), torch.randint(0, 300, (2, 16)))
    assert logits.shape == (2, 16, 300) and loss.item() > 0
    for name in ("ember", "nova"):
        n = sum(p.numel() for p in Starseed(preset_config(name, 8192)).parameters()) / 1e6
        print(f"{name}: {n:.1f}M params")

    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "stories.txt")
        with open(src, "w", encoding="utf-8") as f:
            f.write(STORY * 2000)
        data = os.path.join(d, "data")
        meta = prepare(data, source="file", train_file=src, vocab_size=320, workers=1)
        assert meta["train_tokens"] > 1000

        out = os.path.join(d, "run")
        cfg = TrainConfig(data_dir=data, out_dir=out, preset="spark", batch_size=4, accum=1,
                          max_steps=30, warmup=5, eval_every=15, eval_batches=2,
                          save_every=15, log_every=10, device="cpu", lr=3e-3)
        r1 = train(cfg)
        assert r1["step"] == 30 and os.path.exists(os.path.join(out, "ckpt.pt"))

        cfg.max_steps = 40  # resume
        r2 = train(cfg)
        assert r2["step"] == 40 and r2["loss"] < 5.0, r2

        res = subprocess.run([sys.executable, "-m", "starseed", "sample", "--checkpoint",
                              os.path.join(out, "ckpt.pt"), "--tokens", "20", "--device", "cpu"],
                             cwd=ROOT, capture_output=True, text=True)
        print(res.stdout)
        assert res.returncode == 0, res.stderr
    print("smoke test passed")


if __name__ == "__main__":
    main()
