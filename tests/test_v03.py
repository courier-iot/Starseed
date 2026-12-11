"""v0.3 tests that need no PyTorch: distillation (with a stand-in for Qwen), the shared tokenizer, data mixes."""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starseed import distill  # noqa: E402
from starseed.data import TokenMix, encode_file, parse_mix, train_shared_tokenizer  # noqa: E402
from starseed.tokenizer import EOT, Tokenizer  # noqa: E402


def test_topics_and_jobs():
    topics = distill.load_topics()
    assert len(topics) > 200 and all(not t.startswith("#") for t in topics)
    a = distill.make_job(5, topics, list(distill.STYLES))
    assert a == distill.make_job(5, topics, list(distill.STYLES)), "the same piece every time, so runs resume"
    assert a["topic"] in a["prompt"]
    styles = {distill.make_job(i, topics, list(distill.STYLES))["style"] for i in range(200)}
    assert styles == set(distill.STYLES), styles


def test_clean():
    t = distill.clean("<think>\nhmm, let me plan\n</think>\n\nStars form in clouds.\n\n\n\nThe end.<|im_end|>")
    assert t == "Stars form in clouds.\n\nThe end.", repr(t)


def test_generate_resume_and_export():
    calls = []

    def fake(url, prompt, **k):
        calls.append(prompt)
        if len(calls) == 3:
            raise OSError("busy")                      # one failure: retried on the next run
        if len(calls) == 4:
            return "too short"                         # kept as done, not as text
        return f"<think>x</think>A good explanation number {len(calls)}. " + "Words " * 60

    with tempfile.TemporaryDirectory() as d:
        pieces = os.path.join(d, "pieces.jsonl")
        r = distill.generate("http://x", 6, pieces, asker=fake, say=lambda *a: None)
        assert r["made"] == 5 and r["failed"] == 1 and r["skipped"] == 1, r
        with open(pieces, "a") as f:
            f.write('{"i": 99, "cut off')               # a line cut by a stop is ignored
        r = distill.generate("http://x", 6, pieces, asker=fake, say=lambda *a: None)
        assert r["made"] == 1 and r["total_done"] == 6, r
        st = distill.status(pieces)
        assert st["pieces"] == 5 and sum(st["by_style"].values()) == 5, st
        out = os.path.join(d, "train.txt")
        assert distill.export(pieces, out)["pieces"] == 5
        text = open(out, encoding="utf-8").read()
        assert text.count(EOT) == 5 and "<think>" not in text and "too short" not in text
        try:
            distill.generate("http://x", 3, pieces, styles=["poem"], asker=fake)
            raise AssertionError("an unknown style should be refused")
        except ValueError:
            pass


def test_mix_and_shared_tokenizer():
    assert parse_mix(["data/a:0.7", "data/b", "C:/x/y"]) == [("data/a", 0.7), ("data/b", 1.0), ("C:/x/y", 1.0)]
    for bad in (["data/a:0"], []):
        try:
            parse_mix(bad)
            raise AssertionError(f"{bad} should be refused")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.txt"), os.path.join(d, "b.txt")
        open(a, "w").write(("The star glows. " * 30 + EOT) * 20)
        open(b, "w").write(("def add(x, y): return x + y\n" * 10 + EOT) * 20)
        tok_path = os.path.join(d, "tok.json")
        r = train_shared_tokenizer([a, b], tok_path, vocab_size=400)
        tok = Tokenizer.load(tok_path)
        assert r["vocab"] <= 400 and tok.decode(tok.encode("def glow(): return 1")) == "def glow(): return 1"
        dirs = []
        for name, src in (("A", a), ("B", b)):
            dd = os.path.join(d, name)
            os.makedirs(dd)
            import shutil
            shutil.copy(tok_path, os.path.join(dd, "tokenizer.json"))
            for split in ("train", "val"):
                encode_file(src, os.path.join(dd, f"{split}.bin"), tok_path, None, workers=1)
            dirs.append(dd)
        mix = TokenMix([(dirs[0], 3.0), (dirs[1], 1.0)])
        rng = np.random.default_rng(0)
        star = tok.encode(" star")[0]
        from_a = 0
        for _ in range(50):
            x, y = mix.batch(8, 16, rng)
            assert x.shape == (8, 16) and (x[:, 1:] == y[:, :-1]).all()
            from_a += sum(1 for row in x if star in row)
        assert 220 < from_a < 380, from_a                          # about 3 in 4 sequences come from A
        other = os.path.join(d, "other.json")
        Tokenizer.train(open(b).read(), 300).save(other)
        import shutil
        shutil.copy(other, os.path.join(dirs[1], "tokenizer.json"))
        try:
            TokenMix([(dirs[0], 1), (dirs[1], 1)])
            raise AssertionError("different tokenizers can't be mixed")
        except ValueError as e:
            assert "same tokenizer" in str(e)
        try:
            train_shared_tokenizer([a], tok_path, vocab_size=70000)
            raise AssertionError("a vocabulary over 16 bits should be refused")
        except ValueError:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("v0.3 tests passed")
