"""Tokenizer and data tests. Needs only numpy (no PyTorch)."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starseed.data import TokenData, encode_file, iter_docs  # noqa: E402
from starseed.tokenizer import EOT, Tokenizer  # noqa: E402

CORPUS = (
    "Once upon a time, there was a little star named Seed. "
    "Seed liked to shine at night and talk to the moon.\n" + EOT + "\n"
    "One day, the moon said: \"Why do you glow so bright?\" "
    "Seed smiled. 'I'm learning,' it said. Café naïve 日本語 🌟 123456.\n" + EOT + "\n"
) * 40


def test_roundtrip():
    tok = Tokenizer.train(CORPUS, vocab_size=400)
    assert tok.vocab_size <= 400
    for text in [CORPUS[:500], "unseen wörds ✨ and 999999", "", "  spaces\n\n\ttabs  "]:
        assert tok.decode(tok.encode(text)) == text, repr(text)
    ids = tok.encode("hi" + EOT + "there")
    assert tok.eot_id in ids
    assert len(tok.encode(CORPUS)) < len(CORPUS.encode("utf-8")), "BPE should compress"


def test_save_load():
    tok = Tokenizer.train(CORPUS, vocab_size=350)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "tok.json")
        tok.save(p)
        tok2 = Tokenizer.load(p)
        assert tok2.encode(CORPUS) == tok.encode(CORPUS)
        assert tok2.eot_id == tok.eot_id


def test_encode_file_and_batches():
    tok = Tokenizer.train(CORPUS, vocab_size=350)
    with tempfile.TemporaryDirectory() as d:
        src, tp, dst = (os.path.join(d, n) for n in ("in.txt", "tok.json", "out.bin"))
        with open(src, "w", encoding="utf-8") as f:
            f.write(CORPUS)
        tok.save(tp)
        assert "".join(iter_docs(src, batch_chars=300)) == CORPUS
        n = encode_file(src, dst, tp, None, workers=1)
        arr = np.fromfile(dst, dtype=np.uint16)
        assert n == arr.size and tok.decode(arr.tolist()) == CORPUS
        x, y = TokenData(dst).batch(4, 32, np.random.default_rng(0))
        assert x.shape == (4, 32) and (x[:, 1:] == y[:, :-1]).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("tokenizer tests passed")
