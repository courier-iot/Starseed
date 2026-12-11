"""v0.4 tests that need no PyTorch: chat formats, what she learns from, chat data batches, tone pairs."""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starseed import chatdata  # noqa: E402
from starseed.data import TokenMix  # noqa: E402
from starseed.tokenizer import EOT, Tokenizer  # noqa: E402
from starseed.tone import load_pairs  # noqa: E402

CORPUS = ("User: How do stars shine?\nStella: They fuse hydrogen into helium in their cores.\n" + EOT + "\n") * 50


def test_formats():
    msgs = chatdata.normalize({"messages": [{"role": "system", "content": "Be kind."},
                                            {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]})
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    share = chatdata.normalize({"conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Yo"}]})
    assert share == [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo"}]
    alp = chatdata.normalize({"instruction": "Add these", "input": "2 and 3", "output": "5"})
    assert alp[0]["content"] == "Add these\n\n2 and 3" and alp[1]["content"] == "5"
    assert chatdata.normalize({"messages": [{"role": "user", "content": "only a question"}]}) is None
    assert chatdata.normalize({"text": "plain text"}) is None
    convs = chatdata.parse_starseed_text("User: hi\nStella: Hello!\nSecond line.\n" + EOT + "\nUser: nothing back\n" + EOT)
    assert convs == [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!\nSecond line."}]], convs


def test_mask_learns_only_her_replies():
    tok = Tokenizer.train(CORPUS, 400)
    msgs = [{"role": "user", "content": "How do stars shine?"},
            {"role": "assistant", "content": "They fuse hydrogen."}]
    ids, mask = chatdata.encode_chat(tok, msgs)
    learned = tok.decode([i for i, m in zip(ids, mask) if m])
    skipped = tok.decode([i for i, m in zip(ids, mask) if not m])
    assert learned == " They fuse hydrogen.\n" + EOT, repr(learned)
    assert skipped == "User: How do stars shine?\nStella:", repr(skipped)
    assert chatdata.prompt_text(msgs[:1]) == "User: How do stars shine?\nStella:"


def test_prepare_and_batches():
    tok = Tokenizer.train(CORPUS, 400)
    with tempfile.TemporaryDirectory() as d:
        tp = os.path.join(d, "tok.json")
        tok.save(tp)
        src = os.path.join(d, "chats.jsonl")
        with open(src, "w") as f:
            for i in range(120):
                f.write(json.dumps({"messages": [{"role": "user", "content": f"Question {i}?"},
                                                 {"role": "assistant", "content": f"Answer {i}."}]}) + "\n")
            f.write("not json\n")
            f.write(json.dumps({"text": "no chat"}) + "\n")
        out = os.path.join(d, "chat")
        meta = chatdata.prepare_chat(out, tp, "file", src)
        assert meta["kind"] == "chat" and meta["train_chats"] + meta["val_chats"] == 120 and meta["val_chats"] == 2, meta
        data = chatdata.open_part(out, "train")
        assert isinstance(data, chatdata.ChatData)
        rng = np.random.default_rng(1)
        x, y = data.batch(6, 32, rng)
        assert x.shape == (6, 32) and (y == chatdata.IGNORE).any() and (y != chatdata.IGNORE).any()
        for row_x, row_y in zip(x, y):
            assert tok.decode(row_x[:3].tolist()).startswith("User"), tok.decode(row_x[:8].tolist())
            keep = row_y[row_y != chatdata.IGNORE]
            assert keep.size and "User" not in tok.decode(keep.tolist()), tok.decode(keep.tolist())
        stella = os.path.join(d, "stella.txt")
        open(stella, "w").write(CORPUS[:300])
        m2 = chatdata.prepare_chat(os.path.join(d, "st"), tp, "file", stella)
        assert m2["train_chats"] >= 1 and m2["val_chats"] >= 1, "a tiny set still has something to check with"
        mix = TokenMix([(out, 1.0), (os.path.join(d, "st"), 1.0)])     # chat datasets mix like text ones
        x, y = mix.batch(4, 16, rng)
        assert x.shape == (4, 16)


def test_tone_pairs():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "pairs.jsonl")
        with open(p, "w") as f:
            f.write(json.dumps({"prompt": [{"role": "system", "content": "You are Stella."},
                                           {"role": "user", "content": "2+2?"}], "chosen": "4.", "rejected": "5."}) + "\n")
            f.write(json.dumps({"prompt": [{"role": "user", "content": "x"}], "chosen": "same", "rejected": "same"}) + "\n")
            f.write("{broken\n")
        pairs = load_pairs(p)
        assert len(pairs) == 1 and pairs[0]["prompt"] == "User: 2+2?\nStella:" and pairs[0]["chosen"] == " 4.\n", pairs


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("v0.4 tests passed")
