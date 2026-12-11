"""v0.2 tests that need no PyTorch: Stella sync, Hugging Face listings, idle-aware waiting, the ladder's bookkeeping."""
import json
import os
import stat
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starseed import ladder, sources, sync  # noqa: E402
from starseed.polite import wait_until_quiet  # noqa: E402

EOT = "<|endoftext|>"


class FakeHub(BaseHTTPRequestHandler):
    exports = {"starseed": "", "pairs": ""}
    tree = []
    parquet = {}

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/training/export"):
            if self.headers.get("Authorization") != "Bearer good":
                return self._send(401, '{"error": "wrong API key"}')
            fmt = self.path.split("format=")[1]
            if fmt not in self.exports:
                return self._send(400, '{"error": "format"}')
            return self._send(200, self.exports[fmt], "text/plain")
        if "/tree/main/" in self.path:
            return self._send(200, json.dumps(self.tree))
        if self.path.endswith("/parquet"):
            return self._send(200, json.dumps(self.parquet))
        if "/parquet/" in self.path:
            cfg, split = self.path.rsplit("/", 2)[-2:]
            return self._send(200, json.dumps(self.parquet.get(cfg, {}).get(split, [])))
        self._send(404, "{}")


def serve():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeHub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_sync():
    srv, url = serve()
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            FakeHub.exports["starseed"] = f"User: hi\nStella: Hello!\n{EOT}\nUser: 2+2?\nStella: 4.\n{EOT}\n"
            FakeHub.exports["pairs"] = '{"prompt": [], "chosen": "4", "rejected": "5"}\n'
            sync.save_hub(url, "good")
            mode = stat.S_IMODE(os.stat(sync.HUB_FILE).st_mode)
            assert os.name == "nt" or mode == 0o600, oct(mode)
            r = sync.sync()
            assert r["new_chats"] == 2 and r["total_chats"] == 2 and r["total_pairs"] == 1, r
            FakeHub.exports["starseed"] += f"User: name?\nStella: Stella.\n{EOT}\n"   # one new chat, two old
            r = sync.sync()
            assert r["new_chats"] == 1 and r["total_chats"] == 3 and r["new_pairs"] == 0, r
            text = open("data/stella/stella.txt", encoding="utf-8").read()
            assert text.count(EOT) == 3 and text.index("hi") < text.index("name?")
            assert len(os.listdir("data/stella/raw")) >= 2
            del FakeHub.exports["pairs"]            # an older StellAI: no tone pairs, text still syncs
            r = sync.sync()
            assert "pairs_note" in r and r["total_pairs"] == 1, r
            FakeHub.exports["pairs"] = ""
            try:
                sync.sync(url, "bad")
                raise AssertionError("a wrong key should fail")
            except RuntimeError as e:
                assert "API key" in str(e)
        finally:
            os.chdir(cwd)
    srv.shutdown()


def test_hf_listing():
    srv, url = serve()
    FakeHub.tree = [{"type": "file", "path": "sample/10BT/001.parquet"}, {"type": "file", "path": "sample/10BT/000.parquet"},
                    {"type": "file", "path": "sample/10BT/README.md"}, {"type": "directory", "path": "sample/10BT/x"}]
    urls = sources.hf_parquet_urls("Org/data set", path="sample/10BT", base=url)
    assert len(urls) == 2 and urls[0].endswith("/datasets/Org/data%20set/resolve/main/sample/10BT/000.parquet"), urls
    FakeHub.parquet = {"default": {"train": [url + "/a.parquet"], "test": []}}
    assert sources.hf_parquet_urls("Org/x", base=url) == [url + "/a.parquet"]
    assert sources.hf_parquet_urls("Org/x", config="default", split="train", base=url) == [url + "/a.parquet"]
    try:
        sources.hf_parquet_urls("Org/x", split="valid", base=url)
        raise AssertionError("a missing split should be named")
    except RuntimeError as e:
        assert "train" in str(e)
    srv.shutdown()


def test_polite():
    said, slept = [], []
    readings = iter([80, 75, 10])
    w = wait_until_quiet(30, settle=1, recheck=5, say=said.append, probe=lambda u: next(readings), sleep=slept.append)
    assert w == 11 and slept == [1, 5, 5] and len(said) == 2, (w, slept, said)
    assert wait_until_quiet(30, probe=lambda u: 5, sleep=lambda s: None, say=said.append) == 0
    assert wait_until_quiet(30, probe=lambda u: None, sleep=lambda s: None) == 0   # no nvidia-smi: carry on


def test_ladder_bookkeeping():
    with tempfile.TemporaryDirectory() as d:
        ladder.LADDER_DIR = os.path.join(d, "ladder")
        try:
            exam = os.path.join(d, "val.txt")
            open(exam, "w").write("Once upon a time. " * 200)
            ladder.init(exam)
            assert ladder.ready() and len(ladder.prompts()) == 5
            ck = os.path.join(d, "run", "best.pt")
            os.makedirs(os.path.dirname(ck))
            open(ck, "wb").write(b"weights")
            open(os.path.join(d, "run", "tokenizer.json"), "w").write("{}")
            fake = lambda bpb: {"bpb": bpb, "params": 30_000_000, "step": 100, "samples": [{"prompt": "a", "text": "b"}]}  # noqa
            a = ladder.add(ck, "first", score=fake(1.9))
            b = ladder.add(ck, "second", score=fake(1.4))
            assert b["is_champion"] and not ladder.add(ck, "third", score=fake(1.6))["is_champion"]
            st = ladder.load()
            assert st["champion"] == b["id"] and open(os.path.join(ladder.LADDER_DIR, "champion", "model.pt"), "rb").read()
            t = ladder.table()
            assert "★" in t and "second" in t and "1.4000" in t, t
            try:
                ladder.init(exam)
                raise AssertionError("a new exam would make old scores meaningless")
            except ValueError:
                pass
            st["entries"][0]["judge"] = 9.0     # judge rule: the first model writes best
            ladder.save(st)
            assert ladder.set_rule("judge")["champion"] == a["id"]
            ladder.set_rule("bpb")
            removed = ladder.prune(keep=1)
            assert len(removed) == 2 and [e["id"] for e in ladder.load()["entries"]] == [b["id"]]
            assert not os.path.exists(os.path.join(ladder.LADDER_DIR, "models", a["id"]))
            assert ladder._parse_grades('Sure: {"quality": 7, "voice": 4}') == {"quality": 7.0, "voice": 4.0}
            assert abs(ladder.bits_per_byte(693.147, 1000) - 1.0) < 1e-3
        finally:
            ladder.LADDER_DIR = "ladder"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("v0.2 tests passed")
