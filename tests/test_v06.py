"""v0.6 tests that need no PyTorch: who may connect, the web page's API, jobs, settings, the nightly sync."""
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from starseed import web  # noqa: E402
from starseed.serve import Brain, make_handler  # noqa: E402


def test_who_may_connect():
    for a in ("127.0.0.1", "192.168.1.20", "10.0.0.5", "172.20.1.1", "100.101.102.103", "::1",
              "fd7a:115c:a1e0::1", "::ffff:192.168.1.9", "fe80::1%eth0"):
        assert web.allowed_address(a), a
    for a in ("8.8.8.8", "1.1.1.1", "203.0.113.5", "2001:4860:4860::8888", "172.32.0.1", "100.128.0.1", "junk"):
        assert not web.allowed_address(a), a


def test_sync_due():
    st = {"sync_enabled": True, "sync_hour": 3}
    t = time.strptime("2026-12-11 04:10", "%Y-%m-%d %H:%M")
    assert web.sync_due(st, True, {}, t)
    assert not web.sync_due(st, True, {"day": "2026-12-11"}, t), "once a day"
    assert web.sync_due(st, True, {"day": "2026-12-10"}, t)
    assert not web.sync_due(st, True, {}, time.strptime("2026-12-11 02:59", "%Y-%m-%d %H:%M")), "not before the hour"
    assert not web.sync_due(st, False, {}, t), "no StellAI known yet"
    assert not web.sync_due({**st, "sync_enabled": False}, True, {}, t)


def test_page_and_api():
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            os.makedirs("configs")
            open("configs/ember-2060.toml", "w").write("[train]\n")
            os.makedirs("data/stories/raw")
            open("data/stories/meta.json", "w").write(json.dumps({"vocab_size": 300, "train_tokens": 5000}))
            open("data/stories/raw/val_split.txt", "w").write("Once upon a time. " * 100)
            os.makedirs("data/distill")
            open("data/distill/pieces.jsonl", "w").write(json.dumps({"i": 0, "style": "qa", "hash": "x", "text": "Q: a\nA: b"}) + "\n")
            os.environ["STARSEED_HUB"], os.environ["STARSEED_HUB_KEY"] = "http://127.0.0.1:8092", "devkey"
            assert web.adopt_hub_from_env() and not web.adopt_hub_from_env(), "saved once, then already known"
            del os.environ["STARSEED_HUB"], os.environ["STARSEED_HUB_KEY"]
            brain = Brain("ladder/champion/model.pt", None, "cpu")      # no model yet: no PyTorch needed
            jobs = web.Jobs(base=".")
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(brain, "k", jobs))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"

            def get(path, key="k"):
                req = urllib.request.Request(base + path, headers={"Authorization": "Bearer " + key} if key else {})
                with urllib.request.urlopen(req, timeout=10) as r:
                    return r.status, r.read()

            def post(path, body, key="k"):
                req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                             headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        return r.status, json.loads(r.read())
                except urllib.error.HTTPError as e:
                    return e.code, json.loads(e.read() or b"{}")

            st, page = get("/", key=None)
            assert st == 200 and b"<title>Starseed</title>" in page, "the page opens without the key (it asks for it)"
            st, h = get("/health", key=None)
            assert json.loads(h)["ok"] and json.loads(h)["model"] is None
            try:
                get("/api/overview", key="wrong")
                raise AssertionError("a wrong key should be refused")
            except urllib.error.HTTPError as e:
                assert e.code == 401
            ov = json.loads(get("/api/overview")[1])
            assert ov["model"] is None and ov["configs"] == ["ember-2060"] and ov["data"][0]["name"] == "stories"
            assert ov["sync"]["hub"] == "http://127.0.0.1:8092" and ov["distill"]["pieces"] == 1 and not ov["ladder"]["ready"]
            assert ov["exams"] == ["data/stories/raw/val_split.txt"], ov["exams"]
            st, r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
            assert st == 503 and "no model yet" in r["error"]["message"], r
            st, r = post("/api/chat", {"messages": [{"role": "user", "content": "hi"}]})
            assert st == 503, r
            st, r = post("/api/ladder/init", {"exam": "/etc/passwd"})
            assert st == 400, "only the listed validation files can be the exam"
            st, r = post("/api/ladder/init", {"exam": "data/stories/raw/val_split.txt"})
            assert st == 200 and json.loads(get("/api/overview")[1])["ladder"]["ready"]
            st, r = post("/api/settings", {"sync_hour": 5, "judge_url": "http://10.0.0.2:8080"})
            assert st == 200 and r["sync_hour"] == 5
            st, r = post("/api/settings", {"sync_hour": 30})
            assert st == 400
            # jobs: only commands Starseed builds itself
            for bad in ({"kind": "train", "args": {"config": "../../etc/x"}}, {"kind": "rm", "args": {}},
                        {"kind": "distill", "args": {"url": "file:///etc", "n": 5}}):
                st, r = post("/api/jobs", bad)
                assert st == 400, (bad, r)
            cmd, title = jobs.command("train", {"config": "ember-2060", "polite": True})
            assert cmd[1:] == ["-m", "starseed", "train", "--config", os.path.join("configs", "ember-2060.toml"), "--polite"]
            jobs.python = sys.executable
            os.environ["PYTHONPATH"] = ROOT
            st, j = post("/api/jobs", {"kind": "export"})
            assert st == 200 and j["status"] == "running", j
            for _ in range(100):
                log = json.loads(get(f"/api/jobs/{j['id']}")[1])
                if log["status"] != "running":
                    break
                time.sleep(0.1)
            assert log["status"] == "finished" and any("1 pieces written" in ln for ln in log["lines"]), log
            assert os.path.isfile("data/distill/train.txt")
            srv.shutdown()
        finally:
            os.environ.pop("PYTHONPATH", None)
            os.chdir(cwd)


def test_loss_lines():
    with tempfile.TemporaryDirectory() as d:
        j = web.Jobs(base=d)
        p = os.path.join(d, "x.log")
        open(p, "w").write("Starseed | 1M\nstep      1 | loss 5.6000 | lr 1e-4 | 0 tok/s\nstep     20 | loss 4.1000 | lr\n"
                           "  val loss 4.3000\nstep     40 | loss 3.5\n")
        j.jobs["a"] = {"id": "a", "kind": "train", "title": "t", "status": "finished", "started": 0, "ended": 1,
                       "code": 0, "log": p}
        r = j.log("a")
        assert r["loss"] == [[1, 5.6], [20, 4.1], [40, 3.5]] and r["val"] == [[20, 4.3]], r


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("v0.6 tests passed")
