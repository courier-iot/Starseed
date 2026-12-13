"""Starseed as a small model server that speaks the same language as llama-server (OpenAI-style chat completions),
so StellAI can ask it for replies.

    python -m starseed serve                       # the ladder's champion on 127.0.0.1:8093
    python -m starseed serve --device cpu --threads 4 --host 0.0.0.0 --key SECRET

  GET  /health                 {ok, model, params, step, device, loaded_at}
  GET  /v1/models
  POST /v1/chat/completions    {messages, max_tokens, temperature, top_k, stream?}
       Each answer also carries "starseed": {"confidence", "tokens"}. Confidence is the average log-probability
       of the words she chose (near 0 = sure, very negative = guessing); StellAI's router uses it.

When the checkpoint file changes (a new champion), the next request loads it by itself, with no restart needed.
Before any model exists the server still starts: the page works, and /v1 answers 503 until a model is trained.

v0.6: the same port serves Starseed's web page (ladder, training, data, distillation, sync, chat). With --network
it's reachable from your own network and Tailscale (never the open internet); --key protects it.
It runs on the CPU by default (a model this size answers in a second or two there) so the graphics card stays
with Stella's main model; --device cuda uses the card instead.
"""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .chatdata import prompt_text

DEFAULT_PORT = 8093


class Brain:
    def __init__(self, checkpoint: str, tokenizer: str | None, device: str, assistant: str = "Stella"):
        self.checkpoint, self.tokenizer_path, self.device_name = checkpoint, tokenizer, device
        self.assistant = assistant
        self.lock = threading.Lock()
        self.mtime = 0.0
        self.model = self.tok = None
        self.info = {"model": None, "checkpoint": os.path.abspath(checkpoint)}
        if os.path.isfile(checkpoint):
            self.load()

    def load(self):
        import torch
        from .model import ModelConfig, Starseed
        from .tokenizer import Tokenizer
        from .train import pick_device
        self.torch = torch
        mtime = os.path.getmtime(self.checkpoint)
        ck = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        model = Starseed(ModelConfig.from_dict(ck["model_config"]))
        model.load_state_dict(ck["model"])
        device = pick_device(self.device_name)
        model.to(device).eval()
        tok = Tokenizer.load(self.tokenizer_path or os.path.join(os.path.dirname(self.checkpoint), "tokenizer.json"))
        self.model, self.tok, self.device, self.mtime = model, tok, device, mtime
        self.info = {"model": "starseed", "checkpoint": os.path.abspath(self.checkpoint), "step": ck.get("step"),
                     "params": sum(p.numel() for p in model.parameters()), "context": model.cfg.context,
                     "device": device, "loaded_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        print(f"Loaded {self.checkpoint}: {self.info['params'] / 1e6:.1f}M params on {device}")

    def maybe_reload(self):
        try:
            if not os.path.isfile(self.checkpoint):
                return
            if os.path.getmtime(self.checkpoint) != self.mtime:
                time.sleep(1.0)          # the file may still be being written
                self.load()
        except (OSError, RuntimeError, ValueError, KeyError) as e:
            print(f"Couldn't load the new checkpoint yet ({e}); still using the previous one")

    def reply(self, messages: list[dict], max_tokens: int = 200, temperature: float = 0.7, top_k: int = 40) -> dict:
        msgs = [{"role": m.get("role"), "content": _text(m.get("content"))} for m in messages
                if m.get("role") in ("user", "assistant", "system") and _text(m.get("content"))]
        if not msgs or msgs[-1]["role"] != "user":
            raise ValueError("the last message must be the user's")
        with self.lock:
            self.maybe_reload()
            if self.model is None:
                raise LookupError(f"no model yet at {self.checkpoint}: train one first")
            torch = self.torch
            room = max(16, self.model.cfg.context - max_tokens)
            ids = self.tok.encode(prompt_text(msgs, self.assistant))
            while len(ids) > room and len(msgs) > 1:       # the oldest turns go first
                msgs = msgs[1:]
                ids = self.tok.encode(prompt_text(msgs, self.assistant))
            ids = ids[-room:]
            lps: list[float] = []
            out = self.model.generate(torch.tensor([ids], device=self.device), max_tokens, temperature=temperature,
                                      top_k=top_k, stop_id=self.tok.eot_id, logprobs=lps)
            new = out[0].tolist()[len(ids):]
        text = self.tok.decode(new).replace("<|endoftext|>", "")
        finish = "stop" if (new and new[-1] == self.tok.eot_id) else "length"
        for stop in ("User:", f"{self.assistant}:", "System:"):
            if stop in text:
                text, finish = text.split(stop)[0], "stop"
        return {"text": text.strip(), "finish": finish, "tokens": len(new),
                "confidence": round(sum(lps) / len(lps), 4) if lps else -99.0, "prompt_tokens": len(ids)}


def _text(content) -> str:
    if isinstance(content, list):     # OpenAI's parts format: keep the text parts
        return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text").strip()
    return str(content or "").strip()


UI_FILE = os.path.join(os.path.dirname(__file__), "ui.html")


def make_handler(brain: Brain, key: str = "", jobs=None, brains=None):
    """Routes: / (the page), /health, /api/* (the page's data), /v1/* (for StellAI). Only your own network and
    Tailscale may connect; everything but the page and /health needs the key when one is set."""
    from . import ladder, web
    from . import __version__
    brains = brains if brains is not None else {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, obj, ctype="application/json"):
            data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _authed(self):
            return not key or self.headers.get("Authorization", "") == "Bearer " + key

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def _gate(self):
            if not web.allowed_address(self.client_address[0]):
                self._send(403, {"error": "Starseed only answers your own network and Tailscale"})
                return False
            return True

        def do_GET(self):
            if not self._gate():
                return
            path = self.path.split("?")[0].rstrip("/") or "/"
            if path in ("/", "/ui", "/index.html"):
                with open(UI_FILE, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if path == "/health":
                brain.maybe_reload()
                return self._send(200, {"ok": True, "version": __version__, **brain.info})
            if not self._authed():
                return self._send(401, {"error": "wrong key"})
            q = dict(x.split("=", 1) for x in self.path.split("?", 1)[1].split("&") if "=" in x) if "?" in self.path else {}
            if path == "/v1/models":
                return self._send(200, {"object": "list", "data": [{"id": "starseed", "object": "model",
                                                                    "owned_by": "you"}]})
            if path == "/api/overview":
                from .distill import status as distill_status
                from .sync import load_hub
                from . import tasks as mc_tasks
                st = ladder.load() if ladder.ready() else None
                champ = next((e for e in st["entries"] if e["id"] == st.get("champion")), None) if st else None
                return self._send(200, {
                    "version": __version__, "model": brain.info if brain.model is not None else None,
                    "ladder": {"ready": ladder.ready(), "models": len(st["entries"]) if st else 0,
                               "by": st.get("by", "bpb") if st else "bpb",
                               "champion": {k: champ.get(k) for k in ("id", "name", "bpb", "judge", "core", "added", "params")}
                               if champ else None},
                    "sync": {"hub": load_hub().get("hub", ""), "last": web.last_sync()},
                    "settings": web.load_settings(), "jobs": jobs.list() if jobs else [],
                    "configs": jobs.configs() if jobs else [], "data": web.datasets(),
                    "exams": web.exam_candidates(), "grafts": web.grafts(), "graft_sources": web.GRAFT_SOURCES,
                    "tasks": {k: len(v) for k, v in mc_tasks.load_tasks(ladder.LADDER_DIR).items()},
                    "distill": distill_status()})
            if path == "/api/ladder":
                return self._send(200, ladder.load() if ladder.ready() else {"entries": [], "champion": None})
            if path.startswith("/api/jobs/") and jobs:
                try:
                    return self._send(200, jobs.log(path.split("/")[3], int(q.get("tail", 200))))
                except (KeyError, OSError):
                    return self._send(404, {"error": "no such job"})
            if path == "/api/settings":
                return self._send(200, web.load_settings())
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._gate():
                return
            if not self._authed():
                return self._send(401, {"error": "wrong key"})
            path = self.path.split("?")[0].rstrip("/")
            try:
                body = self._body()
            except ValueError:
                return self._send(400, {"error": "that isn't JSON"})
            try:
                if path == "/v1/chat/completions":
                    return self._completion(brain, body)
                if path == "/api/chat":
                    which = str(body.get("model") or "champion")
                    b = brain if which == "champion" else self._ladder_brain(which)
                    r = b.reply(body.get("messages") or [], 200, float(body.get("temperature", 0.7)))
                    return self._send(200, r)
                if path == "/api/jobs" and jobs:
                    return self._send(200, jobs.start(str(body.get("kind")), body.get("args") or {}))
                if path.startswith("/api/jobs/") and path.endswith("/stop") and jobs:
                    return self._send(200, jobs.stop(path.split("/")[3]))
                if path == "/api/sync":
                    return self._send(200, web.run_sync_now())
                if path == "/api/settings":
                    return self._send(200, web.save_settings(body))
                if path == "/api/ladder/rule":
                    return self._send(200, ladder.set_rule(str(body.get("by"))))
                if path == "/api/ladder/init":
                    exam = str(body.get("exam", ""))
                    if exam not in web.exam_candidates():
                        raise ValueError("choose one of the validation files listed")
                    return self._send(200, ladder.init(exam))
                if path == "/api/ladder/prune":
                    return self._send(200, {"removed": ladder.prune(int(body.get("keep") or 5))})
            except LookupError as e:
                return self._send(503, {"error": str(e).strip("'")})
            except KeyError:
                return self._send(404, {"error": "not found"})
            except (ValueError, TypeError) as e:
                return self._send(400, {"error": str(e)})
            self._send(404, {"error": "not found"})

        def _ladder_brain(self, eid):
            st = ladder.load()
            if not any(e["id"] == eid for e in st["entries"]):
                raise KeyError(eid)
            if eid not in brains:
                if len(brains) >= 2:
                    brains.pop(next(iter(brains)))
                brains[eid] = Brain(os.path.join(ladder.LADDER_DIR, "models", eid, "model.pt"), None, "cpu",
                                    brain.assistant)
            return brains[eid]

        def _completion(self, b, body):
            try:
                r = b.reply(body.get("messages") or [], max(1, min(1024, int(body.get("max_tokens") or 200))),
                            float(body.get("temperature", 0.7)), int(body.get("top_k") or 40))
            except LookupError as e:
                return self._send(503, {"error": {"message": str(e).strip("'")}})
            except (ValueError, TypeError, KeyError) as e:
                return self._send(400, {"error": {"message": str(e)}})
            rid = f"chatcmpl-starseed-{int(time.time() * 1000)}"
            extra = {"confidence": r["confidence"], "tokens": r["tokens"]}
            usage = {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["tokens"],
                     "total_tokens": r["prompt_tokens"] + r["tokens"]}
            if body.get("stream"):
                chunk = {"id": rid, "object": "chat.completion.chunk", "model": "starseed", "starseed": extra,
                         "choices": [{"index": 0, "delta": {"role": "assistant", "content": r["text"]},
                                      "finish_reason": r["finish"]}]}
                data = ("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode()
                return self._send(200, data, "text/event-stream")
            self._send(200, {"id": rid, "object": "chat.completion", "model": "starseed", "starseed": extra,
                             "usage": usage, "choices": [{"index": 0, "finish_reason": r["finish"],
                                                          "message": {"role": "assistant", "content": r["text"]}}]})
    return Handler


def serve(checkpoint: str = "ladder/champion/model.pt", host: str = "127.0.0.1", port: int = DEFAULT_PORT,
          device: str = "cpu", tokenizer: str | None = None, key: str = "", threads: int = 0,
          assistant: str = "Stella", ready=None, scheduler: bool = True) -> None:
    """host 0.0.0.0 (--network) lets your other computers and phone reach the page; the open internet never can."""
    from . import web
    if threads:
        import torch
        torch.set_num_threads(threads)
    if web.adopt_hub_from_env():
        print("StellAI's address and Starseed's key were saved for Stella sync")
    brain = Brain(checkpoint, tokenizer, device, assistant)
    if brain.model is None:
        print(f"No model at {checkpoint} yet: the page works, and replies start once one is trained")
    jobs = web.Jobs()
    srv = ThreadingHTTPServer((host, port), make_handler(brain, key, jobs))
    stop = threading.Event()
    if scheduler:
        threading.Thread(target=web.sync_scheduler, args=(stop,), daemon=True, name="sync").start()
    shown = "this computer's address" if host in ("0.0.0.0", "::") else host
    print(f"Starseed is listening on port {srv.server_address[1]}: open http://{shown}:{srv.server_address[1]}/ "
          "(Ctrl+C stops it)")
    if ready:
        ready(srv)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        jobs.stop_all()
        srv.server_close()
