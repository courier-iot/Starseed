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
        self.info = {}
        self.load()

    def load(self):
        import torch
        from .model import ModelConfig, Starseed
        from .tokenizer import Tokenizer
        from .train import pick_device
        self.torch = torch
        mtime = os.path.getmtime(self.checkpoint)
        ck = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        model = Starseed(ModelConfig(**ck["model_config"]))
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


def make_handler(brain: Brain, key: str = ""):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, obj, ctype="application/json"):
            data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authed(self):
            return not key or self.headers.get("Authorization", "") == "Bearer " + key

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                return self._send(200, {"ok": True, **brain.info})
            if not self._authed():
                return self._send(401, {"error": "wrong key"})
            if self.path.rstrip("/") == "/v1/models":
                return self._send(200, {"object": "list", "data": [{"id": "starseed", "object": "model",
                                                                    "owned_by": "you"}]})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._authed():
                return self._send(401, {"error": "wrong key"})
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._send(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                r = brain.reply(body.get("messages") or [], max(1, min(1024, int(body.get("max_tokens") or 200))),
                                float(body.get("temperature", 0.7)), int(body.get("top_k") or 40))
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
          assistant: str = "Stella", ready=None) -> None:
    if threads:
        import torch
        torch.set_num_threads(threads)
    if not os.path.isfile(checkpoint):
        raise RuntimeError(f"no model at {checkpoint} yet: train one, or give --checkpoint")
    brain = Brain(checkpoint, tokenizer, device, assistant)
    srv = ThreadingHTTPServer((host, port), make_handler(brain, key))
    print(f"Starseed is listening on http://{host}:{srv.server_address[1]} (Ctrl+C stops it)")
    if ready:
        ready(srv)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
