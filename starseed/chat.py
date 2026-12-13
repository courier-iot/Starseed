"""Talk to Starseed:  python -m starseed chat  (uses the ladder's champion; /reset starts over, /quit leaves)."""
from __future__ import annotations

import os

from .chatdata import prompt_text


class Chatter:
    def __init__(self, checkpoint: str, tokenizer: str | None = None, device: str = "auto",
                 assistant: str = "Stella", temperature: float = 0.7, top_k: int = 40, max_new_tokens: int = 200):
        import torch
        from .model import ModelConfig, Starseed
        from .tokenizer import Tokenizer
        from .train import pick_device
        self.torch = torch
        self.device = pick_device(device)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = Starseed(ModelConfig.from_dict(ck["model_config"]))
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.tok = Tokenizer.load(tokenizer or os.path.join(os.path.dirname(checkpoint), "tokenizer.json"))
        self.assistant, self.temperature, self.top_k, self.max_new = assistant, temperature, top_k, max_new_tokens
        self.history: list[dict] = []

    def reply(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})
        ids = self.tok.encode(prompt_text(self.history, self.assistant))
        ctx = self.model.cfg.context - self.max_new
        while len(ids) > ctx and len(self.history) > 1:     # too long: the oldest turns go first
            self.history = self.history[1:]
            ids = self.tok.encode(prompt_text(self.history, self.assistant))
        ids = ids[-max(1, ctx):]
        x = self.torch.tensor([ids], device=self.device)
        out = self.model.generate(x, self.max_new, temperature=self.temperature, top_k=self.top_k,
                                  stop_id=self.tok.eot_id)
        answer = self.tok.decode(out[0].tolist()[len(ids):]).replace("<|endoftext|>", "")
        for stop in ("User:", f"{self.assistant}:", "System:"):   # she ends her turn where another one would start
            answer = answer.split(stop)[0]
        answer = answer.strip()
        self.history.append({"role": "assistant", "content": answer})
        return answer


def repl(chatter: Chatter, once: str | None = None) -> None:
    if once is not None:
        print(chatter.reply(once))
        return
    print(f"Talking to Starseed as {chatter.assistant}. /reset starts over, /quit leaves.")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text in ("/quit", "/exit"):
            return
        if text == "/reset":
            chatter.history = []
            print("(started over)")
            continue
        if text:
            print(f"{chatter.assistant}: {chatter.reply(text)}")
