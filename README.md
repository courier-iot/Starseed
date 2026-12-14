<div align="center">

# ✦ Starseed

### Stella's own mind, grown from scratch on your own hardware.

Its own tokenizer, its own transformer, its own weights. Nothing borrowed, nothing rented.<br>
It learns from your conversations with Stella, gets a little smarter every night, and grows with your hardware.

[![Build](https://github.com/courier-iot/Starseed/actions/workflows/build.yml/badge.svg)](https://github.com/courier-iot/Starseed/actions/workflows/build.yml)
[![Latest release](https://img.shields.io/github/v/release/courier-iot/Starseed?label=release&color=7c5cff)](https://github.com/courier-iot/Starseed/releases)

**[Get started](#-get-started)** · **[What it does](#-what-starseed-does)** · **[How it works](#-how-it-works)** · **[Full guide](docs/guide.md)**

</div>

---

## 🌱 What is Starseed?

> **You:** "Morning, Stella!"
> **Stella** *(answered by Starseed)*: "Good morning! Clear skies on my end. What are we building today?"

Starseed is a language model you train **yourself, from nothing**. It starts as random numbers and learns language only from what you feed it: stories, educational text, text written for it by [StellAI](https://github.com/courier-iot/StellAI)'s bigger model, and your own conversations with Stella.

It's a **side-by application** to StellAI:

- **StellAI works on its own,** and Starseed works on its own too.
- **Together,** Starseed becomes Stella's **voice** (small talk, greetings, quick personal replies) while her main model (Qwen) stays her **brain** for tools, facts and code.
- **Learning loop:** every night Starseed reads what Stella learned that day, and the next model it trains is a little more *her*.

**The honest version:**

- **Better than GPT-2:** a model built from scratch on home hardware clearly beats GPT-2 and sounds like Stella.
- **Not Qwen-level:** it won't reach Qwen. Training a model that size from scratch would take thousands of years on one card.
- **That's why it's a hybrid:** Starseed is the part that's entirely yours, and Qwen covers the rest.

## ✨ What Starseed does

<table>
<tr>
<td width="50%" valign="top">

**🧬 Built from scratch**
Its own byte-level BPE tokenizer and a modern transformer (RoPE, RMSNorm, SwiGLU) in four sizes, from a 2M test model to a 320M two-card model. It chooses bf16 or fp16 for your card, resumes after a stop and backs off when memory runs out.

**📚 Learns real knowledge**
It reads educational web text (FineWeb-Edu) straight from Hugging Face, one file at a time. Stella's Qwen also writes teaching text for it on 235 topics in five styles (distillation), so it learns from a smarter model while staying its own.

**💬 Learns to talk like Stella**
Chat training learns only from *her* replies, never your words, using SmolTalk, ShareGPT and Alpaca datasets plus Stella's own chats. Tone training (SimPO / ORPO) learns from every time you corrected her.

**🪜 Keeps the best one**
The **model ladder** gives every model the same two exams (how well it predicts text, and multiple-choice questions), charts its growth and crowns a champion. Each model is kept, so you can always roll back. Stella's Qwen can grade quality and voice too.

</td>
<td width="50%" valign="top">

**🤝 Lives beside Stella**
`starseed serve` answers StellAI the same way her main model does, with a confidence score, so StellAI hands anything it's unsure of to Qwen. **Shadow mode** compares quietly first. **Router mode** lets it answer for real.

**🌙 Syncs every night**
It pulls Stella's chats and corrections from StellAI with its own key, which can only read her training set. There are no files to move by hand.

**🖥️ Its own page**
A Stellar-themed web page for a server with no screen. It covers the ladder, live training with a loss chart, datasets, distillation and chat with any model. It's reachable from your own network and Tailscale only, behind a key.

**🐢 Polite, and grows with you**
It pauses training while Stella is using the graphics card, has memory savers for small cards (now an 8-bit optimizer too), learns faster per step with Muon, and trains on two cards at once (`--gpus 2`) when you add a second.

**🌿 The graft track**
A second way up the ladder: start from a small open model (SmolLM2), cut it down to size, retrain it as Starseed while it learns from the original. It races the from-scratch models, and the better one wins.

</td>
</tr>
</table>

## 🔒 Private by design

- **Everything stays home.** The datasets, your chats, the models and the training all live on your own disk.
- **One narrow key.** The key StellAI gives Starseed can read her training export and nothing else. Remove it in StellAI's *Security and devices* and Starseed is cut off.
- **Your network only.** Starseed's page refuses every address outside your home network and Tailscale, even if a port gets forwarded by mistake.
- **Only its own commands.** The page can start training, distillation, sync and judging, nothing else.
- **No Google services.** Only PyTorch, Hugging Face's open datasets and your own StellAI.

## 🚀 Get started

### With StellAI (the easy way)

Install Starseed **from StellAI** in one click. StellAI downloads the newest release, checks it, gives it its own Python and PyTorch, then connects and starts it. Pick whichever place is handy:

| Where | How |
|---|---|
| 🐧 Linux / 🖥️ Proxmox setup | Answer **yes** to "Also install Starseed?" |
| 🪟 Windows installer | Tick **Extras → Also install Starseed** |
| 🌐 StellAI's admin page | `http://SERVER:8092/admin` → **Install Starseed** |
| 🪟🐧 The StellAI window | The **Starseed** button or row |
| ⌨️ A terminal on the server | `sudo -u stellai bash ~stellai/llm/stellai-starseed.sh install` |

It starts in **Shadow mode**, so Stella answers as usual while Starseed quietly practises. Open its page with **Open Starseed**.

### On its own

| Your computer | Do this |
|---|---|
| 🐧 Linux | `scripts/setup_linux.sh`, then `scripts/train_linux.sh ember` |
| 🪟 Windows | `scripts\setup_windows.bat`, then `scripts\train_windows.bat ember` |

### Your first model

1. **Set the exam** (once): on its page, Settings → *The ladder's exam*, or `python -m starseed ladder init --exam data/tinystories/raw/val.txt`.
2. **Train** a first model on TinyStories: Training → `ember-2060`, or `scripts/train_linux.sh ember`. When it finishes, it lands on the ladder by itself.
3. **Check the card** once: Settings → *Self-test*, or `python -m starseed selftest` (a minute or two).
4. **Talk to it** in the Chat tab, or with `python -m starseed chat`.
5. **Grow it** through the [knowledge stage](docs/guide.md#the-knowledge-stage) and the [personality stage](docs/guide.md#chat-personality-and-tone).

### 💪 What hardware do I need?

| You have | Expect |
|---|---|
| GTX 1650 (4 GB) | Small models (spark, ember), and nova with the memory savers on. Slow, but it works |
| RTX 2060 (6 GB) | ember on TinyStories comfortably: a first model in a night or two |
| RTX 2000 Ada (16 GB) | nova (~91M) through the knowledge and personality stages, sharing the card politely with Stella |
| Two 16 GB cards | comet (~320M), about 1.8× faster training (Linux) |
| No graphics card | Serving and chatting work fine on the processor; training only the tiniest models |

## 🧩 How it works

```text
   1. Stories          TinyStories                         ─┐
   2. Knowledge        FineWeb-Edu  +  text Qwen writes     ├──► train ──► 🪜 the ladder ──► ★ champion
   3. Chat & voice     SmolTalk     +  Stella's own chats   │                (same exam,        │
   4. Tone             your corrections (SimPO / ORPO)     ─┘                 every model)      ▼
                                                                                        starseed serve
                         🌙 nightly sync  ◄── her chats & corrections ──┐                   │
                                                                        │                   ▼
   ┌──────────────────────────────────── StellAI ─────────────────────────────────────────────────┐
   │  you ─► the router ─► small talk, greetings, quick replies ─► ✦ Starseed (her voice)         │
   │                    └► tools, facts, code, photos, unsure  ─► Qwen (her brain)                 │
   └───────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Each stage starts from the last stage's champion,** so the model keeps what it already knows.
- **Bits per byte:** the ladder scores this way, so models with different vocabularies compare fairly.
- **Shadow before Router:** Starseed only gets real conversations once you've seen in Shadow mode that it's ready.

## 🗺️ Roadmap

| | |
|---|---|
| ✅ v0.1 – v0.6 | From scratch, TinyStories, Stella sync, big datasets, the ladder, distillation, chat and tone, serving Stella, two cards, its own page |
| ✅ v0.7 | **The graft track** (a cut-down SmolLM2 retrained as Starseed, learning from the original), Muon and 8-bit optimizers, the multiple-choice exam |
| 🌌 Later | Starseed on the phone, offline |

## 📚 Documentation

| | |
|---|---|
| [Full guide](docs/guide.md) | Every command and stage, step by step |
| [configs/](configs/) | Ready-made training runs for the 1650, the 2060, the RTX 2000 Ada and two cards |
| [Changelog](CHANGELOG.md) | What changed in each version |
| [StellAI's Starseed section](https://github.com/courier-iot/StellAI/blob/main/docs/guide.md#starseed-her-own-model) | Shadow, Router and the voice rewrite, from Stella's side |

## 🧑‍💻 For developers

```text
starseed/   tokenizer · model · optim · train · data · chat data · distill · ladder · tasks · graft · serve + web page · sync · tone
configs/    TOML training runs          scripts/   setup, train and serve, for Linux and Windows
tests/      python tests/test_v0*.py (no PyTorch needed) · python tests/smoke_test.py (PyTorch, CPU)
```

- **CI:** GitHub Actions runs every test and a full CPU smoke test (training, resuming, the ladder, the cache, the server, two-process training, chat and tone, Muon, pruning and a converted Llama model) on each upload to `main`. It then publishes a release `vX.Y.Z` with the project attached.
- **Commands:** `python -m starseed --help` lists everything, and each command has its own `--help`.

## ⚖️ Data and credits

- **Datasets:** check each one's licence before you train on it. TinyStories, FineWeb-Edu and SmolTalk are published openly on Hugging Face.
- **Qwen's text:** distillation uses text from Stella's Qwen model, which uses the Apache 2.0 licence.
- **The graft track:** a grafted model starts as someone else's (SmolLM2 is Apache 2.0) and keeps that licence. The multiple-choice questions come from HellaSwag (MIT), ARC (CC BY-SA 4.0) and OpenBookQA (Apache 2.0).

Starseed stands on the shoulders of PyTorch, Hugging Face's open datasets and tokenizers, bitsandbytes, and ideas from nanochat (Muon, the CORE score), NVIDIA's Minitron (pruning), Unsloth, Axolotl, LlamaFactory and torchtune. Thank you. 💜

<div align="center">

**Grown, not rented.** ✦

</div>
