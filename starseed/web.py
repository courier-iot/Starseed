"""The pieces behind Starseed's web page: who may connect, background jobs, settings, and the nightly sync.

Kept free of PyTorch, so the page works (and can be tested) before any model exists.
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid

STATE_DIR = ".starseed"
SETTINGS_FILE = os.path.join(STATE_DIR, "settings.json")
JOBS_DIR = os.path.join("runs", "_jobs")
DEFAULTS = {"sync_enabled": True, "sync_hour": 3, "judge_url": "", "distill_url": "", "assistant": "Stella"}

# Your own network and Tailscale only: home and office ranges, this computer, Tailscale's 100.64.0.0/10.
PRIVATE_NETS = [ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "169.254.0.0/16",
    "::1/128", "fc00::/7", "fe80::/10", "fd7a:115c:a1e0::/48")]


def allowed_address(addr: str) -> bool:
    """True for this computer, your home network and Tailscale; never the open internet."""
    try:
        ip = ipaddress.ip_address(addr.split("%")[0])
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return any(ip in n for n in PRIVATE_NETS if n.version == ip.version)


# ---- settings ----------------------------------------------------------------------------------------------------
def load_settings() -> dict:
    try:
        with open(SETTINGS_FILE) as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    return {**DEFAULTS, **{k: v for k, v in d.items() if k in DEFAULTS}}


def save_settings(data: dict) -> dict:
    cur = load_settings()
    if "sync_enabled" in data:
        cur["sync_enabled"] = bool(data["sync_enabled"])
    if "sync_hour" in data:
        h = int(data["sync_hour"])
        if not 0 <= h <= 23:
            raise ValueError("the sync hour is 0 to 23")
        cur["sync_hour"] = h
    for k in ("judge_url", "distill_url"):
        if k in data:
            v = str(data[k] or "").strip()
            if v and not re.match(r"^https?://[\w.\-\[\]:]+(:\d+)?/?$", v):
                raise ValueError(f"{k.replace('_', ' ')} looks like http://SERVER:8080")
            cur[k] = v
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(SETTINGS_FILE + ".tmp", "w") as f:
        json.dump(cur, f, indent=1)
    os.replace(SETTINGS_FILE + ".tmp", SETTINGS_FILE)
    return cur


# ---- jobs: training runs, distillation, syncs, judging -----------------------------------------------------------
STEP_LINE = re.compile(r"^step\s+(\d+) \| loss ([\d.]+)")
VAL_LINE = re.compile(r"^\s*val loss ([\d.]+)")


class Jobs:
    """Starseed commands started from the page, each its own process with its own log. Only commands built here
    can run (a config from configs/, a checked address, a number): nothing typed on the page is run as-is."""

    def __init__(self, python: str | None = None, base: str = "."):
        self.python = python or sys.executable
        self.base = base
        self.lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        os.makedirs(os.path.join(base, JOBS_DIR), exist_ok=True)

    def configs(self) -> list[str]:
        d = os.path.join(self.base, "configs")
        return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".toml")) if os.path.isdir(d) else []

    def command(self, kind: str, args: dict) -> tuple[list[str], str]:
        """(argv, title) for a job; ValueError for anything not allowed."""
        m = [self.python, "-m", "starseed"]
        if kind == "train":
            name = str(args.get("config", ""))
            if name not in self.configs():
                raise ValueError(f"no config named {name!r} in configs/")
            cmd = m + ["train", "--config", os.path.join("configs", name + ".toml")]
            if args.get("polite"):
                cmd.append("--polite")
            if args.get("fresh"):
                cmd.append("--fresh")
            return cmd, f"Training: {name}"
        if kind == "distill":
            url = str(args.get("url", "")).strip()
            if not re.match(r"^https?://[\w.\-\[\]:]+(:\d+)?/?$", url):
                raise ValueError("the model server's address looks like http://SERVER:8080")
            n = int(args.get("n") or 1000)
            if not 1 <= n <= 1_000_000:
                raise ValueError("between 1 and 1,000,000 pieces")
            return m + ["distill", "generate", "--url", url, "--n", str(n)], f"Distillation: {n:,} pieces"
        if kind == "export":
            return m + ["distill", "export"], "Distillation: export"
        if kind == "sync":
            return m + ["sync"], "Stella sync"
        if kind == "judge":
            url = str(args.get("url", "")).strip()
            if not re.match(r"^https?://[\w.\-\[\]:]+(:\d+)?/?$", url):
                raise ValueError("the judge's address looks like http://SERVER:8080")
            return m + ["ladder", "judge", "--url", url], "Ladder: judging"
        if kind == "selftest":
            return m + ["selftest"], "Self-test: every part, tiny, on this card"
        if kind == "tasks":
            return m + ["ladder", "tasks"], "Ladder: fetching multiple-choice questions"
        if kind == "graft_fetch":
            src = str(args.get("source", ""))
            if src not in GRAFT_SOURCES:
                raise ValueError("pick one of the listed models")
            return m + ["graft", "fetch", src], f"Graft track: fetching {src}"
        if kind == "graft_prune":
            target = str(args.get("graft", ""))
            if target not in [g["path"] for g in grafts(self.base)]:
                raise ValueError("fetch a model for the graft track first")
            calib = str(args.get("calib", ""))
            if calib not in [d["path"] for d in datasets(self.base)]:
                raise ValueError("pick a prepared dataset")
            layers, ffn = int(args.get("layers") or 0), float(args.get("ffn") or 1.0)
            if not 1 <= layers <= 200 or not 0.05 <= ffn <= 1.0:
                raise ValueError("layers from 1 to 200, feed-forward share from 0.05 to 1")
            return (m + ["graft", "prune", target, "--calib", calib, "--layers", str(layers), "--ffn", str(ffn)],
                    f"Graft track: cutting {os.path.basename(target)} to {layers} layers")
        raise ValueError(f"unknown job {kind!r}")

    def start(self, kind: str, args: dict | None = None) -> dict:
        cmd, title = self.command(kind, args or {})
        with self.lock:
            busy = [j for j in self.jobs.values() if j["status"] == "running" and j["kind"] == kind]
            if busy and kind in ("train", "distill", "sync"):
                raise ValueError(f"a {kind} job is already running ({busy[0]['title']})")
            jid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
            log_path = os.path.join(self.base, JOBS_DIR, jid + ".log")
            logf = open(log_path, "wb")
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            p = subprocess.Popen(cmd, cwd=self.base, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 env=env, creationflags=0x08000000 if os.name == "nt" else 0)
            job = {"id": jid, "kind": kind, "title": title, "status": "running", "started": time.time(),
                   "ended": None, "code": None, "log": log_path, "_p": p, "_f": logf}
            self.jobs[jid] = job
        threading.Thread(target=self._watch, args=(job,), daemon=True).start()
        return self.view(job)

    def _watch(self, job):
        code = job["_p"].wait()
        job["_f"].close()
        job.update(status="finished" if code == 0 else ("stopped" if job["status"] == "stopping" else "failed"),
                   code=code, ended=time.time())

    def stop(self, jid: str) -> dict:
        job = self.jobs.get(jid)
        if not job:
            raise KeyError(jid)
        if job["status"] == "running":
            job["status"] = "stopping"
            job["_p"].terminate()
        return self.view(job)

    def stop_all(self):
        for j in list(self.jobs.values()):
            if j["status"] == "running":
                j["status"] = "stopping"
                j["_p"].terminate()

    def view(self, job) -> dict:
        return {k: v for k, v in job.items() if not k.startswith("_") and k != "log"}

    def list(self) -> list[dict]:
        return [self.view(j) for j in sorted(self.jobs.values(), key=lambda j: j["started"], reverse=True)]

    def log(self, jid: str, tail: int = 200) -> dict:
        job = self.jobs.get(jid)
        if not job:
            raise KeyError(jid)
        with open(job["log"], "rb") as f:
            text = f.read().decode("utf-8", "replace").replace("\r", "\n")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        points, vals = [], []
        for ln in lines:
            m = STEP_LINE.match(ln)
            if m:
                points.append([int(m.group(1)), float(m.group(2))])
            v = VAL_LINE.match(ln)
            if v and points:
                vals.append([points[-1][0], float(v.group(1))])
        return {**self.view(job), "lines": lines[-tail:], "loss": points[-2000:], "val": vals}


# ---- the graft track (v0.7) ----------------------------------------------------------------------------------------
GRAFT_SOURCES = ("HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-360M")


def grafts(base: str = ".") -> list[dict]:
    out = []
    root = os.path.join(base, "graft")
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isfile(os.path.join(d, "teacher.pt")):
            rep = {}
            try:
                with open(os.path.join(d, "prune.json")) as f:
                    rep = json.load(f)
            except (OSError, ValueError):
                pass
            out.append({"name": name, "path": os.path.join("graft", name), "pruned": os.path.isfile(
                os.path.join(d, "start.pt")), "params": rep.get("params"), "layers_kept": rep.get("layers_kept")})
    return out


# ---- what's prepared -----------------------------------------------------------------------------------------------
def datasets(base: str = ".") -> list[dict]:
    out = []
    root = os.path.join(base, "data")
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        meta = os.path.join(d, "meta.json")
        if not os.path.isfile(meta):
            continue
        try:
            with open(meta) as f:
                m = json.load(f)
        except (OSError, ValueError):
            continue
        out.append({"name": name, "path": os.path.join("data", name), "kind": m.get("kind", "text"),
                    "vocab": m.get("vocab_size"), "train_tokens": m.get("train_tokens"),
                    "chats": m.get("train_chats"), "source": m.get("source")})
    return out


# ---- the nightly sync ---------------------------------------------------------------------------------------------
def sync_status_path():
    return os.path.join(STATE_DIR, "sync-status.json")


def last_sync() -> dict:
    try:
        with open(sync_status_path()) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def record_sync(result: dict) -> None:
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(sync_status_path() + ".tmp", "w") as f:
        json.dump({**result, "at": time.strftime("%Y-%m-%d %H:%M"), "day": time.strftime("%Y-%m-%d")}, f)
    os.replace(sync_status_path() + ".tmp", sync_status_path())


def sync_due(settings: dict, hub_known: bool, last: dict, now: time.struct_time | None = None) -> bool:
    """Once a day, at or after the chosen hour, when a StellAI server is known."""
    now = now or time.localtime()
    if not settings.get("sync_enabled") or not hub_known:
        return False
    if now.tm_hour < int(settings.get("sync_hour", 3)):
        return False
    return last.get("day") != time.strftime("%Y-%m-%d", now)


def run_sync_now() -> dict:
    from .sync import sync
    try:
        r = sync()
        r = {k: v for k, v in r.items() if k != "hub"}
        r["ok"] = True
    except RuntimeError as e:
        r = {"ok": False, "error": str(e)}
    record_sync(r)
    return r


def sync_scheduler(stop: threading.Event, every: float = 60.0):
    from .sync import load_hub
    while not stop.wait(every):
        try:
            if sync_due(load_settings(), bool(load_hub().get("hub")), last_sync()):
                print("Nightly Stella sync…")
                r = run_sync_now()
                print("  " + (f"{r.get('new_chats', 0)} new chat(s)" if r["ok"] else "failed: " + r["error"]))
        except Exception as e:  # noqa: BLE001 - the scheduler never takes the server down
            print(f"Sync scheduler: {e}")


def adopt_hub_from_env() -> bool:
    """StellAI passes its address and Starseed's own key when it starts Starseed; keep them for sync."""
    from .sync import load_hub, save_hub
    hub, key = os.environ.get("STARSEED_HUB", ""), os.environ.get("STARSEED_HUB_KEY", "")
    if hub and key and load_hub() != {"hub": hub.rstrip("/"), "key": key}:
        save_hub(hub, key)
        return True
    return False


def exam_candidates(base: str = ".") -> list[str]:
    """Validation texts that could be the ladder's exam (text the models never train on)."""
    import glob
    found = glob.glob(os.path.join(base, "data", "*", "raw", "val*.txt"))
    return sorted(os.path.relpath(f, base).replace(os.sep, "/") for f in found)
