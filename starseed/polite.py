"""Idle-aware training: give the graphics card back to Stella while she's busy.

Every few hundred steps the trainer stops for a moment and looks at how busy its card is. If something else (Stella
answering, a game) is using it above the threshold, training waits and checks again until it's quiet. It needs
nvidia-smi; without it, training just carries on.
"""
from __future__ import annotations

import shutil
import subprocess
import time


def gpu_utilization(uuid: str | None = None) -> int | None:
    """The card's current utilization in percent (the card with this UUID, else the busiest one). None if unknown."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=uuid,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[1].isdigit():
            rows.append((parts[0], int(parts[1])))
    if not rows:
        return None
    if uuid:
        mine = [u for g, u in rows if g.lower().endswith(uuid.lower()) or uuid.lower().endswith(g.lower())]
        if mine:
            return mine[0]
    return max(u for _, u in rows)


def torch_gpu_uuid() -> str | None:
    try:
        import torch
        u = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "uuid", None)
        return ("GPU-" + str(u)) if u else None
    except Exception:  # noqa: BLE001 - no CUDA, older PyTorch: fall back to the busiest card
        return None


def wait_until_quiet(threshold: int = 30, settle: float = 1.5, recheck: float = 20.0, say=print,
                     probe=gpu_utilization, sleep=time.sleep) -> float:
    """Waits while the card is busier than `threshold` with training paused. Returns the seconds waited."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass
    uuid = torch_gpu_uuid()
    sleep(settle)                       # our own last kernels finish, so what's left is someone else
    use = probe(uuid)
    if use is None or use <= threshold:
        return 0.0
    waited = settle
    say(f"  the graphics card is busy ({use}%): pausing so Stella stays quick")
    while use is not None and use > threshold:
        sleep(recheck)
        waited += recheck
        use = probe(uuid)
    say(f"  quiet again after {waited:.0f} s: training continues")
    return waited
