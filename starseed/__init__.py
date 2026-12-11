"""Starseed: a small language model built from scratch."""
import os as _os

_vfile = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "VERSION")
try:
    with open(_vfile) as _f:
        __version__ = _f.read().strip()
except OSError:
    __version__ = "0.0.0"
