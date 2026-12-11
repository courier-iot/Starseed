#!/usr/bin/env bash
# Usage: scripts/train_linux.sh [preset] [extra train args]
# Prepares TinyStories once, then trains. Safe to stop and re-run: it resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

PRESET="${1:-ember}"
shift || true

if [ ! -f data/tinystories/meta.json ]; then
  python -m starseed prepare --out data/tinystories
fi
python -m starseed train --data data/tinystories --preset "$PRESET" "$@"
