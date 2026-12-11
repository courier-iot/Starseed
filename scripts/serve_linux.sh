#!/usr/bin/env bash
# Runs Starseed's model server for StellAI (the ladder's champion, on the CPU, port 8093).
# StellAI v0.59+ can start this itself (Settings → Starseed → its folder); use this script to run it by hand.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
exec python -m starseed serve "$@"
