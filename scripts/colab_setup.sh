#!/usr/bin/env bash
# WP7 Colab offload: install Webots R2027a (OI-23), xvfb and the Python 3.10 .venv (OI-24) on a
# Colab / Ubuntu VM. Run from the unpacked repo: bash scripts/colab_setup.sh
# Idempotent: skips what is already installed. Torch comes from the CPU wheel index (no CUDA download).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
WEBOTS_VERSION="${WEBOTS_VERSION:-R2027a}"
DEB="webots_${WEBOTS_VERSION#R}_amd64.deb"

if ! command -v webots >/dev/null; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq xvfb rsync wget > /dev/null
  wget -q "https://github.com/cyberbotics/webots/releases/download/$WEBOTS_VERSION/$DEB" -O "/tmp/$DEB"
  apt-get install -y -qq "/tmp/$DEB" > /dev/null
  rm -f "/tmp/$DEB"
fi
echo "webots: $(webots --version 2>/dev/null | head -1 || echo '?')"

command -v uv >/dev/null || pip install -q uv
if [ ! -x .venv/bin/python3 ]; then
  uv venv --python 3.10 .venv
  uv pip install --python .venv/bin/python3 -r requirements.lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
fi
echo "python: $(.venv/bin/python3 --version)"
.venv/bin/python3 -c "import torch, stable_baselines3; print('torch', torch.__version__, 'sb3', stable_baselines3.__version__)"
echo "cpus: $(nproc)"
