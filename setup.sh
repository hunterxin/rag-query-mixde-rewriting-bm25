#!/usr/bin/env bash
# Create the project runtime environment: venv + dependencies + editable install.
set -euo pipefail

# Use the Tsinghua PyPI mirror by default — pypi.org is slow/unreachable on some
# networks. Override or disable with: PIP_INDEX_URL=https://pypi.org/simple bash setup.sh
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"

echo "==> Creating virtual environment (.venv)"
python3 -m venv .venv

echo "==> Upgrading pip"
.venv/bin/python -m pip install --upgrade pip

echo "==> Installing runtime dependencies"
.venv/bin/python -m pip install -r requirements.txt

echo "==> Installing dev dependencies"
.venv/bin/python -m pip install -r requirements-dev.txt

echo "==> Installing package in editable mode"
.venv/bin/python -m pip install -e .

if [ ! -f .env ]; then
  cp .env.example .env
  echo "==> Created .env from .env.example"
  echo "    Edit .env and add your DEEPSEEK_API_KEY before running the demo."
fi

echo "==> Done. Activate with:  source .venv/bin/activate"
