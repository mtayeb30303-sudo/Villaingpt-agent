#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "== Magnus setup =="

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is required for the sandbox."
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "Docker's daemon is not reachable."
  exit 1
fi

uv venv --python 3.12
source .venv/bin/activate

uv pip install --upgrade pip
uv pip install -e .

echo
echo "== Installing browser =="

python -m playwright install chromium

echo
echo "== Installing heretic =="

if command -v heretic >/dev/null 2>&1; then
  echo "heretic is already installed."
elif uv tool install heretic-llm; then
  export PATH="$HOME/.local/bin:$PATH"
  echo "heretic installed from the package index."
elif uv tool install \
  "heretic-llm @ git+https://github.com/p-e-w/heretic.git"; then
  export PATH="$HOME/.local/bin:$PATH"
  echo "heretic installed from the Git repository."
else
  echo
  echo "Automatic heretic installation failed."
  echo "Install the intended Heretic project manually, then run:"
  echo "  heretic --help"
fi

echo
echo "== Building sandbox =="

docker build \
  -f docker/Dockerfile \
  -t magnus-sandbox:latest \
  .

mkdir -p workspace

echo
echo "Setup complete."
echo
echo "Next:"
echo "  1. cp .env.example .env"
echo "  2. Add replacement credentials to .env"
echo "  3. source .venv/bin/activate"
echo "  4. python download_models.py"
echo "  5. python download_models.py --execute"
echo "  6. magnus models"
echo "  7. magnus chat"
