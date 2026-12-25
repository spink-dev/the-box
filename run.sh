#!/usr/bin/env bash
# bash run.sh <step> [options]
set -euo pipefail
cd "$(dirname "$0")"
export UV_CACHE_DIR="$PWD/cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/tools/python"
if ! command -v uv >/dev/null; then
  [ -x tools/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$PWD/tools" sh
  export PATH="$PWD/tools:$PATH"
fi
exec uv run --no-project --python 3.12 box.py "$@"
