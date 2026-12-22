#!/usr/bin/env bash
# Create the environment, fetch weights and samples, and check that everything works.
# Needs internet; on a cluster run it on a login node. Extra arguments go to download_models.py,
# e.g.  scripts/setup.sh --allow-mirrors
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

command -v uv >/dev/null || { echo "uv is missing: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
uv sync --frozen
uv run python scripts/download_models.py "$@"
uv run python scripts/download_samples.py || echo "sample download failed; any video of yours works too"
uv run python main.py --mode status
