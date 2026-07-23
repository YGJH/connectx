#!/usr/bin/env bash
#
# Build the Rust engine (maturin) and run the AlphaZero ConnectX training pipeline.
#
# Usage:
#   ./run.sh [pipeline args...]
#
# Examples:
#   ./run.sh --tiny --generations 1                 # quick smoke run
#   ./run.sh --generations 50 --wandb               # full run, wandb online
#   ./run.sh --tiny --generations 5 --wandb --wandb-mode offline
#   BUILD_PROFILE=debug ./run.sh --tiny             # faster compile, slower search
#
# Notes (environment quirks this script handles for you):
#   - Builds a FRESH wheel and force-installs it, avoiding uv's stale editable cache.
#   - Runs via .venv/bin/python (NOT `uv run`) so uv doesn't re-sync a stale build.
#   - Clears PYTHONPATH so a system ROS pytest/plugin path can't shadow imports.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUST="$ROOT/rust"
PY="$ROOT/python"
VENV="$PY/.venv"
PYBIN="$VENV/bin/python"
PROFILE="${BUILD_PROFILE:-release}"   # release (fast search) | debug (fast compile)

# 1. First-time environment setup (skipped if the venv already exists).
if [ ! -x "$PYBIN" ]; then
  echo ">> Creating Python venv and installing dependencies (this is a one-time step)"
  ( cd "$PY" && uv venv --python 3.12 )
  ( cd "$PY" && uv pip install numpy pytest wandb )
  echo ">> Installing PyTorch (CUDA 12.8 build for the RTX 50-series; ~large download)"
  ( cd "$PY" && uv pip install torch --index-url https://download.pytorch.org/whl/cu128 )
  ( cd "$PY" && uv pip install -e . --no-deps )
fi

# 2. Build a fresh engine wheel with maturin.
echo ">> Building connectx_engine (maturin, profile=$PROFILE)"
mkdir -p "$RUST/dist"
rm -f "$RUST"/dist/*.whl
if [ "$PROFILE" = "release" ]; then
  ( cd "$RUST" && uv run maturin build --release --out dist )
else
  ( cd "$RUST" && uv run maturin build --out dist )
fi

# 3. Force-install the fresh wheel into the Python venv (defeats stale editable installs).
echo ">> Installing engine wheel into $VENV"
( cd "$PY" && uv pip install --force-reinstall --no-deps "$RUST"/dist/connectx_engine-*.whl )

# 4. Run the training pipeline (clean PYTHONPATH; venv Python directly).
echo ">> Running training pipeline: $*"
cd "$PY"
exec env PYTHONPATH= "$PYBIN" -m connectx.pipeline "$@"
