#!/usr/bin/env bash
#
# Package the Kaggle ConnectX submission tarball.
#
# Everything is placed at the ARCHIVE ROOT, because Kaggle extracts the tarball
# into /kaggle_simulations/agent/ and runs main.py from there:
#
#   main.py            -- the agent (act / agent entry point)
#   tool.py            -- pure-python helpers imported by main.py
#   connectx_engine/   -- compiled Rust engine (.so) from the built wheel
#   best.pt            -- trained AlphaZero policy/value checkpoint
#
# Usage:
#   ./submit.sh                 # build ./submission.tar.gz
#   OUT=/path/x.tar.gz ./submit.sh
#
set -euo pipefail

# --- paths (this script lives at the repo root) ---------------------------
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN="$ROOT/python/common/main.py"
TOOL="$ROOT/python/common/tool.py"
MODEL="${MODEL:-$ROOT/python/checkpoints/best.pt}"
OUT="${OUT:-$ROOT/submission.tar.gz}"

# newest built wheel (version-agnostic)
WHEEL="$(ls -t "$ROOT"/rust/dist/connectx_engine-*.whl 2>/dev/null | head -n1 || true)"

fail() { echo "ERROR: $*" >&2; exit 1; }

# --- preflight checks -----------------------------------------------------
command -v unzip >/dev/null || fail "unzip is required but not installed"
[ -f "$MAIN" ]  || fail "main.py not found: $MAIN"
[ -f "$TOOL" ]  || fail "tool.py not found: $TOOL"
[ -f "$MODEL" ] || fail "model not found: $MODEL"
[ -n "$WHEEL" ] || fail "no connectx_engine wheel in $ROOT/rust/dist -- build it:
       cd rust && maturin build --release"

echo "engine wheel : $(basename "$WHEEL")"
echo "model        : $MODEL ($(du -h "$MODEL" | cut -f1))"

# ABI reminder. An abi3 wheel (stable ABI) imports on CPython >= its floor
# (e.g. cp310-abi3 => 3.10+), so it works on Kaggle's 3.11 without an exact
# match. A version-specific wheel (e.g. cp312) MUST match Kaggle's Python or
# 'import connectx_engine' fails at run time.
if basename "$WHEEL" | grep -q 'abi3'; then
    floor="$(basename "$WHEEL" | grep -oE 'cp[0-9]+' | head -n1)"
    echo "ABI note     : abi3 wheel ($floor-abi3) -- imports on CPython >= 3.${floor#cp3}; Kaggle 3.11 OK."
else
    echo "ABI note     : version-specific wheel '$(basename "$WHEEL" | grep -oE 'cp[0-9]+' | head -n1)'"\
         "-- MUST match Kaggle's Python (check 'import sys; sys.version' in a Kaggle notebook)."
fi

# --- stage ----------------------------------------------------------------
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cp "$MAIN"  "$STAGE/main.py"
cp "$TOOL"  "$STAGE/tool.py"
cp "$MODEL" "$STAGE/best.pt"

# extract only the importable package (skip the .dist-info metadata)
unzip -oq "$WHEEL" 'connectx_engine/*' -d "$STAGE"
ls "$STAGE"/connectx_engine/*.so >/dev/null 2>&1 \
    || fail "wheel did not contain a connectx_engine/*.so"

# --- tar (main.py at the archive root) ------------------------------------
rm -f "$OUT"
tar -czf "$OUT" -C "$STAGE" .

echo
echo "built: $OUT ($(du -h "$OUT" | cut -f1))"
echo "contents:"
tar -tzf "$OUT" | sed 's/^/  /'

# --- optional smoke test: does the .so import on this machine? -------------
# Only meaningful if this host's Python matches the wheel ABI (it does when you
# built the wheel here). A failure here does not necessarily mean it fails on
# Kaggle, but a success confirms the .so is not corrupt.
if command -v python3 >/dev/null; then
    if python3 -c "import sys; sys.path.insert(0, '$STAGE'); import connectx_engine" 2>/dev/null; then
        echo "smoke test   : import connectx_engine OK (this machine's Python)"
    else
        echo "smoke test   : import connectx_engine FAILED here (ABI/glibc mismatch or missing deps) -- investigate before submitting" >&2
    fi
fi
