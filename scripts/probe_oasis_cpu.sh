#!/usr/bin/env bash
# Install OASIS WITHOUT the CUDA stack.
#
# Why this works: camel-oasis hard-pins sentence-transformers==3.0.0, which
# requires torch. PyPI's default torch wheel for linux/x86_64 bundles the CUDA
# runtime (nvidia-*, triton) -- several GB that this service never uses, because
# we call the LLM over HTTP and never run inference locally. The only local model
# OASIS wants is a sentence-embedding model for its recommender feed.
#
# So: install a CPU-only torch from PyTorch's CPU index FIRST, then let
# camel-oasis resolve against it. torch is already satisfied, so the CUDA
# wheels are never pulled.
#
# Target is under $HOME, never /tmp (which is a 3.5GB tmpfs on this host).
set -u

export PATH="$HOME/.local/bin:$PATH"
TIMEOUT="${1:-900}"
WORKDIR="${2:-$HOME/.cache/oasis-cpu}"
LOG="${3:-/tmp/oasis_cpu_probe.log}"

: > "$LOG"
exec > >(tee -a "$LOG") 2>&1

echo "=== probe started: $(date -u +%FT%TZ)  (CPU-only torch)"
echo "=== workdir: $WORKDIR"

rm -rf "$WORKDIR"
mkdir -p "$WORKDIR"
cd "$WORKDIR" || exit 1

uv python install 3.11 || { echo "=== FAILED: no Python 3.11"; exit 2; }
uv venv --python 3.11 || { echo "=== FAILED: venv"; exit 3; }

PY="$WORKDIR/.venv/bin/python"
echo "=== venv python: $($PY --version 2>&1)"

echo "=== step 1: CPU-only torch (PyTorch CPU index)"
start=$(date +%s)
timeout "$TIMEOUT" uv pip install --python "$PY" \
    --index-url https://download.pytorch.org/whl/cpu \
    torch
rc=$?
echo "=== torch step exit=$rc after $(( $(date +%s) - start ))s"
[ "$rc" -ne 0 ] && { echo "=== RESULT: CPU torch install failed"; exit "$rc"; }

"$PY" -c "import torch; print('torch', torch.__version__, 'cuda_available=', torch.cuda.is_available())" || true

echo "=== step 2: camel-oasis (torch already satisfied, so no CUDA wheels)"
start=$(date +%s)
timeout "$TIMEOUT" uv pip install --python "$PY" camel-oasis
rc=$?
echo "=== camel-oasis exit=$rc after $(( $(date +%s) - start ))s"
[ "$rc" -ne 0 ] && { echo "=== RESULT: OASIS INSTALL DID NOT COMPLETE (exit $rc)"; exit "$rc"; }

echo "=== step 3: import check"
"$PY" -c "
import importlib.metadata as md
print('camel-oasis', md.version('camel-oasis'))
from oasis import ActionType, AgentGraph, LLMAction, OasisEnv, SocialAgent
print('core imports OK')
"
irc=$?
echo "=== import exit=$irc"
if [ "$irc" -eq 0 ]; then
  echo "=== RESULT: OASIS INSTALLED (CPU-only) AND IMPORTABLE"
  echo "=== python: $PY"
else
  echo "=== RESULT: OASIS INSTALLED BUT IMPORT FAILED"
fi
echo "=== disk used: $(du -sh "$WORKDIR" 2>/dev/null | cut -f1)"
exit "$irc"
