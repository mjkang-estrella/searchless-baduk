#!/usr/bin/env bash
# Fetch KataGo's training code at the commit every v3 run used (d91ea85) into third_party/katago-src/
# (git-ignored), and make python/export_model_bf16.py from export_bf16.patch. Rerunning is safe.
# The scripts here then need a Python with torch and numpy: set PY=... (default python3).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); K=$HERE/../../third_party/katago-src
C=d91ea855110dae533f0aada947b2b7d78cc8a4e1
if [ ! -f "$K/python/train.py" ]; then
  mkdir -p "$K"; cd "$K"
  git init -q; git fetch -q --depth 1 https://github.com/lightvector/KataGo.git "$C"; git checkout -q FETCH_HEAD
fi
cd "$K/python"
cp export_model_pytorch.py export_model_bf16.py
(cd "$K" && git apply "$HERE/export_bf16.patch")
echo "KataGo training code at $C in $K; export_model_bf16.py ready"
