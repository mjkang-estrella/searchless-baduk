#!/usr/bin/env bash
# Export a checkpoint to a KataGo .bin.gz on the local CPU.  export.sh IN.ckpt NAME [noswa]  -> nets/NAME.bin.gz
# EXPORTER=export_model_bf16.py rounds every weight to bf16 precision (looped nets need it to fit 4 MB).
# Needs setup.sh first (KataGo's training code at the pinned commit). PY = a Python with torch (default python3).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ck=$(realpath "$1"); name=$2
KPY=${KATAGO_PY:-$HERE/../../third_party/katago-src/python}; mkdir -p "$HERE/nets" "$HERE/tmp"
cd "$KPY"
KATAGO_FLEX_ATTENTION=0 KATAGO_FUSED_SWIGLU_KERNEL=0 PYTHONPATH="$HERE:$KPY" ${PY:-python3} ${EXPORTER:-export_model_pytorch.py} -checkpoint "$ck" \
  -export-dir "$HERE/nets" -model-name "$name" -filename-prefix "$name" $([ "${3:-}" = noswa ] || echo -use-swa) >"$HERE/tmp/export-$name.log" 2>&1 \
  || { tail -5 "$HERE/tmp/export-$name.log"; exit 1; }
gzip -f "$HERE/nets/$name.bin"; ls -l "$HERE/nets/$name.bin.gz"
