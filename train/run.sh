#!/usr/bin/env bash
# Reproduce the released net: public kata1 self-play data -> shuffle -> one pass of training -> export.
#
#   train/run.sh [fetch|shuffle|train|export|all]      (default: all; finished stages are skipped)
#
# Needs: Linux, one NVIDIA GPU, Docker with the NVIDIA container toolkit, git, curl, python3,
# and about 300 GB of disk (47 GB of archives, 70 GB unpacked, 116 GB shuffled, plus scratch).
# Everything is written under $WORK. The released net used the defaults below and trained for
# 12.5 hours on one NVIDIA GB10 (DGX Spark).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(realpath -m "${WORK:-$ROOT/runs/train}")
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}
NAME=${NAME:-searchless-baduk-b8c96}
MODEL=${MODEL:-b8c96h3tfrs}             # 8 transformer blocks, width 96, 3 heads: 936,621 parameters
FIRST=${FIRST:-2026-10-13}; NDAYS=${NDAYS:-40}
MAX_MINUTES=${MAX_MINUTES:-840}
KATAGO_COMMIT=d91ea855110dae533f0aada947b2b7d78cc8a4e1
ARCHIVE=https://katagoarchive.org/kata1/trainingdata
STAGE=${1:-all}

mkdir -p "$WORK"/{tgz,raw,shuf,tmp,train,out,logs,home,python}
cd "$WORK"
log() { echo "[$(date -u +%F\ %H:%M:%S)] $*" | tee -a logs/run.log; }

# KataGo's own training code at the commit the released net was trained with, unmodified.
KG=$ROOT/third_party/KataGo
if [ "$(git -C "$KG" rev-parse HEAD 2>/dev/null)" != "$KATAGO_COMMIT" ]; then
  rm -rf "$KG"; mkdir -p "$KG"
  git -C "$KG" init -q
  git -C "$KG" fetch -q --depth 1 https://github.com/lightvector/KataGo.git "$KATAGO_COMMIT"
  git -C "$KG" checkout -q FETCH_HEAD
fi

box() {  # run a command in the PyTorch container, as the current user, with $WORK at /w
  local name=$1; shift
  docker run --rm --name "$name" --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    --user "$(id -u):$(id -g)" -e HOME=/w/home -e TORCHINDUCTOR_CACHE_DIR=/w/home/inductor \
    -v "$WORK:/w" -v "$KG/python:/w/python" -w /w/python --entrypoint "$1" "$IMAGE" "${@:2}"
}
want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }
days() { for i in $(seq 0 $((NDAYS - 1))); do date -u -d "$FIRST + $i days" +%F; done; }

if want fetch && [ ! -e raw/FETCHED ]; then
  log "fetching and unpacking $NDAYS days of kata1 training data from $FIRST"
  export ARCHIVE
  days | xargs -P 3 -I{} bash -c '
    day={}; [ -e raw/$day.done ] && exit 0
    f=tgz/${day}npzs.tgz
    if [ ! -s "$f" ]; then
      curl -fsSL --retry 8 --retry-delay 30 --retry-all-errors -o "$f.part" "$ARCHIVE/${day}npzs.tgz" && mv "$f.part" "$f" \
        || { echo "download failed: $day"; exit 0; }
    fi
    rm -rf raw/$day; mkdir -p raw/$day && tar -xzf "$f" --no-same-owner -C raw/$day && touch raw/$day.done || echo "unpack failed: $day"'
  for d in $(days); do [ -e "raw/$d.done" ] || { log "missing day $d; rerun to retry"; exit 1; }; done
  touch raw/FETCHED
  log "have $NDAYS days, $(du -sh raw | cut -f1)"
fi

if want shuffle && [ ! -e shuf/SHUFFLED ]; then
  [ -e raw/FETCHED ] || { log "run the fetch stage first"; exit 1; }
  log "shuffling (1% of games, chosen by file hash, held out for validation)"
  box "$NAME-shuffle" bash -c '
    set -e
    python -c "import psutil, packaging" 2>/dev/null || pip install -q --user psutil packaging
    rm -rf /w/shuf/* /w/tmp/*; mkdir -p /w/shuf/train /w/shuf/val /w/tmp/train /w/tmp/val
    python shuffle.py /w/raw -keep-target-rows all -out-dir /w/shuf/val -out-tmp-dir /w/tmp/val -num-processes 16 \
      -only-include-md5-path-prop-lbound 0.99 -only-include-md5-path-prop-ubound 1.00
    python shuffle.py /w/raw -keep-target-rows all -out-dir /w/shuf/train -out-tmp-dir /w/tmp/train -num-processes 16 \
      -only-include-md5-path-prop-lbound 0.00 -only-include-md5-path-prop-ubound 0.99
  ' >logs/shuffle.log 2>&1 || { log "shuffle failed; see logs/shuffle.log"; exit 1; }
  rm -rf tmp/*
  python3 -c "
import re
t = open('logs/shuffle.log', errors='ignore').read()
print(sum(int(n) for n in re.findall(r\"\('/w/shuf/train/[^']+', (\d+)\)\", t)))" >shuf/TRAIN_ROWS
  touch shuf/SHUFFLED
  log "shuffled: $(cat shuf/TRAIN_ROWS) training positions"
fi

if want train && [ ! -e "train/$NAME/DONE" ]; then
  [ -e shuf/SHUFFLED ] || { log "run the shuffle stage first"; exit 1; }
  rows=$(cat shuf/TRAIN_ROWS)
  # One pass over the data: train on 98% of the rows, rounded down to a million, and drop the
  # learning rate at 70% and 88% of the way. (The released run: 144.2M rows -> 141M samples.)
  SAMPLES=$(( rows * 98 / 100 / 1000000 * 1000000 ))
  # Points are rounded down to a million (as in the released run), or to a thousand for small test runs.
  if [ "$SAMPLES" -ge 20000000 ]; then U=1000000 S=M; else U=1000 S=K; fi
  D1=$(( SAMPLES * 70 / 100 / U )); D2=$(( SAMPLES * 88 / 100 / U ))
  SCHEDULE="(0,8.0),(${D1}${S},2.8),(${D2}${S},0.96)"
  log "training $NAME ($MODEL): $SAMPLES samples, learning-rate schedule $SCHEDULE, at most $MAX_MINUTES min"
  # train.py resumes from train/$NAME/checkpoint.ckpt if it exists.
  box "$NAME" timeout -s INT -k 120 "${MAX_MINUTES}m" python train.py \
    -traindir "/w/train/$NAME" -datadir /w/shuf -pos-len 19 -batch-size 256 -model-kind "$MODEL" \
    -samples-per-epoch 1000000 -max-val-samples 50000 -max-training-samples "$SAMPLES" \
    -lr-schedule "$SCHEDULE" -use-bf16 -use-muon \
    -no-export -no-longterm-checkpoints -quit-if-no-data >>"logs/$NAME.log" 2>&1 || true
  [ -e "train/$NAME/checkpoint.ckpt" ] || { log "no checkpoint; see logs/$NAME.log"; exit 1; }
  touch "train/$NAME/DONE"
  log "trained to $(grep -ao 'nsamp = [0-9.]*' "logs/$NAME.log" | tail -1)"
fi

if want export && [ ! -e "out/$NAME.bin.gz" ]; then
  [ -e "train/$NAME/DONE" ] || { log "run the train stage first"; exit 1; }
  log "exporting (averaged weights)"
  cp "train/$NAME/checkpoint.ckpt" "out/$NAME.ckpt"
  cp "train/$NAME"/metrics_*.json out/ 2>/dev/null || true
  # -use-swa exports the running average of recent weights. Use it only at the end of training:
  # early in a run the average still holds the warm-up weights and the export plays near-randomly.
  box "$NAME-export" python export_model_pytorch.py -checkpoint "/w/out/$NAME.ckpt" -export-dir /w/out \
    -model-name "$NAME" -filename-prefix "$NAME" -use-swa >logs/export.log 2>&1 || { log "export failed; see logs/export.log"; exit 1; }
  gzip -f "out/$NAME.bin"
  (cd out && sha256sum "$NAME.bin.gz" "$NAME.ckpt" | tee SHA256SUMS)
  log "done: $WORK/out/$NAME.bin.gz"
fi
