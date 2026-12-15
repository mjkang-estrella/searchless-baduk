#!/usr/bin/env bash
# Run the probes in queue.txt one after another via drive.sh. Line: NAME|MODEL|DATASET|SAMPLES|OPTS_JSON|NEW_SAMPLES
# Stops at the first probe that fails or would break the CCU floor. Log: logs/queue.log
cd "$(dirname "$(realpath "$0")")"
while IFS='|' read -r name model data samples opts new; do
  [ -z "$name" ] || [ "${name:0:1}" = "#" ] && continue
  [ "$name" = STOP ] && break
  echo "[$(date -u +%F\ %T)] $name start" >>logs/queue.log
  NEW=${new:-$samples} ./drive.sh "$name" "$model" "$data" "$samples" "$opts" </dev/null; rc=$?
  echo "[$(date -u +%F\ %T)] $name exit $rc: $(tail -1 "logs/$name.drive.log")" >>logs/queue.log
  [ $rc = 0 ] || { echo "[$(date -u +%F\ %T)] queue stopped" >>logs/queue.log; exit $rc; }
done <queue.txt
echo "[$(date -u +%F\ %T)] queue finished" >>logs/queue.log
