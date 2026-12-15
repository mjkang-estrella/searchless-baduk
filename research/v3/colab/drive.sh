#!/usr/bin/env bash
# Run one Colab probe until runs/NAME/DONE is on HF, relaunching after disconnects (the VM script
# resumes from the checkpoint it pushes every 10 minutes). Tries G4 then L4 each round.
#   drive.sh NAME MODEL DATASET SAMPLES [OPTS_JSON]      env: NEW=<samples this run trains> for the cost check
# Never launches when the balance after the estimated cost would fall under FLOOR (default 22; the
# hard stop is a balance of 20 = 180 CCU spent). Always stops the session at the end. Log: logs/NAME.drive.log
cd "$(dirname "$(realpath "$0")")"
NAME=$1 MODEL=$2 DATA=$3 SAMPLES=$4 OPTS=${5:-}
COLAB=${COLAB:-colab}; REPO=${SB_HF_REPO:?set SB_HF_REPO to your private HF dataset repo}; FLOOR=${FLOOR:-22}
mkdir -p logs vm tmp
log() { echo "[$(date -u +%F\ %T)] $*" | tee -a "logs/$NAME.drive.log"; }
bal() { COLUMNS=200 $COLAB usage 2>/dev/null | sed -n 's/.*balance: *\([0-9.]*\).*/\1/p'; }
isdone() { rm -rf "tmp/$NAME"; hf download $REPO "runs/$NAME/DONE" --repo-type dataset --local-dir "tmp/$NAME" >/dev/null 2>&1; }
release() { COLUMNS=200 $COLAB sessions 2>/dev/null | grep -q "probe-$NAME" && $COLAB stop -s "probe-$NAME" >/dev/null 2>&1; }
./mkvm.py "$NAME" "$MODEL" "$DATA" "$SAMPLES" "$OPTS" || exit 1
b0=$(bal); [ -n "$b0" ] || { log "cannot read the balance"; exit 1; }
est=$(python3 -c "print(round(${NEW:-$SAMPLES} * 0.27e-6 + 1.5, 1))")
python3 -c "import sys; sys.exit(0 if $b0 - $est >= $FLOOR else 1)" || { log "balance $b0, estimated cost $est: would break the floor of $FLOOR, not starting"; exit 3; }
log "start $NAME ($MODEL on $DATA to $SAMPLES samples, opts $OPTS), balance $b0, estimated cost $est"
try=0; nocap=0
while ! isdone; do
  b=$(bal); python3 -c "import sys; sys.exit(0 if ${b:-0} >= $FLOOR else 1)" || { log "balance ${b:-?} under the floor, stopping"; release; exit 3; }
  [ $try -lt 12 ] || { log "12 tries without finishing, stopping"; release; exit 1; }
  for gpu in ${GPUS:-G4 L4}; do
    try=$((try + 1)); out=logs/$NAME.$try.log; log "try $try on $gpu, balance $b"
    $COLAB run --gpu "$gpu" --timeout 1800 -s "probe-$NAME" "vm/$NAME.py" >"$out" 2>&1; rc=$?
    release
    grep -q "^\[..:..:..\] FAILED" "$out" && { log "script failure, stopping; see $out: $(grep -a -A3 FAILED "$out" | head -4 | cut -c1-300)"; exit 1; }
    grep -q "^\[..:..:..\] setup" "$out" && { nocap=0; log "try $try ended (exit $rc): $(grep -a '^\[' "$out" | tail -1 | cut -c1-200)"; break; }
    log "no $gpu runtime (exit $rc): $(tr '\r' '\n' <"$out" | grep -a . | tail -1 | cut -c1-160)"; try=$((try - 1)); 
  done
  if ! grep -q "^\[..:..:..\] setup" "$out" 2>/dev/null; then nocap=$((nocap + 1)); [ $nocap -lt 36 ] || { log "no runtime for 6 hours, stopping"; exit 2; }; sleep 600; fi
done
release
b1=$(bal); log "DONE on HF; spent $(python3 -c "print(round($b0 - ${b1:-$b0}, 2))") CCU, balance $b1"
