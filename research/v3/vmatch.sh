#!/usr/bin/env bash
# Our net at 1 visit against opponents that search. Stock KataGo v1.18.1, resignation off, same
# settings as eval/match.sh except per-opponent maxVisits. Opponents play only our net(s).
#   vmatch.sh OUT GAMES_PER_PAIRING "name=net [name=net ...]" "opp:visits [opp:visits ...]"
# Our nets also play each other (the engine cannot exclude those pairings), which gives their Elo against v1.
# opp is b6c96 or b10c128. Writes OUT/{match.cfg,sgf,summary.txt,pairs.tsv}; appends to results.tsv next to OUT
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); R=$HERE/../..; N=$R/third_party/nets
out=$(realpath -m "$1"); G=$2; read -ra OURS <<<"$3"; read -ra OPPS <<<"$4"
declare -A NET=([b6c96]=$N/kata1-b6c96-s175395328-d26788732.txt.gz [b10c128]=$N/kata1-b10c128-s1141046784-d204142634.txt.gz)
rm -rf "$out"; mkdir -p "$out/sgf"; T=${THREADS:-$(nproc)}
no=${#OURS[@]}; np=${#OPPS[@]}
{
cat <<CFG
logSearchInfo = false
logMoves = false
logGamesEvery = 100
logToStdout = true
numGameThreads = $T
numGamesTotal = $((G * (no * np + no * (no - 1) / 2)))
maxMovesPerGame = 800
allowResignation = false
resignThreshold = -0.95
resignConsecTurns = 6
koRules = POSITIONAL
scoringRules = AREA
taxRules = NONE
multiStoneSuicideLegals = false
hasButtons = false
bSizes = 19
bSizeRelProbs = 1
komiMean = 7.5
handicapProb = 0.0
maxVisits = 1
numSearchThreads = 1
nnMaxBatchSize = 8
nnCacheSizePowerOfTwo = 20
nnMutexPoolSizePowerOfTwo = 16
nnRandomize = true
numNNServerThreadsPerModel = $T
chosenMoveTemperatureEarly = 0.60
chosenMoveTemperature = 0.20
numBots = $((no + np))
CFG
i=0; sec=; ex=
for s in "${OURS[@]}"; do
  echo "botName$i = ${s%%=*}"; echo "nnModelFile$i = $(realpath "${s#*=}")"

  i=$((i + 1))
done
for s in "${OPPS[@]}"; do
  o=${s%%:*}; v=${s#*:}
  echo "botName$i = $o-v$v"; echo "nnModelFile$i = $(realpath "${NET[$o]}")"; echo "maxVisits$i = $v"
  sec+="${sec:+,}$i"; i=$((i + 1))
done
echo "secondaryBots = $sec"
} >"$out/match.cfg"
start=$(date +%s)
(cd "$out" && "$R/third_party/katago/katago" match -config match.cfg -log-file match.log -sgf-output-dir sgf >stdout.log 2>&1)
python3 "$R/eval/summarize.py" "$out/sgf" >"$out/summary.txt"
python3 "$HERE/pairs.py" "$out/sgf" "$(( $(date +%s) - start ))" | tee "$out/pairs.tsv" >>"$(dirname "$out")/results.tsv"
