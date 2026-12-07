#!/usr/bin/env bash
# Searchless matches: every bot gets exactly one network evaluation per move (maxVisits = 1), and
# resignation is off, so the policy alone decides each game.
#
#   eval/match.sh <outdir> <games> name=net.bin.gz name=net.bin.gz [more...]
#
# With more than two bots every pairing is played (round robin), unless SECONDARY lists bot
# indexes (e.g. SECONDARY=1,2) that only play the others, not each other.
# Writes <outdir>/match.cfg, sgf/, stdout.log and summary.txt.
# KATAGO overrides the engine (default: third_party/katago/katago from eval/get_katago.sh).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
KATAGO=${KATAGO:-$HERE/../third_party/katago/katago}
THREADS=${THREADS:-$(nproc)}
out=$(realpath -m "$1"); games=$2; shift 2
[ $# -ge 2 ] || { echo "need at least two name=net bots" >&2; exit 2; }
mkdir -p "$out/sgf"
{
  cat <<CFG
logSearchInfo = false
logMoves = false
logGamesEvery = 50
logToStdout = true
numGameThreads = $THREADS
numGamesTotal = $games
maxMovesPerGame = 800
allowResignation = false
# Required keys, unused while resignation is off.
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
numNNServerThreadsPerModel = $THREADS
# Sampling from the policy (rather than always taking its top move) makes the games differ.
chosenMoveTemperatureEarly = 0.60
chosenMoveTemperature = 0.20
numBots = $#
${SECONDARY:+secondaryBots = $SECONDARY}
CFG
  i=0
  for spec in "$@"; do
    echo "botName$i = ${spec%%=*}"
    echo "nnModelFile$i = $(realpath "${spec#*=}")"
    i=$((i + 1))
  done
} >"$out/match.cfg"
(cd "$out" && "$KATAGO" match -config match.cfg -log-file match.log -sgf-output-dir sgf >stdout.log 2>&1)
python3 "$HERE/summarize.py" "$out/sgf" | tee "$out/summary.txt"
