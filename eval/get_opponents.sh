#!/usr/bin/env bash
# Download the two kata1 reference nets used in the results table into third_party/nets/.
#   b6c96   1,004,333 parameters (about the same size as ours)
#   b10c128 2,962,049 parameters (about three times larger)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party/nets
cd third_party/nets
BASE=https://media.katagotraining.org/uploaded/networks/models/kata1
while read -r sha name; do
  if [ ! -s "$name" ]; then
    curl -fL --retry 5 -o "$name.part" "$BASE/$name"
    mv "$name.part" "$name"
  fi
  echo "$sha  $name" | sha256sum -c -
done <<'NETS'
48d6754de3c4754f95bf6a5ca40957a49e5e915aaaeede133a17b9ccf8fa5fcb kata1-b6c96-s175395328-d26788732.txt.gz
3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4 kata1-b10c128-s1141046784-d204142634.txt.gz
NETS
