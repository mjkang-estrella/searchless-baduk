#!/usr/bin/env bash
# Download the stock KataGo v1.18.1 CPU engine (static Linux x64 build, AVX2) into third_party/katago/.
# The net was tested with this release; this build needs no GPU and no shared libraries.
set -euo pipefail
cd "$(dirname "$0")/.."
ZIP=katago-v1.18.1-eigenavx2-linux-x64.zip
SHA=33e79780dbe3bf6ee859e16f64952cdfc90f7210c8f71ad978ffcba85ad20d79
mkdir -p third_party/katago
cd third_party/katago
if [ ! -s "$ZIP" ]; then
  curl -fL --retry 5 -o "$ZIP.part" "https://github.com/lightvector/KataGo/releases/download/v1.18.1/$ZIP"
  mv "$ZIP.part" "$ZIP"
fi
echo "$SHA  $ZIP" | sha256sum -c -
unzip -oq "$ZIP" katago default_gtp.cfg
chmod +x katago
./katago version | head -1
