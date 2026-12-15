#!/usr/bin/env python3
"""Per-pairing win table for our nets against searching opponents: us, opp, wins/games, win%, Elo diff ± 1 SE, 95% CI of win%."""
import math, pathlib, re, sys
sgf, secs = sys.argv[1], sys.argv[2]
w = {}
for f in sorted(pathlib.Path(sgf).glob("*.sgf*")):
    for line in f.read_text(errors="replace").splitlines():
        m = [re.search(rf"{t}\[([^\]]*)\]", line) for t in ("PB", "PW", "RE")]
        if not all(m): continue
        b, wh, r = (x.group(1) for x in m)
        opp = lambda n: re.fullmatch(r"b\d+c\d+-v\d+", n) is not None
        if opp(b) == opp(wh): continue
        us, op, uswin = (wh, b, r[:2] == "W+") if opp(b) else (b, wh, r[:2] == "B+")
        k = w.setdefault((us, op), [0, 0, 0])
        if r[:2] in ("B+", "W+"): k[1] += 1; k[0] += uswin
        else: k[2] += 1
for (us, op), (k, n, d) in sorted(w.items()):
    p = k / n; pc = min(max(p, 1e-3), 1 - 1e-3)
    se = 400 / math.log(10) / math.sqrt(n * pc * (1 - pc))
    ci = 1.96 * math.sqrt(pc * (1 - pc) / n)
    print("\t".join([us, op, f"{k}/{n}", f"{100*p:.1f}%", f"{-400*math.log10(1/pc-1):+.0f}±{se:.0f}", f"95% {100*(p-ci):.1f}-{100*(p+ci):.1f}", f"draws {d}", f"{secs}s"]))
