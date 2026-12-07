#!/usr/bin/env python3
"""Win table and Elo for a directory of KataGo match SGFs (one game per line in *.sgf / *.sgfs).

Standard library only. Elo is a Bradley-Terry fit with a weak prior (each player is credited one
win and one loss against a virtual player at Elo 0), the same convention as KataGo's
summarize_sgfs.py, so the numbers are comparable to it. Errors are one standard error of each
rating relative to the mean of all ratings.
"""
import math
import pathlib
import re
import sys
from collections import defaultdict

ELO = 400 / math.log(10)


def games(sgf_dir):
    for path in sorted(pathlib.Path(sgf_dir).glob("*.sgf*")):
        for line in path.read_text(errors="replace").splitlines():
            b, w, re_ = (re.search(rf"{t}\[([^\]]*)\]", line) for t in ("PB", "PW", "RE"))
            if b and w and re_:
                yield b.group(1), w.group(1), re_.group(1)


def fit(players, wins):
    """Newton's method on the Bradley-Terry log-likelihood (ratings in natural log-odds units)."""
    n = len(players)
    r = [0.0] * n
    for _ in range(100):
        grad = [0.0] * n
        hess = [[0.0] * n for _ in range(n)]
        for i in range(n):
            # prior: one win and one loss against a fixed player at 0
            p = 1 / (1 + math.exp(-r[i]))
            grad[i] += 1 - 2 * p
            hess[i][i] -= 2 * p * (1 - p)
            for j in range(n):
                if i == j:
                    continue
                w_ij, w_ji = wins[i][j], wins[j][i]
                if w_ij + w_ji == 0:
                    continue
                p = 1 / (1 + math.exp(r[j] - r[i]))
                grad[i] += w_ij - (w_ij + w_ji) * p
                if i < j:
                    h = (w_ij + w_ji) * p * (1 - p)
                    hess[i][i] -= h
                    hess[j][j] -= h
                    hess[i][j] += h
                    hess[j][i] += h
        cov = invert([[-x for x in row] for row in hess])
        step = [sum(cov[i][k] * grad[k] for k in range(n)) for i in range(n)]
        r = [r[i] + step[i] for i in range(n)]
        if max(abs(s) for s in step) < 1e-10:
            break
    # The prior pins the overall level only loosely, so report each rating's error relative to the
    # field's mean rating (what matters when comparing players), not its absolute error.
    row = [sum(cov[i]) / n for i in range(n)]
    tot = sum(row) / n
    err = [math.sqrt(max(cov[i][i] - 2 * row[i] + tot, 0.0)) * ELO for i in range(n)]
    return [x * ELO for x in r], err


def invert(m):
    n = len(m)
    a = [row[:] + [float(i == k) for k in range(n)] for i, row in enumerate(m)]
    for c in range(n):
        piv = max(range(c, n), key=lambda i: abs(a[i][c]))
        a[c], a[piv] = a[piv], a[c]
        d = a[c][c]
        a[c] = [x / d for x in a[c]]
        for i in range(n):
            if i != c and a[i][c]:
                f = a[i][c]
                a[i] = [x - f * y for x, y in zip(a[i], a[c])]
    return [row[n:] for row in a]


def main(sgf_dir):
    order, wins, other = {}, defaultdict(lambda: defaultdict(int)), 0
    for b, w, result in games(sgf_dir):
        for name in (b, w):
            order.setdefault(name, len(order))
        if result.startswith("B+"):
            wins[order[b]][order[w]] += 1
        elif result.startswith("W+"):
            wins[order[w]][order[b]] += 1
        else:
            other += 1
    players = list(order)
    n = len(players)
    total = sum(wins[i][j] for i in range(n) for j in range(n))
    print(f"{total} decided games" + (f", {other} without a winner (left out)" if other else ""))
    width = max(len(p) for p in players) + 2
    print("\nWins of row against column (wins/games, win %):")
    print(" " * width + "".join(p.rjust(width + 8) for p in players))
    for i, p in enumerate(players):
        cells = []
        for j in range(n):
            g = wins[i][j] + wins[j][i]
            cells.append("-" if i == j or g == 0 else f"{wins[i][j]}/{g} {100 * wins[i][j] / g:.1f}%")
        print(p.ljust(width) + "".join(c.rjust(width + 8) for c in cells))
    elo, err = fit(players, wins)
    print("\nElo (one standard error, relative to the field):")
    for k in sorted(range(n), key=lambda k: -elo[k]):
        print(f"  {players[k].ljust(width)} {elo[k]:8.1f} +/- {err[k]:.1f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: summarize.py <sgf-dir>")
    main(sys.argv[1])
