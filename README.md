# searchless-baduk

A 0.94M-parameter transformer that plays Go (baduk) with **one network evaluation per move, no
tree search**. It was trained from scratch on 40 days of KataGo's public self-play data in
12.5 hours on one NVIDIA GB10 (DGX Spark). Played at one evaluation per move, it beats KataGo's
own 1.0M-parameter net (b6c96) in 94% of games, and plays its 3.0M-parameter net (b10c128) close
to even (47%).

The idea comes from [Pawn](https://github.com/d3xvn/pawn), a 0.94M-parameter chess transformer
that plays without search after training on public engine evaluations. This is the same
experiment for Go, with KataGo as the engine.

## Results

Every bot gets exactly one network evaluation per move (KataGo `maxVisits = 1`) with
resignation off, so the policy alone decides each game. The opponents are official kata1 nets,
also at one evaluation per move. 19×19, komi 7.5, area scoring, 500 games per pairing.

| searchless-baduk (40 days of data) against | win rate | games |
|---|---|---|
| KataGo b10c128 (2,962,049 parameters) | 46.8% | 234 / 500 |
| the same model trained on 12 days of data | 70.4% | 352 / 500 |
| KataGo b6c96 (1,004,333 parameters) | 93.6% | 468 / 500 |

| Elo (one standard error) | |
|---|---|
| KataGo b10c128 | 142 ± 10 |
| **searchless-baduk, 40 days** (this release) | **105 ± 8** |
| searchless-baduk, 40 days, unaveraged weights | 82 ± 8 |
| searchless-baduk, 12 days | −55 ± 11 |
| KataGo b6c96 | −341 ± 17 |

The full table is in [`results/match-40day.txt`](results/match-40day.txt), where `tiny-40d` is
this release. The earlier 12-day run is in [`results/match-12day.txt`](results/match-12day.txt):
it won 87.2% against b6c96 and 29.2% against b10c128. Tripling the data closed most of the gap to
the three-times-larger net.

Those matches ran on a KataGo engine built from source. Replaying the two main pairings with the
stock **KataGo v1.18.1** release (`eval/` in this repo, 500 games each) gave 44.8% against
b10c128 and 90.0% against b6c96 ([`results/match-stock-engine.txt`](results/match-stock-engine.txt)).
The first is within noise of the original; the second is about two standard errors lower. Treat
the b6c96 figure as roughly 90–94%.

On held-out positions the net picks the same top move as the training target 41.6% of the time
(40.7% for the 12-day run, on its own held-out set). Curves measured every million
positions are in [`results/`](results/).

### What the numbers do and don't say

- **It is a comparison of raw policies.** At one evaluation per move, KataGo's nets are much weaker
  than they are with search, and so is this one. The results say this net's single forward pass is
  nearly as good as b10c128's, not that it beats KataGo as an engine.
- **No search, but not raw pixels.** The net reads KataGo's standard input features, which the
  engine computes for each position. They include liberty counts and ladder status, and the
  ladder feature comes from a small hand-coded ladder reader. There is no tree search over moves.
- **It is distilled from KataGo.** The training targets come from KataGo's self-play search, as
  Pawn's come from chess-engine evaluations.
- **Not calibrated against people.** There is no human rank estimate yet.
- **Tested on 19×19 only**, with komi 7.5 and area scoring. The training data includes other board
  sizes and rules, but no other setting has been measured.

## Play it

The weights are a standard KataGo model file, so any KataGo engine from v1.18.1 on plays it, on
CPU or GPU, in any GTP program (Sabaki, Lizzie, q5Go, GoGui and others).

```sh
eval/get_katago.sh     # Linux x64: stock KataGo v1.18.1 CPU build into third_party/katago/
third_party/katago/katago gtp -model weights/searchless-baduk-b8c96.bin.gz -config play/searchless.cfg
```

On other systems, download KataGo from its [releases page](https://github.com/lightvector/KataGo/releases)
and use the same `gtp` command. [`play/searchless.cfg`](play/searchless.cfg) sets one evaluation
per move, so the engine plays the policy's top move. Raising `maxVisits` adds normal KataGo search
on top of the net; that has not been measured.

KataGo's logs show the model's internal name, `tiny-b8-40d`.

## Model

| | |
|---|---|
| Architecture | KataGo `b8c96h3tfrs`: 8 transformer blocks, width 96, 3 attention heads, rotary position embeddings, SwiGLU feed-forward |
| Parameters | 936,621 |
| Inputs | KataGo input features, version 7 (22 per-point, 19 global) |
| Outputs | policy, win/loss, score, ownership and KataGo's other auxiliary heads |
| Files | `weights/searchless-baduk-b8c96.bin.gz` (3.4 MB, for the engine), `weights/searchless-baduk-b8c96.ckpt` (PyTorch training checkpoint, for fine-tuning); hashes in `weights/SHA256SUMS` |

## Training

- **Data:** kata1 self-play training data for the 40 days 2026-10-13 to 2026-11-21, from the
  public [archive](https://katagoarchive.org/kata1/trainingdata/). 144.2M training positions after
  holding out 1% of the games (chosen by file hash) for validation.
- **Run:** one pass, 141.65M samples, batch 256, Muon optimizer, bf16. Learning-rate multipliers
  8.0, then 2.8 from 98M samples, then 0.96 from 124M.
- **Export:** the running average of recent weights (SWA), which scored 22 Elo above the plain
  final weights.
- **Time:** 12.5 hours on one NVIDIA GB10, about 3,100 positions per second, plus about an hour
  each to download and to shuffle the data.
- **Code:** KataGo's own training code, unmodified, at commit
  [`d91ea85`](https://github.com/lightvector/KataGo/commit/d91ea855110dae533f0aada947b2b7d78cc8a4e1).

To reproduce it on a Linux machine with an NVIDIA GPU and Docker:

```sh
train/run.sh            # fetch -> shuffle -> train -> export, into runs/train/
```

The script fetches KataGo at the pinned commit and runs it in NVIDIA's PyTorch container. It
needs about 300 GB of disk. Finished stages are skipped, so a rerun resumes. `FIRST`, `NDAYS`,
`MODEL` and `MAX_MINUTES` change the data range, architecture and time limit; for example,
`FIRST=2026-11-21 NDAYS=1 train/run.sh` is a 25-minute check that the pipeline works.

One trap: exporting the averaged weights from an early checkpoint (the first few million samples)
gives a near-random net, because the average still holds the warm-up weights. Test early
checkpoints without `-use-swa`.

## Evaluate

```sh
eval/get_katago.sh
eval/get_opponents.sh   # kata1 b6c96 and b10c128, hash-checked
SECONDARY=1,2 eval/match.sh runs/check 1000 \
  searchless-baduk=weights/searchless-baduk-b8c96.bin.gz \
  b6c96=third_party/nets/kata1-b6c96-s175395328-d26788732.txt.gz \
  b10c128=third_party/nets/kata1-b10c128-s1141046784-d204142634.txt.gz
```

`SECONDARY` marks bots that play only the first bot, not each other. These 1,000 games take about
8 minutes on a 32-thread CPU. [`eval/summarize.py`](eval/summarize.py) (standard library only)
prints the win table and Elo. Moves are sampled from the policy at temperature 0.6 early in the
game and 0.2 later, with a random board symmetry per evaluation, so games differ.

## Layout

```
weights/   the released net and its training checkpoint
play/      GTP config for searchless play
eval/      engine download, opponent download, match runner, summarizer
train/     the training pipeline
results/   match tables and validation curves behind the numbers above
docs/      research log and improvement notes (Korean)
research/  code and result tables of the later experiments
```

## Research notes

After this release, two follow-up rounds tried to make a stronger net under the same limits (at most 1M parameters,
a 4 MB file, stock KataGo v1.18.1) and then to beat KataGo nets that search while ours plays at one evaluation per
move. Neither produced a net that beats this release, and the weights above are unchanged. What was tried, what
was measured and why it failed are recorded in Korean:

- [`docs/RESEARCH_LOG_v1-v3.ko.md`](docs/RESEARCH_LOG_v1-v3.ko.md): settings, results, costs and limits of every
  experiment (policy sharpening, architecture and data probes, continued training, looped transformers).
- [`docs/IMPROVEMENTS.ko.md`](docs/IMPROVEMENTS.ko.md): every idea with its status and reason, next priorities,
  and how to reproduce the experiments with [`research/v3/`](research/v3/).
- [`FRONTIER_PLAN.ko.md`](FRONTIER_PLAN.ko.md): the next research plan (strength per megabyte for strong nets).

## Credits and license

KataGo by David J Wu (lightvector) and contributors provides the training code, the engine, the
self-play data and the reference nets. Pawn by d3xvn gave the idea.

The code and weights in this repository are under the MIT license ([`LICENSE`](LICENSE)). KataGo
is under its own license, and the kata1 nets used as opponents are under the
[KataGo network license](https://katagotraining.org/network_license/); neither is included here.
