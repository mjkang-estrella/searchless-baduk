# research/v3

Code behind the v3 experiments (a net at one evaluation per move against KataGo nets that search). The findings are
in [`docs/RESEARCH_LOG_v1-v3.ko.md`](../../docs/RESEARCH_LOG_v1-v3.ko.md); how to rerun everything is in
[`docs/IMPROVEMENTS.ko.md`](../../docs/IMPROVEMENTS.ko.md) section 4.

| File | What it does |
|---|---|
| `setup.sh` | Fetches KataGo's training code at d91ea85 into `third_party/katago-src/` and builds the bf16 exporter from `export_bf16.patch` |
| `sharpen.py` | Multiplies the policy logits by K (K=30 plays the top move) |
| `export.sh` | Exports a checkpoint to an engine `.bin.gz` on the CPU (`EXPORTER=export_model_bf16.py` rounds weights to bf16 precision) |
| `vmatch.sh`, `pairs.py` | Our nets at one visit against `b6c96`/`b10c128` at given visits, stock KataGo v1.18.1, per-pairing table |
| `top1.py` | Held-out top-1 move agreement on 19x19 rows and on all rows |
| `v2configs.py` | Model configs tried in v2/v3, and the looped trunk (`LoopRepeat`, kinds `v3loop2x6`, `v3loop2x6s`) |
| `loopckpt.py` | Plain checkpoint -> looped (`init`), looped -> plain unrolled one stock KataGo can load (`unroll`) |
| `colab/` | Resumable Colab training probes driven by the `colab` CLI, data and checkpoints through a private HF dataset repo |
| `data/mkdata.py` | Takes the first N rows of a KataGo shuffled data dir by symlink |
| `results/` | Match tables, validation curves and held-out top-1 for every v3 run |

Environment: `PY` (a Python with torch, default `python3`), `KATAGO_PY` (KataGo `python/` dir, default
`third_party/katago-src/python`), and for Colab `SB_HF_REPO`, `COLAB`, `HF_TOKEN`.
