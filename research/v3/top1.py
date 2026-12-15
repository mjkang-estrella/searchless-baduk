#!/usr/bin/env python3
"""Held-out top-1 move accuracy on 19x19 positions only (and on all positions).
   top1.py VAL_DIR_OR_NPZ MAXROWS CKPT [CKPT...]   (averaged weights; v1's held-out set is fresh30/val)
Runs on the GPU when there is one (the Colab VM), else on the local CPU (slow: ~100 rows/s)."""
import glob, os, sys
import torch
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cpu":
    os.environ.setdefault("KATAGO_FLEX_ATTENTION", "0"); os.environ.setdefault("KATAGO_FUSED_SWIGLU_KERNEL", "0")
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.getcwd(), here, os.environ.get("KATAGO_PY", here + "/../../third_party/katago-src/python")]
import numpy as np
import v2configs  # noqa: F401
from katago.train.load_model import load_model
src, want = sys.argv[1], int(sys.argv[2])
files = sorted(glob.glob(src + "/*.npz")) if os.path.isdir(src) else [src]
B, G, T, n = [], [], [], 0
for f in files:
    z = np.load(f); k = min(want - n, z["binaryInputNCHWPacked"].shape[0])
    B.append(z["binaryInputNCHWPacked"][:k]); G.append(z["globalInputNC"][:k]); T.append(z["policyTargetsNCMove"][:k, 0, :].argmax(1)); n += k
    if n >= want: break
bp, g, tgt = np.concatenate(B), np.concatenate(G).astype(np.float32), np.concatenate(T)
is19 = (bp[:, 0, :45] == 255).all(1) & (bp[:, 0, 45] >= 128)
torch.set_num_threads(int(os.environ.get("THREADS", "16")))
for ck in sys.argv[3:]:
    model, swa, _ = load_model(ck, True, device=dev, pos_len=19, verbose=False)
    m = swa if swa is not None else model; m.eval(); hit = np.zeros(n, bool)
    with torch.no_grad():
        for i in range(0, n, 1024):
            x = np.unpackbits(bp[i:i + 1024], axis=2)[:, :, :361].reshape(-1, bp.shape[1], 19, 19).astype(np.float32)
            out = m(torch.from_numpy(x).to(dev), torch.from_numpy(g[i:i + 1024]).to(dev))
            hit[i:i + 1024] = model.postprocess_output(out)[0][0][:, 0, :].float().argmax(1).cpu().numpy() == tgt[i:i + 1024]
    p = hit[is19].mean(); se = (p * (1 - p) / is19.sum()) ** 0.5
    print(f"TOP1 {os.path.basename(ck)}\t19x19 top-1 {100 * p:.2f}% ±{100 * se:.2f} ({is19.sum()} rows)\tall sizes {100 * hit.mean():.2f}% ({n} rows)", flush=True)
