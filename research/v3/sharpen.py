#!/usr/bin/env python3
"""Scale a checkpoint's policy logits by K (same as dividing the engine's move temperature by K).
The policy head ends in conv2p (board moves) and linear_pass2 (pass), neither followed by a bias,
so multiplying both weights by K multiplies every policy logit by K.
   sharpen.py IN.ckpt OUT.ckpt K [pol|opt]
The engine file carries two policy outputs, the plain one (row 0) and the optimistic one (row 5), and
the engine may blend them at the root. "pol" writes the plain policy into both, "opt" the optimistic one."""
import sys, torch
src, dst, k = sys.argv[1], sys.argv[2], float(sys.argv[3])
mode = sys.argv[4] if len(sys.argv) > 4 else ""
d = torch.load(src, map_location="cpu", weights_only=False)
n = 0
for part in ("model", "swa_model"):
    for name, w in d[part].items():
        if name.endswith(("policy_head.conv2p.weight", "policy_head.linear_pass2.weight")):
            w = w.clone() * k
            if mode == "pol": w[5] = w[0]
            if mode == "opt": w[0] = w[5]
            d[part][name] = w; n += 1
assert n == 4, n
torch.save(d, dst)
