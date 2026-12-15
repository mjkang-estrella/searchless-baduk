#!/usr/bin/env python3
"""Checkpoint conversions for looped nets (see the v3 section of spark1/v2configs.py).

  loopckpt.py init   PLAIN.ckpt LOOPED_MODEL_KIND OUT.ckpt [GATE]   plain net -> looped net (gates GATE,
                                                             default 0: same outputs as the plain net)
  loopckpt.py unroll LOOPED.ckpt OUT.ckpt                    looped net -> plain net stock KataGo can load
                                                             (each pass its own block, gate folded in)
Both handle the raw and the averaged (swa) weights. The optimizer state is dropped.
Run with a Python that has torch, after setup.sh (or set KATAGO_PY to KataGo's python/ dir)."""
import copy, os, re, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.environ.get("KATAGO_PY", here + "/../../third_party/katago-src/python")]
os.environ.setdefault("KATAGO_FLEX_ATTENTION", "0"); os.environ.setdefault("KATAGO_FUSED_SWIGLU_KERNEL", "0")
import torch
import v2configs
from katago.train import modelconfigs as mc
from katago.train.model_pytorch import Model

BLK = re.compile(r"^blocks\.(\d+)\.(.*)$")


def strip(sd):
    out = {}
    for k, v in sd.items():
        while k.startswith("module.") or k.startswith("_orig_mod."):
            k = k.split(".", 1)[1]
        out[k] = v
    return out


def positions(config):
    """unique block index -> position of its first pass in the executed block list"""
    return {i: k for k, (i, p) in enumerate(v2configs.loop_order(config)) if p == 1}


def convert(sd, fn):
    """Apply fn(key)->tensor over every key of a (stripped) state dict template."""
    return {k: fn(k) for k in sd}


def init(src, kind, dst, gate="0"):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    cfg = mc.config_of_name[kind]
    assert ck["config"]["block_kind"] == cfg["block_kind"], "the looped kind must be built on the source's shape"
    pos = positions(cfg); inv = {k: i for i, k in pos.items()}
    m = Model(cfg, 19)
    template = m.state_dict()

    def remap(old):
        def get(key):
            mm = BLK.match(key)
            if mm and mm.group(2) == "loop_gate":
                return torch.full_like(template[key], float(gate))
            if mm:
                return old[f"blocks.{inv[int(mm.group(1))]}.{mm.group(2)}"]
            return old[key]
        return convert(template, get)

    out = {k: v for k, v in ck.items() if k not in ("optimizer", "model", "swa_model")}
    out["config"] = cfg
    out["train_state"] = {k: v for k, v in ck["train_state"].items() if k != "param_init_rms"}
    m.load_state_dict(remap(strip(ck["model"])))
    out["model"] = m.state_dict()
    if "swa_model" in ck:
        sw = strip(ck["swa_model"]); n_avg = sw.pop("n_averaged")
        out["swa_model"] = {"n_averaged": n_avg, **{"module." + k: v for k, v in remap(sw).items()}}
    torch.save(out, dst)
    print(f"{dst}: {kind}, gates {gate}, {sum(p.numel() for p in m.parameters())} distinct weights, "
          f"{len(m.blocks)} executed blocks, samples {out['train_state']['global_step_samples']}")


def unroll(src, dst):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    cfg = ck["config"]; order = v2configs.loop_order(cfg); pos = positions(cfg)
    flat = copy.deepcopy(cfg); flat.pop("loop", None)
    flat["block_kind"] = [[cfg["block_kind"][i][0] + (f"r{p}" if p > 1 else ""), cfg["block_kind"][i][1]] for i, p in order]
    m = Model(flat, 19)
    template = m.state_dict()

    def unrolled(old):
        def get(key):
            mm = BLK.match(key)
            if not mm:
                return old[key]
            k, rest = int(mm.group(1)), mm.group(2)
            i, p = order[k]
            w = old[f"blocks.{pos[i]}.{rest}"]
            if p > 1 and rest in ("out_proj.weight", "ffn_linear2.weight"):
                w = w * old[f"blocks.{k}.loop_gate"].to(w.dtype)[:, None]
            return w
        return convert(template, get)

    out = {k: v for k, v in ck.items() if k not in ("optimizer", "model", "swa_model")}
    out["config"] = flat
    out["model"] = unrolled(strip(ck["model"]))
    m.load_state_dict(out["model"])
    if "swa_model" in ck:
        sw = strip(ck["swa_model"]); n_avg = sw.pop("n_averaged")
        out["swa_model"] = {"n_averaged": n_avg, **{"module." + k: v for k, v in unrolled(sw).items()}}
    torch.save(out, dst)
    print(f"{dst}: {len(flat['block_kind'])} blocks, {sum(p.numel() for p in m.parameters())} weights in the file")


if __name__ == "__main__":
    {"init": init, "unroll": unroll}[sys.argv[1]](*sys.argv[2:])
