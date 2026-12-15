"""Candidate sub-1M configs for searchless-baduk v2, derived from KataGo's b8c96h3tfrs.
Imported by count/train wrappers; registers configs into katago.train.modelconfigs.config_of_name."""
import copy
from katago.train import modelconfigs as mc

def tf(blocks, width, heads, ffn, kv=None, gpool=32, rope="attnrope", ffn_kind="ffnsg", heads_ch=None):
    c = copy.deepcopy(mc.b8c96h3tfrs)
    c["trunk_num_channels"] = width
    c["mid_num_channels"] = width
    c["gpool_num_channels"] = gpool
    c["transformer_ffn_channels"] = ffn
    c["transformer_heads"] = heads
    c["transformer_kv_heads"] = kv or heads
    c["block_kind"] = [item for i in range(1, blocks + 1) for item in [[f"attn{i}", rope], [f"ffn{i}", ffn_kind]]]
    if heads_ch:
        c["p1_num_channels"], c["g1_num_channels"], c["v1_num_channels"] = heads_ch, heads_ch, heads_ch
    return c

CANDIDATES = {
    "v2b8c96h3": tf(8, 96, 3, 256),        # = b8c96h3tfrs, the v1 shape
    "v2b8c96h6": tf(8, 96, 6, 256),        # more, smaller heads (dim 16)
    "v2b8c96h2": tf(8, 96, 2, 256),        # fewer, larger heads (dim 48)
    "v2b6c112h4": tf(6, 112, 4, 296),      # wider, shallower
    "v2b12c80h4": tf(12, 80, 4, 208),      # narrower, deeper
    "v2b16c64h4": tf(16, 64, 4, 200),      # much deeper
    "v2b10c88h2": tf(10, 88, 2, 232),
    "v2b12c96h3f128": tf(12, 96, 3, 128),  # same width, thinner FFN, more blocks
    "v2b5c128h4": tf(5, 128, 4, 304),      # wider and shallower, head dim 32
    "v2b6c128h4f224": tf(6, 128, 4, 224),  # wider, 6 blocks, thinner FFN
}
for k, v in CANDIDATES.items():
    mc.config_of_name[k] = v


# ---- v3: looped trunk (weight-shared passes over a middle run of blocks) ----
# config["loop"] = {"start": S, "len": L, "times": T, "gate_init": G}, counted in block_kind entries (attn and ffn
# halves). Entries S..S+L-1 run T times in a row. Every pass after the first reuses the first pass's
# weights; its residual is scaled per channel by a gate that starts at G. With the default G = 0 a looped net made
# from a plain one starts out computing exactly the plain net. Stock KataGo cannot share weights,
# so loopckpt.py unroll writes each pass out as its own block (gate folded into the output projection). G = 1 is a plain
# weight-shared loop, for training from scratch.
import torch
from katago.train import model_pytorch as _mp


class LoopRepeat(torch.nn.Module):
    def __init__(self, shared, name, gate_init=0.0):
        super().__init__()
        object.__setattr__(self, "shared_ref", [shared])  # not a submodule: its weights count once
        self.name = name
        self.loop_gate = torch.nn.Parameter(torch.full((shared.c_main,), float(gate_init)))

    def forward(self, x, mask, mask_sum_hw, mask_sum: float, extra_outputs=None, block_shared_data=None):
        r = self.shared_ref[0](x, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum,
                               extra_outputs=extra_outputs, block_shared_data=block_shared_data)
        g = self.loop_gate.to(r.dtype)
        return r * (g.view(1, 1, -1) if r.dim() == 3 else g.view(1, -1, 1, 1))

    def add_reg_dict(self, reg_dict):
        reg_dict["noreg"].append(self.loop_gate)

    def initialize(self, fixup_scale):
        pass

    def set_brenorm_params(self, renorm_avg_momentum, rmax, dmax):
        pass

    def add_brenorm_clippage(self, upper_rclippage, lower_rclippage, dclippage):
        pass


def loop_order(config):
    """[(unique block index, pass number)] in execution order; pass 1 is the stored weights."""
    n = len(config["block_kind"]); lp = config.get("loop")
    if not lp:
        return [(i, 1) for i in range(n)]
    s, L, t = lp["start"], lp["len"], lp["times"]
    return ([(i, 1) for i in range(s + L)] + [(s + j, p) for p in range(2, t + 1) for j in range(L)]
            + [(i, 1) for i in range(s + L, n)])


if not hasattr(_mp.Model, "_v3_orig_init"):
    _mp.Model._v3_orig_init = _mp.Model.__init__

    def _looped_init(self, config, *args, **kwargs):
        _mp.Model._v3_orig_init(self, config, *args, **kwargs)
        if config.get("loop"):
            base = list(self.blocks)
            self.blocks = torch.nn.ModuleList(
                base[i] if p == 1 else LoopRepeat(base[i], f"{config['block_kind'][i][0]}r{p}", config["loop"].get("gate_init", 0.0))
                for i, p in loop_order(config))

    _mp.Model.__init__ = _looped_init


def looped(base_name, start, length, times, gate_init=0.0):
    c = copy.deepcopy(mc.config_of_name[base_name])
    c["loop"] = {"start": start, "len": length, "times": times, "gate_init": gate_init}
    return c


# v1's 8 blocks with blocks 2-7 (entries 2..13) run twice: 14 blocks of compute, v1's 936,621
# weights plus 6x2x96 gates.
# v3loop2x6s: the same shape for training from scratch, gates starting at 1 (a plain weight-shared loop).
LOOPED = {"v3loop2x6": looped("v2b8c96h3", 2, 12, 2), "v3loop2x6s": looped("v2b8c96h3", 2, 12, 2, 1.0)}
for k, v in LOOPED.items():
    mc.config_of_name[k] = v
