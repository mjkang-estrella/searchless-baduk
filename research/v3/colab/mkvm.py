#!/usr/bin/env python3
"""Write vm/NAME.py (mode 600): header with argv, configs, HF token, repo and options, then probe_vm.py.
   The token comes from $HF_TOKEN or the huggingface-cli cache; vm/ is git-ignored and must stay private.
   mkvm.py NAME MODEL DATASET SAMPLES [OPTS_JSON]"""
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
name, model, data, samples = sys.argv[1:5]
opts = json.loads(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else {}
token = os.environ.get("HF_TOKEN") or open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
repo = os.environ["SB_HF_REPO"]
cfg = open(os.path.join(here, "..", "v2configs.py")).read()
top1 = open(os.path.join(here, "..", "top1.py")).read()
head = (f"import sys, os\nsys.argv = {[name + '.py', name, model, data, samples]!r}\n__name__ = '__main__'\n"
        f"V2CONFIGS = {cfg!r}\nTOP1 = {top1!r}\nOPTS = {opts!r}\nos.environ['HF_TOKEN'] = {token!r}\nos.environ['SB_HF_REPO'] = {repo!r}\n")
os.makedirs(os.path.join(here, "vm"), mode=0o700, exist_ok=True)
path = os.path.join(here, "vm", name + ".py")
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
os.write(fd, (head + open(os.path.join(here, "probe_vm.py")).read()).encode()); os.close(fd)
