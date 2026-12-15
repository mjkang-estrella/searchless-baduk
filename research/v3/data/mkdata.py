"""Make a training data dir from a subset of an existing shuffled dir, by symlink.
   mkdata.py <src shuffled dir> <dst dir> <rows> [skip_rows]
Takes whole files in name order (the files are already globally shuffled) after skipping skip_rows,
until at least <rows> rows. Links val/ and the json files unchanged."""
import json, os, re, sys
src, dst, want = sys.argv[1], sys.argv[2], int(float(sys.argv[3]))
skip = int(float(sys.argv[4])) if len(sys.argv) > 4 else 0
os.makedirs(f"{dst}/train", exist_ok=True)
files = sorted((f for f in os.listdir(f"{src}/train") if f.endswith(".npz")), key=lambda f: [int(x) for x in re.findall(r"\d+", f)])
got = skipped = 0
for f in files:
    n = json.load(open(f"{src}/train/{f[:-4]}.json"))["num_rows"]
    if skipped < skip:
        skipped += n; continue
    for ext in (".npz", ".json"):
        os.symlink(os.path.abspath(f"{src}/train/{f[:-4]}{ext}"), f"{dst}/train/{f[:-4]}{ext}")
    got += n
    if got >= want: break
for f in ("val", "val.json", "train.json"):
    if not os.path.lexists(f"{dst}/{f}"):
        os.symlink(os.path.abspath(f"{src}/{f}"), f"{dst}/{f}")
print(f"{dst}: {got} rows in {len(os.listdir(dst + '/train')) // 2} files (skipped {skipped})")
