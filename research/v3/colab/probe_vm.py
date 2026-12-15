"""searchless-baduk v3 probe on a Colab VM (recovered from the v2 script, plus options). Resumable.

  python probe_vm.py NAME MODEL DATASET SAMPLES

mkvm.py prepends a header that sets sys.argv, V2CONFIGS, TOP1, OPTS (a dict), HF_TOKEN and SB_HF_REPO:
  lr     explicit -lr-schedule string (default: 8.0 / 2.8 / 0.96 with drops at 70% and 88% of SAMPLES)
  init   repo path of a checkpoint to start from (its sample counter carries over, so SAMPLES is then
         the absolute end point and lr must be given in absolute samples)
  extra  extra train.py arguments
  only19 true: keep only 19x19 rows of the training and validation files (filtered on the VM)
  refs   repo paths of checkpoints to score next to this run's in the final top-1 check
  noexport  true: skip the engine export on the VM (looped nets are unrolled and exported locally)
DATASET may be several sets joined with "+" (their training files are pooled; validation is the first set's).
At the end it prints held-out top-1 on 19x19 positions for this run and the reference checkpoints.
Pulls DATASET/ from the private dataset repo, resumes from runs/NAME/checkpoint.ckpt there if present,
pushes the checkpoint every 10 minutes, then exports (averaged and plain weights) and uploads
runs/NAME/{NAME.bin.gz, NAME-noswa.bin.gz, NAME.ckpt, metrics_*.json, train.log, DONE}.
"""
import json, os, re, subprocess, sys, threading, time

NAME, MODEL, DATASET, SAMPLES = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
REPO = os.environ["SB_HF_REPO"]
K, T, H = "/content/KataGo", f"/content/t/{NAME}", "/content/hf"
token = os.environ["HF_TOKEN"]
opts = OPTS  # noqa: F821


def status(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def sh(cmd):
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if r.returncode:
        status(f"FAILED: {cmd}\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}")
        raise SystemExit(1)
    return r.stdout


from huggingface_hub import HfApi, hf_hub_download, snapshot_download  # noqa: E402
api = HfApi(token=token)
files = set(api.list_repo_files(REPO, repo_type="dataset"))
if f"runs/{NAME}/DONE" in files:
    status("DONE (already on HF)")
    raise SystemExit(0)

status(f"setup {NAME}: {MODEL} on {DATASET}, to {SAMPLES} samples, opts {opts}; GPU {sh('nvidia-smi --query-gpu=name --format=csv,noheader').strip()}")
if not os.path.exists(K + "/python/train.py"):
    sh(f"mkdir -p {K} && cd {K} && git init -q && git fetch -q --depth 1 https://github.com/lightvector/KataGo.git "
       "d91ea855110dae533f0aada947b2b7d78cc8a4e1 && git checkout -q FETCH_HEAD")
P = K + "/python"
open(P + "/v2configs.py", "w").write(V2CONFIGS)  # noqa: F821
open(P + "/v2train.py", "w").write("import runpy, sys\nimport v2configs\nsys.argv[0] = 'train.py'\nrunpy.run_path('train.py', run_name='__main__')\n")

open(P + "/top1.py", "w").write(TOP1)  # noqa: F821

t0 = time.time()
sets = DATASET.split("+")
for ds in sets:
    snapshot_download(REPO, repo_type="dataset", allow_patterns=[f"{ds}/*", f"{ds}/**"], local_dir=H, token=token)
D = f"/content/data/{NAME}"
if not os.path.exists(D + "/READY"):
    sh(f"rm -rf {D}; mkdir -p {D}/train {D}/val; cp {H}/{sets[0]}/train.json {H}/{sets[0]}/val.json {D}/")
    jobs = [(f"{H}/{ds}/train/{f}", f"{D}/train/{ds}_{f}") for ds in sets for f in sorted(os.listdir(f"{H}/{ds}/train")) if f.endswith(".npz")]
    jobs += [(f"{H}/{sets[0]}/val/{f}", f"{D}/val/{f}") for f in sorted(os.listdir(f"{H}/{sets[0]}/val")) if f.endswith(".npz")]
    if opts.get("only19"):
        open("/content/filter19.py", "w").write(
            "import json, sys, numpy as np\n"
            "from multiprocessing import Pool\n"
            "def one(j):\n"
            "    z = np.load(j[0]); m = z['binaryInputNCHWPacked'][:, 0, :]\n"
            "    keep = (m[:, :45] == 255).all(1) & (m[:, 45] >= 128)\n"
            "    np.savez_compressed(j[1], **{k: z[k][keep] for k in z.files})\n"
            "    json.dump({'num_rows': int(keep.sum())}, open(j[1][:-4] + '.json', 'w')); return int(keep.sum()), len(keep)\n"
            "if __name__ == '__main__':\n"
            "    r = Pool(int(sys.argv[2])).map(one, json.load(open(sys.argv[1])), chunksize=1)\n"
            "    print(sum(a for a, _ in r), sum(b for _, b in r))\n")
        json.dump(jobs, open("/content/filter19.json", "w"))
        kept = sh(f"python /content/filter19.py /content/filter19.json {max(2, (os.cpu_count() or 4) - 1)}").split()
        status(f"kept {kept[0]} 19x19 rows of {kept[1]}")
    else:
        for a, b in jobs:
            os.symlink(a, b); os.symlink(a[:-4] + ".json", b[:-4] + ".json")
    open(D + "/READY", "w").close()
status(f"data ready in {time.time() - t0:.0f}s: {len([f for f in os.listdir(D + '/train') if f.endswith('.npz')])} train files")

os.makedirs(T, exist_ok=True)
init = ""
if f"runs/{NAME}/checkpoint.ckpt" in files:
    hf_hub_download(REPO, f"runs/{NAME}/checkpoint.ckpt", repo_type="dataset", local_dir="/content/ckdl", token=token)
    os.replace(f"/content/ckdl/runs/{NAME}/checkpoint.ckpt", T + "/checkpoint.ckpt")
    status("resuming from the uploaded checkpoint")
elif opts.get("init"):
    hf_hub_download(REPO, opts["init"], repo_type="dataset", local_dir="/content/init", token=token)
    init = f"-initial-checkpoint /content/init/{opts['init']} "
    status(f"starting from {opts['init']}")

d1, d2 = SAMPLES * 70 // 100 // 1000, SAMPLES * 88 // 100 // 1000
schedule = opts.get("lr") or f"(0,8.0),({d1}K,2.8),({d2}K,0.96)"
cmd = (f"cd {P} && python v2train.py -traindir {T} -datadir {D} -pos-len 19 -batch-size 256 -model-kind {MODEL} "
       f"-samples-per-epoch 1000000 -max-val-samples 200000 -max-training-samples {SAMPLES} {init}"
       f"-lr-schedule '{schedule}' -use-bf16 -use-muon -no-export -no-longterm-checkpoints -quit-if-no-data {opts.get('extra', '')}")
status(f"training: schedule {schedule}")

stop = threading.Event()


def pusher():
    last = 0
    while not stop.wait(600):
        ck = T + "/checkpoint.ckpt"
        if os.path.exists(ck) and os.path.getmtime(ck) > last:
            last = os.path.getmtime(ck)
            try:
                api.upload_file(path_or_fileobj=ck, path_in_repo=f"runs/{NAME}/checkpoint.ckpt", repo_id=REPO,
                                repo_type="dataset", commit_message=f"{NAME} checkpoint")
                status("checkpoint pushed")
            except Exception as e:  # keep training; the next push retries
                status(f"checkpoint push failed: {e}")


def val_acc():
    try:
        r = json.loads(open(T + "/metrics_val.json").read().strip().splitlines()[-1])
        return f", val top-1 {100 * r['pacc1']:.2f}%"
    except Exception:
        return ""


threading.Thread(target=pusher, daemon=True).start()
log = open(f"/content/{NAME}.log", "a")
proc = subprocess.Popen(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
last_print = 0
for line in proc.stdout:
    log.write(line)
    m = re.search(r"nsamp = ([0-9.]+).*time_since_last_print = ([0-9.]+)", line)
    if m and time.time() - last_print > 300:
        status(f"nsamp {float(m.group(1)):.0f}, {25600 / float(m.group(2)):.0f} pos/s{val_acc()}")
        last_print = time.time()
proc.wait()
log.flush()
stop.set()
tail = open(f"/content/{NAME}.log").read()[-4000:]
if proc.returncode != 0 or "Hit max training samples" not in tail:
    status(f"FAILED: train.py exit {proc.returncode}\n{tail[-1500:]}")
    raise SystemExit(1)

O = f"/content/out/{NAME}"
os.makedirs(O, exist_ok=True)
sh(f"cp {T}/checkpoint.ckpt {O}/{NAME}.ckpt; cp {T}/metrics_*.json {O}/")
if not opts.get("noexport"):  # looped nets are unrolled and exported locally (lab/v3/unroll.py)
    sh(f"cd {P} && python export_model_pytorch.py -checkpoint {O}/{NAME}.ckpt -export-dir {O} -model-name {NAME} "
       f"-filename-prefix {NAME} -use-swa > {O}/export.log 2>&1")
    sh(f"cd {P} && python export_model_pytorch.py -checkpoint {O}/{NAME}.ckpt -export-dir {O} -model-name {NAME}-noswa "
       f"-filename-prefix {NAME}-noswa >> {O}/export.log 2>&1")
    sh(f"gzip -f {O}/{NAME}.bin {O}/{NAME}-noswa.bin")
sh(f"cp /content/{NAME}.log {O}/train.log; date -u > {O}/DONE")
refs = []
for r in opts.get("refs", ["init/v1.ckpt", "runs/c0-p1colab/c0-p1colab.ckpt"]):
    hf_hub_download(REPO, r, repo_type="dataset", local_dir="/content/refs", token=token); refs.append("/content/refs/" + r)
top = sh(f"cd {P} && python top1.py {H}/{sets[0]}/val 200000 {O}/{NAME}.ckpt {' '.join(refs)} 2>/dev/null | grep ^TOP1 | tee {O}/top1.txt")
status("held-out top-1:\n" + top.strip())
api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=O, path_in_repo=f"runs/{NAME}",
                  allow_patterns=["*.bin.gz", "*.ckpt", "metrics_*.json", "export.log", "train.log", "top1.txt", "DONE"],
                  commit_message=f"{NAME} done")
status(f"DONE{val_acc()}")
