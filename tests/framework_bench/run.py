"""Prepare a common FP32 training workload and run independent GPU workers."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid
import numpy as np
from worker import HERE, ROOT, initial_weights

NAMES = {"EnNeuro":"EnNeuro", "PyTorch":"pytorch", "TensorFlow":"tf-gpu", "PaddlePaddle":"paddle30"}
CAR = Path(r"D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data")
DONKEY = Path(r"D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data")


def records(path, dataset):
    if dataset == "donkey":
        for f in sorted(path.glob("*_*.jpg"), key=lambda p:int(p.stem.split("_")[0])):
            yield f, float(f.stem.rsplit("_",1)[1])
        return
    log = path/"driving_log.csv"
    if not log.exists():
        log = path/"data"/"driving_log.csv"
    with log.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            p = Path(row["center"].strip().replace("\\","/"))
            f = log.parent/p
            if not f.is_file():
                f = log.parent/"IMG"/p.name
            yield f, float(row["steering"])


def prepare(args, folder):
    from PIL import Image
    source = (args.data or (CAR if args.dataset == "car" else DONKEY)).resolve()
    samples = list(records(source, args.dataset))
    n = args.samples or len(samples)//args.batch*args.batch
    if n > len(samples) or n < args.batch or n % args.batch:
        raise ValueError("Choose a positive multiple of batch size up to %d" % len(samples))
    rng = np.random.RandomState(args.seed)
    ids = rng.choice(len(samples), n, replace=False)
    x = np.empty((n,64,128,3), np.float32)
    y = np.empty((n,1), np.float32)
    with (folder/"samples.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index","file","steering"])
        for i, idx in enumerate(ids):
            file, label = samples[idx]
            with Image.open(file) as img:
                x[i] = np.asarray(img.convert("RGB").resize((128,64), Image.Resampling.BILINEAR))
            y[i] = label
            writer.writerow([idx, file, label])
    x /= 127.5
    x -= 1
    orders = np.stack([rng.permutation(n).reshape(-1,args.batch) for _ in range(args.epochs)])
    weights = initial_weights(args.seed)
    digest = hashlib.sha256()
    for a in (x,y,orders,*weights.values()):
        digest.update(a)
    np.savez(folder/"shared.npz", x=x, y=y, orders=orders, **weights)
    gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader","-i","0"],text=True).strip()
    cfg = dict(run=uuid.uuid4().hex, dataset=args.dataset, source=str(source), available=len(samples),
               samples=n, batch=args.batch, epochs=args.epochs, lr=args.lr, seed=args.seed,
               gpu=gpu, sha256=digest.hexdigest(), commit=git("rev-parse","HEAD"),
               warmup=min(3,n//args.batch), elementwise_limit=args.elementwise_limit)
    (folder/"config.json").write_text(json.dumps(cfg,indent=2))
    print(cfg, flush=True)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def launch(name, folder):
    cfg = json.loads((folder/"config.json").read_text())
    env = os.environ.copy()
    envname = NAMES[name]
    roots = [Path.home()/".conda/envs"/envname, Path(sys.prefix).parent/envname,
             Path(sys.prefix)/"envs"/envname, Path("D:/Anaconda3/envs")/envname]
    override = env.get("BENCH_"+name.upper()+"_PYTHON")
    exe = Path(override) if override else next((p/"python.exe" for p in roots if (p/"python.exe").exists()), None)
    if not exe:
        raise FileNotFoundError(envname)
    root = exe.parent
    paths = [root, root/"Library/bin", root/"Scripts"]
    if name == "TensorFlow":
        cache = folder/"cuda_cache"
        cache.mkdir(exist_ok=True)
        env["CUDA_CACHE_PATH"] = str(cache)
        env.setdefault("CUDA_CACHE_MAXSIZE", "4294967296")
    if name == "EnNeuro":
        cuda = Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6")
        if cuda.exists():
            paths.insert(0,cuda/"bin")
            env["CUDA_PATH"] = str(cuda)
        env.update(ENNEURO_CUDA_BACKEND="cuda_c",
                   ENNEURO_RAW_CUSTOM_ELEMENTWISE_MAX_SIZE=str(cfg["elementwise_limit"]),
                   CUPY_CACHE_DIR=str(Path(tempfile.gettempdir())/"eneuro_bench_kernels"))
    env.update(PATH=os.pathsep.join(map(str,paths))+os.pathsep+env["PATH"], CONDA_PREFIX=str(root),
               PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="0", NVIDIA_TF32_OVERRIDE="0",
               TF_CPP_MIN_LOG_LEVEL="2", PYTHONNOUSERSITE="1")
    print("Running", exe, flush=True)
    subprocess.run([str(exe),"-u",str(HERE/"worker.py"),name,str(folder)],env=env,check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path)
    ap.add_argument("--dataset", choices=["car","donkey"], default="car")
    ap.add_argument("--out",type=Path,default=ROOT/"artifacts/framework_bench")
    ap.add_argument("--samples",type=int,default=1024,help="0 uses all complete batches")
    ap.add_argument("--batch",type=int,default=32)
    ap.add_argument("--epochs",type=int,default=10)
    ap.add_argument("--lr",type=float,default=0.0003)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--elementwise-limit",type=int,default=262144)
    ap.add_argument("--only",choices=["prepare","plot",*NAMES])
    args = ap.parse_args()
    if git("branch","--show-current") != "agent":
        raise RuntimeError("Use the agent worktree")
    if min(args.batch,args.epochs,args.lr,args.elementwise_limit)<=0 or args.samples<0:
        ap.error("Invalid training settings")
    folder = args.out.resolve()
    folder.mkdir(exist_ok=True,parents=True)
    if args.only in (None,"prepare"):
        prepare(args,folder)
    if args.only in NAMES:
        launch(args.only,folder)
    if args.only is None:
        for name in NAMES:
            launch(name,folder)
    if args.only in (None,"plot"):
        from report import report
        report(folder,list(NAMES))
        from verify import check
        check(folder)


if __name__ == "__main__":
    main()



