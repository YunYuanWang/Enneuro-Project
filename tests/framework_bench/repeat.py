"""Run three fresh sets, preserving the two previous logs, or verify and replot."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import csv
import numpy as np
from run import HERE, ROOT, NAMES
from verify import check
from report import report, validate


def summarize(folder):
    check(folder)
    archives = [folder/"first_run", folder/"second_run"]
    report(folder, list(NAMES), archives)
    with (folder/"combined/summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    trials = [validate(p,list(NAMES))[1] for p in archives+[folder]]
    for i, row in enumerate(summary):
        times = [sum(r["seconds"] for r in t[i]["rows"]) for t in trials]
        losses = [t[i]["rows"][-1]["mse"] for t in trials]
        np.testing.assert_allclose([float(row["total_s"]),float(row["final_train_mse"])],
                                   [np.median(times),np.median(losses)],rtol=1e-10)
    print("PASS: medians across three independent runs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=ROOT/"artifacts/framework_bench")
    ap.add_argument("--verify-only",action="store_true")
    args, extra = ap.parse_known_args()
    folder = args.out.resolve()
    if not args.verify_only:
        for archive in ("first_run","second_run",None):
            subprocess.run([sys.executable,str(HERE/"run.py"),"--out",str(folder),*extra],check=True)
            if archive:
                dest = folder/archive
                dest.mkdir(exist_ok=True)
                for name in ["config.json","epochs.csv","summary.csv"]+[k+".json" for k in NAMES]:
                    shutil.copy2(folder/name,dest/name)
    summarize(folder)

