"""Validate the shared inputs, training logs and exported tables without retraining."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
from run import ROOT, NAMES
from report import validate


def check(folder):
    cfg, runs = validate(folder, list(NAMES))
    with np.load(folder/"shared.npz") as data:
        n = cfg["samples"]
        assert data["x"].shape == (n,64,128,3) and data["y"].shape == (n,1)
        assert data["x"].dtype == data["y"].dtype == np.float32
        assert data["orders"].shape == (cfg["epochs"],n//cfg["batch"],cfg["batch"])
        for order in data["orders"]:
            np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(n))
        digest = hashlib.sha256()
        for k in data.files:
            a = data[k]
            assert np.isfinite(a).all()
            digest.update(a)
        assert digest.hexdigest() == cfg["sha256"]
    with (folder/"samples.csv").open(encoding="utf-8",newline="") as f:
        assert len(set(r["index"] for r in csv.DictReader(f))) == n
    with (folder/"summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(NAMES)
    baseline = runs[0]["rows"][-1]["mse"]
    for r, run in zip(rows, runs):
        assert r["framework"] == run["name"]
        loss = run["rows"][-1]["mse"]
        elapsed = sum(e["seconds"] for e in run["rows"])
        np.testing.assert_allclose([float(r[k]) for k in ("final_train_mse","total_s","enneuro_minus_reference_pct")],
                                   [loss,elapsed,(baseline-loss)/loss*100],rtol=1e-10,atol=1e-14)
    with (folder/"epochs.csv").open(newline="") as f:
        assert len(list(csv.DictReader(f))) == len(NAMES)*cfg["epochs"]
    for stem in ("loss","training_time"):
        for ext in (".svg",".png"):
            assert (folder/(stem+ext)).stat().st_size > 1000
    print("PASS",cfg["run"],cfg["gpu"],cfg["sha256"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=ROOT/"artifacts/framework_bench")
    check(ap.parse_args().out)

