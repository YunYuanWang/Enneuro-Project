"""Measure horizontal translation response using the driving run's augmentation geometry."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from matplotlib import pyplot as plt

from diagnose_car_spatial_evidence import ROOT, RUNS, predict_batch, verify_test_rows, write_csv
from drive_car_simulator import DriverModel
from eneuro.agent.car_executor import (
    IMAGENET_MEAN, IMAGENET_STD, _paddle_yuv, preprocess_camera_image,
)


FRACTIONS = np.array([-0.06, -0.03, 0.0, 0.03, 0.06])
STEERING_PER_WIDTH = 0.64


def read_panel(data_dir, models_dir, stride):
    with (data_dir / "driving_log.csv").open(encoding="utf-8-sig", newline="") as handle:
        driving = list(csv.DictReader(handle, skipinitialspace=True))
    protocols = {}
    for name, run in RUNS:
        path = models_dir / run / "results/report.json"
        protocol = json.loads(path.read_text(encoding="utf-8"))["protocol"]
        augmentation = protocol["augmentation"]
        if (augmentation["steering_per_width_shift"] != STEERING_PER_WIDTH
                or augmentation["max_horizontal_shift_fraction"] != FRACTIONS[-1]):
            raise ValueError(f"{name} used a different training translation protocol")
        protocols[name] = protocol
    blocks = [p["splits"]["test"]["csv_row_ranges_inclusive"] for p in protocols.values()]
    if any(intervals != blocks[0] for intervals in blocks):
        raise ValueError("The three training protocols have different test row intervals")
    panel = []
    for block, (lo, hi) in enumerate(blocks[0], start=1):
        for index in range(lo, hi + 1, stride):
            row = driving[index]
            panel.append({"row": index, "block": block, "image": row["center"], "label": float(row["steering"])})
    verify_test_rows(panel, models_dir)
    return panel, protocols


def shifted_inputs(driver, jpeg, preprocessing):
    # Training first resizes RGB, then translates with linear interpolation and
    # replicated borders, then applies the architecture-specific normalization.
    rgb = preprocess_camera_image(jpeg, driver.image_size, road_crop=preprocessing == "paddle_yuv")
    height, width = rgb.shape[1:]
    variants = []
    for fraction in FRACTIONS:
        matrix = np.array([[1, 0, fraction * width], [0, 1, 0]], dtype=np.float32)
        shifted = cv2.warpAffine(rgb.transpose(1, 2, 0), matrix, (width, height),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).transpose(2, 0, 1)
        if preprocessing == "paddle_yuv":
            shifted = _paddle_yuv(shifted)
        elif preprocessing == "imagenet_rgb":
            shifted = (shifted - IMAGENET_MEAN) / IMAGENET_STD
        elif preprocessing != "rgb":
            raise ValueError(f"Unknown preprocessing: {preprocessing}")
        variants.append(shifted)
    np.testing.assert_array_equal(variants[2], driver.preprocess(jpeg, driver.image_size))
    return variants


def collect(panel, protocols, data_dir, models_dir, device, batch_size):
    rows = []
    for name, run in RUNS:
        driver = DriverModel(models_dir / run / "results/best_model.npz", device=device)
        for start in range(0, len(panel), 4):
            frames = panel[start:start + 4]
            pixels = [shifted_inputs(driver, (data_dir / f["image"]).read_bytes(), protocols[name]["preprocessing"])
                      for f in frames]
            outputs = predict_batch(driver, np.concatenate(pixels), batch_size).reshape(len(frames), -1)
            for frame, predictions in zip(frames, outputs):
                expected = np.clip(frame["label"] + FRACTIONS * STEERING_PER_WIDTH, -1, 1)
                increments = predictions - predictions[2]
                errors = increments - (expected - frame["label"])
                diffs = np.diff(predictions)
                row = {**frame, "model": name}
                for percent, value in zip((-6, -3, 0, 3, 6), predictions):
                    row[f"steering_{percent:+d}pct"] = float(value)
                row.update({
                    "slope": float(np.dot(FRACTIONS, increments) / np.dot(FRACTIONS, FRACTIONS)),
                    "target_slope": float(np.dot(FRACTIONS, expected - frame["label"]) / np.dot(FRACTIONS, FRACTIONS)),
                    "endpoint_increases": bool(predictions[-1] > predictions[0]),
                    "all_steps_increase": bool(np.all(diffs > 0)),
                    "local_steps_increasing": float(np.mean(diffs > 0)),
                    "fine_pair_increases": bool(predictions[3] > predictions[1]),
                    "increment_mae": float(np.abs(errors[[0, 1, 3, 4]]).mean()),
                })
                rows.append(row)
        print(f"{name}: {len(panel)} frames × 5 translations", flush=True)
    return rows


def summarize(rows):
    summaries = []
    for name, _ in RUNS:
        selected = [r for r in rows if r["model"] == name]
        for block in ["all", *sorted({r["block"] for r in selected})]:
            group = [r for r in selected if block == "all" or r["block"] == block]
            item = {"model": name, "block": block, "frames": len(group)}
            for field in ("slope", "target_slope", "endpoint_increases", "all_steps_increase",
                          "local_steps_increasing", "fine_pair_increases", "increment_mae"):
                item[field] = float(np.mean([r[field] for r in group]))
            item["median_slope"] = float(np.median([r["slope"] for r in group]))
            for percent in (-6, -3, 0, 3, 6):
                deltas = [r[f"steering_{percent:+d}pct"] - r["steering_+0pct"] for r in group]
                item[f"mean_delta_{percent:+d}pct"] = float(np.mean(deltas))
            summaries.append(item)
    return summaries


def plot(rows, summary, output):
    fig, ax = plt.subplots(figsize=(6.8, 4.5), layout="constrained")
    panel = [r for r in rows if r["model"] == RUNS[0][0]]
    labels = np.asarray([r["label"] for r in panel])[:, None]
    expected = np.clip(labels + FRACTIONS * STEERING_PER_WIDTH, -1, 1) - labels
    ax.plot(100 * FRACTIONS, expected.mean(axis=0), "--", color="black", label="Augmentation target")
    for item in summary:
        if item["block"] == "all":
            means = [item[f"mean_delta_{p:+d}pct"] for p in (-6, -3, 0, 3, 6)]
            ax.plot(100 * FRACTIONS, means, marker="o", label=item["model"])
    ax.set(xticks=100 * FRACTIONS, xlabel="Horizontal shift (% of image width)",
           ylabel="Mean steering change from original frame",
           title=f"Response to image translation on {len(panel)} test frames")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.savefig(output / "translation_response.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "artifacts/automl-car-scheduled")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=10, help="Keep every Nth center frame starting at each test block")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.stride, args.batch_size) < 1:
        parser.error("--stride and --batch-size must be positive")
    panel, protocols = read_panel(args.data_dir, args.models_dir, args.stride)
    rows = collect(panel, protocols, args.data_dir, args.models_dir, args.device, args.batch_size)
    summary = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "frame_response.csv", rows)
    write_csv(args.output / "translation_summary.csv", summary)
    plot(rows, summary, args.output)


if __name__ == "__main__":
    main()
