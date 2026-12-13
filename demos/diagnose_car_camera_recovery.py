"""Measure corrective steering on synchronized held-out left/center/right camera views."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from car_diagnosis_common import RUNS, predict_steering
from drive_car_simulator import ROOT, DriverModel


CAMERAS = ("left", "center", "right")


def metrics(views, labels, correction):
    left, center, right = views.T
    targets_left = np.clip(labels + correction, -1., 1.)
    targets_right = np.clip(labels - correction, -1., 1.)
    delta_left, delta_right = left - center, center - right
    return {
        "rows": len(center),
        "center_mse": float(np.mean((center - labels) ** 2)),
        "left_minus_center": float(delta_left.mean()),
        "center_minus_right": float(delta_right.mean()),
        "left_moves_correctly": float(np.mean(delta_left > 0)),
        "right_moves_correctly": float(np.mean(delta_right > 0)),
        "both_move_correctly": float(np.mean((delta_left > 0) & (delta_right > 0))),
        "mean_half_left_minus_right": float(np.mean((left - right) / 2)),
        "side_mae_vs_corrected_labels": float(
            (np.mean(np.abs(left - targets_left)) + np.mean(np.abs(right - targets_right))) / 2),
        "side_mae_if_repeating_center_prediction": float(
            (np.mean(np.abs(center - targets_left)) + np.mean(np.abs(center - targets_right))) / 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Merged Lake directory with driving_log.csv")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "artifacts" / "automl-car-scheduled")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "resnet_reference_diagnosis" / "cameras")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-rows", type=int, default=4, help="Each row contains three images")
    args = parser.parse_args()
    if args.batch_rows < 1:
        parser.error("--batch-rows must be positive")

    with (args.data_dir / "driving_log.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source, skipinitialspace=True))
    reports = {name: json.loads((args.models_dir / run / "results/report.json").read_text(encoding="utf-8"))
               for name, run in RUNS.items()}
    protocol = reports["Paddle"]["protocol"]
    blocks = protocol["splits"]["test"]["csv_row_ranges_inclusive"]
    correction = protocol["camera_correction"]
    for report in reports.values():
        other = report["protocol"]
        if (other["splits"]["test"]["csv_row_ranges_inclusive"] != blocks
                or other["camera_correction"] != correction):
            raise ValueError("The three runs require matching test rows and camera correction")
    indices = [row for first, last in blocks for row in range(first, last + 1)]
    if max(indices) >= len(rows) or len(set(indices)) != len(indices):
        raise ValueError("The CSV does not cover the disjoint test blocks specified in the reports")
    labels = np.array([float(rows[row]["steering"]) for row in indices])
    results, all_predictions = {}, {}
    for name, run in RUNS.items():
        driver = DriverModel(args.models_dir / run / "results/best_model.npz", device=args.device)
        batches = []
        for start in range(0, len(indices), args.batch_rows):
            ids = indices[start:start + args.batch_rows]
            encoded = [(args.data_dir / rows[row][camera].strip()).read_bytes()
                       for row in ids for camera in CAMERAS]
            batch = predict_steering(driver, encoded).reshape(-1, 3)
            if start == 0:
                np.testing.assert_allclose(batch[0, 1], driver.predict(encoded[1])["steering"], atol=2e-5)
            batches.append(batch)
        views = np.concatenate(batches)
        all_predictions[name] = views
        group_metrics = {"all": metrics(views, labels, correction)}
        np.testing.assert_allclose(group_metrics["all"]["center_mse"], reports[name]["outer_test"]["test_steering_mse"],
                                   rtol=.001, atol=1e-5, err_msg="Center replay disagrees with the historical test")
        for first, last in blocks:
            selected = (np.asarray(indices) >= first) & (np.asarray(indices) <= last)
            group_metrics[f"{first}-{last}"] = metrics(views[selected], labels[selected], correction)
        results[name] = group_metrics
        print(name, json.dumps(group_metrics["all"]), flush=True)
        del driver

    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"camera_correction": correction, "runs": RUNS, "data_dir": str(args.data_dir.resolve()),
               "blocks_inclusive": blocks, "device": args.device, "models": results}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / "views.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["row", "center_image", "steering"] + [f"{m}_{c}" for m in RUNS for c in CAMERAS])
        for i, row in enumerate(indices):
            writer.writerow([row, rows[row]["center"], labels[i], *(v for m in RUNS for v in all_predictions[m][i])])


if __name__ == "__main__":
    main()
