"""Audit the three matched Lake refits at the exported and final training epochs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from car_diagnosis_common import RUNS


ROOT = Path(__file__).resolve().parents[1]


def validation_labels(rows, protocol):
    split = protocol["splits"]["validation"]
    indices = [i for start, end in split["csv_row_ranges_inclusive"] for i in range(start, end + 1)]
    if len(indices) != len(set(indices)) or len(indices) != split["center_images"]:
        raise ValueError("Invalid validation ranges")
    y = np.array([float(rows[i]["steering"]) for i in indices])
    threshold = protocol["turn_threshold"]
    return {"near_straight": y[np.abs(y) < threshold], "left": y[y <= -threshold], "right": y[y >= threshold]}


def epoch_rows(report, rows, name):
    fit = report["outer_test"]
    history = fit["train_mse_by_epoch"]
    group_labels = validation_labels(rows, report["protocol"])
    curve = []
    for item in fit["refit_validation_curve"]:
        epoch = item["epoch"]
        groups = item["steering_by_direction"]
        for group, labels in group_labels.items():
            if groups[group]["samples"] != len(labels) or not np.isclose(groups[group]["mean_label"], labels.mean()):
                raise ValueError(f"{name} epoch {epoch}: local validation labels disagree for {group}")
        raw = np.average([groups[g]["mse"] for g in group_labels], weights=[len(y) for y in group_labels.values()])
        curve.append(dict(model=name, epoch=epoch, train_normalized_mse=history[epoch - 1],
                          val_selection_objective=item["objective"], val_center_steering_mse=float(raw),
                          val_straight_mse=groups["near_straight"]["mse"], val_left_mse=groups["left"]["mse"],
                          val_right_mse=groups["right"]["mse"], lr=item["lr"], selected=epoch == fit["selected_epoch"]))
    if [r["epoch"] for r in curve] != list(range(1, fit["epochs_completed"] + 1)):
        raise ValueError(f"Incomplete per-epoch records in {name}")
    return curve


def analyze(models_dir, data_file):
    with data_file.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source, skipinitialspace=True))
    all_epochs, summaries = [], []
    shared_splits = None
    for name, run in RUNS.items():
        folder = models_dir / run / "results"
        report_path = folder / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        protocol = report["protocol"]
        if shared_splits is None:
            shared_splits = protocol["splits"]
        if protocol["splits"] != shared_splits:
            raise ValueError("Model reports specify different splits")
        curve = epoch_rows(report, rows, name)
        best = min(curve, key=lambda r: r["val_selection_objective"])
        last = curve[-1]
        with zipfile.ZipFile(folder / "best_model.npz") as package:
            manifest = np.load(io.BytesIO(package.read("__manifest__.npy")), allow_pickle=False)
            exported_epoch = json.loads(manifest.tobytes())["model_config"]["epoch"]
        if best["epoch"] != exported_epoch or not best["selected"]:
            raise ValueError(f"{name}: exported epoch disagrees with validation optimum")
        later = [x for x in curve if x["epoch"] > best["epoch"]]
        metric = "val_selection_objective"
        thirds = []
        for indices in np.array_split(np.arange(len(curve)), 3):
            period = [curve[i] for i in indices]
            thirds.append({
                "epochs": [period[0]["epoch"], period[-1]["epoch"]],
                "mean_train_loss": float(np.mean([r["train_normalized_mse"] for r in period])),
                "mean_val_center_mse": float(np.mean([r["val_center_steering_mse"] for r in period])),
            })
        summary = dict(model=name, run=run, report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
                       training_seed=protocol["training_seed"], training_targets=protocol["target_names"],
                       config=report["config"], early_stopped=report["outer_test"]["refit_early_stopped"],
                       exported_epoch=exported_epoch, last_epoch=last["epoch"],
                       selected_train_mse=best["train_normalized_mse"], last_train_mse=last["train_normalized_mse"],
                       selected_objective=best[metric], last_objective=last[metric],
                       objective_name=report["outer_test"]["refit_validation_metric"],
                       selected_val_raw_mse=best["val_center_steering_mse"], last_val_raw_mse=last["val_center_steering_mse"],
                       test_raw_mse_at_export=report["outer_test"]["test_steering_mse"],
                       median_later_objective=float(np.median([r[metric] for r in later])) if later else None,
                       chronological_thirds=thirds)
        summaries.append(summary)
        all_epochs.extend(curve)
    return all_epochs, summaries


def plot(curves, path):
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.05), constrained_layout=True)
    metrics = (("train_normalized_mse", "Training objective", "Percent of own first-epoch loss"),
               ("val_selection_objective", "Checkpoint selection", "Validation directional objective"),
               ("val_center_steering_mse", "Center-camera validation", "Steering MSE in original units"))
    for ax, (metric, title, ylabel) in zip(axes, metrics):
        for name, color in zip(RUNS, ["#945e0c", "#1c6aa1", "#247957"]):
            selected = [r for r in curves if r["model"] == name]
            best = next(r for r in selected if r["selected"])
            factor = 100 / selected[0][metric] if metric == "train_normalized_mse" else 1
            label = "Paddle Lake" if name == "Paddle" else name
            ax.plot([r["epoch"] for r in selected], [r[metric] * factor for r in selected],
                    label=label, color=color, lw=1.8)
            ax.scatter(best["epoch"], best[metric] * factor, color=color, edgecolor="white", s=58, zorder=4)
        ax.set(title=title, xlabel="Refit epoch", ylabel=ylabel, xticks=[1, 4, 8, 12, 16, 20])
        ax.grid(axis="y", alpha=.22)
    axes[0].legend(frameon=False)
    fig.suptitle("Lake refits  |  Markers show the exported epoch", fontsize=14)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Lake dataset directory containing driving_log.csv")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "artifacts" / "automl-car-scheduled")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "resnet_reference_diagnosis" / "learning")
    args = parser.parse_args()
    data_file = args.data_dir / "driving_log.csv"
    curves, models = analyze(args.models_dir, data_file)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    manifest = {"csv_sha256": hashlib.sha256(data_file.read_bytes()).hexdigest(), "models": models}
    (args.output / "summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plot(curves, args.output / "learning_curves.png")
    for model in models:
        print(f"{model['model']}, epochs {model['exported_epoch']} -> {model['last_epoch']}, "
              f"validation objective {model['selected_objective']:.6f} -> {model['last_objective']:.6f}")


if __name__ == "__main__":
    main()
