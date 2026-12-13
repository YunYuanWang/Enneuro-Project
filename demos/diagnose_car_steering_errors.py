"""Replay the three Lake checkpoints on matched, unaugmented center-camera frames."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from car_diagnosis_common import RUNS, predict_steering
from drive_car_simulator import ROOT, DriverModel


def source_name(image):
    name = Path(image).name
    if name.startswith("center_"):
        return "original_" + name.split("_")[1]
    if name.startswith("lake_"):
        return "_".join(name.split("_")[:2])
    raise ValueError(f"Unknown recording source in {image}")


def load_frames(data_dir, reports, train_sample, seed):
    csv_file = data_dir / "driving_log.csv"
    with csv_file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    ranges = {}
    for name, report in reports.items():
        protocol = report["protocol"]
        splits = protocol["splits"]
        model_ranges = {k: v["csv_row_ranges_inclusive"] for k, v in splits.items()}
        for split, blocks in model_ranges.items():
            n = sum(last - first + 1 for first, last in blocks)
            if n != splits[split]["center_images"] or n != splits[split]["driving_rows"]:
                raise ValueError(f"{name} has inconsistent {split} row counts")
        if ranges and ranges != model_ranges:
            raise ValueError(f"{name} uses a different set of rows")
        ranges = model_ranges

    rng = np.random.default_rng(seed)
    frames = []
    seen = set()
    for split, blocks in ranges.items():
        ids = [i for first, last in blocks for i in range(first, last + 1)]
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f"Overlapping {split} ranges")
        seen.update(ids)
        selected = None
        if split == "train" and 0 < train_sample < len(ids):
            selected = set(rng.choice(ids, size=train_sample, replace=False))
        for first, last in blocks:
            for i in range(first, last + 1):
                if selected is not None and i not in selected:
                    continue
                row = rows[i]
                frames.append(dict(row=i, split=split, block=f"{first}-{last}", source=source_name(row["center"]),
                                   image=row["center"], steering=float(row["steering"])))
    if max(seen) != len(rows) - 1:
        raise ValueError("CSV row count differs from the archived Lake protocol.")
    return frames, ranges


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def save_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def exact_image_overlap(frames, data_dir):
    hashes = {split: [] for split in ("train", "validation", "test")}
    for f in frames:
        hashes[f["split"]].append(hashlib.sha256((data_dir / f["image"]).read_bytes()).digest())
    train = set(hashes["train"])
    return {split: {"frames": len(values), "distinct_jpeg_sha256": len(set(values)),
                    "frames_with_train_jpeg_sha256": sum(v in train for v in values)}
            for split, values in hashes.items() if split != "train"}


def evaluate(frames, reports, args):
    inventory = {}
    for name, run in RUNS.items():
        checkpoint = args.models_dir / run / "results/best_model.npz"
        driver = DriverModel(checkpoint, device=args.device)
        selected_epoch = reports[name]["outer_test"]["selected_epoch"]
        if driver.epoch != selected_epoch:
            raise ValueError(f"{name} archive epoch {driver.epoch} differs from report epoch {selected_epoch}")
        print(f"{name} epoch {driver.epoch}, {len(frames)} center frames", flush=True)
        for start in range(0, len(frames), args.batch_size):
            batch = frames[start:start + args.batch_size]
            images = [(args.data_dir / f["image"]).read_bytes() for f in batch]
            predictions = predict_steering(driver, images)
            if start == 0:
                np.testing.assert_allclose(predictions[0], driver.predict(images[0])["steering"], atol=2e-5, rtol=1e-4)
            for f, value in zip(batch, predictions, strict=True):
                f[name] = float(value)
            if start and start % (args.batch_size * 128) == 0:
                print(f"{name} {start}/{len(frames)}", flush=True)
        inventory[name] = {"run": run, "epoch": driver.epoch, "archive_sha256": digest(checkpoint)}
        del driver
    return inventory


def slices(split_frames):
    y = np.array([f["steering"] for f in split_frames])
    yield "all", "all", np.ones(len(y), dtype=bool)
    for k in ("block", "source"):
        values = np.array([f[k] for f in split_frames])
        for value in np.unique(values):
            yield k, value, values == value
    for label, mask in (("exact_zero", y == 0), ("near_straight", np.abs(y) < 0.1),
                        ("left", y <= -0.1), ("right", y >= 0.1),
                        ("strong_left", y <= -0.25), ("strong_right", y >= 0.25),
                        ("extreme_left", y <= -0.50), ("extreme_right", y >= 0.50)):
        if mask.any():
            yield "direction", label, mask


def paired_test_intervals(frames, y, p):
    """Paired circular moving-block resampling within each reported contiguous test interval."""
    blocks = np.array([f["block"] for f in frames])
    rng = np.random.default_rng(42)
    estimates = np.zeros((2000, 2))
    # Preserve the number of observations in each historical interval and the pairing of the models.
    delta = ((p[:, 1:] - y[:, None]) ** 2 - (p[:, 0] - y)[:, None] ** 2)
    for block in np.unique(blocks):
        values = delta[blocks == block]
        length = min(32, len(values))
        n_windows = (len(values) + length - 1) // length
        for i in range(len(estimates)):
            starts = rng.integers(len(values), size=n_windows)
            positions = (starts[:, None] + np.arange(length)) % len(values)
            estimates[i] += values[positions.ravel()[:len(values)]].sum(axis=0)
    ci = np.quantile(estimates / len(frames), [0.025, 0.975], axis=0).T
    return {name: {"delta_mse": float(mean), "conditional_95pct": bounds.tolist()}
            for name, mean, bounds in zip(list(RUNS)[1:], delta.mean(axis=0), ci, strict=True)}


def plot_test_predictions(frames, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm

    test = [f for f in frames if f["split"] == "test"]
    values = np.array([[f["steering"], *(f[name] for name in RUNS)] for f in test], dtype=float)
    limit = np.ceil(np.abs(values).max() * 10) / 10
    edges = np.linspace(-limit, limit, 21)
    sources = np.array([f["source"].startswith("lake_") for f in test])
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.3), sharex=True, sharey=True, layout="constrained")
    plots = []
    for row, (lake, label) in enumerate(((False, "Original recording"), (True, "Lake recordings"))):
        data = values[sources == lake]
        target = data[:, 0]
        for col, name in enumerate(RUNS):
            ax = axes[row, col]
            pred = data[:, col + 1]
            plots.append(ax.hexbin(target, pred, gridsize=33, mincnt=1, cmap="Blues",
                                   extent=(-limit, limit, -limit, limit)))
            ax.plot([-limit, limit], [-limit, limit], "--", color="#777777", linewidth=0.9)
            xmed, ymed = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                mask = (target >= lo) & ((target < hi) | ((hi == edges[-1]) & (target == hi)))
                if mask.sum() >= 10:
                    xmed.append(np.median(target[mask]))
                    ymed.append(np.median(pred[mask]))
            ax.plot(xmed, ymed, ".-", color="#c15527", linewidth=1.3, markersize=4)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
            if row == 0:
                ax.set_title(name)
            if col == 0:
                ax.set_ylabel(f"{label} (n={len(data)})\nPredicted steering")
            if row == 1:
                ax.set_xlabel("Recorded steering")
    norm = LogNorm(vmin=1, vmax=max(plot.get_array().max() for plot in plots))
    for plot in plots:
        plot.set_norm(norm)
    fig.colorbar(plots[-1], ax=axes, shrink=0.72, label="Test frames per hexagon")
    fig.suptitle("Held-out center frames · dashed line = exact prediction\n"
                 "Orange = bin medians (at least 10 frames per recorded-steering bin)", fontsize=12)
    fig.savefig(output / "test_calibration.png", dpi=150)
    plt.close(fig)


def standardized_gaps(frames):
    """Reweight train errors to each held-out source / turn-bin mix on common support."""
    cells = {}
    for f in frames:
        label = f["steering"]
        if abs(label) < 0.1:
            direction = "near_straight"
        else:
            direction = ("strong_" if abs(label) >= 0.25 else "") + ("left" if label < 0 else "right")
        key = (f["source"], direction)
        cells.setdefault(f["split"], {}).setdefault(key, []).append([f[name] - label for name in RUNS])
    records = []
    train = cells["train"]
    for split in ("validation", "test"):
        held_out = cells[split]
        supported = sorted(train.keys() & held_out.keys())
        counts = np.array([len(held_out[k]) for k in supported])
        train_mse = np.array([np.mean(np.square(train[k]), axis=0) for k in supported])
        held_mse = np.array([np.mean(np.square(held_out[k]), axis=0) for k in supported])
        matched_train = np.average(train_mse, axis=0, weights=counts)
        matched_holdout = np.average(held_mse, axis=0, weights=counts)
        total = sum(map(len, held_out.values()))
        for i, name in enumerate(RUNS):
            records.append(dict(split=split, model=name, heldout_n=int(counts.sum()), all_heldout_n=total,
                                cells_with_train_and_heldout=len(supported),
                                min_training_cell_n=min(len(train[k]) for k in supported),
                                standardized_train_mse=matched_train[i], heldout_mse_on_support=matched_holdout[i],
                                heldout_minus_standardized_train_mse=matched_holdout[i] - matched_train[i]))
    return records


def summarize(frames, reports, output):
    metrics, paired, comparisons = [], [], {}
    for split in ("train", "validation", "test"):
        group = [f for f in frames if f["split"] == split]
        y = np.array([f["steering"] for f in group])
        predictions = np.array([[f[name] for name in RUNS] for f in group])
        for dimension, label, mask in slices(group):
            target = y[mask]
            ref_error = predictions[mask, 0] - target
            for i, name in enumerate([*RUNS, "Zero"]):
                prediction = np.zeros_like(target) if name == "Zero" else predictions[mask, i]
                error = prediction - target
                target_variance = np.var(target)
                slope = (float(np.mean((target - target.mean()) * (prediction - prediction.mean())) / target_variance)
                         if target_variance > 1e-12 else None)
                record = dict(split=split, grouping=dimension, group=label, n=len(target), model=name)
                turn = np.abs(target) >= 0.1
                weights = 1 + 2 * turn
                metrics.append({**record, "mse": np.mean(error ** 2), "mae": np.mean(abs(error)),
                                "weighted_mse": np.average(error ** 2, weights=weights), "bias": error.mean(),
                                "mean_prediction": prediction.mean(), "mean_label": target.mean(),
                                "prediction_on_label_slope": slope,
                                "prediction_on_label_intercept": prediction.mean() - slope * target.mean()
                                if slope is not None else None,
                                "turn_correct_sign_rate": (np.sign(target[turn]) == np.sign(prediction[turn])).mean()
                                if turn.any() else None})
                if name in ("ResNet18", "ResNet34"):
                    delta = error ** 2 - ref_error ** 2
                    paired.append({**record, "delta_mse_vs_paddle": delta.mean(),
                                   "delta_mae_vs_paddle": np.mean(abs(error) - abs(ref_error)),
                                   "fraction_lower_abs_error": np.mean(abs(error) < abs(ref_error)),
                                   "contribution_to_split_delta_mse": delta.sum() / len(y)})
        if split == "test":
            comparisons["test_paired_moving_block_bootstrap"] = paired_test_intervals(group, y, predictions)
            comparisons["archived_test_mse_check"] = {}
            for i, name in enumerate(RUNS):
                expected = reports[name]["outer_test"]["test_steering_mse"]
                measured = float(np.mean((predictions[:, i] - y) ** 2))
                comparisons["archived_test_mse_check"][name] = {"archived": expected, "replayed": measured,
                                                                "absolute_delta": abs(expected - measured)}
                np.testing.assert_allclose(measured, expected, rtol=1e-4, atol=1e-7,
                                           err_msg=f"{name} center replay disagrees with the archived test MSE")
    save_csv(output / "error_slices.csv", metrics)
    save_csv(output / "paired_differences.csv", paired)
    save_csv(output / "standardized_gaps.csv", standardized_gaps(frames))
    plot_test_predictions(frames, output)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Merged Lake driving_log.csv and IMG directory")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "artifacts/automl-car-scheduled")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/resnet_reference_diagnosis/predictions")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-sample", type=int, default=0, help="Uniform draw without replacement; 0 = all train rows")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.train_sample < 0:
        parser.error("--batch-size must be positive and --train-sample non-negative")
    reports = {name: json.loads((args.models_dir / run / "results/report.json").read_text(encoding="utf-8"))
               for name, run in RUNS.items()}
    frames, ranges = load_frames(args.data_dir, reports, args.train_sample, args.seed)
    args.output.mkdir(exist_ok=True, parents=True)
    inventory = evaluate(frames, reports, args)
    save_csv(args.output / "center_predictions.csv", frames)
    analysis = summarize(frames, reports, args.output)
    result = dict(data_dir=str(args.data_dir.resolve()), csv_sha256=digest(args.data_dir / "driving_log.csv"),
                  models=inventory, device=args.device, batch_size=args.batch_size, seed=args.seed,
                  train_sample=args.train_sample, counts=dict(Counter(f["split"] for f in frames)), ranges=ranges,
                  direction_threshold=0.1, strong_turn_threshold=0.25, extreme_turn_threshold=0.5, turn_weight=3,
                  exact_jpeg_overlap=exact_image_overlap(frames, args.data_dir),
                  bootstrap="2000 paired circular resamples, 32 consecutive rows, stratified by the 3 fixed test blocks; conditional on these recordings and checkpoints.",
                  **analysis)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()
