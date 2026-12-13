"""Compare steering Grad-CAM with original-image perturbations on matched test frames."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize

from collect_car_gradcam import ROOT, collect_maps, overlay, read_frames
from drive_car_simulator import DriverModel


RUNS = (
    ("Paddle reference", "paddle-lake-track-run-20261207-232438-645672"),
    ("ResNet18", "resnet18/run-20261208-131051-106505"),
    ("ResNet34", "resnet34/run-20261208-114144-210711"),
)
# Equal-area tiles start at y=10. Three rows lie wholly within the Paddle
# crop and three wholly outside it. The top ten pixels are not perturbed.
Y_EDGES = (10, 35, 60, 85, 110, 135, 160)
X_EDGES = (0, 80, 160, 240, 320)
ROAD = np.array([False, False, True, True, True, False])
SCENES = ("bridge", "fork", "right_turn")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def verify_test_rows(frames, models_dir):
    for _, run in RUNS:
        report = json.loads((models_dir / run / "results/report.json").read_text(encoding="utf-8"))
        splits = report["protocol"]["splits"]
        for frame in frames:
            memberships = [name for name, split in splits.items()
                           if any(lo <= frame["row"] <= hi for lo, hi in split["csv_row_ranges_inclusive"])]
            if memberships != ["test"]:
                raise ValueError(f"{run} row {frame['row']} has split memberships {memberships}")


def masked_inputs(driver, frame):
    bgr = frame["bgr"]
    if bgr.shape[:2] != (160, 320):
        raise ValueError("This experiment uses the original 160 × 320 simulator camera coordinates")

    def preprocess(bgr_image):
        ok, encoded = cv2.imencode(".png", bgr_image)
        if not ok:
            raise ValueError("Cannot encode masked frame")
        return driver.preprocess(encoded.tobytes(), driver.image_size)

    inputs = [driver.preprocess(frame["jpeg"], driver.image_size)]
    clean = preprocess(bgr)
    np.testing.assert_array_equal(clean, inputs[0])
    inside, outside = bgr.copy(), bgr.copy()
    for row, (top, bottom) in enumerate(zip(Y_EDGES, Y_EDGES[1:])):
        for left, right in zip(X_EDGES, X_EDGES[1:]):
            tile = np.s_[top:bottom, left:right]
            fill = np.rint(bgr[tile].mean(axis=(0, 1))).astype(np.uint8)
            edited = bgr.copy()
            edited[tile] = fill
            inputs.append(preprocess(edited))
            joint = inside if ROAD[row] else outside
            joint[tile] = fill
    inputs.extend([preprocess(inside), preprocess(outside)])
    return np.stack(inputs)


def predict_batch(driver, inputs, batch_size):
    predictions = []
    index = driver.target_names.index("steering")
    with driver.config.no_grad(), driver.config.test_mode():
        for batch in range(0, len(inputs), batch_size):
            tensor = driver.tensor(inputs[batch:batch + batch_size], device=driver.device)
            values = driver.model(tensor).to("cpu").data[:, index]
            predictions.extend(values.astype(float) * driver.scales[index] + driver.means[index])
    if not np.isfinite(predictions).all():
        raise ValueError("Encountered non-finite steering output")
    return np.asarray(predictions)


def map_outside_fraction(cam, cropped):
    # Map the normalized heatmap onto the same source-pixel grid as the mask.
    full = np.zeros((160, 320), dtype=np.float64)
    band = full[60:135] if cropped else full
    band[:] = cv2.resize(cam, (band.shape[1], band.shape[0]), interpolation=cv2.INTER_LINEAR)
    total = full.sum()
    if total == 0:
        return None
    return float((full[:60].sum() + full[135:].sum()) / total)


def collect_occlusions(frames, models, models_dir, device, batch_size, maps, cam_lookup):
    measurements, tiles = [], []
    for model in models:
        run = model["run"]
        driver = DriverModel(models_dir / run / "results/best_model.npz", device=device)
        for frame in frames:
            result = cam_lookup[run, frame["row"]]
            predictions = predict_batch(driver, masked_inputs(driver, frame), batch_size)
            clean = predictions[0]
            np.testing.assert_allclose(clean, result["steering"], rtol=0, atol=2e-5)
            changes = (predictions[1:-2] - clean).reshape(6, 4)
            if model["road_crop"] and np.max(np.abs(changes[~ROAD])) > 2e-5:
                raise ValueError("A tile outside the Paddle crop changed its output")
            common = {"model": model["name"], "scene": frame["scene"], "source": frame["source"],
                      "row": frame["row"], "image": frame["image"], "split": "test"}
            fractions = {f"{direction}_cam_outside": map_outside_fraction(maps[key], model["road_crop"])
                         for direction, key in result["maps"].items()}
            measurements.append({
                **common, "label": frame["label"], "steering": clean,
                "mean_abs_delta_inside": float(np.abs(changes[ROAD]).mean()),
                "mean_abs_delta_outside": float(np.abs(changes[~ROAD]).mean()),
                "steering_mask_all_inside": predictions[-2], "steering_mask_all_outside": predictions[-1],
                **fractions,
            })
            for (r, c), delta in np.ndenumerate(changes):
                tiles.append({**common, "tile_y": Y_EDGES[r], "tile_x": X_EDGES[c],
                              "inside_crop": bool(ROAD[r]), "masked_minus_clean": float(delta)})
        print(f"{model['name']} completed {len(frames)} paired mask experiments", flush=True)
    return measurements, tiles


def summarize(rows, models):
    summaries = []
    for model in models:
        for scene in ("all", *SCENES):
            group = [r for r in rows if r["model"] == model["name"] and (scene == "all" or r["scene"] == scene)]
            if not group:
                continue
            labels = np.asarray([r["label"] for r in group])
            clean = np.asarray([r["steering"] for r in group])
            data = {"model": model["name"], "scene": scene, "frames": len(group),
                    "clean_mae": float(np.abs(clean - labels).mean())}
            for region in ("inside", "outside"):
                field = f"mean_abs_delta_{region}"
                data[field] = float(np.mean([r[field] for r in group]))
                joint = np.asarray([r[f"steering_mask_all_{region}"] for r in group])
                data[f"joint_mask_{region}_mae"] = float(np.abs(joint - labels).mean())
                data[f"joint_mask_{region}_mean_abs_delta"] = float(np.abs(joint - clean).mean())
            for direction in ("left", "right"):
                field = f"{direction}_cam_outside"
                values = [r[field] for r in group if r[field] is not None]
                data[field] = float(np.mean(values)) if values else None
                data[f"{direction}_nonempty_cams"] = len(values)
            summaries.append(data)
    return summaries


def figures(frames, models, maps, cam_lookup, tiles, output):
    # First bridge frame with smallest |label|; strongest expert turn of each sign.
    examples = []
    for scene in SCENES:
        candidates = [f for f in frames if f["scene"] == scene]
        if candidates:
            choose = min if scene == "bridge" else max
            examples.append(choose(candidates, key=lambda f: abs(f["label"])))
    results = {}
    for item in tiles:
        key = (item["model"], item["row"])
        if key not in results:
            results[key] = np.zeros((6, 4))
        r = Y_EDGES.index(item["tile_y"])
        c = X_EDGES.index(item["tile_x"])
        results[key][r, c] = abs(item["masked_minus_clean"])
    norm = Normalize(0, max(max(g.ravel()) for g in results.values()))
    for kind in ("gradcam", "occlusion"):
        fig, axes = plt.subplots(len(examples), len(models) + 1, figsize=(12, 2.05 * len(examples) + 1),
                                 squeeze=False, layout="constrained")
        for row, frame in enumerate(examples):
            axes[row, 0].imshow(cv2.cvtColor(frame["bgr"], cv2.COLOR_BGR2RGB))
            show_direction = "left" if frame["scene"] == "fork" else "right"
            axes[row, 0].set_xlabel(f"{frame['scene'].replace('_',' ')} | row {frame['row']}\n"
                                    f"label {frame['label']:+.3f}")
            for col, model in enumerate(models, start=1):
                ax = axes[row, col]
                pred = cam_lookup[model["run"], frame["row"]]
                if kind == "gradcam":
                    cam = maps[pred["maps"][show_direction]]
                    ax.imshow(overlay(frame["bgr"], cam, model["road_crop"]))
                    caption = f"{show_direction} score" if np.any(cam) else f"empty {show_direction} map"
                else:
                    grid = results[model["name"], frame["row"]]
                    ax.set_facecolor("#c9c9c9")
                    img = ax.imshow(grid, extent=(0, 320, 160, 10), origin="upper",
                                    aspect="equal", interpolation="nearest", cmap="magma", norm=norm)
                    ax.set_ylim(160, 0)
                    ax.hlines([60, 135], 0, 320, colors="#53c1bd", linewidth=0.65)
                    caption = f"max |change| {grid.max():.3f}"
                ax.set_xlabel(f"prediction {pred['steering']:+.3f} | {caption}", fontsize=9)
        for ax, label in zip(axes[0], ["Camera", *(m["name"] for m in models)]):
            ax.set_title(label)
        for ax in axes.flat:
            ax.set(xticks=[], yticks=[])
        if kind == "occlusion":
            fig.suptitle("Steering change after replacing one tile with its mean color")
            fig.colorbar(img, ax=axes[:, 1:], shrink=0.8, label="Absolute steering change")
        else:
            fig.suptitle("Directional Grad-CAM | each map normalized separately")
        fig.savefig(output / f"{kind}_cases.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Lake-track directory with driving_log.csv")
    parser.add_argument("--samples", type=Path, default=ROOT / "demos/fixtures/lake_heatmap_cases.json")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "artifacts/automl-car-scheduled")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    frames = read_frames(args.data_dir, args.samples)
    verify_test_rows(frames, args.models_dir)
    maps, predictions, models = collect_maps(frames, args.models_dir, args.device, RUNS)
    lookup = {(r["run"], r["row"]): r for r in predictions}
    rows, tiles = collect_occlusions(frames, models, args.models_dir, args.device, args.batch_size, maps, lookup)
    summaries = summarize(rows, models)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "frame_measures.csv", rows)
    write_csv(args.output / "tile_perturbations.csv", tiles)
    write_csv(args.output / "spatial_summary.csv", summaries)
    np.savez_compressed(args.output / "gradcam_maps.npz", **maps)
    manifest = {"dataset": str(args.data_dir.resolve()), "models": models, "predictions": predictions,
                "device": args.device, "samples": str(args.samples.resolve()), "batch_size": args.batch_size,
                "road_y_range_half_open": [60, 135], "tile_x_edges": X_EDGES, "tile_y_edges": Y_EDGES,
                "mask": "Rounded per-channel mean of the corresponding original-image tile, encoded losslessly"}
    (args.output / "spatial_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    figures(frames, models, maps, lookup, tiles, args.output)


if __name__ == "__main__":
    main()
