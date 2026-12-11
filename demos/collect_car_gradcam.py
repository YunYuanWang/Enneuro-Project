"""Collect left- and right-steering Grad-CAM maps from matched simulator frames."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from math import isclose, isfinite
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from drive_car_simulator import ROOT, DriverModel

matplotlib.use("Agg")
from matplotlib import pyplot as plt

sys.path.insert(0, str(ROOT / "code"))
from eneuro.agent.car_executor import preprocess_paddle_camera_image
from eneuro.base import Config, Tensor
from eneuro.explainability import GradCAM
from eneuro.nn.module import FrozenBackbone
from eneuro.nn.resnet18_regression import ResNet18Regressor
from eneuro.utils.serializer import Serializer


RUNS = (
    ("Paddle Lake", "paddle-lake-track-run-20261207-232438-645672"),
    ("ResNet34 transfer", "resnet34-transfer-run-20261207-232838-853943"),
    ("ResNet18 1205", "resnet18-run-20261205-225110-859029"),
    ("ResNet18 1206", "resnet18-run-20261206-155846-770216"),
    ("Paddle 1206", "paddle-run-20261206-155843-771669"),
    ("Paddle 1207", "paddle-run-20261207-112520-446100"),
)
SCENES = {"bridge": "Stone bridge", "fork": "Bridge exit / dirt fork", "right_turn": "Right turn"}
DIRECTIONS = {"left": -1, "right": 1}


def read_frames(data_dir: Path, selection: Path):
    with (data_dir / "driving_log.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source, skipinitialspace=True))
    seen_rows = set()
    frames = []
    for sample in json.loads(selection.read_text(encoding="utf-8")):
        index = sample["row"]
        if sample["scene"] not in SCENES or not 0 <= index < len(rows) or index in seen_rows:
            raise ValueError(f"Invalid frame selection: {sample}")
        seen_rows.add(index)
        row = rows[index]
        if row["center"] != sample["image"]:
            raise ValueError(f"Dataset row {index} no longer points to {sample['image']}")
        jpeg = (data_dir / row["center"]).read_bytes()
        bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot decode {row['center']}")
        frames.append({**sample, "label": float(row["steering"]), "speed_mph": float(row["speed"]),
                       "jpeg": jpeg, "bgr": bgr})
    if not frames:
        raise ValueError("The frame selection is empty")
    return frames


def attribution_model(driver, checkpoint):
    if driver.preprocess is preprocess_paddle_camera_image:
        # The simulator replaces ELU with a forward-only function. The package
        # decoder restores the equivalent native differentiable implementation.
        model = Serializer.load_model(checkpoint, device=driver.device)
        return model, model, model.l4, "l4 (conv3)", True
    model = driver.model
    frozen_backbone = getattr(model, "l0", None)
    if isinstance(frozen_backbone, FrozenBackbone):
        backbone = frozen_backbone.backbone

        def forward(x):
            # Keep the backbone parameters and test-mode statistics intact.
            # Invoke it directly here to record gradients inside the frozen stem.
            return model.l1(backbone(x))

        return model, forward, backbone.get_layer("layers.5.3.bn2"), "stage2.block4.bn2", False
    if isinstance(model, ResNet18Regressor):
        return model, model, model.layer2.layers[-1].bn2, "stage2.block2.bn2", False
    raise ValueError(f"No Grad-CAM target defined for {checkpoint}")


def collect_maps(frames, models_dir, device, runs=RUNS):
    maps, summaries, model_metadata = {}, [], []
    for name, run in runs:
        checkpoint = models_dir / run / "results" / "best_model.npz"
        driver = DriverModel(checkpoint, device=device)
        model, forward, target, target_name, road_crop = attribution_model(driver, checkpoint)
        run_key = "__".join(Path(run).parts)
        index = driver.target_names.index("steering")
        scale, mean = driver.scales[index], driver.means[index]
        # Two targets share the same location and semantics across all models.
        gradcams = {
            name: GradCAM(lambda x, sign=sign: forward(x) * sign, target)
            for name, sign in DIRECTIONS.items()
        }
        for frame in frames:
            pixels = driver.preprocess(frame["jpeg"], driver.image_size)[None, ...]
            deployed = driver.predict(frame["jpeg"])["steering"]
            with Config.test_mode(), Config.no_grad():
                output = forward(Tensor(pixels, device=device)).to("cpu").data
                steering = float(output[0, index]) * scale + mean
            if not isfinite(steering) or not isclose(steering, deployed, abs_tol=1e-5):
                raise ValueError(f"Grad-CAM forward disagrees with the simulator for {run} row {frame['row']}")

            keys = {}
            for direction, gradcam in gradcams.items():
                try:
                    with Config.test_mode():
                        cam = gradcam.generate(Tensor(pixels.copy(), device=device, requires_grad=True),
                                               class_idx=index)
                finally:
                    model.cleargrads()
                if cam.ndim != 2 or cam.size == 0 or not np.all(np.isfinite(cam)):
                    raise ValueError(f"Invalid heatmap for {run}, row {frame['row']}, direction {direction}")
                key = f"{run_key}__{frame['row']}__{direction}"
                maps[key] = cam
                keys[direction] = key
            summaries.append({"row": frame["row"], "run": run, "steering": steering, "maps": keys})
        model_metadata.append({"name": name, "run": run, "checkpoint": str(checkpoint), "epoch": driver.epoch,
                               "image_size": list(driver.image_size), "target_layer": target_name,
                               "road_crop": road_crop, "heatmap_size": list(cam.shape)})
        print(f"{name}: epoch {driver.epoch}, {len(frames)} frames, CAM {cam.shape}", flush=True)
    return maps, summaries, model_metadata


def overlay(bgr, heatmap, road_crop):
    height, width = bgr.shape[:2]
    top = height * 60 // 160 if road_crop else 0
    bottom = max(height * 135 // 160, top + 1) if road_crop else height
    intensity = cv2.resize(heatmap, (width, bottom - top), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap(np.uint8(np.clip(intensity, 0, 1) * 255), cv2.COLORMAP_INFERNO)
    opacity = (0.72 * intensity)[..., None]
    result = bgr.copy()
    result[top:bottom] = np.uint8((1 - opacity) * bgr[top:bottom] + opacity * color)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)


def render_scene(output_dir, frames, scene, direction, maps, results, models):
    fig, axes = plt.subplots(len(frames), len(models) + 1, squeeze=False,
                             figsize=(17, 1.82 * len(frames) + 1.45))
    fig.suptitle(f"{SCENES[scene]}  |  Evidence for steering {direction}", fontsize=18, y=0.984)
    for column, model in enumerate(models, start=1):
        height, width = model["heatmap_size"]
        axes[0, column].set_title(f"{model['name']} · epoch {model['epoch']}\nCAM {height} × {width}", fontsize=10)
    axes[0, 0].set_title("Original camera", fontsize=10)

    for row, frame in enumerate(frames):
        axes[row, 0].imshow(cv2.cvtColor(frame["bgr"], cv2.COLOR_BGR2RGB))
        axes[row, 0].set_xlabel(f"{frame['phase']}  |  row {frame['row']}\n"
                                f"Label {frame['label']:+.3f}  ·  {frame['speed_mph']:.1f} mph", fontsize=9)
        for col, model in enumerate(models, start=1):
            result = results[(frame["row"], model["run"])]
            heatmap = maps[result["maps"][direction]]
            axes[row, col].imshow(overlay(frame["bgr"], heatmap, model["road_crop"]))
            state = "\nNo positive evidence" if not np.any(heatmap) else ""
            axes[row, col].set_xlabel(f"Prediction {result['steering']:+.3f}{state}", fontsize=9)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(0.5, 0.012, "Bright areas support this steering direction. Each CAM is normalized separately. "
             "Paddle overlays cover its road crop.", ha="center", fontsize=10)
    fig.subplots_adjust(left=0.009, right=0.991, bottom=0.062, top=0.924, hspace=0.40, wspace=0.025)
    fig.savefig(output_dir / f"{scene}_{direction}.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with driving_log.csv and IMG")
    parser.add_argument("--samples", type=Path, required=True, help="JSON selection of zero-based CSV rows")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "artifacts" / "automl-car-scheduled")
    parser.add_argument("--model", nargs=2, action="append", metavar=("LABEL", "RUN_DIR"),
                        help="Choose a model by label and run directory. Repeat to compare models.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    runs = args.model or RUNS
    run_dirs = [Path(run) for _, run in runs]
    if len(set(run_dirs)) != len(run_dirs):
        parser.error("Choose each run directory once")

    frames = read_frames(args.data_dir, args.samples)
    maps, results, models = collect_maps(frames, args.models_dir, args.device, runs)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "heatmaps.npz", **maps)
    metadata = {"dataset": str(args.data_dir), "device": args.device,
                "scenes": SCENES, "direction_score_sign": DIRECTIONS,
                "frames": [{key: value for key, value in frame.items() if key not in {"bgr", "jpeg"}}
                           for frame in frames],
                "models": models, "predictions": results}
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    lookup = {(result["row"], result["run"]): result for result in results}
    for scene in SCENES:
        selected = [frame for frame in frames if frame["scene"] == scene]
        if selected:
            for direction in DIRECTIONS:
                render_scene(args.output, selected, scene, direction, maps, lookup, models)


if __name__ == "__main__":
    main()
