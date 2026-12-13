"""Join the three-camera replay to Lake capture telemetry and plot the held-out bridge approach."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from car_diagnosis_common import RUNS


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, required=True, help="views.csv from diagnose_car_camera_recovery.py")
    parser.add_argument("--capture-segments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = read_rows(args.capture_segments)
    by_name = {item["center"]: item for item in metadata}
    if len(by_name) != len(metadata):
        raise ValueError("Expected a unique telemetry record per center image")
    replay = [r for r in read_rows(args.views) if Path(r["center_image"]).name.startswith("lake_")]
    rows = [{**r, **by_name[r["center_image"]]} for r in replay]
    if not rows:
        raise ValueError("No Lake camera rows matched the capture telemetry")
    args.output.mkdir(parents=True, exist_ok=True)
    def column(key):
        return np.array([float(row[key]) for row in rows])

    labels = column("steering")
    positions = column("offset_m")
    bridge = np.array([r["group"] == "bridge_03" for r in rows])
    parts = {"all_lake_test": np.ones(len(rows), dtype=bool), "bridge_03_run": bridge}
    for field in ("bridge", "post_bridge", "sharp_turn", "pre_turn_braking"):
        parts[field] = column(field) == 1
    # Fixed distance bands in metres. The recording contains offset magnitude only.
    parts["offset_lt_0.25m"] = positions < .25
    parts["offset_0.25_to_0.50m"] = (positions >= .25) & (positions < .50)
    parts["offset_ge_0.50m"] = positions >= .50
    parts["post_bridge_sharp_turn"] = parts["post_bridge"] & parts["sharp_turn"]
    with (args.output / "scene_metrics.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["group", "model", "rows", "mean_abs_steering", "mean_route_offset_m",
                         "max_route_offset_m", "center_mae", "center_bias", "mean_half_left_minus_right",
                         "both_move_correctly"])
        for group, mask in parts.items():
            if not np.any(mask):
                continue
            for model in RUNS:
                left, center, right = [column(f"{model}_{view}")[mask] for view in ("left", "center", "right")]
                residual = center - labels[mask]
                writer.writerow([group, model, mask.sum(), np.abs(labels[mask]).mean(), positions[mask].mean(),
                                 positions[mask].max(), np.abs(residual).mean(), residual.mean(),
                                 np.mean(left - right) / 2, np.mean((left > center) & (center > right))])

    if not bridge.any():
        raise ValueError("Expected the held-out bridge_03 capture")
    time = column("elapsed_s")[bridge]
    if np.any(np.diff(time) <= 0):
        raise ValueError("Bridge telemetry timestamps must increase")
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 8), constrained_layout=True)
    axes[0].plot(time, labels[bridge], label="Recorded", color="black", linewidth=2)
    colors = {"Paddle": "#c76b12", "ResNet18": "#027e79", "ResNet34": "#5549a6"}
    axes[1].axhline(.2, color="0.35", linestyle=":", label="Training target (+0.20)")
    for model, color in colors.items():
        axes[0].plot(time, column(f"{model}_center")[bridge], color=color, label=model, alpha=.85)
        response = .5 * (column(f"{model}_left") - column(f"{model}_right"))
        axes[1].plot(time, response[bridge], label=model, color=color)
    axes[2].plot(time, positions[bridge], color="#315c81", label="Recorded route offset")
    for ax in axes:
        ax.fill_between(time, 0, 1, where=parts["bridge"][bridge], transform=ax.get_xaxis_transform(),
                        color="#b4c1cc", alpha=.24)
        ax.grid(axis="y", alpha=.2)
        ax.legend(loc="upper right", fontsize=8, ncol=2)
    axes[0].set(title="Held-out Lake bridge run (bridge_03)  |  shaded region = on bridge", ylabel="Center steering")
    axes[1].set_ylabel("(Left - right) / 2")
    axes[2].set(ylabel="Route offset (m)", xlabel="Recorded time (s)")
    fig.savefig(args.output / "bridge_recovery.png", dpi=155)
    plt.close(fig)
    print(f"Telemetry joined to {len(rows)} Lake test rows, including {bridge.sum()} bridge_03 rows.")


if __name__ == "__main__":
    main()
