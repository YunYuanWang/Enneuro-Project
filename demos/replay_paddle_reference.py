"""Evaluate upstream Paddle steering checkpoints on the project's center-camera test rows."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True, help="Upstream car-behavioral-cloning-paddle checkout")
    parser.add_argument("--split-report", type=Path, required=True, help="Lake final-fit report.json")
    parser.add_argument("--checkpoint", type=Path, action="append", required=True,
                        help="Local .pdparams checkpoint (repeat for multiple weights)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
    args = parser.parse_args()
    if args.batch_size < 1 or len({p.stem for p in args.checkpoint}) != len(args.checkpoint):
        parser.error("Batch size must be positive and checkpoint names must be unique")

    sys.path.insert(0, str(args.reference_dir.resolve()))
    import paddle
    from car.model import build_model
    from car.utils import preprocess

    paddle.set_device(args.device)
    report = json.loads(args.split_report.read_text(encoding="utf-8"))
    data_file = args.data_dir / "driving_log.csv"
    with data_file.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source, skipinitialspace=True))
    split = report["protocol"]["splits"]["test"]
    samples = []
    blocks = split["csv_row_ranges_inclusive"]
    for start, end in blocks:
        if not 0 <= start <= end < len(rows):
            raise ValueError(f"Invalid dataset range {start}..{end}")
        for index in range(start, end + 1):
            row = rows[index]
            samples.append(dict(row=index, block=f"{start}:{end}", center=row["center"].strip(),
                                steering=float(row["steering"])))
    if len(samples) != split["center_images"] or len({r["row"] for r in samples}) != len(samples):
        raise ValueError("Rows disagree with reported test protocol")

    models = {}
    manifest = {"checkpoints": {}, "rows": len(samples), "blocks": blocks, "device": args.device,
                "paddle_version": paddle.__version__, "dataset": str(args.data_dir),
                "csv_sha256": hashlib.sha256(data_file.read_bytes()).hexdigest(),
                "split_report": str(args.split_report), "reference": str(args.reference_dir),
                "reference_source_sha256": {str(p): hashlib.sha256((args.reference_dir / p).read_bytes()).hexdigest()
                                            for p in ("car/model.py", "car/utils.py", "drive.py")}}
    for path in args.checkpoint:
        model = build_model()
        state = paddle.load(str(path))
        # Older Paddle exports also carry parameter-name metadata.
        for name, param in model.state_dict().items():
            if name not in state or tuple(param.shape) != tuple(state[name].shape):
                raise ValueError(f"Missing or incompatible parameter {name} in {path}")
        model.set_state_dict(state)
        model.eval()
        models[path.stem] = model
        manifest["checkpoints"][path.stem] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    with paddle.no_grad():
        for start in range(0, len(samples), args.batch_size):
            chunk = samples[start:start + args.batch_size]
            frames = []
            for item in chunk:
                with Image.open(args.data_dir / item["center"]) as image:
                    frames.append(preprocess(np.asarray(image.convert("RGB"))))
            inputs = paddle.to_tensor(np.stack(frames).astype(np.float32) / 127.5 - 1.0)
            for name, model in models.items():
                outputs = model(inputs).numpy().reshape(-1)
                if len(outputs) != len(chunk) or not np.isfinite(outputs).all():
                    raise ValueError(f"Invalid steering outputs from {name}")
                for item, prediction in zip(chunk, outputs):
                    item[name] = float(prediction)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    scores = []
    for label in ["all"] + [f"{start}:{end}" for start, end in blocks]:
        selected = [s for s in samples if label == "all" or s["block"] == label]
        y = np.array([s["steering"] for s in selected])
        for name in models:
            errors = np.array([s[name] for s in selected]) - y
            scores.append(dict(model=name, block=label, n=len(y), mse=float(np.mean(errors**2)),
                               mae=float(np.mean(np.abs(errors))), bias=float(np.mean(errors))))
    manifest["scores"] = scores
    (args.output / "summary.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for score in scores:
        print(score)


if __name__ == "__main__":
    main()
