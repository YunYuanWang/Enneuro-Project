"""Replay real camera frames through the driving WebSocket and check the live Grad-CAM worker."""

from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from drive_car_simulator import HOST, ROOT, DriverModel, drive_session, event_packet


def read_frames(directory, start, count):
    with (directory / "driving_log.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    if start + count > len(rows):
        raise ValueError(f"Requested rows {start}..{start + count - 1} from a {len(rows)}-row dataset")
    frames = []
    for row in rows[start:start + count]:
        jpeg = (directory / row["center"].strip()).read_bytes()
        speed = float(row["speed"])
        frames.append((jpeg, speed, event_packet("telemetry", {
            "image": base64.b64encode(jpeg).decode("ascii"), "speed": str(speed),
        })))
    return frames


async def replay(model, frames, input_fps, worker=None, preview=None):
    async def handle(websocket):
        await drive_session(websocket, model, None, heatmap=worker)

    controls, latencies, snapshots = [], [], {}
    first_preview = None
    async with serve(handle, HOST, 0, compression=None, ping_interval=None) as server:
        port = server.sockets[0].getsockname()[1]
        async with connect(f"ws://{HOST}:{port}/socket.io/?EIO=4&transport=websocket", proxy=None) as client:
            hello = await client.recv()
            if hello[:1] != "0":
                raise ValueError(f"Unexpected simulator handshake: {hello[:64]}")
            session = json.loads(hello[1:])["sid"]
            # Make frame 1 an untimed warmup; the following frames are identical in both runs.
            for index, (_, _, packet) in enumerate([frames[0], *frames]):
                sent = perf_counter()
                await client.send(packet)
                reply = await asyncio.wait_for(client.recv(), timeout=60)
                elapsed = perf_counter() - sent
                if reply[:2] != "42":
                    raise ValueError(f"Invalid control packet: {reply[:64]}")
                event, values = json.loads(reply[2:])
                if event != "steer":
                    raise ValueError(f"Unexpected control event {event!r}")
                steering = float(values["steering_angle"])
                throttle = float(values["throttle"])
                if not (-1 <= steering <= 1 and 0 <= throttle <= 1):
                    raise ValueError(f"Invalid control values {values}")
                controls.append((steering, throttle))
                if index:
                    latencies.append(1000 * elapsed)
                if worker is not None:
                    metadata = preview.with_suffix(".json")
                    if index == 0:
                        # Hold this socket and a single frame steady so both files describe exactly this image.
                        async with asyncio.timeout(90):
                            while not metadata.is_file() or not preview.is_file():
                                if worker.error or not worker.ready:
                                    raise RuntimeError(worker.error or "Heatmap worker exited before the first frame")
                                await asyncio.sleep(0.02)
                        first_preview = preview.read_bytes()
                    info = json.loads(metadata.read_text(encoding="utf-8"))
                    n = info["frame_number"]
                    if info["session_id"] != session or not 1 <= n <= index + 1:
                        raise ValueError(f"Stale or unpaired heatmap: {info}")
                    recorded_speed = frames[max(n - 2, 0)][1]
                    if not np.allclose([info["steering"], info["speed"]], [controls[n-1][0], recorded_speed],
                                       rtol=0, atol=1e-6):
                        raise ValueError(f"Heatmap metadata disagrees with control frame {n}")
                    snapshots[n] = info
                await asyncio.sleep(max(0., 1. / input_fps - (perf_counter() - sent)))
    return np.array(controls), np.asarray(latencies), snapshots, first_preview


def timings(milliseconds):
    return {f"p{percentile}_ms": float(np.percentile(milliseconds, percentile)) for percentile in (50, 95)}


async def verify(args):
    from car_live_heatmap import LiveHeatmap
    from car_steering_cam import SteeringCAM

    frames = read_frames(args.data_dir, args.start_row, args.frames)
    model = DriverModel(args.model, device=args.device)
    baseline, off, _, _ = await replay(model, frames, args.input_fps)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        path = Path(tmp) / "latest.png"
        worker = LiveHeatmap(args.model, device=args.heatmap_device, direction="auto", fps=args.heatmap_fps,
                             view="overlay", preview_path=path)
        try:
            worker.start()
            async with asyncio.timeout(120):
                while not worker.ready:
                    if worker.error:
                        raise RuntimeError(worker.error)
                    await asyncio.sleep(0.05)
            live, on, samples, preview = await replay(model, frames, args.input_fps, worker, path)
            if worker.error or not worker.ready:
                raise RuntimeError(worker.error or "Heatmap worker exited during replay")
        finally:
            worker.close()
    np.testing.assert_allclose(live, baseline, atol=1e-6, rtol=0)
    if len(samples) < 2:
        raise ValueError("Worker only rendered the warmup frame; use a longer replay or a lower input frame rate")

    warmup_info = samples[1]
    cam = SteeringCAM(args.model, device=args.heatmap_device, direction="auto")
    expected, direction, evidence = cam.render(frames[0][0], float(live[0, 0]))
    with Image.open(BytesIO(preview)) as image:
        actual = np.array(image.convert("RGB"))
    with Image.open(BytesIO(frames[0][0])) as source:
        source_shape = (source.height, source.width, 3)
    if expected.shape != actual.shape or actual.shape != source_shape:
        raise ValueError(f"Image alignment differs: {expected.shape}, {actual.shape}")
    # Parallel numeric libraries may round a pixel by one intensity level.
    np.testing.assert_allclose(actual, expected, atol=1, rtol=0)
    if (direction, evidence) != (warmup_info["direction"], warmup_info["has_evidence"]):
        raise ValueError("Asynchronous and direct Grad-CAM direction/evidence disagree")
    if not any(info["has_evidence"] for info in samples.values()):
        raise ValueError("All sampled maps were empty; try a segment containing a turn")
    (args.output / "preview.png").write_bytes(preview)
    report = {
        "transport": "localhost WebSocket; recorded center camera, no Unity desktop",
        "checkpoint": str(args.model.resolve()), "epoch": model.epoch,
        "dataset": str(args.data_dir.resolve()), "start_csv_row": args.start_row, "timed_frames": args.frames,
        "driving_device": args.device, "heatmap_device": args.heatmap_device,
        "requested_input_fps": args.input_fps, "requested_heatmap_fps": args.heatmap_fps,
        "steering_max_absolute_difference": float(np.max(np.abs(live[:, 0] - baseline[:, 0]))),
        "throttle_max_absolute_difference": float(np.max(np.abs(live[:, 1] - baseline[:, 1]))),
        "control_round_trip_off": timings(off), "control_round_trip_on": timings(on),
        "observed_heatmap_frames": list(samples), "verified_preview": warmup_info,
        "preview_width_height": [actual.shape[1], actual.shape[0]],
        "preview_max_pixel_difference": int(np.max(np.abs(actual.astype(int) - expected.astype(int)))),
        "observed_heatmap_delay": timings([info["latency_ms"] for n, info in samples.items() if n > 1]),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Car Behavioral Cloning directory with driving_log.csv")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--heatmap-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/live_car_heatmap/verification")
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--input-fps", type=float, default=12.)
    parser.add_argument("--heatmap-fps", type=float, default=4.)
    args = parser.parse_args()
    if args.start_row < 0 or args.frames < 2 or not all(np.isfinite(rate) and rate > 0
                                                        for rate in (args.input_fps, args.heatmap_fps)):
        parser.error("Use a nonnegative start row, at least two frames, and positive finite rates")
    asyncio.run(verify(args))


if __name__ == "__main__":
    main()
