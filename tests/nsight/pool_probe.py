"""Compare the two existing RawModule max-pool paths at the vehicle ResNet stem shape."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rounds, args.iters, args.warmup) < 1:
        parser.error("rounds, iters and warmup must be positive")

    import cupy as cp
    from eneuro.base.cuda import dispatch

    # A 48 x 96 RGB image passes through the stem stride-2, 64-channel
    # convolution and ReLU before this 3x3, stride-2, zero-padded pooling.
    shape = (32, 64, 24, 48)
    pooled = (32, 64, 12, 24)
    rng = np.random.default_rng(42)
    x = cp.asarray(np.maximum(rng.standard_normal(shape, dtype=np.float32), 0))
    x[0, 0, :6, :6] = 0  # All-zero windows include a tie with padding.
    x[0, 1, 1:5, 1:5] = 8  # Equal positive maxima and overlapping windows.
    gy = cp.asarray(rng.standard_normal(pooled, dtype=np.float32))
    stream = cp.cuda.get_current_stream()
    dispatch.set_backend("rawmodule")
    thresholds = {"patches": dispatch._RAW_CUSTOM_ELEMENTWISE_MAX_SIZE, "direct": gy.size}
    if thresholds["patches"] >= gy.size:
        raise RuntimeError("The configured threshold already uses direct pooling for this input")

    def run_pair():
        y, indexes = dispatch.maxpool_forward(x, 3, stride=2, pad=1)
        dx = dispatch.maxpool_backward(gy, indexes, shape, 3, stride=2, pad=1)
        return y, indexes, dx

    outputs, raw_counts = {}, {}
    for mode, threshold in thresholds.items():
        with patch.object(dispatch, "_RAW_CUSTOM_ELEMENTWISE_MAX_SIZE", threshold):
            dispatch.launch_counts(reset=True)
            outputs[mode] = run_pair()
            raw_counts[mode] = dispatch.launch_counts()
            expected = ("im2col_f32", "col2im_f32") if mode == "patches" else ("pool_f32", "pool_bwd_f32")
            if any(raw_counts[mode].get(k) != 1 for k in expected):
                raise RuntimeError(f"Unexpected kernels for {mode}: {raw_counts[mode]}")
    y, idx, dx = outputs["direct"]
    y_ref, idx_ref, dx_ref = outputs["patches"]
    cp.testing.assert_array_equal(y, y_ref)
    cp.testing.assert_array_equal(idx, idx_ref)
    # Atomic additions of overlapping gradients can be reordered.
    cp.testing.assert_allclose(dx, dx_ref, rtol=2e-6, atol=1e-6)
    dx_max_abs = float(cp.max(cp.abs(dx - dx_ref)).get())
    for mode, threshold in thresholds.items():
        with patch.object(dispatch, "_RAW_CUSTOM_ELEMENTWISE_MAX_SIZE", threshold):
            for _ in range(args.warmup):
                run_pair()
            stream.synchronize()

    measurements = {mode: [] for mode in thresholds}
    start, end = cp.cuda.Event(), cp.cuda.Event()
    modes = list(thresholds)
    for iteration in range(args.rounds):
        for mode in modes if iteration % 2 == 0 else reversed(modes):
            with patch.object(dispatch, "_RAW_CUSTOM_ELEMENTWISE_MAX_SIZE", thresholds[mode]):
                wall = perf_counter()
                start.record(stream)
                for _ in range(args.iters):
                    run_pair()
                end.record(stream)
                end.synchronize()
                wall = (perf_counter() - wall) * 1000
                measurements[mode].append({"stream_ms_per_pair": cp.cuda.get_elapsed_time(start, end) / args.iters,
                                           "wall_ms_per_pair": wall / args.iters})
    summary = {mode: {k: median(v[k] for v in rounds) for k in rounds[0]}
               for mode, rounds in measurements.items()}
    window_bytes = int(gy.size * 9 * x.itemsize)
    result = {
        "gpu": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
        "shape": shape, "output_shape": pooled, "kernel": 3, "stride": 2, "pad": 1, "input_layout": "NCHW contiguous",
        "dtype": "float32", "seed": 42, "warmup": args.warmup, "iterations_per_round": args.iters,
        "forward_and_indices_exact": True, "max_abs_dx_delta": dx_max_abs,
        "rawmodule_kernel_counts_per_pair": raw_counts,
        "derived_window_buffer_bytes_forward": {"patches": window_bytes, "direct": 0},
        "derived_window_buffer_bytes_backward": {"patches": window_bytes, "direct": 0},
        "samples": measurements, "medians": summary,
        "wall_speedup": summary["patches"]["wall_ms_per_pair"] / summary["direct"]["wall_ms_per_pair"],
    }
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
