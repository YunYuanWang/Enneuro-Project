"""Compare CUDA fusion on identical vehicle training batches, with optional Nsight counts."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from car_workload import DEFAULT_DATA
from systems_analysis import analyze_systems


HERE = Path(__file__).resolve().parent
MODES = {"original": ["--unfused"], "adam_only": ["--unfused-transforms"], "fused": []}


def workload(args, mode, steps, output):
    return [
        sys.executable, str(HERE / "car_workload.py"), "--data-dir", str(args.data_dir),
        "--backend", "rawmodule", "--batch-size", str(args.batch_size),
        "--warmup-steps", str(args.warmup_steps), "--steps", str(steps),
        "--optimizer", "adam", "--seed", str(args.seed), "--result", str(output),
        *MODES[mode],
    ]


def read_result(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_inputs(results):
    for field in ("initial_weights_sha256", "warmup_sample_sha256", "measured_sample_sha256"):
        if len({run[field] for run in results}) != 1:
            raise ValueError(f"The compared runs have different {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, help="New directory for timings and traces")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nsight", action="store_true", help="Also count actual GPU kernels in separate runs")
    parser.add_argument("--trace-steps", type=int, default=2)
    args = parser.parse_args()
    if min(args.steps, args.rounds, args.warmup_steps, args.batch_size, args.trace_steps) < 1:
        parser.error("Round, step and batch counts must be positive")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = (args.out_dir or HERE / "results" / f"fusion_{stamp}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("CUPY_CACHE_DIR", str(output / ".cupy-cache"))
    runs = {mode: [] for mode in MODES}
    modes = list(MODES)
    for iteration in range(args.rounds):
        # Rotate which variant goes first to spread warm-cache and clock effects.
        offset = iteration % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            path = output / f"{mode}_{iteration + 1}.json"
            print(f"Timing {mode}, round {iteration + 1}", flush=True)
            subprocess.run(workload(args, mode, args.steps, path) + ["--no-nvtx"], check=True)
            runs[mode].append(read_result(path))

    check_inputs([run for series in runs.values() for run in series])
    summary = {}
    for mode, series in runs.items():
        times = [run["ms_per_step"] for run in series]
        step_ms = median(times)
        loss_delta = max(abs(x - y) for run, ref in zip(series, runs["original"])
                         for x, y in zip(run["losses"], ref["losses"]))
        summary[mode] = {
            "round_mean_ms_per_step": times, "median_ms_per_step": step_ms,
            "samples_per_second": args.batch_size * 1000 / step_ms,
            "max_abs_loss_delta_vs_original": loss_delta,
        }
    if args.nsight:
        sys.path.insert(0, str(HERE.parents[1] / "code"))
        from eneuro.profiling.nsight import discover_nsight

        nsys = discover_nsight()["nsys"]
        if not nsys:
            raise RuntimeError("Install Nsight Systems to collect kernel counts")
        traced = []
        for mode in modes:
            directory = output / f"trace_{mode}"
            directory.mkdir()
            prefix = directory / "systems"
            result = directory / "workload.json"
            print(f"Counting {mode} kernels in {args.trace_steps} measured steps", flush=True)
            subprocess.run([nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                            "--export=sqlite", f"--output={prefix}",
                            *workload(args, mode, args.trace_steps, result)], check=True)
            stats = analyze_systems(prefix.with_suffix(".sqlite"), directory, batch_size=args.batch_size)
            if stats["steps"] != args.trace_steps:
                raise ValueError("Incomplete measured region in Nsight trace")
            summary[mode]["kernels_per_step"] = stats["kernel_count"] / stats["steps"]
            traced.append(read_result(result))
        check_inputs(traced)

    report = {"gpu": runs["original"][0]["gpu"], "data_dir": str(args.data_dir.resolve()),
              "backend": "rawmodule", "batch_size": args.batch_size, "seed": args.seed,
              "warmup_steps": args.warmup_steps, "steps_per_round": args.steps,
              "trace_steps": args.trace_steps if args.nsight else 0, "results": summary}
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    (output / "comparison.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered, f"\n{output / 'comparison.json'}")


if __name__ == "__main__":
    main()
