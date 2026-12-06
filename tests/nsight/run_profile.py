"""Collect paired Nsight Systems traces and selected Nsight Compute reports."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from systems_analysis import analyze_systems


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code"))

from eneuro.profiling.nsight import discover_nsight


DEFAULT_DATA = Path(r"D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data\data_merged")
WORKLOAD = HERE / "car_workload.py"


def write_json(path, contents):
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def workload_command(run, variant):
    return [
        sys.executable, str(WORKLOAD), "--data-dir", run["data_dir"],
        "--batch-size", str(variant["batch_size"]), "--warmup-steps", str(variant["warmup_steps"]),
        "--steps", str(variant["steps"]), "--backend", run["backend"], "--seed", str(run["seed"]),
        "--device-id", str(run["device_id"]), "--workers", str(run["workers"]),
    ]


def create_run(args, run_dir):
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        raise ValueError("--batch-sizes must contain distinct batch sizes")
    variants = []
    for size in args.batch_sizes:
        if size <= 0 or any(count < size or count % size for count in (args.warmup_samples, args.samples)):
            raise ValueError("warmup and measured sample counts must be positive multiples of every batch size")
        variants.append({
            "directory": f"bs{size}", "batch_size": size,
            "warmup_steps": args.warmup_samples // size, "steps": args.samples // size,
        })
    data_dir = args.data_dir.resolve()
    if not (data_dir / "driving_log.csv").is_file() or not (data_dir / "IMG").is_dir():
        raise ValueError(f"Expected driving_log.csv and IMG under {data_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    return {
        "data_dir": str(data_dir), "backend": args.backend, "seed": args.seed,
        "device_id": args.device_id, "workers": args.workers, "warmup_samples": args.warmup_samples,
        "samples": args.samples, "variants": variants,
    }


def capture_systems(nsys, run, run_dir, gpu_metrics_devices):
    for variant in run["variants"]:
        directory = run_dir / variant["directory"]
        directory.mkdir()
        output = directory / "systems"
        app_result = directory / "workload.json"
        log = directory / "systems.log"
        command = [
            nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
            "--export=sqlite", f"--output={output}",
        ]
        if gpu_metrics_devices:
            command.append(f"--gpu-metrics-devices={gpu_metrics_devices}")
        command += workload_command(run, variant) + ["--result", str(app_result)]
        write_json(directory / "systems_command.json", command)
        print(f"Systems: batch {variant['batch_size']}, log {log}", flush=True)
        with log.open("wb") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        report, database = output.with_suffix(".nsys-rep"), output.with_suffix(".sqlite")
        if result.returncode or any(not path.is_file() or not path.stat().st_size
                                    for path in (report, database, app_result)):
            raise RuntimeError(f"Systems capture or workload failed (exit {result.returncode}). See {log}")
        stats = analyze_systems(database, directory, batch_size=variant["batch_size"])
        if stats["steps"] != variant["steps"]:
            raise RuntimeError(f"Expected {variant['steps']} measured steps in {report}, got {stats['steps']}")


def write_comparison(run, run_dir):
    fields = [
        "| Batch | 样本/秒 | P50 step (ms) | P95 step (ms) | Kernel 活动 | GPU 空档 | Kernel/样本 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    sample_ids = set()
    for variant in run["variants"]:
        directory = run_dir / variant["directory"]
        stats = json.loads((directory / "systems_summary.json").read_text(encoding="utf-8"))
        workload = json.loads((directory / "workload.json").read_text(encoding="utf-8"))
        sample_ids.add((workload["warmup_sample_sha256"], workload["measured_sample_sha256"]))
        fields.append(
            f"| {variant['batch_size']} | {run['samples'] * 1000 / stats['wall_ms']:.1f} | "
            f"{stats['median_step_ms']:.2f} | {stats['p95_step_ms']:.2f} | "
            f"{stats['kernel_busy_pct']:.1f}% | {stats['gpu_idle_pct']:.1f}% | "
            f"{stats['kernel_count'] / run['samples']:.1f} |"
        )
    if len(sample_ids) != 1:
        raise RuntimeError("The batch-size comparison did not process identical warmup and measured samples")
    contents = [
        "# 车辆训练 Nsight Systems 对比", "",
        f"数据目录 `{run['data_dir']}`。每个配置预热 {run['warmup_samples']} 个样本，"
        f"采集相同顺序的 {run['samples']} 个样本。CUDA 后端 `{run['backend']}`。", "",
        *fields, "",
        "Kernel 活动按设备时间区间取并集。GPU 空档表示当前 CUDA trace 中没有 kernel 或内存操作的时间。",
        "",
    ]
    comparison = run_dir / "comparison.md"
    comparison.write_text("\n".join(contents), encoding="utf-8")
    print(f"Systems comparison: {comparison}", flush=True)


def capture_compute_runs(ncu, run, run_dir, args):
    from compute_capture import capture_compute

    destination = run_dir / "compute_status.json"
    statuses = {}
    if ncu is None:
        write_json(destination, {"status": "ncu_not_found"})
        print(f"Nsight Compute CLI (ncu) was not found. See {destination}", file=sys.stderr)
        return 1

    for variant in run["variants"]:
        key = variant["directory"]
        directory = run_dir / key
        stats = json.loads((directory / "systems_summary.json").read_text(encoding="utf-8"))
        workload = json.loads((directory / "workload.json").read_text(encoding="utf-8"))
        candidates = stats["compute_candidates"]
        compute_variant = {**variant, "steps": min(variant["steps"], args.compute_steps)}
        print(f"Compute: batch {variant['batch_size']}, {len(candidates)} target kernels", flush=True)
        statuses[key] = capture_compute(
            ncu, workload_command(run, compute_variant), directory / "compute", candidates,
            nvtx_domain=workload["nvtx_domain"], launch_count=args.compute_launch_count,
        )
        write_json(destination, statuses)
        if any(item["status"] == "permission_denied" for item in statuses[key]):
            break
    complete = all(statuses.get(variant["directory"]) and
                   all(item["status"] == "captured" for item in statuses[variant["directory"]])
                   for variant in run["variants"])
    print(f"Compute capture status: {destination}", flush=True)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "systems", "compute"), default="all")
    parser.add_argument("--run-dir", type=Path, help="new output directory, or an existing run for --mode compute")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--warmup-samples", type=int, default=256)
    parser.add_argument("--samples", type=int, default=768, help="measured samples per batch-size variant")
    parser.add_argument("--backend", choices=("cupy", "rawmodule"), default="cupy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--gpu-metrics-devices", help="Nsight Systems GPU Metrics device list, e.g. 0")
    parser.add_argument("--compute-steps", type=int, default=2, help="measured steps in each Compute replay workload")
    parser.add_argument("--compute-launch-count", type=int, default=1, help="sampled launches per Compute target kernel")
    args = parser.parse_args()
    if args.mode == "compute" and args.run_dir is None:
        parser.error("--mode compute requires --run-dir")
    if min(args.seed, args.device_id, args.workers) < 0:
        parser.error("seed, device ID, and worker count must be nonnegative")
    if min(args.compute_steps, args.compute_launch_count) < 1:
        parser.error("Compute step and launch counts must be positive")
    run_dir = (args.run_dir or HERE / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    manifest = run_dir / "run.json"
    profilers = discover_nsight()
    try:
        if args.mode != "compute":
            if profilers["nsys"] is None:
                raise RuntimeError("Nsight Systems CLI (nsys) was not found")
            run = create_run(args, run_dir)
            write_json(manifest, run)
            os.environ.setdefault("CUPY_CACHE_DIR", str(run_dir / ".cupy-cache"))
            capture_systems(profilers["nsys"], run, run_dir, args.gpu_metrics_devices)
            write_comparison(run, run_dir)
        if args.mode != "systems":
            run = json.loads(manifest.read_text(encoding="utf-8"))
            os.environ.setdefault("CUPY_CACHE_DIR", str(run_dir / ".cupy-cache"))
            return capture_compute_runs(profilers["ncu"], run, run_dir, args)
    except (FileExistsError, OSError, RuntimeError, ValueError) as exc:
        print(f"Nsight experiment failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
