"""Compare current EnNeuro and eager PyTorch on the same real vehicle training batches."""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from car_workload import DEFAULT_DATA, ROOT
from compare_fusion import check_inputs
from phase_attribution import attribution
from systems_analysis import analyze_systems


HERE = Path(__file__).resolve().parent
BASELINES = {"enneuro": ("enneuro", []), "pytorch": ("pytorch", [])}
PROBES = {
    "enneuro_prefetch": ("enneuro", ["--workers", "2"]),
    "enneuro_stem_im2col": ("enneuro", ["--stem-im2col"]),
    "enneuro_native_bn": ("enneuro", ["--native-bn"]),
    "enneuro_both": ("enneuro", ["--workers", "2", "--stem-im2col"]),
    "pytorch_prefetch": ("pytorch", ["--workers", "2"]),
    "enneuro_combined": ("enneuro", ["--workers", "2", "--stem-im2col", "--native-bn", "--native-pool"]),
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_workload(args, spec, directory, steps, nsys=None):
    framework, flags = spec
    directory.mkdir(parents=True, exist_ok=False)
    exe = Path(args.torch_python if framework == "pytorch" else sys.executable).resolve()
    script = "torch_car_workload.py" if framework == "pytorch" else "car_workload.py"
    output = directory / "workload.json"
    command = [str(exe), str(HERE / script), "--data-dir", str(args.data_dir.resolve()),
               "--batch-size", str(args.batch_size), "--warmup-steps", str(args.warmup_steps),
               "--steps", str(steps), "--seed", str(args.seed), "--result", str(output), *flags]
    env = dict(os.environ, NVIDIA_TF32_OVERRIDE="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if framework == "enneuro":
        command += ["--backend", "rawmodule"]
        env.setdefault("CUPY_CACHE_DIR", str(args.out / ".cupy-cache"))
    elif os.name == "nt":
        env["PATH"] = os.pathsep.join((str(exe.parent), str(exe.parent / "Library/bin"), env["PATH"]))
    if nsys:
        command = [nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                   "--export=sqlite", f"--output={directory / 'systems'}", *command]
    else:
        command.append("--no-nvtx")
    write_json(directory / "command.json", command)
    print(f"{directory.name} ({framework}), {steps} steps", flush=True)
    log = directory / "run.log"
    with log.open("wb") as stream:
        result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode or not output.is_file():
        raise RuntimeError(f"Workload failed, exit {result.returncode}. See {log}")
    return json.loads(output.read_text(encoding="utf-8"))


def check_comparison(runs):
    check_inputs(runs)
    initial = runs[0]["initial_loss"]
    for run in runs:
        if not math.isclose(run["initial_loss"], initial, rel_tol=1e-4, abs_tol=1e-5):
            raise ValueError(f"Initial forward losses differ: {initial} and {run['initial_loss']}")


def run_timings(args):
    configs = {**BASELINES, **(PROBES if args.probes or args.variants else {})}
    if args.variants:
        configs = {name: configs[name] for name in args.variants}
    rows = {key: [] for key in configs}
    names = list(configs)
    for round_index in range(args.rounds):
        # Move pairs around and reverse every second round to vary run order.
        offset = (2 * round_index) % len(names)
        order = names[offset:] + names[:offset]
        if round_index % 2:
            order.reverse()
        for name in order:
            directory = args.out / "timing" / f"{round_index + 1}_{name}"
            rows[name].append(run_workload(args, configs[name], directory, args.steps))
    check_comparison([run for series in rows.values() for run in series])
    summary = {}
    for name, series in rows.items():
        times = [run["ms_per_step"] for run in series]
        typical = median(times)
        summary[name] = {"round_ms_per_step": times, "median_ms_per_step": typical,
                         "samples_per_second": args.batch_size * 1000 / typical,
                         "initial_loss": series[0]["initial_loss"]}
    write_json(args.out / "timing.json", summary)
    print(json.dumps(summary, indent=2))


def run_systems(args):
    sys.path.insert(0, str(ROOT / "code"))
    from eneuro.profiling.nsight import discover_nsight

    nsys = discover_nsight()["nsys"]
    if not nsys:
        raise RuntimeError("Nsight Systems was not found")
    runs = []
    configs = {**BASELINES, **PROBES}
    for name in (args.variants or BASELINES):
        spec = configs[name]
        directory = args.out / "systems" / name
        runs.append(run_workload(args, spec, directory, args.trace_steps, nsys))
        database = directory / "systems.sqlite"
        stats = analyze_systems(database, directory, batch_size=args.batch_size)
        if stats["steps"] != args.trace_steps:
            raise RuntimeError(f"Incomplete Nsight Systems measurement in {directory}")
        write_json(directory / "phase_attribution.json", attribution(database))
    check_comparison(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("timing", "systems", "both"), default="both")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--torch-python", default=os.environ.get("BENCH_PYTORCH_PYTHON", sys.executable))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=6)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--trace-steps", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--probes", action="store_true", help="Time each experimental configuration")
    modes.add_argument("--variants", nargs="+", choices=[*BASELINES, *PROBES], help="Select cases to time or trace")
    args = parser.parse_args()
    if min(args.batch_size, args.warmup_steps, args.steps, args.trace_steps, args.rounds) < 1:
        parser.error("Batch size and all step and round counts must be positive")
    args.out = (args.out or HERE / "results" / datetime.now().strftime("frameworks_%Y%m%d_%H%M%S_%f")).resolve()
    if args.mode in ("timing", "both"):
        run_timings(args)
    if args.mode in ("systems", "both"):
        run_systems(args)
    print(args.out)


if __name__ == "__main__":
    main()
