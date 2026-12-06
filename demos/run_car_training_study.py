"""在 GPU-2 满足显存条件时，依次跑车辆模型的 AutoML 对照。"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "data_merged")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark-report", type=Path, required=True)
    parser.add_argument("--gpu-report", type=Path, required=True)
    parser.add_argument("--parallel", action="store_true", help="显存有余量时最多同时训练两个候选")
    args = parser.parse_args()

    output = args.output.resolve()
    data = args.data_dir.resolve()
    benchmark = args.benchmark_report.resolve(strict=True)
    gpu_report = args.gpu_report.resolve(strict=True)
    operators = ROOT / "tests" / "artifacts" / "m1_09_benchmark.csv"
    variants = (
        ("paddle-reference", ["--model", "paddle"], 4, 8, 120),
        ("resnet18", ["--model", "resnet18"], 8, 8, 240),
        ("pilotnet-steering", ["--model", "pilotnet", "--steering-only"], 4, 6, 75),
        ("pilotnet-multitask", ["--model", "pilotnet"], 4, 6, 75),
    )
    commands = []
    for name, model_options, epochs, trials, budget in variants:
        if name == "paddle-reference":
            space = ["--lr-min", "3e-5", "--lr-max", "6e-4", "--batch-sizes", "16", "32", "40", "--optimizers", "adam"]
        else:
            space = ["--lr-min", "3e-5", "--lr-max", "2e-3", "--batch-sizes", "16", "32",
                     "--optimizers", "adam", "momentum_sgd", "sgd"]
        launcher = [
            sys.executable, "-u", "-B", str(ROOT / "demos" / "launch_car_automl_when_idle.py"),
            "--data-dir", str(data), "--output", str(output / name), "--gpu-index", "2",
            "--max-used-mib", "12000", "--min-free-mib", "11264", "--max-utilization", "65",
            "--memory-pool-limit-mib", "2048", "--stop-below-free-mib", "8192", "--retry-interval", "300",
        ]
        arm = [
            *model_options, "--epochs", str(epochs), "--trials", str(trials), "--budget-minutes", str(budget),
            "--critic", "--pruner", "median", "--pruner-startup-trials", "2", "--pruner-min-trials", "2",
            *space, "--augment", "--turn-weight", "3", "--seed", "42",
            "--refit-epochs", "100", "--refit-validate-every", "2", "--refit-lr-patience", "3",
            "--refit-early-stop-patience", "10", "--profile-interval", "5", "--export-npz",
            "--expert-report", f"gpu_monitor={gpu_report}", "--expert-report", f"operator_optimization={operators}",
        ]
        if name == "resnet18":
            arm.extend(["--strategy", "beyesian", "--expert-report", f"benchmark={benchmark}"])
        label = f"[对照] {name} | 搜索 {trials} 组，每组 {epochs} 轮，预算 {budget} 分钟"
        commands.append((name, launcher, arm, label))

    failed = []
    group_size = 2 if args.parallel else 1
    for offset in range(0, len(commands), group_size):
        primary, *secondary = commands[offset:offset + group_size]
        name, launcher, training, label = primary
        primary_output = output / name
        previous_logs = set(primary_output.glob("run-*/training.log"))
        print(label, flush=True)
        with subprocess.Popen([*launcher, "--", *training], cwd=ROOT) as first:
            if secondary:
                while first.poll() is None and not set(primary_output.glob("run-*/training.log")) - previous_logs:
                    time.sleep(1)
                second_name, second_launcher, second_training, second_label = secondary[0]
                print(second_label, flush=True)
                peer_lock = str(primary_output / "launcher.lock")
                if subprocess.run([*second_launcher, "--primary-launch-lock", peer_lock, "--", *second_training],
                                  cwd=ROOT).returncode:
                    failed.append(second_name)
            if first.wait():
                failed.append(name)
    if failed:
        print(f"[对照] 未完成的配置 {', '.join(failed)}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
