"""在 Ubuntu 上检查 GPU-0 和 GPU-2，空闲时启动一次车辆 AutoML 训练。"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPU_INDICES = (0, 2)


def log(message: str) -> None:
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}", flush=True)


def gpu_status(indices=GPU_INDICES) -> dict[int, tuple[str, int, int, int, int]]:
    output = subprocess.run(
        ["nvidia-smi", f"--id={','.join(map(str, indices))}",
         "--query-gpu=index,uuid,memory.total,memory.used,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5, check=True,
    ).stdout
    status = {}
    for index, uuid, total, used, free, utilization in csv.reader(output.splitlines(), skipinitialspace=True):
        index = int(index)
        if index not in indices or not uuid.startswith("GPU-"):
            continue
        total, used, free, utilization = map(int, (total, used, free, utilization))
        if total <= 0 or min(used, free) < 0 or used + free > total or not 0 <= utilization <= 100:
            raise ValueError(f"invalid nvidia-smi readings for GPU-{index}")
        status[index] = (uuid, total, used, free, utilization)
    return status


def choose_gpu(args, *, extra_free_mib: int = 0) -> tuple[int, str] | None:
    indices = (args.gpu_index,) if args.gpu_index is not None else GPU_INDICES
    minimum_free = args.min_free_mib + extra_free_mib
    candidates = None
    for sample in range(1, args.samples + 1):
        measurements = gpu_status(indices)
        idle = set()
        for index in indices:
            measurement = measurements.get(index)
            if measurement is None:
                log(f"采样 {sample}/{args.samples} | GPU-{index} 无读数")
                continue
            uuid, total, used, free, utilization = measurement
            available = (used <= args.max_used_mib and free >= minimum_free
                         and utilization <= args.max_utilization)
            log(f"采样 {sample}/{args.samples} | GPU-{index} | 显存 {used}/{total} MiB | "
                f"空余 {free} MiB | 利用率 {utilization}% | {'满足启动条件' if available else '跳过'}")
            if available:
                idle.add((index, uuid))
        candidates = idle if candidates is None else candidates & idle
        if not candidates:
            return None
        if sample < args.samples:
            time.sleep(args.sample_interval)
    return min(candidates, key=lambda gpu: (measurements[gpu[0]][2], gpu[0]))


def peer_launcher_active(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        with path.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        return False
    return False


def run_with_memory_guard(command, *, index: int, uuid: str, minimum_free: int,
                          extra_reserve_mib: int = 0, primary_launch_lock: Path | None = None,
                          **process_options) -> tuple[int, bool]:
    """Watch aggregate free memory and stop only the training child if the reserve is crossed."""
    with subprocess.Popen(command, **process_options) as child:
        log(f"显存监测已开启 | 训练 PID {child.pid} | 预留至少 {minimum_free + extra_reserve_mib} MiB")
        next_heartbeat = time.monotonic() + 60
        while True:
            try:
                return child.wait(timeout=2), False
            except subprocess.TimeoutExpired:
                pass
            try:
                actual_uuid, _, _, free, utilization = gpu_status((index,))[index]
                if actual_uuid != uuid:
                    raise ValueError(f"GPU-{index} UUID changed")
            except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
                log(f"显存监测失败，仅停止我们的训练：{exc}")
                break
            reserve = minimum_free
            if extra_reserve_mib and peer_launcher_active(primary_launch_lock):
                reserve += extra_reserve_mib
            if free < reserve:
                log(f"GPU-{index} 仅剩 {free} MiB，低于预留线 {reserve} MiB，仅停止我们的训练")
                break
            if time.monotonic() >= next_heartbeat:
                log(f"GPU-{index} 共享训练 | 空余 {free} MiB | 利用率 {utilization}%")
                next_heartbeat = time.monotonic() + 60

        child.send_signal(signal.SIGINT)
        try:
            return child.wait(timeout=5), True
        except subprocess.TimeoutExpired:
            child.terminate()
        try:
            return child.wait(timeout=3), True
        except subprocess.TimeoutExpired:
            child.kill()
            return child.wait(), True


def completed(run: Path) -> bool:
    results = run / "results"
    try:
        report = json.loads((results / "report.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return False
    return (report.get("outer_test", {}).get("status") == "completed"
            and (results / "best_checkpoint.bin").is_file()
            and (results / "best_checkpoint.config.json").is_file())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "data_merged")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "automl_car_scheduled")
    parser.add_argument("--gpu-index", type=int, choices=GPU_INDICES, help="只检查并尝试启动指定 GPU")
    parser.add_argument("--max-used-mib", type=int, default=1024)
    parser.add_argument("--min-free-mib", type=int, default=8192)
    parser.add_argument("--max-utilization", type=int, default=5, help="启动前允许的最高 GPU 利用率百分比")
    parser.add_argument("--memory-pool-limit-mib", type=int, help="本次训练的 CuPy 显存池上限")
    parser.add_argument("--stop-below-free-mib", type=int, help="低于此空余显存时停止本次训练")
    parser.add_argument("--primary-launch-lock", type=Path, help="优先训练的 launcher.lock，活动时增加本次训练的显存预留")
    parser.add_argument("--resume-report", type=Path, help="从指定搜索报告继续")
    parser.add_argument("--retry-interval", type=float, help="显存不足或监测暂停后，隔多少秒重新检查")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--sample-interval", type=float, default=2, help="空闲确认的采样间隔（秒）")
    parser.add_argument("--check-only", action="store_true", help="只读取 GPU 状态")
    parser.add_argument("training_args", nargs=argparse.REMAINDER, help="在 -- 后传入 AutoML 训练选项")
    args = parser.parse_args()
    if (args.samples < 1 or not 0 <= args.sample_interval < float("inf")
            or not 0 <= args.max_utilization <= 100 or min(args.max_used_mib, args.min_free_mib) < 0):
        parser.error("GPU 采样参数超出有效范围")
    for value in (args.memory_pool_limit_mib, args.stop_below_free_mib):
        if value is not None and value < 1:
            parser.error("显存池上限和预留显存必须为正数")
    if args.stop_below_free_mib is not None and args.stop_below_free_mib > args.min_free_mib:
        parser.error("预留显存不能高于启动所需的空余显存")
    if args.primary_launch_lock is not None and (args.memory_pool_limit_mib is None or args.stop_below_free_mib is None):
        parser.error("并行训练必须设置显存池上限和预留显存")
    if args.retry_interval is not None and not 0 < args.retry_interval < float("inf"):
        parser.error("重试间隔必须是有限正数")

    if args.check_only:
        selected = choose_gpu(args)
        log(f"GPU-{selected[0]} 满足启动条件" if selected else "没有 GPU 满足启动条件")
        return 0

    output = args.output.resolve()
    if args.primary_launch_lock is not None and args.primary_launch_lock.resolve() == output / "launcher.lock":
        parser.error("优先训练必须使用独立输出目录")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("已有检查或训练在运行")
            return 0
        for run in sorted(output.glob("run-*"), reverse=True):
            if completed(run):
                log(f"已有完成的训练 {run / 'results'}")
                return 0

        data = args.data_dir.resolve()
        if not (data / "driving_log.csv").is_file() or not (data / "IMG").is_dir():
            parser.error(f"数据目录缺少 driving_log.csv 或 IMG/：{data}")
        resume_report = args.resume_report.resolve(strict=True) if args.resume_report is not None else None
        training_args = args.training_args
        if training_args[:1] == ["--"]:
            training_args = training_args[1:]

        while True:
            sharing = peer_launcher_active(args.primary_launch_lock)
            pool_reserve = args.memory_pool_limit_mib if sharing else 0
            # CuPy's pool limit excludes the CUDA context and library allocations.
            extra_free = pool_reserve + 1024 if sharing else 0
            if sharing:
                log(f"第二路训练 | 启动需空余 {args.min_free_mib + extra_free} MiB | "
                    f"空余低于 {args.stop_below_free_mib + pool_reserve} MiB 时暂停")
            try:
                selected = choose_gpu(args, extra_free_mib=extra_free)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                if args.retry_interval is None:
                    raise
                log(f"读取 GPU 状态失败：{exc}")
                selected = None
            if selected is None:
                if args.retry_interval is None:
                    log("没有 GPU 满足启动条件，本轮跳过")
                    return 0
                log(f"等待 GPU 满足启动条件 | {args.retry_interval:g} 秒后再检查")
                time.sleep(args.retry_interval)
                continue

            run, status, guarded = launch_training(
                args, output, data, lock, selected, training_args, resume_report, extra_reserve_mib=pool_reserve,
            )
            if status == 0 and completed(run):
                log(f"训练完成，模型在 {run / 'results'}")
                return 0
            if not guarded or args.retry_interval is None:
                log(f"训练未完成（退出码 {status}），下次检查仍可启动")
                return 1
            for name in ("report.json", "resume_state.json"):
                candidate = run / "results" / name
                if candidate.is_file():
                    resume_report = candidate
                    break
            log(f"显存保护已暂停训练 | 恢复来源 {resume_report} | {args.retry_interval:g} 秒后再检查")
            time.sleep(args.retry_interval)


def launch_training(args, output, data, lock, selected, training_args, resume_report, *, extra_reserve_mib=0):
    index, uuid = selected
    run = output / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
    run.mkdir()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "PYTHONIOENCODING": "utf-8",
           "CUPY_CACHE_DIR": str(output / "cupy-cache"), "MPLCONFIGDIR": str(output / "matplotlib-cache"),
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    if args.memory_pool_limit_mib is not None:
        env["CUPY_GPU_MEMORY_LIMIT"] = str(args.memory_pool_limit_mib * 1024**2)
    log(f"在 GPU-{index} ({uuid}) 启动 AutoML，日志 {run / 'training.log'}")
    command = [sys.executable, "-u", "-B", str(ROOT / "demos" / "automl_car_cuda.py"), *training_args,
               "--data-dir", str(data), "--output", str(run / "results"), "--log-file", str(run / "training.log"),
               "--device", "cuda", "--device-id", "0"]
    if resume_report is not None:
        command.extend(("--resume-report", str(resume_report)))
    if args.retry_interval is not None:
        command.append("--checkpoint-search")
    process_options = {"cwd": ROOT, "env": env, "pass_fds": (lock.fileno(),)}
    if args.stop_below_free_mib is None:
        return run, subprocess.run(command, **process_options).returncode, False
    status, guarded = run_with_memory_guard(command, index=index, uuid=uuid, minimum_free=args.stop_below_free_mib,
                                            extra_reserve_mib=extra_reserve_mib,
                                            primary_launch_lock=args.primary_launch_lock, **process_options)
    return run, status, guarded


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None)
        log(f"检查失败：{detail.strip() if detail else exc}")
        raise SystemExit(1)
