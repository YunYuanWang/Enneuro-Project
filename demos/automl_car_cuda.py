"""用 EnNeuro AutoML 搜索并重训 ResNet18 四目标驾驶回归模型。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from eneuro.agent import CarBehavioralCloningExecutor, SearchSpace
from eneuro.agent._profiling import add_profiling_arguments, profiling_from_args
from eneuro.agent._cli import add_workflow_arguments, expert_reports_from_args, run_from_sources
from eneuro.agent.car_executor import PADDLE_IMAGE_SIZE, STEERING_AUGMENTATION
from eneuro.agent.pruner import MedianPruner
from eneuro.agent.search import DEFAULT_GP_KERNEL, GP_KERNELS, SEARCH_STRATEGIES
from eneuro.agent.timed_search import run_timed_search
from eneuro.agent.trial_tools import TrialTools


class _Tee:
    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, text):
        self.log.write(text)
        return self.terminal.write(text)

    def flush(self):
        self.log.flush()
        self.terminal.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "data_merged",
                        help="包含 driving_log.csv 和 IMG/ 的目录")
    # 默认按墙钟时间停止搜索，快速验证时也可以额外限制候选数。
    parser.add_argument("--budget-minutes", type=float, default=120, help="搜索时间预算（分钟），默认 %(default)s")
    parser.add_argument("--trials", type=int, help="可选的试验数上限，默认仅按时间停止")
    parser.add_argument("--strategy", choices=SEARCH_STRATEGIES, default="random", help="搜索策略，默认随机搜索")
    parser.add_argument("--gp-kernel", choices=GP_KERNELS, default=DEFAULT_GP_KERNEL,
                        help="贝叶斯优化使用的 GP 核，默认 %(default)s")
    parser.add_argument("--pruner", choices=("none", "median"), default="none", help="可选的中位数剪枝")
    parser.add_argument("--pruner-startup-trials", type=int, default=5)
    parser.add_argument("--pruner-min-trials", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10, help="每个候选配置的训练轮数，默认 %(default)s")
    parser.add_argument("--refit-epochs", type=int, default=30, help="最佳配置最终重训的轮数，默认 %(default)s")
    parser.add_argument("--refit-validate-every", type=int, default=0,
                        help="每隔几轮验证并保存最佳权重，0 表示完整开发集重训且保存最后一轮")
    parser.add_argument("--refit-lr-patience", type=int, default=0, help="验证停滞几次后将学习率减半")
    parser.add_argument("--refit-early-stop-patience", type=int, default=0, help="验证停滞几次后终止重训")
    parser.add_argument("--model", choices=("resnet18", "pilotnet", "paddle", "pretrained"), default="resnet18")
    parser.add_argument("--init-model", type=Path, help="--model pretrained 使用的 EnNeuro NPZ 初始化包")
    parser.add_argument("--steering-only", action="store_true", help="只拟合转向，不训练油门、刹车和速度输出")
    parser.add_argument("--image-width", type=int)
    parser.add_argument("--image-height", type=int)
    parser.add_argument("--cameras", nargs="+", choices=("center", "left", "right"),
                        default=("center", "left", "right"))
    parser.add_argument("--selection", choices=("center-steering", "normalized-mse"), default="center-steering",
                        help="AutoML 选参指标，默认使用中心摄像头的转向误差")
    parser.add_argument("--augment", action="store_true", help="训练时随机翻转、平移和改变亮度")
    parser.add_argument("--turn-weight", type=float, default=1.0, help="弯道样本在中心转向 MSE 中的权重")
    parser.add_argument("--turn-threshold", type=float, default=0.1, help="弯道样本的绝对转向值阈值")
    parser.add_argument("--max-samples", type=int, help="快速验证时限制图像数量")
    parser.add_argument("--train-stride", type=int, default=1, help="每隔多少驾驶记录采样训练集，保留完整验证和测试集")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=(16, 32), help="搜索可选批大小")
    parser.add_argument("--lr-min", type=float, default=1e-4, help="搜索学习率下限")
    parser.add_argument("--lr-max", type=float, default=3e-3, help="搜索学习率上限")
    parser.add_argument("--optimizers", nargs="+", choices=("adam", "sgd", "momentum_sgd"),
                        default=("adam", "sgd"), help="搜索可选优化器")
    parser.add_argument("--log-every-batches", type=int, default=50,
                        help="每隔多少批记录一次训练进度，另记录每轮首尾两批")
    default_output = ROOT / "artifacts" / f"automl_car_cuda_{datetime.now():%Y%m%d_%H%M%S}"
    parser.add_argument("--output", type=Path, default=default_output, help="本次运行的新输出目录")
    parser.add_argument("--log-file", type=Path, help="训练日志路径，默认在输出目录旁生成同名 .log 文件")
    parser.add_argument("--resume-report", type=Path, help="从中断的报告恢复已完成试验和剩余预算")
    parser.add_argument("--checkpoint-search", action="store_true", help="每组完成后保存可恢复的搜索状态")
    parser.add_argument("--export-npz", action=argparse.BooleanOptionalAction, default=True,
                        help="将最佳终训权重导出为 EnNeuro NPZ 模型包")
    add_profiling_arguments(parser)
    add_workflow_arguments(parser)
    args = parser.parse_args()
    width, height = PADDLE_IMAGE_SIZE if args.model == "paddle" else (96, 48)
    if (args.model == "pretrained") != (args.init_model is not None):
        parser.error("--model pretrained 和 --init-model 必须配合使用")
    if args.init_model is not None:
        from eneuro.utils.model_archive import read_manifest

        try:
            width, height = read_manifest(args.init_model)["model_config"]["image_size"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"无法读取初始化包的输入尺寸：{exc}")
    if args.image_width is None:
        args.image_width = width
    if args.image_height is None:
        args.image_height = height
    if args.model == "paddle" and (args.image_width, args.image_height) != PADDLE_IMAGE_SIZE:
        parser.error("Paddle 候选使用 200×66 图像")
    budget_s = args.budget_minutes * 60
    if not isfinite(budget_s) or budget_s <= 0:
        parser.error("--budget-minutes 必须是正数")
    if min(args.epochs, args.refit_epochs, args.image_width, args.image_height) < 1:
        parser.error("训练轮数和图像宽高必须是正整数")
    if args.trials is not None and args.trials < 1:
        parser.error("--trials 必须是正整数")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples 必须是正整数")
    if args.train_stride < 1:
        parser.error("--train-stride 必须是正整数")
    if min(args.log_every_batches, *args.batch_sizes) < 1:
        parser.error("批大小和日志间隔必须是正整数")
    if args.selection == "center-steering" and "center" not in args.cameras:
        parser.error("中心摄像头转向评估需要 --cameras 包含 center")
    if not 0 < args.lr_min < args.lr_max < float("inf"):
        parser.error("学习率上下限必须是有限正数，且上限大于下限")
    if (not isfinite(args.turn_weight) or args.turn_weight < 1 or not 0 < args.turn_threshold <= 1
            or (args.turn_weight != 1 and args.selection != "center-steering")):
        parser.error("弯道加权需要中心摄像头转向评估，权重至少为 1，阈值在 (0, 1] 内")
    if min(args.refit_validate_every, args.refit_lr_patience, args.refit_early_stop_patience) < 0:
        parser.error("验证间隔和耐心值不能为负数")
    if not args.refit_validate_every and (args.refit_lr_patience or args.refit_early_stop_patience):
        parser.error("学习率衰减和早停需要正数 --refit-validate-every")
    if args.pruner_startup_trials < 0 or args.pruner_min_trials < 1:
        parser.error("中位数剪枝的参考候选参数无效")

    log_path = args.log_file or args.output.with_name(args.output.name + ".log")
    if log_path.resolve().is_relative_to(args.output.resolve()):
        parser.error("--log-file 必须放在本次运行的新输出目录之外")
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("x", encoding="utf-8", buffering=1)
    except OSError as exc:
        parser.exit(1, f"无法创建训练日志 {log_path}：{exc}\n")
    with stream, redirect_stdout(_Tee(sys.stdout, stream)), redirect_stderr(_Tee(sys.stderr, stream)):
        print(f"训练日志 {log_path.resolve()} | {datetime.now().astimezone().isoformat(timespec='seconds')}",
              flush=True)
        try:
            return run_from_sources(parser, args, run)
        except Exception as exc:
            traceback.print_exception(exc)
            return 1


def run(args: argparse.Namespace, *, record_progress: bool = False) -> int:
    device = getattr(args, "device", "cuda")
    log_interval = getattr(args, "log_every_batches", None)
    center_steering = getattr(args, "selection", "normalized-mse") == "center-steering"
    augment = getattr(args, "augment", False)
    refit_validate_every = getattr(args, "refit_validate_every", 0)
    refit_lr_patience = getattr(args, "refit_lr_patience", 0)
    refit_early_stop_patience = getattr(args, "refit_early_stop_patience", 0)
    steering_only = getattr(args, "steering_only", False)
    turn_weight = getattr(args, "turn_weight", 1.0)
    turn_threshold = getattr(args, "turn_threshold", 0.1)
    space = SearchSpace(lr=(getattr(args, "lr_min", 1e-4), getattr(args, "lr_max", 3e-3)),
                        batch_size=tuple(getattr(args, "batch_sizes", (16, 32))),
                        optimizer=tuple(getattr(args, "optimizers", ("adam", "sgd"))))
    search_space = {"lr_log_uniform": list(space.lr), "batch_size": list(space.batch_size),
                    "optimizer": list(space.optimizer)}
    expert_reports = expert_reports_from_args(args)
    device_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    pruner = getattr(args, "pruner", "none")
    if pruner == "median":
        pruner = MedianPruner(startup_trials=getattr(args, "pruner_startup_trials", 5),
                              min_trials=getattr(args, "pruner_min_trials", 3))

    def show_batch(metrics: dict) -> None:
        batch, batches = metrics["batch"], metrics["batches"]
        if batch != 1 and batch != batches and batch % log_interval:
            return
        samples, total = metrics["samples"], metrics["total_samples"]
        ratio = samples / total
        filled = int(ratio * 20)
        bar = "#" * filled + "." * (20 - filled)
        label = "搜索" if metrics["phase"] == "search" else "重训"
        print(f"  [{label}] epoch {metrics['epoch']}/{metrics['epochs']} [{bar}] {ratio:6.1%} | "
              f"batch {batch}/{batches} | 图片 {samples}/{total} | "
              f"batch MSE {metrics['loss']:.6f} | 已用 {metrics['elapsed_s']:.1f}s", flush=True)

    init_model = getattr(args, "init_model", None)
    executor_options = dict(
        data_dir=str(args.data_dir.resolve()), device=device, backend="cupy", device_id=args.device_id, seed=args.seed,
        epochs=args.epochs, refit_epochs=args.refit_epochs, image_size=(args.image_width, args.image_height),
        max_samples=args.max_samples, cameras=tuple(args.cameras), model=getattr(args, "model", "resnet18"),
        select_center_steering=center_steering,
        augment=augment, turn_weight=turn_weight, turn_threshold=turn_threshold,
        refit_validate_every=refit_validate_every, export_npz=getattr(args, "export_npz", False),
        steering_only=steering_only, refit_lr_patience=refit_lr_patience,
        refit_early_stop_patience=refit_early_stop_patience,
        init_model=str(init_model.resolve()) if init_model is not None else None,
        train_stride=getattr(args, "train_stride", 1),
    )
    on_batch = show_batch if log_interval else None
    executor = CarBehavioralCloningExecutor(**executor_options, on_batch=on_batch)
    tools = (TrialTools("car", {**executor_options, "log_every_batches": log_interval}, on_batch=on_batch)
             if getattr(args, "trial_tools", False) else None)
    device_name = executor.device_name
    backend = "CUDA CuPy" if device == "cuda" else "NumPy"
    print(f"设备 {device_name} | {backend} | EnNeuro {executor.model_name}", flush=True)
    print(f"数据目录 {executor.data_dir}", flush=True)
    splits = executor.split_metadata()
    counts = "/".join(f"{split.get('sampled_images', split['images']):,}" for split in splits.values())
    print(f"训练/验证/测试 {counts} 张 | {args.image_width}×{args.image_height}", flush=True)
    search_limit = f"最多 {args.trials} 组" if args.trials is not None else "按时间预算"
    print(f"搜索{search_limit}，每组 {args.epochs} epoch | 最终重训 {args.refit_epochs} epoch，单独计时",
          flush=True)
    print(f"搜索空间 {json.dumps(search_space)}", flush=True)
    if refit_validate_every:
        print(f"重训每 {refit_validate_every} epoch 评估验证集，导出验证最优权重", flush=True)
    print(f"回归目标 {', '.join(executor.target_names)}", flush=True)
    objective = executor.selection_metric
    score_label = {"steering_weighted_mse": "中心转向加权 MSE", "steering_mse": "中心转向 MSE",
                   "mse": "标准化 MSE"}[objective]
    print(f"选参指标 {score_label}", flush=True)
    preprocessing = {"rgb": "RGB CHW float32 / 255", "paddle_yuv": "裁剪道路区域，YUV CHW [-1,1]",
                     "imagenet_rgb": "RGB CHW ImageNet 标准化"}[executor.preprocessing]
    print(f"摄像头 {', '.join(executor.cameras)} | {preprocessing} | 左右转向修正 ±0.2", flush=True)
    print(f"数据划分 {json.dumps(splits)}", flush=True)
    if executor.initialization is not None:
        print(f"迁移初始化 {executor.init_model} | SHA256 {executor.initialization['sha256']}", flush=True)
    normalization = executor.target_normalization()
    print(f"训练集目标标准化 {json.dumps(normalization)}", flush=True)
    if augment:
        print(f"训练增强 {json.dumps(STEERING_AUGMENTATION)}", flush=True)
    if turn_weight > 1:
        print(f"选参加权 | 转向绝对值 ≥ {turn_threshold:g} 的样本权重为 {turn_weight:g}", flush=True)

    def format_test(scores: dict) -> str:
        per_target = scores["test_per_target"]
        fields = " | ".join(f"{name} MAE {per_target[name]['mae']:.4f}" for name in executor.target_names)
        if center_steering:
            fields = (f"中心转向 MSE {scores['test_steering_mse']:.6f} | "
                      f"直行基线 MSE {scores['test_straight_baseline_mse']:.6f} | {fields}")
        if turn_weight > 1:
            fields = (f"中心转向加权 MSE {scores['test_steering_weighted_mse']:.6f} | "
                      f"加权直行基线 {scores['test_straight_baseline_weighted_mse']:.6f} | {fields}")
        if "selected_epoch" in scores:
            fields = f"采用第 {scores['selected_epoch']} 轮权重 | {fields}"
        if "model_export" in scores:
            fields += f" | NPZ {scores['model_export']}"
        return f"标准化 MSE {scores['test_mse']:.6f} | {fields}"

    def format_validation(mse: float) -> str:
        return f"{score_label} {mse:.6f}"

    return run_timed_search(
        executor, space,
        budget_s=args.budget_minutes * 60, trials=args.trials, seed=args.seed, output=args.output,
        strategy=args.strategy,
        gp_kernel=args.gp_kernel,
        profiling=profiling_from_args(args),
        pruner=pruner,
        record_progress=record_progress,
        resume_report=getattr(args, "resume_report", None),
        checkpoint_search=getattr(args, "checkpoint_search", False),
        critic=getattr(args, "critic", False),
        trial_tools=tools,
        trigger=getattr(args, "trigger", None),
        expert_reports=expert_reports,
        protocol={
            "task": "car_behavioral_cloning", "data": str(executor.data_dir),
            "model": executor.model_name, "device": device_name, "device_id": args.device_id,
            **({"preprocessing": executor.preprocessing} if executor.preprocessing != "rgb" else {}),
            **({"initialization": executor.initialization} if executor.initialization is not None else {}),
            **({"train_stride": executor.train_stride} if executor.train_stride > 1 else {}),
            **({"device_uuid": device_uuid} if "gpu_monitor" in expert_reports and device_uuid.startswith("GPU-")
               and "," not in device_uuid else {}),
            "backend": executor.backend if device == "cuda" else "numpy", "image_size": list(executor.image_size),
            "epochs": args.epochs, "refit_epochs": args.refit_epochs,
            "refit_validate_every": refit_validate_every, "search_space": search_space,
            **({"refit_lr_patience": refit_lr_patience, "refit_early_stop_patience": refit_early_stop_patience}
               if refit_lr_patience or refit_early_stop_patience else {}),
            "augmentation": STEERING_AUGMENTATION if augment else None,
            "turn_weight": turn_weight, "turn_threshold": turn_threshold,
            "max_samples": args.max_samples, "cameras": list(executor.cameras),
            "camera_correction": executor.camera_correction,
            "split_type": "grouped_contiguous_inner_holdout_and_chronological_outer_holdout",
            "splits": splits, "objective": f"val_{objective}", "test_metric": f"test_{objective}",
            "scoring_cameras": ["center"] if center_steering else list(executor.cameras),
            "target_names": list(executor.target_names), "target_normalization": normalization,
            "aggregate_metric": "normalized_steering_mse" if executor.steering_only else "mean_normalized_error_over_four_targets",
        },
        plot_ylabel={"steering_weighted_mse": "Best validation weighted steering MSE (center)",
                     "steering_mse": "Best validation steering MSE (center)",
                     "mse": "Best validation normalized MSE"}[objective],
        format_validation=format_validation,
        format_epoch_validation=format_validation,
        format_test=format_test,
    )


if __name__ == "__main__":
    raise SystemExit(main())
