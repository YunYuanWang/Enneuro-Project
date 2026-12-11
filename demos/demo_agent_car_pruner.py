"""Run a small, matched Car Behavioral Cloning search with and without pruning."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from automl_car_cuda import run


ROOT = Path(__file__).resolve().parents[1]
CAR_DATA = Path(r"D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data")
TRIALS = 8
EPOCHS = 5
MODES = ("none", "median")


def resolve_data(directory: Path) -> Path:
    directory = directory.resolve()
    for candidate in (directory, directory / "data_merged", directory / "data"):
        if (candidate / "driving_log.csv").is_file() and (candidate / "IMG").is_dir():
            return candidate
    raise ValueError(f"找不到车辆数据，请指定含 driving_log.csv 与 IMG 的目录：{directory}")


def compare(reports: dict) -> dict:
    plain, pruned = (reports[mode] for mode in MODES)
    if plain["protocol"] != pruned["protocol"] or plain["seed"] != pruned["seed"]:
        raise RuntimeError("两组训练协议或随机种子不同，无法比较")
    choices = [[trial["config"] for trial in report["trials"]] for report in (plain, pruned)]
    if choices[0] != choices[1] or len(choices[0]) != TRIALS:
        raise RuntimeError("两组没有按同一顺序跑完相同的候选")

    runs = {}
    for mode, report in reports.items():
        search = report["search"]
        counts = search["trial_counts"]
        if search["stop_reason"] != "trial_limit" or counts["failed"] or counts["timed_out"]:
            raise RuntimeError(f"{mode} 出现失败或超时，请查看原始报告")
        trials = []
        for trial in report["trials"]:
            result = trial["result"]
            epochs = result["metrics"]["epochs_completed"]
            if set(result["intermediate_values"]) != {str(i) for i in range(1, epochs + 1)}:
                raise RuntimeError(f"{mode} 第 {trial['trial_id'] + 1} 组缺少逐轮验证")
            trials.append({
                "candidate": trial["trial_id"] + 1,
                "status": result["status"],
                "epochs": epochs,
                **({"decision": result["pruning"]} if result.get("pruning") else {}),
            })
        if sum(item["epochs"] for item in trials) != search["completed_epochs"]:
            raise RuntimeError(f"{mode} 的总轮数与逐组记录不一致")
        runs[mode] = {
            "report": f"{mode}/report.json",
            "search_epochs": search["completed_epochs"],
            "pruned": counts["pruned"],
            "completed": counts["completed"],
            "best_validation_steering_mse": report["best_result"]["objective"],
            "best_config": report["best_config"],
            "trials": trials,
        }

    saved = runs["none"]["search_epochs"] - runs["median"]["search_epochs"]
    return {
        "protocol": plain["protocol"],
        "seed": plain["seed"],
        "pruner": pruned["pruner"],
        "same_candidates_in_order": True,
        "same_best_config": plain["best_config"] == pruned["best_config"],
        "search_epochs_saved": saved,
        "search_epochs_saved_fraction": saved / runs["none"]["search_epochs"],
        "runs": runs,
    }


def plot_comparison(comparison: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager
    from matplotlib.patches import Rectangle

    fonts = {font.name for font in fontManager.ttflist}
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if name in fonts:
            plt.rcParams["font.family"] = name
            break
    else:
        name = None
    chinese = name is not None
    runs = comparison["runs"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 5.25), sharey=True)
    figure.patch.set_facecolor("#f6f7f3")
    figure.subplots_adjust(left=0.11, right=0.95, bottom=0.19, top=0.82, wspace=0.22)
    protocol = comparison["protocol"]
    device = f"CUDA / {protocol['device']}" if protocol["backend"] == "cupy" else "CPU / NumPy"
    figure.text(0.11, 0.946, device, color="#3e5c50", fontsize=12)
    for ax, mode, cn, en in zip(axes, MODES, ("关闭剪枝", "启用剪枝"),
                                ("Pruning off", "Median pruning")):
        details = runs[mode]
        ax.set_facecolor("#f6f7f3")
        ax.set_title(f"{cn}  {details['search_epochs']} 轮" if chinese else
                     f"{en}  {details['search_epochs']} epochs",
                     loc="left", color="#15382c", fontsize=18, fontweight="bold", pad=18)
        for trial in details["trials"]:
            for epoch in range(1, EPOCHS + 1):
                executed = epoch <= trial["epochs"]
                ax.add_patch(Rectangle((epoch - 0.43, trial["candidate"] - 0.34), 0.86, 0.68,
                                       color="#376e5a" if executed else "#d6ded7"))
        ax.set(xlim=(0.5, EPOCHS + 0.5), ylim=(TRIALS + 0.53, 0.47),
               xticks=range(1, EPOCHS + 1), yticks=range(1, TRIALS + 1),
               xlabel="训练轮次" if chinese else "Training epoch")
        ax.tick_params(axis="both", length=0, labelsize=11, colors="#243e35")
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("候选编号" if chinese else "Candidate")
    first, second = (runs[mode]["best_validation_steering_mse"] for mode in MODES)
    comparison_text = f"{first:.6f}" if first == second else f"{first:.6f} → {second:.6f}"
    label = "最佳验证转向 MSE" if chinese else "Best validation steering MSE"
    figure.text(0.11, 0.07, f"{label}  {comparison_text}", color="#243e35", fontsize=13)
    figure.savefig(output, dpi=180, facecolor=figure.get_facecolor())
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=CAR_DATA,
                        help="Car Behavioral Cloning 根目录或含 driving_log.csv 与 IMG 的目录")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--device-id", type=int, default=0, help="CUDA 设备编号")
    parser.add_argument("--output", type=Path,
                        help="新的输出目录，省略时使用带时间戳的 artifacts 目录")
    args = parser.parse_args()
    try:
        dataset = resolve_data(args.data_dir)
    except ValueError as error:
        parser.error(str(error))
    output = (args.output or ROOT / "artifacts" / f"agent_midterm_car_pruner_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    settings = dict(
        data_dir=dataset, model="pilotnet", device=args.device, device_id=args.device_id,
        cameras=("center",), max_samples=256, image_width=32, image_height=16,
        steering_only=True, selection="center-steering", seed=0, strategy="random", gp_kernel="rbf",
        trials=TRIALS, epochs=EPOCHS, refit_epochs=1, budget_minutes=4,
        batch_sizes=(16, 32), lr_min=1e-4, lr_max=0.03, optimizers=("adam",),
        pruner_startup_trials=3, pruner_min_trials=3,
    )
    reports = {}
    for mode in MODES:
        run_dir = output / mode
        status = run(argparse.Namespace(**settings, output=run_dir, pruner=mode), record_progress=True)
        if status:
            raise RuntimeError(f"{mode} 训练失败（退出码 {status}），请查看 {run_dir}")
        reports[mode] = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))

    result = compare(reports)
    summary = output / "comparison.json"
    summary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    figure = output / "pruning_comparison.png"
    plot_comparison(result, figure)
    baseline, guided = (result["runs"][mode] for mode in MODES)
    print(f"同一批 {TRIALS} 组配置｜搜索轮数 {baseline['search_epochs']} → {guided['search_epochs']}"
          f"｜少跑 {result['search_epochs_saved_fraction']:.1%}｜提前停止 {guided['pruned']} 组")
    print(f"最佳验证转向 MSE {baseline['best_validation_steering_mse']:.6f} → "
          f"{guided['best_validation_steering_mse']:.6f}")
    print(f"对照报告 {summary}\n配图 {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

