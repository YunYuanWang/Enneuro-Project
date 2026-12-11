"""Compare random and Benchmark-guided steering searches on real vehicle images."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from eneuro.agent import EventLogger, ExpertAdvisor, SearchResult, SearchSpace, create_search
from eneuro.agent.car_executor import CarBehavioralCloningExecutor
from eneuro.agent.donkeycar_executor import DonkeyCarSteeringExecutor
from eneuro.agent.evaluation import plot_anytime


SPACE = SearchSpace(lr=(1e-5, 3e-3), batch_size=(16, 32, 64), optimizer=("sgd", "adam"))
CURRENT_TRIALS = 4
HISTORY_TRIALS = 12
CURRENT_SEED = 7
HISTORY_SEED = 23
TRAINING_SEED = 42
EPOCHS = 2
IMAGE_SIZE = (16, 8)
MAX_SAMPLES = 256
DEFAULT_DATA = {
    "car": Path(r"D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data"),
    "donkeycar": Path(r"D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data"),
}


def resolve_data(path: Path, dataset: str) -> Path:
    path = path.resolve(strict=True)
    if dataset == "donkeycar":
        return path
    for candidate in (path, path / "data", path / "data_merged"):
        if (candidate / "driving_log.csv").is_file():
            return candidate
    raise FileNotFoundError(f"找不到车辆数据 driving_log.csv：{path}")


def make_executor(
    path: Path, dataset: str, samples: int, *, device: str, device_id: int,
) -> CarBehavioralCloningExecutor:
    executor_type = CarBehavioralCloningExecutor if dataset == "car" else DonkeyCarSteeringExecutor
    return executor_type(
        path, epochs=EPOCHS, seed=TRAINING_SEED, device=device, device_id=device_id,
        backend="cupy" if device == "cuda" else "auto",
        image_size=IMAGE_SIZE, max_samples=samples,
    )


def run_search(
    output: Path,
    *,
    executor: CarBehavioralCloningExecutor,
    protocol: dict,
    seed: int,
    trials: int,
    benchmark: Path | None = None,
) -> SearchResult:
    logger = EventLogger()
    advisor = ExpertAdvisor({"benchmark": benchmark}, protocol, SPACE, logger) if benchmark else None
    search = create_search(
        "random", executor, SPACE, n_trials=trials, seed=seed, logger=logger, expert_advisor=advisor,
    )
    result = search.run()
    logger.write_json(output / "report.json", {**result.to_dict(), "protocol": protocol, "strategy": "random"})
    logger.write_jsonl(output / "events.jsonl", result.events)
    if len(result.trials) != trials or any(trial["result"]["status"] != "completed" for trial in result.trials):
        raise RuntimeError(f"并非所有候选都正常完成，请查看 {output / 'report.json'}")
    return result


def configs(result: SearchResult) -> list[dict]:
    return [trial["config"] for trial in result.trials]


def summarize(result: SearchResult) -> dict:
    return {
        "trial_count": len(result.trials),
        "best_validation_mse": result.best_result.objective,
        "best_config": result.best_config,
        "first_validation_mse": result.trials[0]["result"]["objective"],
        "first_config": result.trials[0]["config"],
        "validation_mse_by_trial": [trial["result"]["objective"] for trial in result.trials],
    }


def best_curve(result: SearchResult) -> list[dict]:
    best = float("inf")
    curve = []
    for attempt, trial in enumerate(result.trials, 1):
        best = min(best, trial["result"]["objective"])
        curve.append({"evaluations": attempt, "mean": best, "se": 0.0})
    return curve


def describe(config: dict) -> str:
    return f"{config['optimizer']}, lr={config['lr']:.5g}, batch={config['batch_size']}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DEFAULT_DATA), default="car")
    parser.add_argument("--data-dir", type=Path, help="车辆数据目录。Car 分支支持数据集父目录或包含 driving_log.csv 的目录。")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--device-id", type=int, default=0, help="CUDA 逻辑设备编号。")
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    parser.add_argument("--output", type=Path, help="输出目录，默认在 artifacts 下新建带时间戳的目录。")
    parser.add_argument("--plot", action="store_true", help="将两组的当前最优验证 MSE 绘制为 SVG。")
    args = parser.parse_args()
    if args.max_samples < 20:
        parser.error("--max-samples 至少为 20")
    if args.device_id < 0:
        parser.error("--device-id 必须为非负整数")

    path = resolve_data(args.data_dir or DEFAULT_DATA[args.dataset], args.dataset)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    artifact_name = "agent_midterm_car_expert_cuda" if args.device == "cuda" else "agent_midterm_car_expert"
    output = (args.output or ROOT / "artifacts" / artifact_name / stamp).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"输出目录已有文件，请使用新目录：{output}")

    device_options = {"device": args.device, "device_id": args.device_id}
    executor = make_executor(path, args.dataset, args.max_samples, **device_options)
    protocol = {**executor.verification_protocol(), "task": args.dataset + "_steering_regression"}
    print(f"车辆转向回归 · {path} · {protocol['device']} / {protocol['backend']}"
          f" · 每组候选训练 {EPOCHS} 轮", flush=True)
    history = run_search(
        output / "historical", executor=executor, protocol=protocol, seed=HISTORY_SEED, trials=HISTORY_TRIALS,
    )
    print(f"历史 {HISTORY_TRIALS} 次试验，最佳验证 MSE {history.best_result.objective:.6g}"
          f" · {describe(history.best_config)}", flush=True)

    current = {
        "executor": executor, "protocol": protocol,
        "seed": CURRENT_SEED, "trials": CURRENT_TRIALS,
    }
    plain = run_search(output / "baseline", **current)
    guided = run_search(output / "with_expert", benchmark=output / "historical" / "report.json", **current)

    # A real historical report on a different split verifies the advisor's rejection path.
    different_split = make_executor(path, args.dataset, args.max_samples, **device_options)
    different_split.train_ratio -= 0.1
    other_protocol = {**different_split.verification_protocol(), "task": protocol["task"]}
    run_search(
        output / "historical_other_split", executor=different_split, protocol=other_protocol,
        seed=HISTORY_SEED, trials=CURRENT_TRIALS,
    )
    mismatch = run_search(
        output / "protocol_mismatch", benchmark=output / "historical_other_split" / "report.json", **current,
    )

    [application] = guided.experts["applications"]
    [consultation] = guided.experts["consultations"]
    [rejection] = mismatch.experts["consultations"]
    if (
        consultation["usage"] != "candidate_queued"
        or application["trial_id"] != 0
        or application["proposed"] != plain.trials[0]["config"]
        or application["candidate"] != history.best_config
        or configs(guided) != [history.best_config, *configs(plain)[1:]]
        or configs(guided)[0] == configs(plain)[0]
    ):
        raise RuntimeError("未验证只有首个候选由同协议历史配置替换")
    if not (
        protocol["split_fingerprint"] != other_protocol["split_fingerprint"]
        and rejection["usage"] == "protocol_mismatch"
        and not mismatch.experts["applications"]
        and configs(mismatch) == configs(plain)
        and summarize(mismatch)["validation_mse_by_trial"] == summarize(plain)["validation_mse_by_trial"]
    ):
        raise RuntimeError("划分不同的历史建议未按预期回退")

    summary = {
        "protocol": protocol,
        "current_proposal_seed": CURRENT_SEED,
        "historical_proposal_seed": HISTORY_SEED,
        "historical": summarize(history),
        "random": summarize(plain),
        "guided": summarize(guided),
        "mismatched_history": summarize(mismatch),
        "matched_replacement": application,
        "mismatched_history_decision": rejection["usage"],
        "same_remaining_candidates": True,
    }
    EventLogger().write_json(output / "comparison.json", summary)
    print(f"随机组第 1 次 · {describe(plain.trials[0]['config'])}")
    print(f"引导组第 1 次 · {describe(guided.trials[0]['config'])}")
    print(f"两组后 3 个配置相同 · 最佳验证 MSE "
          f"{plain.best_result.objective:.6g} → {guided.best_result.objective:.6g}")
    print("历史划分不一致时回退到相同随机配置和验证结果。")
    if args.plot:
        chart = output / "validation_comparison.svg"
        curves = {"Random search": best_curve(plain), "Benchmark-guided": best_curve(guided)}
        if plot_anytime(chart, curves, "Best validation steering MSE", runs=1):
            print(f"对照图 {chart}")
        else:
            print("生成对照图需要 matplotlib。")
    print(f"报告与事件 {output}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())

