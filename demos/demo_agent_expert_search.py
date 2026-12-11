"""让 Benchmark 专家把历史候选带入当前搜索，并用 CPU 训练复验。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from eneuro.agent import EventLogger, ExpertAdvisor, MNISTExecutor, SearchResult, SearchSpace, create_search, make_tiny_mnist
from eneuro.agent.evaluation import plot_anytime


SPACE = SearchSpace(lr=(1e-5, 1e-1), batch_size=(16, 32, 64), optimizer=("sgd", "adam"))
DATA_SEED = 30
SPLIT_SEED = 31
HISTORY_SEED = 23
CURRENT_SEED = 7
HISTORY_TRIALS = 12
CURRENT_TRIALS = 4
SAMPLES = 400
FEATURES = 24
VALIDATION_SAMPLES = 120
EPOCHS = 1


def run_search(output: Path, *, split_seed: int, seed: int, trials: int,
               benchmark: Path | None = None) -> SearchResult:
    x, y = make_tiny_mnist(seed=DATA_SEED, samples=SAMPLES, features=FEATURES)
    indices = np.random.default_rng(split_seed).permutation(len(x))
    train, validation = indices[:-VALIDATION_SAMPLES], indices[-VALIDATION_SAMPLES:]
    executor = MNISTExecutor(x[train], y[train], x[validation], y[validation],
                             epochs=EPOCHS, seed=seed, max_samples=None)
    protocol = {
        "task": "classification",
        "data": "make_tiny_mnist",
        "data_seed": DATA_SEED,
        "split_seed": split_seed,
        "train_samples": len(train),
        "validation_samples": len(validation),
        "features": FEATURES,
        "model": "linear_softmax",
        "epochs": EPOCHS,
        "objective": "validation_error_rate",
    }
    logger = EventLogger()
    advisor = ExpertAdvisor({"benchmark": benchmark}, protocol, SPACE, logger) if benchmark else None
    search = create_search("random", executor, SPACE, n_trials=trials, seed=seed, logger=logger,
                           expert_advisor=advisor)
    result = search.run()
    logger.write_json(output / "report.json", {**result.to_dict(), "protocol": protocol, "strategy": "random"})
    logger.write_jsonl(output / "events.jsonl", result.events)
    if executor.calls != trials or any(trial["result"]["status"] != "completed" for trial in result.trials):
        raise RuntimeError(f"CPU 训练未完成全部试验，请查看 {output / 'report.json'}")
    return result


def describe(config: dict) -> str:
    return f"{config['optimizer']}, lr={config['lr']:.4g}, batch={config['batch_size']}"


def best_curve(result: SearchResult) -> list[dict]:
    best_error = float("inf")
    curve = []
    for attempt, trial in enumerate(result.trials, start=1):
        best_error = min(best_error, trial["result"]["objective"])
        curve.append({"evaluations": attempt, "mean": best_error, "se": 0.0})
    return curve


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "agent_midterm" / "search",
                        help="报告、事件和对照图的输出目录")
    parser.add_argument("--plot", action="store_true", help="用 matplotlib 输出验证误差对照图")
    args = parser.parse_args()
    output = args.output.resolve()

    print(f"固定种子 CPU softmax 演示 · {SAMPLES} 个合成样本 · 每个配置训练 {EPOCHS} 个 epoch", flush=True)
    print(f"预先生成历史 Benchmark · {HISTORY_TRIALS} 次试验不占当前预算 · 历史种子 {HISTORY_SEED}", flush=True)
    history = run_search(output / "historical", split_seed=SPLIT_SEED, seed=HISTORY_SEED, trials=HISTORY_TRIALS)
    other_split = output / "historical_other_split"
    run_search(other_split, split_seed=SPLIT_SEED + 1, seed=HISTORY_SEED, trials=HISTORY_TRIALS)
    history_accuracy = history.best_result.metrics["accuracy"]
    print(f"历史最优 {history_accuracy:.2%} · {describe(history.best_config)}", flush=True)

    print(f"当前对照 · 每组 {CURRENT_TRIALS} 次随机搜索 · 同一划分与训练种子 {CURRENT_SEED}", flush=True)
    current = {"split_seed": SPLIT_SEED, "seed": CURRENT_SEED, "trials": CURRENT_TRIALS}
    baseline = run_search(output / "baseline", **current)
    advised = run_search(output / "with_expert", benchmark=output / "historical" / "report.json", **current)
    mismatch = run_search(output / "protocol_mismatch", benchmark=other_split / "report.json", **current)

    [application] = advised.experts["applications"]
    [consultation] = advised.experts["consultations"]
    [mismatch_consultation] = mismatch.experts["consultations"]
    first_baseline, first_advised = baseline.trials[0], advised.trials[0]
    if (consultation["usage"] != "candidate_queued"
            or application["expert"] != "benchmark" or application["trial_id"] != 0
            or application["proposed"] != first_baseline["config"]
            or application["candidate"] != history.best_config
            or first_advised["config"] != history.best_config
            or first_advised["config"] == first_baseline["config"]):
        raise RuntimeError(f"历史候选未进入第一轮 CPU 复验，请查看 {output / 'with_expert' / 'report.json'}")
    if (mismatch_consultation["usage"] != "protocol_mismatch"
            or mismatch.experts["applications"] or mismatch.trials != baseline.trials):
        raise RuntimeError(f"划分不同的历史候选改变了搜索，请查看 {output / 'protocol_mismatch' / 'report.json'}")

    current_accuracy = first_advised["result"]["metrics"]["accuracy"]
    baseline_accuracy = baseline.best_result.metrics["accuracy"]
    advised_accuracy = advised.best_result.metrics["accuracy"]
    print(f"专家建议进入第 1 次试验 · {describe(application['proposed'])} → {describe(application['candidate'])}")
    print(f"当前复验历史候选 · 验证准确率 {current_accuracy:.2%}")
    print(" 试验    随机搜索    专家引导")
    for attempt, (plain, guided) in enumerate(zip(baseline.trials, advised.trials), start=1):
        print(f"{attempt:>5}     {plain['result']['metrics']['accuracy']:>7.2%}     "
              f"{guided['result']['metrics']['accuracy']:>7.2%}")
    delta = 100 * (advised_accuracy - baseline_accuracy)
    print(f"同预算最优准确率 · {baseline_accuracy:.2%} → {advised_accuracy:.2%} · {delta:+.2f} 个百分点")
    print(f"历史划分种子 {SPLIT_SEED + 1} 与当前 {SPLIT_SEED} 不一致 · {mismatch_consultation['usage']} · 候选序列与随机搜索一致")

    if args.plot:
        chart = output / "validation_comparison.svg"
        curves = {"random_search": best_curve(baseline), "Benchmark-guided search": best_curve(advised)}
        if plot_anytime(chart, curves, "Best validation error rate", runs=1):
            print(f"对照图 {chart}")
        else:
            print("生成对照图需要 matplotlib。")
    print(f"报告与事件 {output}")
    return 0


if __name__ == "__main__":
    # PowerShell 7 按 UTF-8 读取重定向的输出，Windows Python 可能默认采用系统代码页。
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
