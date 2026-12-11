"""在车辆模型训练中复现数值故障和检查点损坏，展示 Critic 判定与恢复。"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime
from math import isclose, isfinite
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from eneuro.agent import CarBehavioralCloningExecutor, SearchSpace
from eneuro.agent.donkeycar_executor import DonkeyCarSteeringExecutor
from eneuro.agent.timed_search import run_timed_search
from eneuro.agent.training_state import file_sha256
from eneuro.agent.trial_tools import TrialTools, read_checkpoint


SCENARIOS = {
    "nonfinite": ("nonfinite_metric", "stop_trial", "内存中的训练集转向标签"),
    "checkpoint": ("checkpoint_invalid", "report", "生成清单后写入的候选检查点文件"),
}
FAULT_TRIAL = 1
SEARCH_EPOCHS = 2


def _fixture(root: Path, dataset: str) -> Path:
    import cv2

    root.mkdir()
    rng = np.random.default_rng(17)
    rows = ["center,steering"]
    for index in range(16):
        angle = round((index % 5 - 2) * 0.1, 2)
        name = f"{index}_{angle}.jpg"
        image = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
        encoded, data = cv2.imencode(".jpg", image)
        if not encoded:
            raise RuntimeError(f"无法生成演示图像 {name}")
        (root / name).write_bytes(data.tobytes())
        rows.append(f"{name},{angle}")
    if dataset == "car":
        (root / "driving_log.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


def _is_fault_candidate(directory: Path) -> bool:
    return directory.parent.name == f"{FAULT_TRIAL:04d}" and directory.name == "candidate"


def _inject_nonfinite(executor):
    def execute(config, report_progress, *, checkpoint, **kwargs):
        if not _is_fault_candidate(checkpoint.parent):
            return executor.execute_with_progress(config, report_progress, checkpoint=checkpoint, **kwargs)

        saved = []

        def poison_next_epoch(epoch, objective):
            stop = report_progress(epoch, objective)
            if epoch == 1 and not stop:
                rows = executor._splits[0]
                print(f"[故障注入] 试验 {FAULT_TRIAL + 1} 第 1 轮正常完成，下一轮读取到 NaN 转向标签", flush=True)
                for index in executor._training_indices:
                    row = rows[index]
                    saved.append((row, row["steering"]))
                    row["steering"] = float("nan")
            return stop

        try:
            return executor.execute_with_progress(config, poison_next_epoch, checkpoint=checkpoint, **kwargs)
        finally:
            for row, steering in saved:
                row["steering"] = steering

    return SimpleNamespace(
        epochs=executor.epochs, execute_with_progress=execute, evaluate_final=executor.evaluate_final,
        verification_protocol=executor.verification_protocol,
    )


class DamagedCheckpointTools(TrialTools):
    """Break one newly written checkpoint between worker output and verification."""

    def start_training(self, config, *, directory, checkpoint, **kwargs):
        outcome = super().start_training(config, directory=directory, checkpoint=checkpoint, **kwargs)
        if _is_fault_candidate(directory) and outcome.result.status == "completed" and outcome.manifest is not None:
            with checkpoint.open("r+b") as stream:
                first_byte = stream.read(1)
                stream.seek(0)
                stream.write(bytes([first_byte[0] ^ 1]))
            print(f"[故障注入] 试验 {FAULT_TRIAL + 1} 训练完成，写出清单后修改候选检查点字节", flush=True)
        return outcome


def _check(condition, message):
    if not condition:
        raise RuntimeError(message)


def _checkpoint_equal(expected, actual):
    if isinstance(expected, np.ndarray):
        return (isinstance(actual, np.ndarray) and expected.shape == actual.shape
                and np.allclose(expected, actual, rtol=1e-6, atol=1e-8))
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(_checkpoint_equal(expected[k], actual[k]) for k in expected)
    if isinstance(expected, (list, tuple)):
        return len(expected) == len(actual) and all(
            _checkpoint_equal(left, right) for left, right in zip(expected, actual, strict=True)
        )
    return expected == actual


def _train(executor, tools, config, checkpoint, budget, *, resume_from=None, on_epoch=None):
    checkpoint.parent.mkdir()
    deadline = perf_counter() + budget
    if tools is None:
        result = executor.execute(config, checkpoint=checkpoint, resume_from=resume_from, on_epoch=on_epoch,
                                  deadline=deadline)
        _check(result.status == "completed", f"训练未完成 {result.error}")
        return result, None

    outcome = tools.start_training(config, deadline=deadline, directory=checkpoint.parent, checkpoint=checkpoint,
                                   resume_from=resume_from, on_epoch=on_epoch or (lambda *_: None),
                                   report_progress=lambda *_: False)
    _check(outcome.exit_code == 0 and outcome.result.status == "completed" and outcome.manifest is not None,
           f"训练子进程未完成，请查看 {outcome.stderr}")
    read_checkpoint(checkpoint, outcome.manifest, config=config, protocol=outcome.protocol,
                    expected_epochs=executor.epochs)
    return outcome.result, outcome


def _resume(executor, tools, active: dict, accepted_objective: float, output: Path, budget: float) -> dict:
    config = active["config"]
    source = Path(active["checkpoint"])
    source_digest = file_sha256(source)
    prior = executor.evaluate_checkpoint(config, source, deadline=perf_counter() + budget)
    _check(prior["epoch"] == SEARCH_EPOCHS
           and isclose(prior["objective"], accepted_objective, rel_tol=1e-6, abs_tol=1e-8),
           "恢复来源的训练轮次或复评分数与已通过的候选不一致")

    resumed = output / "resumed" / "checkpoint.bin"
    uninterrupted = output / "uninterrupted" / "checkpoint.bin"
    observed = []

    def show_epoch(epoch, loss, validation):
        observed.append(epoch)
        print(f"[恢复训练] epoch {epoch} | 训练损失 {loss:.6g} | 验证 MSE {validation:.6g}", flush=True)

    print(f"[恢复训练] 加载试验 {active['trial_id'] + 1} 的第 {prior['epoch']} 轮检查点", flush=True)
    continued, outcome = _train(executor, tools, config, resumed, budget, resume_from=source, on_epoch=show_epoch)
    if tools is None:
        verified = executor.evaluate_checkpoint(config, resumed, deadline=perf_counter() + budget)
    else:
        assessed = tools.run_evaluation(config, deadline=perf_counter() + budget, directory=resumed.parent,
                                        checkpoint=resumed, manifest=outcome.manifest, protocol=outcome.protocol,
                                        expected_epochs=executor.epochs)
        _check(assessed.exit_code == 0 and assessed.result.status == "completed",
               f"续训检查点独立复评失败，请查看 {assessed.stderr}")
        verified = assessed.result.metrics
    continuous, _ = _train(executor, tools, config, uninterrupted, budget)
    _check(
        observed == [executor.epochs] and verified["epoch"] == executor.epochs
        and isclose(continued.objective, verified["objective"], rel_tol=1e-6, abs_tol=1e-8)
        and isclose(continuous.objective, verified["objective"], rel_tol=1e-6, abs_tol=1e-8)
        and file_sha256(source) == source_digest,
        "续训检查点复评、连续训练结果或来源检查点完整性验证失败",
    )
    # 两个检查点均由本次演示训练产生，续训文件已经通过上面的独立复评。
    with resumed.open("rb") as resumed_file, uninterrupted.open("rb") as uninterrupted_file:
        actual = pickle.load(resumed_file)
        expected = pickle.load(uninterrupted_file)
    model_equivalent = _checkpoint_equal(expected["model_state"], actual["model_state"])
    optimizer_equivalent = _checkpoint_equal(expected["optim_state"], actual["optim_state"])
    _check(model_equivalent and optimizer_equivalent, "续训与连续训练的模型或优化器状态不一致")
    print(f"[恢复验证] 续训检查点复评 MSE {verified['objective']:.8g}，连续训练 MSE {continuous.objective:.8g}",
          flush=True)
    print("[恢复验证] 模型和优化器状态与同配置的连续训练一致", flush=True)
    return {
        "source_checkpoint": str(source), "source_epoch": prior["epoch"], "source_validation_mse": prior["objective"],
        "source_sha256": source_digest,
        "resumed_checkpoint": str(resumed), "uninterrupted_checkpoint": str(uninterrupted), "resumed_epochs": observed,
        "resumed_validation_mse": continued.objective, "verified_validation_mse": verified["objective"],
        "uninterrupted_validation_mse": continuous.objective, "model_state_equivalent": model_equivalent,
        "optimizer_state_equivalent": optimizer_equivalent, "isolated_worker": tools is not None,
    }


def _fault_evidence(scenario: str, directory: Path) -> dict:
    evidence_path = directory / "evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    epochs = [json.loads(line) for line in (directory / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    if scenario == "nonfinite":
        _check(len(epochs) == 1 and epochs[0]["epoch"] == 1 and isfinite(epochs[0]["loss"])
               and isfinite(epochs[0]["validation"]) and evidence["failure_code"] == "nonfinite_metric",
               f"没有找到首轮正常、次轮训练失败的证据 {evidence_path}")
        return {"evidence": str(evidence_path), "last_completed_epoch": 1, "first_epoch_loss": epochs[0]["loss"]}

    checkpoint = Path(evidence["checkpoint"])
    manifest_path = Path(evidence["checkpoint_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_digest = file_sha256(checkpoint)
    expected_digest = manifest["checkpoint"]["sha256"]
    same_size = checkpoint.stat().st_size == manifest["checkpoint"]["size_bytes"]
    _check(evidence["exit_code"] == 0 and [row["epoch"] for row in epochs] == list(range(1, SEARCH_EPOCHS + 1))
           and all(isfinite(row["loss"]) and isfinite(row["validation"]) for row in epochs)
           and evidence["failure_code"] == "checkpoint_invalid" and same_size and actual_digest != expected_digest,
           f"没有找到子进程正常退出后检查点摘要变化的证据 {evidence_path}")
    return {"evidence": str(evidence_path), "worker_exit_code": evidence["exit_code"],
            "manifest_sha256": expected_digest, "actual_sha256": actual_digest, "checkpoint_size_unchanged": same_size,
            "validation_mse_before_verification": epochs[-1]["validation"]}


def run_scenario(scenario: str, dataset: str, data: Path, max_samples: int, output: Path, budget: float,
                 *, device: str = "cpu", device_id: int = 0) -> None:
    builder, worker_kind = ((CarBehavioralCloningExecutor, "car") if dataset == "car"
                            else (DonkeyCarSteeringExecutor, "donkey"))
    options = {"data_dir": str(data), "device": device, "device_id": device_id, "backend": "cupy",
               "epochs": SEARCH_EPOCHS,
               "refit_epochs": 1, "max_samples": max_samples, "image_size": (16, 16), "seed": 17}
    executor = builder(**options)
    numeric = scenario == "nonfinite"
    print(f"\n[演示] {scenario} | {executor.device_name} | 数据 {data}", flush=True)
    status = run_timed_search(
        _inject_nonfinite(executor) if numeric else executor,
        SearchSpace(lr=(0.0008, 0.0012), batch_size=(4,), optimizer=("adam",)), budget_s=budget,
        trials=FAULT_TRIAL + 1, seed=17, output=output, protocol={}, plot_ylabel="Validation MSE",
        format_validation=lambda value: f" MSE {value:.6g}",
        format_epoch_validation=lambda value: f" MSE {value:.6g}",
        format_test=lambda metrics: f" MSE {metrics['test_mse']:.6g}",
        critic=True, trial_tools=None if numeric else DamagedCheckpointTools(worker_kind, options),
    )
    history_path = output / "critic_history.jsonl"
    _check(status == 0, f"搜索未成功完成，请查看 {output}")
    history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()]
    _check(len(history) == FAULT_TRIAL + 1, f"试验数量与预期不符，请查看 {history_path}")
    accepted, rejected = history
    reason, action, origin = SCENARIOS[scenario]
    _check(
        accepted["decision"]["status"] == "passed" and "reproducibility" in accepted["decision"]["checks"]
        and rejected["decision"]["status"] == "failed" and rejected["decision"]["reason_code"] == reason
        and rejected["action"]["kind"] == action and rejected["rollback"] and rejected["active"] == accepted["active"],
        f"Critic 判定或回滚与预期不符，请查看 {history_path}",
    )
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    _check(report["best_config"] == accepted["config"] and report["best_config"] != rejected["config"]
           and report["trials"][FAULT_TRIAL]["result"]["status"] == "failed"
           and report["trials"][FAULT_TRIAL]["result"]["objective"] is None,
           f"被拒绝的试验进入了有效排名，请查看 {report_path}")
    evidence = _fault_evidence(scenario, Path(rejected["evidence_dir"]))
    print(f"[Critic] {reason} | {rejected['decision']['reason']} | 动作 {action}", flush=True)
    if not numeric:
        print(f"[Critic] 子进程退出码 0 | 文件大小相同 | 清单摘要 {evidence['manifest_sha256'][:12]} "
              f"实际摘要 {evidence['actual_sha256'][:12]} | 候选验证 MSE {evidence['validation_mse_before_verification']:.6g}",
              flush=True)
    print(f"[注入点] {origin} | 证据 {evidence['evidence']}", flush=True)
    print(f"[回滚] 故障候选已排除，保留试验 {rejected['active']['trial_id'] + 1} 的已验证检查点", flush=True)
    recovery_options = {**options, "epochs": SEARCH_EPOCHS + 1}
    recovery = _resume(builder(**recovery_options), None if numeric else TrialTools(worker_kind, recovery_options),
                       rejected["active"], accepted["objective"], output, budget)
    summary_path = output / "recovery_demo.json"
    summary_path.write_text(json.dumps({
        "scenario": scenario, "known_injection_origin": origin, "failed_attempt": rejected["decision"],
        "device": device, "device_id": device_id, "device_name": executor.device_name,
        "rollback": rejected["rollback"], "action": action, "history": str(history_path), "fault_evidence": evidence,
        "recovery": recovery,
    }, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[验证通过] {summary_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("all", *SCENARIOS), default="all")
    parser.add_argument("--dataset", choices=("car", "donkeycar"), default="car")
    parser.add_argument("--data-dir", type=Path, help="车辆数据目录，省略时生成 16 张演示图像")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="训练与复评设备")
    parser.add_argument("--device-id", type=int, default=0, help="从 0 起的 CUDA 设备编号")
    parser.add_argument("--max-samples", type=int, default=16, help="从数据目录读取的样本上限")
    parser.add_argument("--output", type=Path, help="保存训练证据和恢复结果的新目录")
    parser.add_argument("--budget-seconds", type=float, default=90, help="每个场景的搜索时间预算")
    args = parser.parse_args()
    if args.max_samples < 8 or not isfinite(args.budget_seconds) or args.budget_seconds <= 0:
        parser.error("--max-samples 至少为 8，--budget-seconds 必须为有限正数")
    if args.device_id < 0:
        parser.error("--device-id 必须为非负整数")
    data = args.data_dir.resolve() if args.data_dir is not None else None
    if data is not None:
        if args.dataset == "car" and not (data / "driving_log.csv").is_file():
            data = next((data / name for name in ("data", "data_merged") if (data / name / "driving_log.csv").is_file()), data)
        if not data.is_dir() or (args.dataset == "car" and not (data / "driving_log.csv").is_file()):
            parser.error(f"未找到 {args.dataset} 数据目录 {data}")

    default = ROOT / "artifacts" / f"agent_critic_recovery_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output = (args.output or default).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if data is None:
        data = _fixture(output / "fixture", args.dataset)
    scenarios = SCENARIOS if args.scenario == "all" else (args.scenario,)
    for scenario in scenarios:
        run_scenario(scenario, args.dataset, data, args.max_samples, output / scenario, args.budget_seconds,
                     device=args.device, device_id=args.device_id)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
