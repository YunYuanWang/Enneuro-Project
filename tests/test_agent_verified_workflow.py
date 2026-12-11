"""Run event intake, verification and rollback through the timed Agent entry."""

import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from eneuro.agent import MedianPruner, SearchSpace, TrialResult, publish_event
from eneuro.agent._cli import add_workflow_arguments, run_from_sources
from eneuro.agent.timed_search import run_timed_search
from eneuro.agent.trial_tools import WorkerOutcome


class ProgressiveExecutor:
    epochs = 2

    def __init__(self):
        self.values = iter((0.2, 0.2, 0.1, 0.3, 0.8))
        self.configs = []
        self.refit = None

    def execute_with_progress(self, config, report_progress, *, deadline, on_epoch, checkpoint):
        self.configs.append(config)
        value = next(self.values)
        for epoch in range(1, self.epochs + 1):
            on_epoch(epoch, value, value)
            if report_progress(epoch, value):
                checkpoint.write_bytes(b"model")
                return TrialResult(float("inf"), {"epochs_completed": epoch}, status="pruned")
        checkpoint.write_bytes(b"model")
        return TrialResult(value, {"epochs_completed": self.epochs})

    def evaluate_final(self, config, *, on_epoch, checkpoint):
        self.refit = config
        checkpoint.write_bytes(b"refit")
        return {"objective": 0.2, "epochs_completed": self.epochs}


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_external_trigger_verifies_and_restores_last_accepted_candidate(tmp_path):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    add_workflow_arguments(parser)
    trigger = {"event_id": "unique-anomaly", "source": "trainer", "type": "anomaly",
               "object": {"experiment_id": "external-run", "config": {"lr": -2}}, "summary": "loss grew"}
    snapshot = tmp_path / "status.json"
    snapshot.write_text(json.dumps(trigger), encoding="utf-8")
    inbox = tmp_path / "inbox.jsonl"
    publish_event(inbox, trigger)
    publish_event(inbox, {**trigger, "event_id": "completed", "type": "completed"})
    output = tmp_path / "runs"
    args = parser.parse_args([
        "--output", str(output), "--critic", "--event-inbox", str(inbox),
        "--experiment-status", str(snapshot), "--event-polls", "1", "--event-max-runs", "2",
    ])
    executor = ProgressiveExecutor()

    def run(run_args):
        return run_timed_search(
            executor, SearchSpace(), budget_s=20, trials=3, seed=42, output=run_args.output,
            protocol={"objective": "validation_loss", "split": "fixed", "epochs": 2},
            plot_ylabel="objective", format_validation=str, format_epoch_validation=str, format_test=str,
            pruner=MedianPruner(startup_trials=1, warmup_epochs=0, min_trials=1),
            critic=run_args.critic, trigger=run_args.trigger,
        )

    assert run_from_sources(parser, args, run) == 0
    [run_directory] = output.iterdir()
    report = json.loads((run_directory / "report.json").read_text(encoding="utf-8"))
    assert report["trigger"]["event_id"] == "unique-anomaly"
    assert report["search"]["trial_counts"] == {"completed": 1, "failed": 1, "pruned": 1, "timed_out": 0}
    assert len(executor.configs) == 5
    assert executor.configs[0] == executor.configs[1] == executor.refit == report["best_config"]
    assert executor.configs[2] == executor.configs[3]
    assert all(config["lr"] > 0 for config in executor.configs)
    history = _jsonl(Path(report["critic"]["history"]))
    assert [record["decision"]["status"] for record in history] == ["passed", "failed", "early_stop"]
    assert "outside tolerance" in history[1]["decision"]["reason"]
    assert [record["rollback"] for record in history] == [False, True, False]
    assert report["critic"]["replay_completed_epochs"] == 4
    assert report["search"]["training_completed_epochs"] == report["search"]["completed_epochs"] + 4
    assert report["critic"]["active"] == history[0]["active"] == history[1]["active"] == history[2]["active"]
    assert Path(report["critic"]["active"]["checkpoint"]).is_file()
    events = _jsonl(run_directory / "events.jsonl")
    assert events[0]["event"] == "trigger"
    assert [event["trial_id"] for event in events if event["event"] == "rollback"] == [1]


def test_timed_workflow_rejects_executor_protocol_drift_before_replay(tmp_path):
    class ChangedSplitExecutor(ProgressiveExecutor):
        def verification_protocol(self):
            return {"split": "unexpected"}

    executor = ChangedSplitExecutor()
    output = tmp_path / "drift"
    assert run_timed_search(
        executor, SearchSpace(), budget_s=20, trials=1, seed=42, output=output,
        protocol={"objective": "validation_loss", "split": "fixed", "epochs": 2},
        plot_ylabel="objective", format_validation=str, format_epoch_validation=str, format_test=str, critic=True,
    ) == 1
    [record] = _jsonl(output / "critic_history.jsonl")
    assert record["decision"]["status"] == "failed"
    assert "consistency" in record["decision"]["reason"]
    assert record["replay"] is None
    assert record["active"] is None
    assert len(executor.configs) == 1


def test_missing_observations_are_recorded_without_copying_expected_fields(tmp_path):
    executor = ProgressiveExecutor()
    output = tmp_path / "observations"
    assert run_timed_search(
        executor, SearchSpace(), budget_s=20, trials=1, seed=42, output=output,
        protocol={"objective": "validation_loss", "split": "fixed", "epochs": 2},
        plot_ylabel="objective", format_validation=str, format_epoch_validation=str, format_test=str, critic=True,
    ) == 0
    [record] = _jsonl(output / "critic_history.jsonl")
    evidence = json.loads((Path(record["evidence_dir"]) / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["expected_protocol"]["split"] == "fixed"
    assert evidence["observed_protocol"] == {}
    assert "protocol.split" in record["decision"]["unknowns"]
    assert "protocol.split" in evidence["unknowns"]
    assert "exit_code" in record["decision"]["unknowns"]


def test_worker_oom_requeues_new_candidate_and_initialization_failure_stops_run(tmp_path):
    class FailedWorker:
        def start_training(self, config, *, directory, **_):
            code = "oom" if config["batch_size"] == 64 else "worker_initialization_failed"
            stderr = directory / "train.stderr.log"
            stderr.write_text(code, encoding="utf-8")
            return WorkerOutcome(TrialResult(float("inf"), {}, status="failed", error=code),
                                 {}, 1, stderr, failure_code=code)

    output = tmp_path / "worker-failures"
    assert run_timed_search(
        ProgressiveExecutor(), SearchSpace(batch_size=(16, 64)), budget_s=20, trials=3, seed=42, output=output,
        protocol={}, plot_ylabel="objective", format_validation=str, format_epoch_validation=str,
        format_test=str, trial_tools=FailedWorker(),
    ) == 1
    records = _jsonl(output / "critic_history.jsonl")
    assert [record["trial_id"] for record in records] == [0, 1]
    assert [record["config"]["batch_size"] for record in records] == [64, 16]
    assert [record["action"]["kind"] for record in records] == ["requeue", "stop_run"]
    assert all(record["rollback"] is False for record in records)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["best_config"] is None
    assert report["search"]["stop_reason"] == "trial_failed"


def test_restoring_search_rejects_changed_verified_dataset(tmp_path):
    class VersionedExecutor(ProgressiveExecutor):
        def __init__(self, dataset_version):
            super().__init__()
            self.dataset_version = dataset_version

        def verification_protocol(self):
            return {"dataset_version": self.dataset_version, "epochs": 2}

    options = dict(budget_s=20, trials=1, seed=42, protocol={"data": "same-path"}, plot_ylabel="objective",
                   format_validation=str, format_epoch_validation=str, format_test=str, critic=True)
    first = tmp_path / "first"
    assert run_timed_search(VersionedExecutor("v1"), SearchSpace(), output=first, checkpoint_search=True,
                            **options) == 0
    with pytest.raises(ValueError, match="evidence protocol differs"):
        run_timed_search(VersionedExecutor("v2"), SearchSpace(), output=tmp_path / "second",
                         resume_report=first / "resume_state.json", **options)
