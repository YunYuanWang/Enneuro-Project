"""Collect attempt evidence, verify it and route the trial outcome."""

from __future__ import annotations

import json
from dataclasses import replace
from math import isclose, isfinite
from pathlib import Path
from time import perf_counter

from ..profiling.collectors import cuda_device_memory
from ..utils.model_archive import atomic_path
from .critic import TrialEvidence
from .protocol import TrialResult


def _finite(value):
    return float(value) if value is not None and isfinite(value) else None


def _write_json(path, value):
    with atomic_path(path) as temp:
        temp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False), encoding="utf-8")


def _failed_attempt(reason, code, epochs):
    return TrialResult(float("inf"), {"epochs_completed": epochs, "failure_code": code},
                       status="failed", error=reason)


class TrialVerification:
    """Run attempts serially and publish evidence before routing a verdict."""

    def __init__(self, critic, executor, output, protocol, logger, deadline, on_epoch, *, space, tools=None):
        self.critic = critic
        self.executor = executor
        self.output = output
        self.run_id = str(output)
        self.protocol = protocol
        self.logger = logger
        self.deadline = deadline
        self.on_epoch = on_epoch
        self.space = space
        self.tools = tools
        self._history = output / "critic_history.jsonl"
        self._active = None
        self._replayed_epochs = 0
        self._replay_elapsed_s = 0.0
        self._pending_retry = None
        self.stop_run = False

    def _attempt(self, directory: Path, config, report_progress):
        start = perf_counter()
        directory.mkdir(parents=True, exist_ok=False)
        log = directory / "training.jsonl"
        curve_path = directory / "validation.json"
        checkpoint = directory / "checkpoint.bin"
        curve, losses = {}, []
        memory = []
        stop_requested = False
        observed, resources, exit_code, manifest = {}, (), None, None
        refs = []
        failure_code = None
        evaluation = None

        with log.open("w", encoding="utf-8") as stream:
            def record_epoch(epoch, loss, validation):
                fraction = None
                if (self.tools is None and hasattr(self.executor, "device_id")
                        and getattr(self.executor, "device", "cuda") != "cpu"):
                    sample = cuda_device_memory()
                    if sample is not None and sample["memory_total_bytes"] > 0:
                        fraction = sample["memory_used_bytes"] / sample["memory_total_bytes"]
                        memory.append(fraction)
                losses.append(float(loss))
                stream.write(json.dumps({"epoch": epoch, "loss": _finite(loss),
                                         "validation": _finite(validation), "gpu_memory_fraction": fraction},
                                        allow_nan=False) + "\n")
                stream.flush()
                self.on_epoch(epoch, loss, validation)

            def record_progress(epoch, objective):
                nonlocal stop_requested
                curve[str(epoch)] = _finite(objective)
                stop_requested = report_progress(epoch, objective)
                return stop_requested

            if self.tools is None:
                try:
                    observer = getattr(self.executor, "verification_protocol", None)
                    if observer is not None:
                        observed = observer()
                    result = self.executor.execute_with_progress(
                        dict(config), record_progress, deadline=self.deadline, on_epoch=record_epoch,
                        checkpoint=checkpoint,
                    )
                except (FileNotFoundError, ImportError) as exc:
                    failure_code = "initialization_failed"
                    result = _failed_attempt(f"{type(exc).__name__}: {exc}", failure_code, len(losses))
                except Exception as exc:
                    failure_code = "execution_failed"
                    result = _failed_attempt(f"{type(exc).__name__}: {exc}", failure_code, len(losses))
            else:
                outcome = self.tools.start_training(
                    config, deadline=self.deadline, directory=directory, on_epoch=record_epoch,
                    report_progress=record_progress, checkpoint=checkpoint,
                )
                result, observed, exit_code = outcome.result, outcome.protocol, outcome.exit_code
                manifest, failure_code, resources = outcome.manifest, outcome.failure_code, outcome.resources
                refs.append(str(outcome.stderr))

        _write_json(curve_path, curve)
        if result.status in {"completed", "pruned"} and perf_counter() >= self.deadline:
            result = self._timeout(result)
        elif ((result.status == "completed" and (len(curve) != self.executor.epochs or stop_requested))
              or (result.status == "pruned" and (not stop_requested or not 0 < len(curve) < self.executor.epochs))):
            failure_code = "progress_mismatch"
            result = _failed_attempt("训练进度与候选结束状态不一致", failure_code, len(losses))

        if self.tools is not None:
            for resource in resources:
                sample = resource.get("cuda_memory")
                if sample is not None and sample["memory_total_bytes"] > 0:
                    memory.append(sample["memory_used_bytes"] / sample["memory_total_bytes"])
            if (result.status in {"completed", "pruned"}
                    and any(row.get("gradient_norm_status") == "nonfinite" for row in resources)):
                failure_code = "nonfinite_metric"
                result = _failed_attempt("梯度范数出现 NaN/Inf", failure_code, len(losses))
            if result.status in {"completed", "pruned"}:
                result, evaluation, tool_failure = self._verify_checkpoint(
                    directory, config, result, observed, checkpoint, manifest,
                )
                failure_code = tool_failure or failure_code
        if manifest is not None:
            refs.append(str(manifest))
        if evaluation is not None:
            refs.append(evaluation["stderr"])

        devices = [device for sample in resources for device in sample.get("gpus", ())]
        unknowns = tuple(name for name, missing in (
            ("exit_code", exit_code is None), ("gpu_memory_fraction", not memory),
            ("gradient_norm", not any(sample.get("gradient_norm") is not None
                                      or sample.get("gradient_norm_status") for sample in resources)),
            ("gpu_utilization", not any(device.get("utilization_percent") is not None for device in devices)),
            ("gpu_temperature", not any(device.get("temperature_c") is not None for device in devices)),
        ) if missing) + tuple(f"protocol.{name}" for name in sorted(self.protocol.keys() - observed.keys()))
        evidence_path = directory / "evidence.json"
        failure_code = failure_code or result.metrics.get("failure_code")
        _write_json(evidence_path, {
            "run_id": self.run_id, "trial_id": int(directory.parent.name), "attempt_id": directory.name,
            "config": dict(config), "expected_protocol": self.protocol, "observed_protocol": observed,
            "exit_code": exit_code, "failure_code": failure_code, "unknowns": unknowns,
            "resources": resources, "evaluation": evaluation,
            "training_log": str(log), "validation_curve": str(curve_path), "checkpoint": str(checkpoint),
            "checkpoint_manifest": str(manifest) if manifest is not None else None,
        })
        evidence = TrialEvidence(observed, log, curve_path, checkpoint, losses, max(memory, default=None),
                                 unknowns=unknowns, exit_code=exit_code, failure_code=failure_code,
                                 evidence_refs=(str(evidence_path), *refs))
        return result, evidence, perf_counter() - start

    def _verify_checkpoint(self, directory, config, result, observed, checkpoint, manifest):
        from .trial_tools import read_checkpoint

        epochs = result.metrics.get("epochs_completed")
        try:
            if manifest is None:
                raise ValueError("缺少检查点清单")
            read_checkpoint(checkpoint, manifest, config=config, protocol=observed, expected_epochs=epochs)
        except (OSError, ValueError) as exc:
            return _failed_attempt(str(exc), "checkpoint_invalid", epochs), None, "checkpoint_invalid"
        if result.status == "pruned":
            return result, None, None

        checked = self.tools.run_evaluation(config, deadline=self.deadline, directory=directory,
                                            checkpoint=checkpoint, manifest=manifest, protocol=observed,
                                            expected_epochs=epochs)
        objective = _finite(checked.result.objective)
        evaluation = {"status": checked.result.status, "objective": objective,
                      "epoch": checked.result.metrics.get("epoch"), "exit_code": checked.exit_code,
                      "stderr": str(checked.stderr), "error": checked.result.error}
        if checked.result.status == "timed_out":
            return self._timeout(result), evaluation, "timed_out"
        if (checked.result.status != "completed" or checked.exit_code != 0 or objective is None
                or evaluation["epoch"] != epochs
                or not isclose(objective, result.objective, rel_tol=1e-6, abs_tol=1e-8)):
            code = "evaluation_oom" if checked.failure_code == "oom" else checked.failure_code or "evaluation_mismatch"
            return _failed_attempt(checked.result.error or "独立评测与训练记录不一致", code, epochs), evaluation, code
        return result, evaluation, None

    @staticmethod
    def _timeout(result):
        return replace(result, objective=float("inf"), status="timed_out", error="搜索预算已到期，校验未完成")

    def select_candidate(self, trial_id, proposed, is_unseen):
        pending, self._pending_retry = self._pending_retry, None
        if pending is None:
            return None
        for batch in sorted(self.space.batch_size, reverse=True):
            if batch < pending["config"]["batch_size"]:
                candidate = {**pending["config"], "batch_size": batch}
                if self.space.contains(candidate) and is_unseen(candidate):
                    self.logger.emit("requeue", trial_id, from_trial_id=pending["trial_id"],
                                     proposed=proposed, config=candidate, reason_code="oom")
                    return candidate
        return None

    def execute(self, config, report_progress, *, trial_id):
        start = perf_counter()
        if not self.space.contains(config):
            result = _failed_attempt("候选配置不在 SearchSpace 内", "invalid_config", 0)
            decision = self.critic.validate(result, None)
            return self._publish(trial_id, config, result, decision, None, None, start)
        directory = self.output / "trials" / f"{trial_id:04d}"
        result, evidence, _ = self._attempt(directory / "candidate", config, report_progress)
        decision = self.critic.validate(result, evidence)
        replay = None
        if decision.status == "passed" and perf_counter() < self.deadline:
            repeated, repeated_evidence, replay_time = self._attempt(directory / "replay", config, lambda *_: False)
            self._replayed_epochs += repeated.metrics.get("epochs_completed", 0)
            self._replay_elapsed_s += replay_time
            replay = {"status": repeated.status, "objective": _finite(repeated.objective), "elapsed_s": replay_time,
                      "evidence_dir": str(repeated_evidence.log.parent)}
            decision = self.critic.compare(result, evidence, repeated, repeated_evidence)
            if repeated.status == "timed_out":
                result = self._timeout(result)
        if result.status in {"completed", "pruned"} and perf_counter() >= self.deadline:
            result = self._timeout(result)
            decision = self.critic.validate(result, evidence)
        return self._publish(trial_id, config, result, decision, evidence, replay, start)

    def _publish(self, trial_id, config, result, decision, evidence, replay, start):
        active = self._active
        action = "stop_trial"
        if decision.status == "passed":
            active = {"trial_id": trial_id, "config": dict(config), "checkpoint": str(evidence.checkpoint)}
            action = "continue"
        elif result.status == "timed_out" or decision.reason_code in {
            "initialization_failed", "worker_initialization_failed", "worker_start_failed",
        }:
            self.stop_run = True
            action = "stop_run"
        elif (decision.reason_code == "oom" and self.tools is not None
              and any(batch < config["batch_size"] for batch in self.space.batch_size)):
            self._pending_retry = {"trial_id": trial_id, "config": dict(config)}
            action = "requeue"
        elif decision.reason_code in {"protocol_missing", "protocol_mismatch", "checkpoint_invalid", "invalid_config"}:
            action = "report"
        if decision.status == "failed" and result.status != "timed_out":
            result = _failed_attempt(decision.reason, decision.reason_code, result.metrics.get("epochs_completed", 0))

        # The legacy rollback event refers to the last verified configuration.
        rollback = decision.status == "failed" and action != "stop_run" and active is not None
        record = {"trial_id": trial_id, "config": dict(config), "status": result.status,
                  "objective": _finite(result.objective), "decision": decision.to_dict(), "replay": replay,
                  "protocol": evidence.protocol if evidence else {}, "expected_protocol": self.protocol,
                  "elapsed_s": perf_counter() - start,
                  "action": {"kind": action, "trial_id": trial_id, "reason_code": decision.reason_code},
                  "evidence_dir": str(evidence.log.parent) if evidence else None, "active": active,
                  "rollback": rollback}
        with self._history.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self._active = active
        self.logger.emit("critic", trial_id, record=record)
        if rollback:
            self.logger.emit("rollback", trial_id, restored=self._active, reason=decision.reason)
        return result

    def summary(self):
        return {"history": str(self._history) if self._history.is_file() else None, "active": self._active,
                "replay_completed_epochs": self._replayed_epochs, "replay_elapsed_s": self._replay_elapsed_s,
                "max_replays_per_trial": 1, "trial_tools": self.tools is not None,
                "expected_protocol": self.protocol, "pending_retry": self._pending_retry, "run_id": self.run_id}

    def restore(self, summary) -> None:
        self.run_id = summary.get("run_id", self.run_id)
        self._active = summary.get("active")
        self._replayed_epochs = summary.get("replay_completed_epochs", 0)
        self._replay_elapsed_s = summary.get("replay_elapsed_s", 0.0)
        self._pending_retry = summary.get("pending_retry")
