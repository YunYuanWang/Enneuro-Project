"""Receive a registered trial request and return JSON events over standard output."""

from __future__ import annotations

import json
import os
import sys
import traceback
from contextlib import redirect_stdout
from math import inf, isfinite
from pathlib import Path
from time import perf_counter, time_ns

from ..profiling.collectors import SystemCollector, cuda_device_memory
from .protocol import TrialResult
from .trial_tools import (_json_text, _manifest_path, _read_checkpoint, _write_manifest,
                          build_mnist_executor, read_checkpoint)


def _build_executor(kind, options, on_batch):
    if kind == "mnist":
        return build_mnist_executor(**options)
    if kind == "car":
        from .car_executor import CarBehavioralCloningExecutor

        return CarBehavioralCloningExecutor(**options, on_batch=on_batch)
    if kind == "donkey":
        from .donkeycar_executor import DonkeyCarSteeringExecutor

        return DonkeyCarSteeringExecutor(**options)
    raise ValueError(f"unknown trial executor: {kind}")


def collect_metrics(collector, *, cuda):
    """Return worker and device measurements for the current training epoch."""
    sample = {"pid": os.getpid(), "timestamp_ns": time_ns()}
    if cuda:
        sample["cuda_memory"] = cuda_device_memory()
    try:
        system = collector.sample()
        sample.update(process=system["process"], gpus=system["gpus"], sources=system["sources"])
        if system.get("errors"):
            sample["errors"] = system["errors"]
    except Exception as error:
        sample["errors"] = {"system": str(error)}
    return sample


def _finite(value):
    return float(value) if value is not None and isfinite(value) else None


def _failure_code(error, stage):
    if isinstance(error, TimeoutError):
        return "timed_out"
    if stage == "initialization":
        return "worker_initialization_failed"
    if stage == "checkpoint":
        return "checkpoint_invalid"
    error_type = type(error)
    if error_type.__module__.startswith(("cupy.", "cupy_backends.")) and (
            error_type.__name__ == "OutOfMemoryError" or getattr(error, "status", None) == 2):
        return "oom"
    return "worker_execution_failed"


def _run_request(request, emit):
    kind, action = request["kind"], request["action"]
    stage = "initialization"
    epochs_completed = 0
    checkpoint = Path(request["checkpoint"])
    config = request["config"]
    options = dict(request["executor_options"])
    log_every = options.pop("log_every_batches", 1)
    deadline = perf_counter() + request["budget_s"]
    manifest = None
    failure = None

    def on_batch(metrics):
        if (metrics["batch"] in (1, metrics["batches"])
                or metrics["batch"] % max(1, log_every) == 0):
            emit("batch", metrics=metrics)

    try:
        executor = _build_executor(kind, options, on_batch if request.get("batch_events") else None)
        protocol = executor.verification_protocol()
        emit("observed", protocol=protocol)
        if action == "evaluate":
            stage = "checkpoint"
            if _json_text(protocol) != _json_text(request["expected_protocol"]):
                raise ValueError("assessment protocol differs from the candidate's observed protocol")
            record = read_checkpoint(checkpoint, request["manifest"], config=config, protocol=protocol,
                                     expected_epochs=request["expected_epochs"])
            stage = "execution"
            metrics = executor.evaluate_checkpoint(config, checkpoint, deadline=deadline)
            if metrics.get("epoch") != record["epoch"]:
                raise ValueError("loaded checkpoint epoch differs from the manifest")
            result = TrialResult(float(metrics["objective"]), metrics)
        elif action == "train":
            resume_value = request.get("resume_from")
            kwargs = {}
            if resume_value is not None:
                stage = "checkpoint"
                resume_from = Path(resume_value)
                record = _read_checkpoint(resume_from, _manifest_path(resume_from), config, protocol,
                                          None, continuation=True)
                if record["epoch"] >= executor.epochs:
                    raise ValueError("resume checkpoint must precede the requested training epoch")
                epochs_completed = record["epoch"]
                kwargs["resume_from"] = resume_from

            stage = "execution"
            cuda = getattr(executor, "device", "cuda") != "cpu"
            collector = SystemCollector(gpu=cuda)
            training_metrics = {}

            def on_epoch_metrics(epoch, metrics):
                training_metrics[epoch] = metrics

            def on_epoch(epoch, loss, validation):
                nonlocal epochs_completed
                epochs_completed = epoch
                resources = collect_metrics(collector, cuda=cuda)
                measurements = training_metrics.pop(epoch, {})
                gradient_norm = measurements.get("gradient_norm")
                resources["gradient_norm"] = _finite(gradient_norm)
                if gradient_norm is not None and resources["gradient_norm"] is None:
                    resources["gradient_norm_status"] = "nonfinite"
                emit("epoch", epoch=epoch, loss=_finite(loss), validation=_finite(validation), resources=resources)

            def progress(epoch, objective):
                emit("progress", epoch=epoch, objective=_finite(objective))
                reply = json.loads(sys.stdin.readline())
                if type(reply.get("stop")) is not bool:
                    raise ValueError("worker progress reply requires a stop flag")
                return reply["stop"]

            try:
                result = executor.execute_with_progress(config, progress, deadline=deadline, on_epoch=on_epoch,
                                                        on_epoch_metrics=on_epoch_metrics, checkpoint=checkpoint,
                                                        **kwargs)
            finally:
                collector.close()
            failure = result.metrics.get("failure_code")
            if result.status == "timed_out":
                failure = "timed_out"
            if result.status in {"completed", "pruned"}:
                stage = "checkpoint"
                manifest = _write_manifest(checkpoint, config=config, protocol=protocol,
                                           epoch=result.metrics.get("epochs_completed", epochs_completed))
        else:
            raise ValueError(f"unknown worker action: {action}")
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        failure = _failure_code(error, stage)
        status = "timed_out" if failure == "timed_out" else "failed"
        result = TrialResult(inf, {"epochs_completed": epochs_completed}, status=status,
                             error=f"{type(error).__name__}: {error}")
        emit("terminal", result=result.to_dict(), failure_code=failure)
        return 1
    emit("terminal", result=result.to_dict(), failure_code=failure,
         manifest=str(manifest) if manifest is not None else None)
    return 0


def main() -> int:
    if len(sys.argv) != 2:
        raise ValueError("expected a trial request path")
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    stream = sys.stdout

    def emit(event, **payload):
        print(json.dumps({"event": event, **payload}, ensure_ascii=False, allow_nan=False), file=stream, flush=True)

    with redirect_stdout(sys.stderr):
        return _run_request(request, emit)


if __name__ == "__main__":
    raise SystemExit(main())
