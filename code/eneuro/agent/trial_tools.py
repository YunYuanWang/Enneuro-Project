"""Local tools for one isolated training attempt and its evidence."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from math import inf
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import perf_counter
from typing import Any

from .protocol import TrialResult


_EXECUTORS = frozenset({"mnist", "car", "donkey"})
_CHECKPOINT_VERSION = 1


def _json_text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, default=os.fspath)


def build_mnist_executor(*, data: str | Path, train_samples: int, val_samples: int, test_samples: int,
                         split_seed: int, **options):
    """Recreate the demo's seeded split from its input file inside each worker."""
    import numpy as np

    from train_mnist_three_way import load_mnist

    from .mnist_cuda_executor import CudaMNISTExecutor

    source = Path(data).resolve()
    x_train, y_train, x_test, y_test = load_mnist(source)
    development_samples = train_samples + val_samples
    if min(train_samples, val_samples, test_samples) < 1:
        raise ValueError("MNIST split sizes must be positive")
    if development_samples > len(x_train) or test_samples > len(x_test):
        raise ValueError(f"请求的样本数超过文件内容（训练分区 {len(x_train)}，测试分区 {len(x_test)}）")
    split_rng = np.random.default_rng(split_seed)
    development = split_rng.permutation(len(x_train))[:development_samples]
    train, val = development[:train_samples], development[train_samples:]
    test = split_rng.permutation(len(x_test))[:test_samples]
    return CudaMNISTExecutor(
        x_train[train], y_train[train], x_train[val], y_train[val], x_test[test], y_test[test],
        source_path=source, split_seed=split_seed, **options,
    )


def _manifest_path(checkpoint: Path) -> Path:
    return checkpoint.with_suffix(checkpoint.suffix + ".manifest.json")


def _state_path(checkpoint: Path) -> Path:
    return checkpoint.with_suffix(checkpoint.suffix + ".state.json")


def _file_identity(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    if not size:
        raise ValueError(f"empty checkpoint artifact: {path.name}")
    return {"name": path.name, "size_bytes": size, "sha256": digest.hexdigest()}


def _write_manifest(checkpoint: Path, *, config, protocol, epoch: int) -> Path:
    if type(epoch) is not int or epoch <= 0:
        raise ValueError("checkpoint epoch must be a positive integer")
    state_path = _state_path(checkpoint)
    manifest = _manifest_path(checkpoint)
    content = {"schema_version": _CHECKPOINT_VERSION, "checkpoint": _file_identity(checkpoint),
               "epoch": epoch, "config": config, "protocol": protocol,
               "state": _file_identity(state_path) if state_path.is_file() else None}
    temporary = manifest.with_suffix(".tmp")
    try:
        temporary.write_text(_json_text(content), encoding="utf-8")
        temporary.replace(manifest)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def read_checkpoint(checkpoint: str | Path, manifest: str | Path, *, config: Mapping[str, Any],
                    protocol: Mapping[str, Any], expected_epochs: int | None = None) -> dict[str, Any]:
    """Read metadata and verify the checkpoint bytes without loading its payload."""
    return _read_checkpoint(Path(checkpoint), Path(manifest), config, protocol, expected_epochs,
                            continuation=False)


def _read_checkpoint(checkpoint, manifest, config, protocol, expected_epochs, *, continuation):
    if (checkpoint.is_symlink() or manifest.is_symlink()
            or manifest.resolve() != _manifest_path(checkpoint.resolve())):
        raise ValueError("checkpoint manifest must be beside its checkpoint")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or type(record.get("schema_version")) is not int:
        raise ValueError("invalid checkpoint manifest")
    if record["schema_version"] != _CHECKPOINT_VERSION or type(record.get("epoch")) is not int:
        raise ValueError("unsupported checkpoint manifest version or epoch")
    epoch = record["epoch"]
    if epoch <= 0 or (expected_epochs is not None and epoch != expected_epochs):
        raise ValueError("checkpoint epoch differs from the observed training epoch")
    prior = record.get("protocol")
    if not isinstance(prior, dict) or _json_text(record.get("config")) != _json_text(dict(config)):
        raise ValueError("checkpoint configuration differs from the requested configuration")
    allowed_changes = ("epochs", "refit_epochs") if continuation else ()
    prior_protocol = {key: value for key, value in prior.items() if key not in allowed_changes}
    requested_protocol = {key: value for key, value in protocol.items() if key not in allowed_changes}
    if _json_text(prior_protocol) != _json_text(requested_protocol):
        raise ValueError("checkpoint protocol differs from the observed protocol")
    if record.get("checkpoint") != _file_identity(checkpoint):
        raise ValueError("checkpoint digest or size differs from its manifest")
    state_path = _state_path(checkpoint)
    state = record.get("state")
    if state is not None:
        if state_path.is_symlink() or state != _file_identity(state_path):
            raise ValueError("checkpoint training state differs from its manifest")
    elif state_path.exists() or continuation:
        raise ValueError("checkpoint training state is missing from its manifest")
    return record


def _worker_command(request: Path) -> list[str]:
    return [sys.executable, "-u", "-m", "eneuro.agent.trial_worker", str(request)]


def _receive_lines(stream, messages: Queue) -> None:
    try:
        for line in stream:
            messages.put(line)
    finally:
        messages.put(None)


@dataclass(frozen=True)
class WorkerOutcome:
    result: TrialResult
    protocol: dict[str, Any]
    exit_code: int | None
    stderr: Path
    resources: tuple[dict[str, Any], ...] = ()
    failure_code: str | None = None
    manifest: Path | None = None


class TrialTools:
    """Run a registered workload with a hard deadline and synchronous epoch decisions."""

    def __init__(self, executor_kind: str, executor_options: Mapping[str, Any], *,
                 on_batch: Callable[[dict], None] | None = None):
        if executor_kind not in _EXECUTORS:
            raise ValueError(f"unknown trial executor: {executor_kind}")
        self.kind = executor_kind
        self.options = dict(executor_options)
        self.on_batch = on_batch

    def start_training(self, config: Mapping[str, Any], *, deadline: float, directory: Path,
                       on_epoch: Callable[[int, float, float | None], None],
                       report_progress: Callable[[int, float], bool], checkpoint: Path,
                       resume_from: Path | None = None) -> WorkerOutcome:
        directory = Path(directory).resolve()
        checkpoint = Path(checkpoint).absolute()
        if checkpoint.is_symlink():
            raise ValueError("training checkpoint cannot be a symbolic link")
        checkpoint = checkpoint.resolve()
        if checkpoint.parent != directory:
            raise ValueError("training checkpoint must be written inside the attempt directory")
        resume_path = Path(resume_from).absolute() if resume_from is not None else None
        if resume_path is not None and checkpoint == resume_path.resolve():
            raise ValueError("continuation must use a new checkpoint destination")
        if any(path.exists() or path.is_symlink()
               for path in (checkpoint, _manifest_path(checkpoint), _state_path(checkpoint))):
            raise FileExistsError("training checkpoint destination already exists")
        return self._run("train", config, directory, deadline, on_epoch, report_progress,
                         checkpoint=str(checkpoint), resume_from=str(resume_path) if resume_path is not None else None,
                         batch_events=self.on_batch is not None)

    def run_evaluation(self, config: Mapping[str, Any], *, deadline: float, directory: Path,
                       checkpoint: Path, manifest: Path, protocol: Mapping[str, Any],
                       expected_epochs: int | None = None) -> WorkerOutcome:
        """Evaluate a verified checkpoint on the registered workload's validation split."""
        return self._run("evaluate", config, Path(directory).resolve(), deadline, None, None,
                         checkpoint=str(Path(checkpoint).absolute()), manifest=str(Path(manifest).absolute()),
                         expected_protocol=dict(protocol), expected_epochs=expected_epochs)

    def _run(self, action, config, directory, deadline, on_epoch, report_progress, **options):
        directory.mkdir(parents=True, exist_ok=True)
        stderr = directory / f"{action}.stderr.log"
        request_path = directory / f"{action}.request.json"
        request = {"action": action, "kind": self.kind, "executor_options": self.options, "config": dict(config),
                   "budget_s": max(0, deadline - perf_counter()), **options}
        request_text = _json_text(request)
        with request_path.open("x", encoding="utf-8") as stream:
            stream.write(request_text)
        env = os.environ.copy()
        code_root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (code_root, env.get("PYTHONPATH"))))
        env["PYTHONIOENCODING"] = "utf-8"

        with stderr.open("w", encoding="utf-8") as diagnostics:
            if perf_counter() >= deadline:
                return self._failure("timed_out", "trial budget expired before launch", stderr, None)
            try:
                process = subprocess.Popen(
                    _worker_command(request_path), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=diagnostics, env=env, encoding="utf-8", errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError as error:
                return self._failure("worker_start_failed", str(error), stderr, None)
            return self._consume(process, deadline, stderr, on_epoch, report_progress)

    def _consume(self, process, deadline, stderr, on_epoch, report_progress):
        messages: Queue = Queue()
        reader = Thread(target=_receive_lines, args=(process.stdout, messages), daemon=True)
        reader.start()
        resources = []
        observed = {}
        terminal = None
        failure = None
        try:
            while (remaining := deadline - perf_counter()) > 0:
                line = messages.get(timeout=remaining)
                if line is None:
                    break
                message = json.loads(line)
                event = message["event"]
                if event == "observed":
                    observed = message["protocol"]
                elif event == "epoch":
                    resources.append({"epoch": message["epoch"], **message["resources"]})
                    loss = float("nan") if message["loss"] is None else message["loss"]
                    on_epoch(message["epoch"], loss, message["validation"])
                elif event == "progress":
                    objective = float("nan") if message["objective"] is None else message["objective"]
                    stop = bool(report_progress(message["epoch"], objective))
                    process.stdin.write(json.dumps({"stop": stop}) + "\n")
                    process.stdin.flush()
                elif event == "batch" and self.on_batch is not None:
                    self.on_batch(message["metrics"])
                elif event == "terminal":
                    if terminal is not None:
                        raise ValueError("worker sent multiple terminal results")
                    terminal = message
                else:
                    raise ValueError(f"unknown worker event: {event}")
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(process.args, timeout=0)
            process.wait(timeout=remaining)
        except (Empty, subprocess.TimeoutExpired):
            failure = ("timed_out", "trial subprocess exceeded the search budget")
        except (ValueError, KeyError, TypeError, BrokenPipeError) as error:
            failure = ("worker_protocol_error", f"worker communication failed: {error}")
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            reader.join()
            with suppress(BrokenPipeError):
                process.stdin.close()
            process.stdout.close()

        if failure is None and (terminal is None or (process.returncode and not terminal.get("failure_code"))):
            failure = ("worker_exit", f"worker exited with code {process.returncode} without a usable result")
        if failure is not None:
            return self._failure(*failure, stderr, process.returncode, observed, tuple(resources))
        try:
            raw = dict(terminal["result"])
            if raw["objective"] is None:
                raw["objective"] = inf
            manifest = Path(terminal["manifest"]) if terminal.get("manifest") is not None else None
            return WorkerOutcome(TrialResult(**raw), observed, process.returncode, stderr, tuple(resources),
                                 terminal.get("failure_code"), manifest)
        except (ValueError, KeyError, TypeError) as error:
            return self._failure("worker_protocol_error", f"malformed worker result: {error}", stderr,
                                 process.returncode, observed, tuple(resources))

    @staticmethod
    def _failure(code, message, stderr, exit_code, observed=None, resources=()):
        result = TrialResult(inf, {"epochs_completed": len(resources)},
                             status="timed_out" if code == "timed_out" else "failed", error=message)
        return WorkerOutcome(result, {} if observed is None else observed, exit_code, stderr, resources, code)
