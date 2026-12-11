"""Read-only validation and same-configuration comparison for AutoML trials."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import isclose, isfinite
from numbers import Real
from pathlib import Path
from typing import Any, Literal

from .protocol import TrialResult


@dataclass(frozen=True)
class TrialEvidence:
    """Independent observations made by the executor for one attempt."""

    protocol: Mapping[str, Any]
    log: Path
    curve: Path
    checkpoint: Path
    losses: Sequence[float] = ()
    gpu_memory_fraction: float | None = None
    unknowns: tuple[str, ...] = ()
    exit_code: int | None = None
    failure_code: str | None = None
    evidence_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class CriticDecision:
    status: Literal["passed", "early_stop", "failed"]
    reason: str | None = None
    checks: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)
    reason_code: str | None = None
    evidence_refs: tuple[str, ...] = ()
    unknowns: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "reason": self.reason, "checks": list(self.checks),
                "details": dict(self.details), "reason_code": self.reason_code,
                "evidence_refs": list(self.evidence_refs), "unknowns": list(self.unknowns)}


def _protocol_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _finite_number(value: Any) -> bool:
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _finite_metrics(value: Any) -> bool:
    if isinstance(value, Mapping):
        return all(_finite_metrics(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(_finite_metrics(item) for item in value)
    return not isinstance(value, Real) or isinstance(value, bool) or _finite_number(value)


def _read_evidence(evidence: TrialEvidence) -> tuple[list[dict], dict]:
    with Path(evidence.log).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    with Path(evidence.curve).open(encoding="utf-8") as stream:
        curve = json.load(stream)
    with Path(evidence.checkpoint).open("rb") as stream:
        # Check readability without deserializing an executable pickle payload.
        if not stream.read(1):
            raise ValueError("empty checkpoint")
    if not rows or not all(isinstance(row, dict) and {"epoch", "loss", "validation"} <= row.keys()
                           for row in rows):
        raise ValueError("training log needs epoch, loss and validation records")
    if not isinstance(curve, dict) or not curve:
        raise ValueError("validation curve must be a nonempty object keyed by epoch")
    return rows, curve


class TrialCritic:
    """Judge evidence and metrics without executing a trial or updating state."""

    def __init__(self, protocol: Mapping[str, Any], *, loss_growth_factor: float = 4.0,
                 loss_growth_patience: int = 2, gpu_memory_limit: float = 0.98,
                 abs_tolerance: float = 1e-6, rel_tolerance: float = 1e-4,
                 required_protocol_fields: Sequence[str] | None = None):
        if not _finite_number(loss_growth_factor) or loss_growth_factor <= 1:
            raise ValueError("loss_growth_factor must be finite and greater than 1")
        if type(loss_growth_patience) is not int or loss_growth_patience < 1:
            raise ValueError("loss_growth_patience must be a positive integer")
        if not _finite_number(gpu_memory_limit) or not 0 < gpu_memory_limit <= 1:
            raise ValueError("gpu_memory_limit must be in (0, 1]")
        if any(not _finite_number(value) or value < 0 for value in (abs_tolerance, rel_tolerance)):
            raise ValueError("reproduction tolerances must be finite and nonnegative")
        self._protocol = {name: _protocol_key(value) for name, value in protocol.items()}
        required = self._protocol if required_protocol_fields is None else required_protocol_fields
        self._required_protocol_fields = frozenset(required)
        if self._required_protocol_fields.difference(self._protocol):
            raise ValueError("required protocol fields must be present in the reference")
        self.loss_growth_factor = loss_growth_factor
        self.loss_growth_patience = loss_growth_patience
        self.gpu_memory_limit = gpu_memory_limit
        self.abs_tolerance = abs_tolerance
        self.rel_tolerance = rel_tolerance

    def validate(self, result: TrialResult, evidence: TrialEvidence | None) -> CriticDecision:
        checks: tuple[str, ...] = ()
        refs: tuple[str, ...] = ()
        unknowns = []
        observed = evidence.protocol if evidence is not None else {}
        missing = self._protocol.keys() - observed.keys()
        unknowns.extend(f"protocol.{name}" for name in sorted(missing))
        if evidence is not None:
            refs = tuple(dict.fromkeys([
                *evidence.evidence_refs,
                *(str(path) for path in (evidence.log, evidence.curve, evidence.checkpoint)
                  if Path(path).is_file()),
            ]))
            unknowns.extend(evidence.unknowns)

        def decide(code, reason=None, *, status="failed", details=None):
            return CriticDecision(status, reason, checks, details or {}, code, refs,
                                  tuple(dict.fromkeys(unknowns)))

        if result.status == "timed_out":
            return decide("timed_out", f"timed_out: {result.error or 'trial did not finish'}")
        if result.status not in {"completed", "pruned"}:
            code = evidence.failure_code if evidence is not None else result.metrics.get("failure_code")
            exit_code = evidence.exit_code if evidence is not None else None
            if code is None:
                code = "process_exit" if exit_code not in (None, 0) else "execution_failed"
            details = {"exit_code": exit_code} if exit_code is not None else {}
            return decide(code, f"{result.status}: {result.error or 'trial did not finish'}", details=details)
        if evidence is None:
            return decide("evidence_missing", "completeness: missing trial evidence")
        if evidence.exit_code not in (None, 0):
            return decide("process_exit", "consistency: worker exited unsuccessfully",
                          details={"exit_code": evidence.exit_code})
        try:
            rows, curve = _read_evidence(evidence)
        except (OSError, ValueError) as exc:
            return decide("evidence_invalid", f"completeness: {exc}")

        expected_epochs = range(1, len(rows) + 1)
        completed_epochs = result.metrics.get("epochs_completed", len(rows))
        if (any(type(row["epoch"]) is not int or row["epoch"] != epoch
                for epoch, row in zip(expected_epochs, rows, strict=True))
                or curve.keys() != {str(epoch) for epoch in expected_epochs}
                or type(completed_epochs) is not int or completed_epochs != len(rows)):
            return decide("epoch_mismatch", "completeness: log, curve and completed epochs disagree")

        checks = ("completeness",)
        required_missing = missing.intersection(self._required_protocol_fields)
        if required_missing:
            return decide("protocol_missing", "consistency: required protocol evidence is missing",
                          details={"fields": sorted(required_missing)})
        try:
            mismatches = [name for name in sorted(self._protocol.keys() & observed.keys())
                          if _protocol_key(observed[name]) != self._protocol[name]]
        except (TypeError, ValueError):
            return decide("protocol_invalid", "consistency: invalid observed protocol")
        if mismatches:
            return decide("protocol_mismatch", "consistency: trial protocol differs from the reference",
                          details={"fields": mismatches})

        checks += ("consistency",)
        losses = [row["loss"] for row in rows]
        memory = [row["gpu_memory_fraction"] for row in rows
                  if row.get("gpu_memory_fraction") is not None]
        if evidence.gpu_memory_fraction is not None:
            memory.append(evidence.gpu_memory_fraction)
        if (not all(_finite_number(value) for value in (*losses, *evidence.losses, *curve.values()))
                or not all(_finite_number(row["validation"]) for row in rows)
                or not _finite_metrics(result.metrics)
                or (result.status == "completed" and not _finite_number(result.objective))):
            return decide("nonfinite", "anomalies: nonfinite or invalid loss, validation or objective")
        if any(not _finite_number(value) or not 0 <= value <= 1 for value in memory):
            return decide("memory_invalid", "anomalies: invalid GPU memory fraction")
        if any(value >= self.gpu_memory_limit for value in memory):
            return decide("memory_limit", "anomalies: GPU memory reached the configured limit")

        lowest, high_epochs = losses[0], 0
        for loss in losses[1:]:
            margin = (self.loss_growth_factor - 1) * max(abs(lowest), 1e-12)
            high_epochs = high_epochs + 1 if loss - lowest > margin else 0
            if high_epochs >= self.loss_growth_patience:
                return decide("loss_diverged", "anomalies: training loss diverged")
            lowest = min(lowest, loss)

        checks += ("anomalies",)
        if result.status == "pruned":
            return decide("pruned", "trial was pruned", status="early_stop")
        if not isclose(curve[str(len(rows))], result.objective, rel_tol=1e-12, abs_tol=1e-12):
            checks = ("completeness", "anomalies")
            return decide("objective_mismatch", "consistency: final validation curve point differs from objective")
        return decide("passed", status="passed")

    def compare(self, result: TrialResult, evidence: TrialEvidence, rerun: TrialResult,
                rerun_evidence: TrialEvidence | None) -> CriticDecision:
        original = self.validate(result, evidence)
        if original.status != "passed":
            return original
        repeated = self.validate(rerun, rerun_evidence)
        original = replace(original,
                           evidence_refs=tuple(dict.fromkeys((*original.evidence_refs, *repeated.evidence_refs))),
                           unknowns=tuple(dict.fromkeys((*original.unknowns, *repeated.unknowns))))
        if repeated.status != "passed":
            return replace(original, status="failed",
                           reason=f"reproducibility: replay failed validation ({repeated.reason})",
                           reason_code=repeated.reason_code, details={**repeated.details, "attempt": "replay"})

        details = {"objective": float(result.objective), "replayed_objective": float(rerun.objective),
                   "abs_tolerance": self.abs_tolerance, "rel_tolerance": self.rel_tolerance}
        if not isclose(result.objective, rerun.objective,
                       rel_tol=self.rel_tolerance, abs_tol=self.abs_tolerance):
            return replace(original, status="failed", reason="reproducibility: replay objective outside tolerance",
                           reason_code="replay_mismatch", details=details)
        return replace(original, checks=(*original.checks, "reproducibility"), details=details)
