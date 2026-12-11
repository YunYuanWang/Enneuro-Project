"""Continuation metadata for executor-owned binary checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..utils.serializer import Serializer

_SCHEMA = "eneuro.agent.training-state.v1"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_context(config, protocol) -> dict:
    """Bind the actual training context, allowing a later epoch budget."""
    training_protocol = {key: value for key, value in protocol.items()
                         if key not in {"epochs", "refit_epochs"}}
    return {"config": dict(config), "protocol": training_protocol}


def validate_resume_paths(checkpoint, resume_from) -> None:
    if resume_from is not None and checkpoint is not None and Path(checkpoint).resolve() == Path(resume_from).resolve():
        raise ValueError("resume output must differ from the source checkpoint")


def _state_path(checkpoint: Path) -> Path:
    return checkpoint.with_suffix(checkpoint.suffix + ".state.json")


def write_training_state(checkpoint, epoch: int, context: dict, rng: dict) -> None:
    checkpoint = Path(checkpoint)
    sidecar = _state_path(checkpoint)
    metadata = {
        "schema": _SCHEMA, "epoch": epoch, "checkpoint_sha256": file_sha256(checkpoint),
        "context": context, "rng": rng,
    }
    tmp = sidecar.with_suffix(sidecar.suffix + ".tmp")
    tmp.write_text(json.dumps(metadata, sort_keys=True, allow_nan=False), encoding="utf-8")
    tmp.replace(sidecar)


def load_training_checkpoint(checkpoint, model, optimizer, context: dict, *, before_epoch=None) -> dict:
    """Check the context and digest of a local executor artifact before loading it."""
    checkpoint = Path(checkpoint)
    metadata = json.loads(_state_path(checkpoint).read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("schema") != _SCHEMA:
        raise ValueError("unsupported training checkpoint state schema")
    expected = json.dumps(context, sort_keys=True, allow_nan=False)
    actual = json.dumps(metadata.get("context"), sort_keys=True, allow_nan=False)
    if expected != actual:
        raise ValueError("training checkpoint config or evaluation context differs")
    epoch = metadata.get("epoch")
    if type(epoch) is not int or epoch < 1 or (before_epoch is not None and epoch >= before_epoch):
        raise ValueError("training checkpoint epoch does not precede the requested budget")
    if not isinstance(metadata.get("rng"), dict):
        raise ValueError("missing training checkpoint random state")
    if metadata.get("checkpoint_sha256") != file_sha256(checkpoint):
        raise ValueError("training checkpoint digest differs from its saved state")
    if Serializer.load_checkpoint_binary(checkpoint, model, optimizer) != epoch:
        raise ValueError("binary checkpoint epoch differs from its saved state")
    return metadata
