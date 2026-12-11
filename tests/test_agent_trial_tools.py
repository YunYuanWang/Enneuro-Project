import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from eneuro.agent import trial_tools
from eneuro.agent.trial_tools import TrialTools, read_checkpoint


CONFIG = {"lr": 0.001, "batch_size": 4, "optimizer": "sgd"}


def _use_fake_worker(monkeypatch, tmp_path, source):
    script = tmp_path / "protocol_fixture.py"
    script.write_text(source, encoding="utf-8")
    monkeypatch.setattr(trial_tools, "_worker_command", lambda request: [sys.executable, "-u", str(script), str(request)])


def test_worker_waits_for_parent_pruning_decision(monkeypatch, tmp_path):
    _use_fake_worker(monkeypatch, tmp_path, """
import json
import sys
print(json.dumps({'event': 'observed', 'protocol': {'training_seed': 17}}), flush=True)
print(json.dumps({'event': 'epoch', 'epoch': 1, 'loss': 0.4, 'validation': 0.6,
                  'resources': {'pid': 23}}), flush=True)
print(json.dumps({'event': 'progress', 'epoch': 1, 'objective': 0.4}), flush=True)
assert json.loads(sys.stdin.readline()) == {'stop': True}
print(json.dumps({'event': 'terminal', 'result': {'objective': None,
                  'metrics': {'epochs_completed': 1}, 'status': 'pruned'}}), flush=True)
""")
    attempt = tmp_path / "candidate"
    epochs = []
    progress = []

    def stop(epoch, objective):
        progress.append((epoch, objective))
        return True

    outcome = TrialTools("mnist", {}).start_training(
        CONFIG, deadline=perf_counter() + 10, directory=attempt, checkpoint=attempt / "checkpoint.bin",
        on_epoch=lambda *row: epochs.append(row), report_progress=stop,
    )
    assert outcome.exit_code == 0
    assert outcome.result.status == "pruned"
    assert outcome.protocol == {"training_seed": 17}
    assert outcome.resources == ({"epoch": 1, "pid": 23},)
    assert epochs == [(1, 0.4, 0.6)]
    assert progress == [(1, 0.4)]


@pytest.mark.parametrize("timed_out", [False, True])
def test_worker_records_nonzero_exit_and_enforces_deadline(monkeypatch, tmp_path, timed_out):
    _use_fake_worker(monkeypatch, tmp_path, """
import sys
import time
print('worker diagnostic', file=sys.stderr, flush=True)
""" + ("time.sleep(30)\n" if timed_out else "sys.exit(17)\n"))
    attempt = tmp_path / "candidate"
    start = perf_counter()
    outcome = TrialTools("car", {}).start_training(
        CONFIG, deadline=start + (1 if timed_out else 10), directory=attempt,
        checkpoint=attempt / "checkpoint.bin", on_epoch=lambda *_: None, report_progress=lambda *_: False,
    )
    if timed_out:
        assert perf_counter() - start < 5
        assert outcome.failure_code == "timed_out"
        assert outcome.result.status == "timed_out"
        assert outcome.exit_code is not None
    else:
        assert outcome.failure_code == "worker_exit"
        assert outcome.result.status == "failed"
        assert outcome.exit_code == 17
        assert "worker diagnostic" in outcome.stderr.read_text(encoding="utf-8")


def test_vehicle_worker_evaluates_and_resumes_a_verified_checkpoint(tmp_path):
    cv2 = pytest.importorskip("cv2")
    image_dir = tmp_path / "IMG"
    image_dir.mkdir()
    rows = ["center,steering"]
    for index in range(8):
        image = f"IMG/{index}.jpg"
        assert cv2.imwrite(str(tmp_path / image), np.full((8, 8, 3), index * 20, np.uint8))
        rows.append(f"{image},{index / 20}")
    (tmp_path / "driving_log.csv").write_text("\n".join(rows), encoding="utf-8")

    tools = TrialTools("car", {"data_dir": str(tmp_path), "epochs": 2, "image_size": [8, 8], "device": "cpu"})
    attempt = tmp_path / "candidate"
    checkpoint = attempt / "checkpoint.bin"
    outcome = tools.start_training(
        CONFIG, deadline=perf_counter() + 40, directory=attempt, checkpoint=checkpoint,
        on_epoch=lambda *_: None, report_progress=lambda epoch, objective: epoch == 1,
    )
    assert outcome.exit_code == 0, outcome.stderr.read_text(encoding="utf-8")
    assert outcome.result.status == "pruned"
    manifest = read_checkpoint(checkpoint, outcome.manifest, config=CONFIG, protocol=outcome.protocol,
                               expected_epochs=1)
    assert manifest["epoch"] == 1
    assert outcome.resources[0]["process"]["pid"] == outcome.resources[0]["pid"]
    assert np.isfinite(outcome.resources[0]["gradient_norm"])

    evaluation = tools.run_evaluation(CONFIG, deadline=perf_counter() + 40, directory=attempt,
                                      checkpoint=checkpoint, manifest=outcome.manifest,
                                      protocol=outcome.protocol, expected_epochs=1)
    assert evaluation.exit_code == 0, evaluation.stderr.read_text(encoding="utf-8")
    assert evaluation.result.status == "completed"
    assert evaluation.result.metrics["epoch"] == 1
    assert evaluation.result.objective == pytest.approx(outcome.result.metrics["val_mse"])

    resumed_dir = tmp_path / "resumed"
    resumed_checkpoint = resumed_dir / "checkpoint.bin"
    observed_epochs = []
    resumed = tools.start_training(
        CONFIG, deadline=perf_counter() + 40, directory=resumed_dir, checkpoint=resumed_checkpoint,
        on_epoch=lambda epoch, *_: observed_epochs.append(epoch), report_progress=lambda *_: False,
        resume_from=checkpoint,
    )
    assert resumed.exit_code == 0, resumed.stderr.read_text(encoding="utf-8")
    assert resumed.result.status == "completed"
    assert observed_epochs == [2]
    assert read_checkpoint(resumed_checkpoint, resumed.manifest, config=CONFIG, protocol=resumed.protocol,
                           expected_epochs=2)["epoch"] == 2
    assert read_checkpoint(checkpoint, outcome.manifest, config=CONFIG, protocol=outcome.protocol,
                           expected_epochs=1) == manifest

    full_dir = tmp_path / "continuous"
    full = tools.start_training(
        CONFIG, deadline=perf_counter() + 40, directory=full_dir, checkpoint=full_dir / "checkpoint.bin",
        on_epoch=lambda *_: None, report_progress=lambda *_: False,
    )
    assert full.exit_code == 0, full.stderr.read_text(encoding="utf-8")
    assert resumed.result.objective == pytest.approx(full.result.objective)

    with checkpoint.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="digest"):
        read_checkpoint(checkpoint, outcome.manifest, config=CONFIG, protocol=outcome.protocol, expected_epochs=1)
