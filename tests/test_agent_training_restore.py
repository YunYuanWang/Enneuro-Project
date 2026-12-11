"""Compare uninterrupted and resumed trials at the same training epoch."""

import pickle

import numpy as np
import pytest

from eneuro.agent.car_executor import CarBehavioralCloningExecutor
from eneuro.agent.donkeycar_executor import DonkeyCarSteeringExecutor
from eneuro.agent.mnist_cuda_executor import CudaMNISTExecutor


CONFIG = {"lr": 0.001, "batch_size": 4, "optimizer": "adam"}


def assert_equal_state(expected, actual):
    if isinstance(expected, np.ndarray):
        np.testing.assert_allclose(expected, actual, rtol=1e-6, atol=1e-8)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            assert_equal_state(expected[key], actual[key])
    else:
        assert expected == actual


def assert_equivalent(executor, tmp_path, *, first_stage=None):
    resume_source = tmp_path / "first.bin"
    continuous = tmp_path / "continuous.bin"
    resumed = tmp_path / "resumed.bin"
    uninterrupted = executor.execute(CONFIG, checkpoint=continuous)
    if first_stage is None:
        interrupted = executor.execute_with_progress(CONFIG, lambda epoch, score: epoch == 1, checkpoint=resume_source)
        assert interrupted.status == "pruned"
    else:
        interrupted = first_stage.execute(CONFIG, checkpoint=resume_source)
        assert interrupted.status == "completed"
    assert uninterrupted.status == "completed"
    assert interrupted.metrics["epochs_completed"] == 1

    observed, measurements = [], {}
    continued = executor.execute(
        CONFIG, resume_from=resume_source, checkpoint=resumed, on_epoch=lambda epoch, *_: observed.append(epoch),
        on_epoch_metrics=lambda epoch, fields: measurements.update({epoch: fields}),
    )
    assert continued.status == "completed"
    assert continued.metrics["epochs_completed"] == 2
    assert observed == [2]
    assert np.isfinite(measurements[2]["gradient_norm"])
    assert continued.objective == pytest.approx(uninterrupted.objective, rel=1e-6, abs=1e-8)

    with continuous.open("rb") as stream:
        expected = pickle.load(stream)
    with resumed.open("rb") as stream:
        actual = pickle.load(stream)
    assert expected["epoch"] == actual["epoch"] == 2
    assert_equal_state(expected["model_state"]["params"], actual["model_state"]["params"])
    assert_equal_state(expected["optim_state"], actual["optim_state"])
    independent = executor.evaluate_checkpoint(CONFIG, resumed)
    assert independent["epoch"] == 2
    assert independent["objective"] == pytest.approx(continued.objective, rel=1e-6, abs=1e-8)

    with pytest.raises(ValueError, match="context differs"):
        executor.evaluate_checkpoint({**CONFIG, "lr": 1e-4}, resumed)
    resumed.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="digest differs"):
        executor.evaluate_checkpoint(CONFIG, resumed)


@pytest.mark.parametrize("layout", ["car", "donkeycar"])
def test_vehicle_resume_preserves_model_optimizer_and_sample_order(tmp_path, layout):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(19)
    rows = ["center,steering"]
    for index in range(8):
        name = f"{index}_{index / 20}.jpg"
        image = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        assert cv2.imwrite(str(tmp_path / name), image)
        rows.append(f"{name},{index / 20}")
    if layout == "car":
        (tmp_path / "driving_log.csv").write_text("\n".join(rows), encoding="utf-8")
        builder = CarBehavioralCloningExecutor
        options = {"augment": True}
    else:
        builder = DonkeyCarSteeringExecutor
        options = {"device": "cpu"}
    executor = builder(tmp_path, epochs=2, image_size=(16, 16), **options)
    assert_equivalent(executor, tmp_path)

    with (tmp_path / "0_0.0.jpg").open("ab") as stream:
        stream.write(b"changed dataset version")
    changed = builder(tmp_path, epochs=2, image_size=(16, 16), **options)
    with pytest.raises(ValueError, match="context differs"):
        changed.evaluate_checkpoint(CONFIG, tmp_path / "continuous.bin")


def test_cuda_mnist_resume_preserves_model_and_shuffle_state(tmp_path):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    rng = np.random.default_rng(12)
    images = rng.random((20, 1, 28, 28), dtype=np.float32)
    labels = rng.integers(0, 10, size=len(images), dtype=np.int32)
    arrays = (images[:12], labels[:12], images[12:16], labels[12:16], images[16:], labels[16:])
    executor = CudaMNISTExecutor(*arrays, epochs=2, seed=4)
    assert_equivalent(executor, tmp_path, first_stage=CudaMNISTExecutor(*arrays, epochs=1, seed=4))
