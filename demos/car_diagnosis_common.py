"""Shared checkpoints and simulator-compatible batched steering inference for the Lake study."""

import numpy as np


RUNS = {
    "Paddle": "paddle-lake-track-run-20261207-232438-645672",
    "ResNet18": "resnet18/run-20261208-131051-106505",
    "ResNet34": "resnet34/run-20261208-114144-210711",
}


def predict_steering(driver, encoded_images: list[bytes]) -> np.ndarray:
    """Return the deployed model's unclipped steering in the original label units."""
    frames = np.stack([driver.preprocess(image, driver.image_size) for image in encoded_images])
    index = driver.target_names.index("steering")
    with driver.config.test_mode(), driver.config.no_grad():
        inputs = driver.tensor(frames, device=driver.device)
        outputs = driver.model(inputs).to("cpu").data
    steering = np.asarray(outputs[:, index], dtype=np.float64) * driver.scales[index] + driver.means[index]
    if not np.isfinite(steering).all():
        raise ValueError("Non-finite steering prediction")
    return steering
