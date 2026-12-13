"""Directional steering Grad-CAM in the simulator camera's original pixel coordinates."""

from __future__ import annotations

import sys
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from drive_car_simulator import ROOT, DriverModel

sys.path.insert(0, str(ROOT / "code"))
from eneuro.agent.car_executor import preprocess_paddle_camera_image
from eneuro.base import Config, Tensor
from eneuro.explainability import GradCAM
from eneuro.nn.module import FrozenBackbone
from eneuro.nn.resnet18_regression import ResNet18Regressor
from eneuro.utils.serializer import Serializer


DIRECTIONS = {"left": -1, "right": 1}


def attribution_model(driver, checkpoint):
    if driver.preprocess is preprocess_paddle_camera_image:
        # DriverModel uses a forward-only ELU. Restore its differentiable equivalent.
        model = Serializer.load_model(checkpoint, device=driver.device)
        return model, model, model.l4, "l4 (conv3)", True
    model = driver.model
    frozen_backbone = getattr(model, "l0", None)
    if isinstance(frozen_backbone, FrozenBackbone):
        backbone = frozen_backbone.backbone

        def forward(x):
            # Direct traversal records gradients through the frozen ResNet34 stem.
            return model.l1(backbone(x))

        return model, forward, backbone.get_layer("layers.5.3.bn2"), "stage2.block4.bn2", False
    if isinstance(model, ResNet18Regressor):
        return model, model, model.layer2.layers[-1].bn2, "stage2.block2.bn2", False
    raise ValueError(f"No Grad-CAM target defined for {checkpoint}")


def overlay(bgr, heatmap, road_crop):
    """Return an RGB overlay, leaving pixels outside the model's input crop untouched."""
    height, width = bgr.shape[:2]
    top = height * 60 // 160 if road_crop else 0
    bottom = max(height * 135 // 160, top + 1) if road_crop else height
    intensity = cv2.resize(heatmap, (width, bottom - top), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap(np.uint8(np.clip(intensity, 0, 1) * 255), cv2.COLORMAP_INFERNO)
    opacity = (0.72 * intensity)[..., None]
    result = bgr.copy()
    result[top:bottom] = np.uint8((1 - opacity) * bgr[top:bottom] + opacity * color)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)


class SteeringCAM:
    """Explain steering with a separate model and one backward pass per selected frame."""

    def __init__(self, checkpoint: Path, device: str = "cpu", direction: str = "auto"):
        if direction not in ("auto", *DIRECTIONS):
            raise ValueError(f"Unknown steering direction: {direction}")
        self.direction = direction
        self.driver = DriverModel(Path(checkpoint), device=device)
        self.index = self.driver.target_names.index("steering")
        self.model, forward, target, self.target_name, self.road_crop = attribution_model(
            self.driver, Path(checkpoint)
        )
        self.forward = forward
        self.gradcams = {
            name: GradCAM(lambda x, sign=sign: forward(x) * sign, target)
            for name, sign in DIRECTIONS.items()
        }

    def heatmap(self, pixels, direction):
        """Take a preprocessed NCHW frame and return the target layer's normalized map."""
        try:
            with Config.test_mode():
                inputs = Tensor(pixels, device=self.driver.device, requires_grad=True)
                cam = self.gradcams[direction].generate(inputs, class_idx=self.index)
        finally:
            self.model.cleargrads()
        if cam.ndim != 2 or not cam.size or not np.isfinite(cam).all():
            raise ValueError("Invalid steering heatmap")
        return cam

    def render(self, jpeg: bytes, steering: float) -> tuple[np.ndarray, str, bool]:
        """Render a matched frame. In auto mode exact zero has no left/right target."""
        if not isfinite(steering) or not jpeg:
            raise ValueError("Render requires an image and a finite steering command")
        bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Cannot decode simulator camera frame")
        direction = self.direction
        if direction == "auto":
            if steering == 0:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "neutral", False
            direction = "right" if steering > 0 else "left"
        pixels = self.driver.preprocess(jpeg, self.driver.image_size)[None, ...]
        cam = self.heatmap(pixels, direction)
        return overlay(bgr, cam, self.road_crop), direction, bool(np.any(cam))
