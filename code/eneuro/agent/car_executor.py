"""读取本地 CSV 和图像文件的车辆行为克隆调参执行器。

先从 driving_log.csv 读取路径和标签，DataLoader 请求样本时才读取并
解码对应的 JPEG。执行器支持 center/left/right 三路摄像头，并可对
左右摄像头的转向标签施加修正量。
"""

from __future__ import annotations

import csv
import json
import random
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from functools import cached_property
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from .._nvtx import nvtx_annotate, nvtx_range
from ..profiling import current_profile
from ..profiling.cuda import cuda_device_name
from ._profiling import profile_span
from .protocol import TrialResult
from .training_metrics import gradient_norm
from .training_state import (
    checkpoint_context,
    file_sha256,
    load_training_checkpoint,
    validate_resume_paths,
    write_training_state,
)

DRIVING_TARGETS = ("steering", "throttle", "brake", "speed")
CAR_MODEL_NAMES = {
    "tiny": "TinySteeringRegressor", "resnet18": "ResNet18Regressor",
    "pilotnet": "PilotNet", "paddle": "PaddleCarRegressor", "pretrained": "PretrainedRegressor",
}
PADDLE_IMAGE_SIZE = (200, 66)
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
STEERING_AUGMENTATION = {
    "probability": 0.65, "horizontal_flip_probability": 0.5,
    "max_horizontal_shift_fraction": 0.06, "steering_per_width_shift": 2.0,
    "brightness_gain_range": (0.75, 1.25),
}


# 统一把 CPU 上的 NumPy 数组和 CUDA 上的 CuPy 数组转换成 NumPy，方便
# 计算 MAE、写 JSON 报告以及比较不同设备上的同一个 trial。


def _as_numpy(value: Any) -> np.ndarray:
    """把 NumPy/CuPy 标量或数组统一转换成 NumPy 数组。

    验证阶段可能在 CPU 或 CUDA 上执行。CuPy 数组不能直接交给 NumPy 的
    统计函数，所以这里集中处理设备转换，避免在训练主流程中散落判断。
    """
    try:
        import cupy as cp  # type: ignore

        if isinstance(value, cp.ndarray):
            with nvtx_range("cuda/copy/D2H"):
                return cp.asnumpy(value)
    except ImportError:
        pass
    return np.asarray(value)


class _SearchDeadline(TimeoutError):
    epochs_completed: int = 0


class _NonFiniteTrial(ValueError):
    epochs_completed: int = 0


def _model_generators(layer):
    from eneuro.nn.module import Layer

    rng = getattr(layer, "rng", None)
    if isinstance(rng, np.random.Generator):
        yield "", rng
    for name in sorted(layer._params):
        child = getattr(layer, name)
        if isinstance(child, Layer):
            for key, value in _model_generators(child):
                yield f"{name}/{key}" if key else name, value


def _vehicle_generators(model, dataset):
    rngs = {f"model/{name}": rng for name, rng in _model_generators(model)}
    if dataset.rng is not None:
        rngs["augmentation"] = dataset.rng
    return rngs


def _vehicle_rng_state(rngs) -> dict:
    np_state = list(np.random.get_state())
    np_state[1] = np_state[1].tolist()
    return {
        "numpy": np_state, "python": random.getstate(),
        "generators": {name: rng.bit_generator.state for name, rng in rngs.items()},
    }


def _restore_vehicle_rng(rngs, saved: dict) -> None:
    if set(saved["generators"]) != rngs.keys():
        raise ValueError("checkpoint random generators differ from the vehicle training setup")
    for name, rng in rngs.items():
        rng.bit_generator.state = saved["generators"][name]
    kind, keys, position, has_gaussian, gaussian = saved["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), position, has_gaussian, gaussian))
    version, state, next_gaussian = saved["python"]
    random.setstate((version, tuple(state), next_gaussian))


def preprocess_camera_image(encoded_image: bytes, image_size: tuple[int, int], *,
                            preprocessing: str = "rgb", road_crop: bool = False) -> np.ndarray:
    """将摄像头图像解码为指定模型使用的 CHW、float32 输入。"""
    if not encoded_image:
        raise ValueError("摄像头图像为空")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("读取车辆图像需要安装 opencv-python") from exc

    image = cv2.imdecode(np.frombuffer(encoded_image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("OpenCV 无法解码摄像头图像")
    if preprocessing == "paddle_yuv":
        road = image[60:-25]
        if not road.size:
            raise ValueError("摄像头图像高度不足，无法裁剪道路区域")
        road = cv2.resize(road, image_size, interpolation=cv2.INTER_AREA)
        road = cv2.cvtColor(road, cv2.COLOR_BGR2YUV)
        return np.asarray(road, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0
    if preprocessing != "rgb":
        raise ValueError(f"不支持的车载图像预处理：{preprocessing}")
    if road_crop:
        # 将 160 像素高的模拟器画面中 60:135 的道路区域等比例映射到其他尺寸。
        height = image.shape[0]
        top = height * 60 // 160
        bottom = max(height * 135 // 160, top + 1)
        image = image[top:bottom]
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0


def _paddle_yuv(image: np.ndarray) -> np.ndarray:
    import cv2

    rgb = np.rint(image.transpose(1, 2, 0) * 255).astype(np.uint8)
    yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV)
    return np.ascontiguousarray(yuv.transpose(2, 0, 1), dtype=np.float32) / 127.5 - 1.0


def preprocess_paddle_camera_image(encoded_image: bytes, image_size: tuple[int, int]) -> np.ndarray:
    return _paddle_yuv(preprocess_camera_image(encoded_image, image_size, road_crop=True))


def preprocess_imagenet_camera_image(encoded_image: bytes, image_size: tuple[int, int]) -> np.ndarray:
    image = preprocess_camera_image(encoded_image, image_size)
    return (image - IMAGENET_MEAN) / IMAGENET_STD


CAMERA_PREPROCESSORS = {
    "rgb": preprocess_camera_image, "paddle_yuv": preprocess_paddle_camera_image,
    "imagenet_rgb": preprocess_imagenet_camera_image,
}


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.perf_counter() >= deadline:
        raise _SearchDeadline("试验完成验证前已达到搜索时限")


def _augment_steering_image(image: np.ndarray, steering: float, rng: np.random.Generator):
    import cv2

    config = STEERING_AUGMENTATION
    if rng.random() >= config["probability"]:
        return image, steering
    if rng.random() < config["horizontal_flip_probability"]:
        image = image[:, :, ::-1]
        steering = -steering
    fraction = config["max_horizontal_shift_fraction"]
    shift = rng.uniform(-fraction, fraction)
    _, height, width = image.shape
    matrix = np.array([[1, 0, shift * width], [0, 1, 0]], dtype=np.float32)
    # 图中道路右移时，车辆需要增加向右的转向指令。
    image = cv2.warpAffine(image.transpose(1, 2, 0), matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    steering = float(np.clip(steering + shift * config["steering_per_width_shift"], -1.0, 1.0))
    gain = rng.uniform(*config["brightness_gain_range"])
    return np.ascontiguousarray(np.clip(image * gain, 0.0, 1.0).transpose(2, 0, 1)), steering


class SteeringDataset:
    """按需从磁盘读取图像的车辆转向数据集。

    `rows` 保存 CSV 解析出的图像路径和标签，`indices` 只保存当前数据
    划分的行号。这样训练、验证、测试集可以共享同一份元数据，而不会复制
    图像本身。
    """

    def __init__(self, rows: Sequence[dict[str, Any]],
                 indices: Sequence[int], image_size: tuple[int, int] = (64, 32), *,
                 targets: np.ndarray | None = None, augmentation_seed: int | None = None,
                 steering_scale: float = 1.0, paddle_preprocessing: bool = False,
                 imagenet_normalization: bool = False):
        self.rows = rows
        self.indices = list(indices)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.targets = targets
        self.rng = np.random.default_rng(augmentation_seed) if augmentation_seed is not None else None
        self.steering_scale = steering_scale
        self.paddle_preprocessing = paddle_preprocessing
        self.imagenet_normalization = imagenet_normalization

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        from eneuro.base import Tensor

        source = self.indices[index]
        row = self.rows[source]
        # 先由 Python 读取文件字节，再由 OpenCV 解码，兼容 Windows 中文路径。
        path = row["image_path"]
        try:
            image_options = {"road_crop": True} if self.paddle_preprocessing else {}
            image = preprocess_camera_image(path.read_bytes(), self.image_size, **image_options)
        except ValueError as exc:
            raise ValueError(f"OpenCV 无法解码图像：{path}") from exc
        target = (self.targets[source] if self.targets is not None
                  else np.asarray([row["steering"]], dtype=np.float32))
        if self.rng is not None:
            image, steering = _augment_steering_image(image, row["steering"], self.rng)
            target = target.copy()
            target[0] += (steering - row["steering"]) / self.steering_scale
        if self.paddle_preprocessing:
            image = _paddle_yuv(image)
        if self.imagenet_normalization:
            image = (image - IMAGENET_MEAN) / IMAGENET_STD
        return Tensor(image), Tensor(target)


@nvtx_annotate("automl/read_vehicle_manifest")
def read_steering_rows(data_dir: str | Path, *, camera: str | Sequence[str] = "center",
                       max_samples: int | None = None, camera_correction: float = 0.2,
                       include_telemetry: bool = False) -> list[dict[str, Any]]:
    """读取并校验 driving_log.csv，但不解码图像。

    参数中的 `camera` 可以是单个摄像头名称，也可以是多个名称。left/right
    图像通常需要相对 center 图像施加转向修正，这里分别加上和减去
    `camera_correction`，并把标签裁剪到 [-1, 1]。
    """

    root = Path(data_dir).resolve()
    cameras = (camera,) if isinstance(camera, str) else tuple(camera)
    if not cameras or any(c not in {"center", "left", "right"} for c in cameras):
        raise ValueError("camera must be center, left, right, or a sequence of those names")
    rows: list[dict[str, Any]] = []
    with (root / "driving_log.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = DRIVING_TARGETS if include_telemetry else ("steering",)
        missing = set(required).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"driving_log.csv 缺少标签列：{', '.join(sorted(missing))}")
        for source_group, raw_row in enumerate(reader):
            try:
                values = tuple(float(raw_row[label]) for label in required)
            except (TypeError, ValueError):
                # 个别坏行不应使整个搜索任务失败，跳过即可。
                continue
            if not all(isfinite(value) for value in values):
                continue
            # 保留 CSV 行号，供训练、验证和测试按原始驾驶记录分组。
            for selected_camera in cameras:
                image_ref = (raw_row.get(selected_camera) or "").strip()
                if not image_ref:
                    continue
                relative = Path(image_ref.replace("\\", "/").removeprefix("data/"))
                if relative.anchor or ".." in relative.parts:
                    continue
                image_path = root / relative
                if not image_path.is_file():
                    continue
                correction = 0.0
                if selected_camera == "left":
                    correction = float(camera_correction)
                elif selected_camera == "right":
                    correction = -float(camera_correction)
                steering = float(np.clip(values[0] + correction, -1.0, 1.0))
                row = {
                    "image_path": image_path,
                    "steering": steering,
                    "camera": selected_camera,
                    "group": source_group,
                }
                if include_telemetry:
                    # 左右摄像头的方向偏移只改变转向标签，其余标签来自同一驾驶记录。
                    row["targets"] = (steering, *values[1:])
                rows.append(row)
                if max_samples is not None and len(rows) >= max_samples:
                    break
            if max_samples is not None and len(rows) >= max_samples:
                break
    if not rows:
        raise ValueError(f"no valid steering rows found in {root / 'driving_log.csv'}")
    return rows


def _validation_start(development_groups: list[int], size: int, brake_groups: set[int]) -> int:
    """在开发数据中选连续验证块，尽量在训练和验证两边保留刹车记录。"""
    brake_positions = [i for i, group in enumerate(development_groups) if group in brake_groups]
    if len(brake_positions) >= 2:
        prefix = np.cumsum([0, *(group in brake_groups for group in development_groups)])
        latest_start = len(development_groups) - size
        for position in reversed(brake_positions):
            start = min(max(0, position - size // 2), latest_start)
            # 避免通过切开同一段刹车来人为制造两边都有正例。
            near_edges = (start - 1, start, start + size - 1, start + size)
            if any(0 <= i < len(development_groups) and development_groups[i] in brake_groups
                   for i in near_edges):
                continue
            if 0 < prefix[start + size] - prefix[start] < len(brake_positions):
                return start
    return len(development_groups) - size


class TinySteeringRegressor:
    """用于车辆调参演示的小型 EnNeuro 回归模型。

    首轮端到端验收的重点是验证调参 agent 的闭环，而不是比较复杂 CNN 的
    精度。这里使用一个延迟初始化的 Linear 头直接回归转向角，既能真正
    调用 EnNeuro Trainer，又能把每个 trial 的运行时间控制在可接受范围内。
    将来可以在相同 Executor 接口中替换为更大的 CNN。
    """

    def __new__(cls):
        # Linear 是延迟初始化的，第一次前向时会根据展平后的图像维度创建权重。
        from eneuro.base import functions as F
        from eneuro.nn.module import Linear, Module

        class _Model(Module):
            def __init__(self):
                super().__init__()
                self.fc = Linear(1)

            def forward(self, x):
                x = F.flatten(x)
                return self.fc(x)

        return _Model()


def _pilotnet(out_features: int):
    from eneuro.base import functions as F
    from eneuro.nn import Conv2d, Linear, Sequential

    return Sequential(
        Conv2d(16, 5, stride=2, pad=2, in_channels=3), F.relu,
        Conv2d(24, 5, stride=2, pad=2), F.relu,
        Conv2d(32, 3, stride=2, pad=1), F.relu,
        Conv2d(48, 3, stride=2, pad=1), F.relu,
        F.flatten, Linear(64), F.relu, Linear(out_features),
    )


class CarBehavioralCloningExecutor:
    """在本地车辆数据上执行一次 EnNeuro 回归 trial。

    AutoML 搜索器只需要调用 `execute(config)`。执行器内部负责固定随机
    种子、读取 CSV、建立时间顺序划分、训练模型并返回验证 MSE。
    配置选定后，evaluate_final 重训模型，再评分外层留出集。重训可以使用
    完整开发集，或保留内层验证集挑选检查点。重训轮数可单独指定。
    """

    def __init__(self, data_dir: str | Path, *, epochs: int = 1, refit_epochs: int | None = None,
                 seed: int = 0, device: str = "cpu", backend: str = "auto",
                 device_id: int = 0,
                 image_size: tuple[int, int] = (64, 32), max_samples: int | None = None,
                 cameras: Sequence[str] = ("center",), camera_correction: float = 0.2,
                 train_ratio: float = 0.8, val_ratio: float = 0.1, model: str = "tiny",
                 on_batch: Callable[[dict[str, Any]], None] | None = None,
                 select_center_steering: bool = False, augment: bool = False,
                 turn_weight: float = 1.0, turn_threshold: float = 0.1, refit_validate_every: int = 0,
                 export_npz: bool = False, steering_only: bool = False,
                 refit_lr_patience: int = 0, refit_early_stop_patience: int = 0,
                 init_model: str | Path | None = None, train_stride: int = 1):
        if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
            raise ValueError("train_ratio and val_ratio must leave a test split")
        if model not in CAR_MODEL_NAMES:
            raise ValueError(f"model must be one of {', '.join(CAR_MODEL_NAMES)}")
        if (model == "pretrained") != (init_model is not None):
            raise ValueError("the pretrained model requires an EnNeuro initialization package")
        if train_stride < 1:
            raise ValueError("train_stride must be positive")
        if model == "paddle" and tuple(image_size) != PADDLE_IMAGE_SIZE:
            raise ValueError("the Paddle model requires 200x66 images")
        if select_center_steering and (model == "tiny" or "center" not in cameras):
            raise ValueError("center steering selection requires a convolutional model and the center camera")
        if not isfinite(turn_weight) or turn_weight < 1 or not 0 < turn_threshold <= 1:
            raise ValueError("turn_weight must be finite and >= 1; turn_threshold must be in (0, 1]")
        if turn_weight != 1 and not select_center_steering:
            raise ValueError("turn weighting requires center steering selection")
        if min(refit_validate_every, refit_lr_patience, refit_early_stop_patience) < 0:
            raise ValueError("refit validation interval and patience must be nonnegative")
        if not refit_validate_every and (refit_lr_patience or refit_early_stop_patience):
            raise ValueError("refit scheduling requires periodic validation")
        if model == "tiny" and (export_npz or steering_only):
            raise ValueError("NPZ export and normalized steering-only training require a convolutional model")
        self.model = model
        self.model_name = CAR_MODEL_NAMES[model]
        steering_only = steering_only or model == "paddle"
        self.target_names = ("steering",) if model == "tiny" or steering_only else DRIVING_TARGETS
        self.steering_only = steering_only
        self.preprocessing = "paddle_yuv" if model == "paddle" else "rgb"
        self.init_model = None
        self.train_stride = train_stride
        if init_model is not None:
            from eneuro.utils.model_archive import read_manifest

            self.init_model = Path(init_model).resolve(strict=True)
            if self.init_model.suffix.lower() != ".npz":
                raise ValueError("initialization package must be an EnNeuro .npz file")
            config = read_manifest(self.init_model)["model_config"]
            if (not config or tuple(config.get("target_names", ())) != self.target_names
                    or tuple(config.get("image_size", ())) != tuple(image_size)):
                raise ValueError("initialization package must match the configured targets and input size")
            self.preprocessing = config.get("preprocessing", "rgb")
            if self.preprocessing not in CAMERA_PREPROCESSORS:
                raise ValueError(f"unknown preprocessing: {self.preprocessing}")
            self.model_name = config.get("backbone_name", self.model_name)
        self.data_dir = Path(data_dir).resolve()
        self.epochs = int(epochs)
        self.refit_epochs = self.epochs if refit_epochs is None else int(refit_epochs)
        if refit_epochs is not None and self.refit_epochs < 1:
            raise ValueError("refit_epochs must be positive")
        self.seed = int(seed)
        self.device = str(device).lower()
        self.device_id = device_id
        self.backend = str(backend).lower()
        self.image_size = image_size
        self.max_samples = max_samples
        self.cameras = tuple(cameras)
        self.camera_correction = float(camera_correction)
        self.train_ratio = float(train_ratio)
        self.val_ratio = float(val_ratio)
        self.on_batch = on_batch
        self.select_center_steering = select_center_steering
        self.augment = augment
        self.turn_weight = turn_weight
        self.turn_threshold = turn_threshold
        self.refit_validate_every = refit_validate_every
        self.refit_lr_patience = refit_lr_patience
        self.refit_early_stop_patience = refit_early_stop_patience
        self.export_npz = export_npz

    @property
    def selection_metric(self) -> str:
        if not self.select_center_steering:
            return "mse"
        return "steering_weighted_mse" if self.turn_weight > 1 else "steering_mse"

    @cached_property
    def device_name(self) -> str:
        """确认 CUDA 设备可用并取得名称。"""
        if self.device not in {"cuda", "gpu"}:
            return "CPU"
        import cupy as cp

        count = cp.cuda.runtime.getDeviceCount()
        if not 0 <= self.device_id < count:
            raise RuntimeError(f"CUDA 设备 {self.device_id} 不可用（可见设备数 {count}）")
        return cuda_device_name(self.device_id)

    @contextmanager
    def _device_scope(self):
        if self.device not in {"cuda", "gpu"}:
            yield
            return
        import cupy as cp
        from eneuro.base.cuda import dispatch

        previous = dispatch.get_backend()
        try:
            if self.backend != "auto":
                dispatch.set_backend(self.backend)
            with cp.cuda.Device(self.device_id):
                yield
        finally:
            dispatch.set_backend(previous)

    @cached_property
    def _splits(self):
        # 按 CSV 行划分，哪怕样本上限截断了最后一行的摄像头也不跨集合。
        rows = read_steering_rows(self.data_dir, camera=self.cameras,
                                  max_samples=self.max_samples,
                                  camera_correction=self.camera_correction,
                                  include_telemetry=self.model != "tiny")
        groups = sorted({row["group"] for row in rows})
        n_groups = len(groups)
        if n_groups < 3:
            raise ValueError("need at least three driving records for train/validation/test")
        train_end = min(max(1, int(n_groups * self.train_ratio)), n_groups - 2)
        val_end = min(max(train_end + 1, int(n_groups * (self.train_ratio + self.val_ratio))),
                      n_groups - 1)
        test_groups = set(groups[val_end:])
        validation_start = train_end
        if self.model != "tiny":
            brake_groups = {row["group"] for row in rows
                            if row["group"] not in test_groups and row["targets"][2] > 0}
            validation_start = _validation_start(groups[:val_end], val_end - train_end, brake_groups)
        validation_groups = set(groups[validation_start:validation_start + val_end - train_end])
        train, val, test = [], [], []
        for i, row in enumerate(rows):
            group = row["group"]
            split = test if group in test_groups else val if group in validation_groups else train
            split.append(i)
        return rows, train, val, test

    @cached_property
    def _training_indices(self):
        rows, train, _, _ = self._splits
        if self.train_stride == 1:
            return train
        groups = set(sorted({rows[i]["group"] for i in train})[::self.train_stride])
        return [i for i in train if rows[i]["group"] in groups]

    @cached_property
    def initialization(self):
        if self.init_model is None:
            return None
        return {"file": self.init_model.name, "sha256": file_sha256(self.init_model)}

    def split_metadata(self) -> dict[str, Any]:
        rows, train, val, test = self._splits
        splits = {}
        for name, indices in (("train", train), ("validation", val), ("test", test)):
            groups = sorted({rows[i]["group"] for i in indices})
            info = {"images": len(indices), "driving_rows": len(groups),
                    "first_csv_row_index": groups[0], "last_csv_row_index": groups[-1]}
            if name == "train" and self.train_stride > 1:
                info.update(sampled_images=len(self._training_indices),
                            sampled_driving_rows=len({rows[i]["group"] for i in self._training_indices}))
            if self.select_center_steering and name != "train":
                info["evaluated_images"] = sum(rows[i]["camera"] == "center" for i in indices)
            if self.model != "tiny":
                ranges = [[groups[0], groups[0]]]
                for group in groups[1:]:
                    if group == ranges[-1][1] + 1:
                        ranges[-1][1] = group
                    else:
                        ranges.append([group, group])
                info["csv_row_ranges_inclusive"] = ranges
                info["braking_driving_rows"] = len({rows[i]["group"] for i in indices if rows[i]["targets"][2] > 0})
            splits[name] = info
        return splits

    @cached_property
    def _normalized_targets(self):
        if len(self.target_names) == 1 and not self.steering_only:
            return None, None
        rows = self._splits[0]
        train = self._training_indices
        targets = np.asarray([row["targets"][:len(self.target_names)] for row in rows], dtype=np.float32)
        # 统计量只从内层训练样本拟合。固定同一坐标系用于所有候选和最终重训。
        mean = targets[train].mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = targets[train].std(axis=0, dtype=np.float64).astype(np.float32)
        scale = np.where(scale > 1e-6, scale, np.float32(1))
        stats = {name: {"mean": float(mu), "scale": float(sigma)}
                 for name, mu, sigma in zip(self.target_names, mean, scale)}
        return (targets - mean) / scale, stats

    def target_normalization(self) -> dict | None:
        return self._normalized_targets[1]

    @cached_property
    def _input_identity(self) -> tuple[str, str]:
        rows, _, val, test = self._splits
        dataset = sha256()
        for row in rows:
            path = row["image_path"]
            stat = path.stat()
            item = (path.relative_to(self.data_dir).as_posix(), stat.st_size, stat.st_mtime_ns,
                    row["group"], row.get("camera"), row.get("targets", (row["steering"],)))
            dataset.update(json.dumps(item, ensure_ascii=False).encode("utf-8") + b"\n")
        if self.select_center_steering:
            val, test = ([i for i in split if rows[i]["camera"] == "center"] for split in (val, test))
        splits = json.dumps([self._training_indices, val, test], separators=(",", ":")).encode("utf-8")
        version = dataset.hexdigest()
        return version, sha256(dataset.digest() + splits).hexdigest()

    def verification_protocol(self) -> dict[str, Any]:
        """报告执行器实际使用的划分、回归口径与训练设置。"""
        dataset_version, split_fingerprint = self._input_identity
        return {
            "data": str(self.data_dir), "splits": self.split_metadata(),
            "dataset_version": dataset_version, "split_fingerprint": split_fingerprint,
            "model": self.model_name, "device": self.device_name,
            "device_id": self.device_id, "backend": "numpy" if self.device == "cpu" else self.backend,
            "image_size": list(self.image_size),
            "epochs": self.epochs, "refit_epochs": self.refit_epochs, "training_seed": self.seed,
            "max_samples": self.max_samples, "cameras": list(self.cameras),
            "camera_correction": self.camera_correction,
            "objective": f"val_{self.selection_metric}", "test_metric": f"test_{self.selection_metric}",
            "target_names": list(self.target_names), "target_normalization": self.target_normalization(),
            "preprocessing": self.preprocessing, "augmentation": STEERING_AUGMENTATION if self.augment else None,
            "scoring_cameras": ["center"] if self.select_center_steering else list(self.cameras),
            "turn_weight": self.turn_weight, "turn_threshold": self.turn_threshold,
            **({"initialization": self.initialization} if self.init_model is not None else {}),
            **({"train_stride": self.train_stride} if self.train_stride > 1 else {}),
        }

    def execute(self, config: Mapping[str, Any], *, deadline: float | None = None,
                on_epoch: Callable[[int, float, float | None], None] | None = None,
                report_progress: Callable[[int, float], bool] | None = None,
                checkpoint: str | Path | None = None, resume_from: str | Path | None = None,
                on_epoch_metrics: Callable[[int, dict], None] | None = None) -> TrialResult:
        """执行车辆回归试验，超时或发散的结果不参与排名。"""
        try:
            _check_deadline(deadline)
            val = self._splits[2]
            with self._device_scope():
                metrics = self._fit_and_score(
                    config, self._training_indices, val, "val", epochs=self.epochs, deadline=deadline, on_epoch=on_epoch,
                    report_progress=report_progress, checkpoint=checkpoint, resume_from=resume_from,
                    on_epoch_metrics=on_epoch_metrics,
                )
            if metrics["epochs_completed"] < self.epochs:
                return TrialResult(float("inf"), metrics, status="pruned")
            return TrialResult(metrics[f"val_{self.selection_metric}"], metrics)
        except _SearchDeadline as exc:
            return TrialResult(float("inf"), {"epochs_completed": exc.epochs_completed},
                               status="timed_out", error=str(exc))
        except _NonFiniteTrial as exc:
            return TrialResult(float("inf"), {"epochs_completed": exc.epochs_completed,
                                              "failure_code": "nonfinite_metric"},
                               status="failed", error=str(exc))
        except Exception as exc:
            if deadline is not None:
                # 限时脚本遇到设备或数据错误时结束运行，避免不断重复失败。
                raise
            return TrialResult(float("inf"), status="failed",
                               error=f"{type(exc).__name__}: {exc}")

    def execute_with_progress(self, config: Mapping[str, Any], report_progress: Callable[[int, float], bool], *,
                              deadline: float | None = None,
                              on_epoch: Callable[[int, float, float | None], None] | None = None,
                              checkpoint: str | Path | None = None,
                              resume_from: str | Path | None = None,
                              on_epoch_metrics: Callable[[int, dict], None] | None = None) -> TrialResult:
        """在每轮结束时上报完整验证集的 MSE，并在下一轮开始前处理剪枝。"""
        return self.execute(config, deadline=deadline, on_epoch=on_epoch,
                            report_progress=report_progress, checkpoint=checkpoint, resume_from=resume_from,
                            on_epoch_metrics=on_epoch_metrics)

    def evaluate_checkpoint(self, config: Mapping[str, Any], checkpoint: str | Path, *,
                            deadline: float | None = None) -> dict[str, Any]:
        """Score a trained candidate with the same inner evaluation recipe."""
        with self._device_scope():
            return self._fit_and_score(config, self._training_indices, self._splits[2], "val",
                                       epochs=self.epochs, deadline=deadline, evaluate_from=checkpoint)

    def evaluate_final(self, config: Mapping[str, Any], *,
                       on_epoch: Callable[[int, float, float | None], None] | None = None,
                       checkpoint: str | Path | None = None) -> dict[str, Any]:
        """重训后在外层测试集评分。启用轮次选择时，保留内层验证集选权重。"""
        _, _, val, test = self._splits
        train = self._training_indices
        select_epoch = self.refit_validate_every > 0
        with self._device_scope(), ExitStack() as stack:
            selected_path = checkpoint
            if select_epoch and checkpoint is None:
                selected_path = Path(stack.enter_context(TemporaryDirectory())) / "best.bin"
            metrics = self._fit_and_score(
                config, train if select_epoch else train + val, test, "test", epochs=self.refit_epochs,
                on_epoch=on_epoch, checkpoint=selected_path, refit_validation=val if select_epoch else None,
            )
            if checkpoint is None:
                metrics.pop("checkpoint", None)
            return metrics

    @nvtx_annotate("automl/vehicle_fit_and_score")
    def _fit_and_score(self, config: Mapping[str, Any], train_indices: list[int],
                       score_indices: list[int], split: str, *, epochs: int, deadline: float | None = None,
                       on_epoch=None, checkpoint: str | Path | None = None,
                       report_progress: Callable[[int, float], bool] | None = None,
                       refit_validation: list[int] | None = None,
                       resume_from: str | Path | None = None, evaluate_from: str | Path | None = None,
                       on_epoch_metrics: Callable[[int, dict], None] | None = None) -> dict[str, Any]:
        from eneuro.base import Config, as_Tensor
        from eneuro.data import DataLoader
        from eneuro.nn.loss import meanSquaredError
        from eneuro.nn.optim import LR_KEY, Adam, MomentumSGD, SGD
        from eneuro.train.trainer import Trainer
        from eneuro.utils.serializer import Serializer

        validate_resume_paths(checkpoint, resume_from)
        # 同一评估对的所有配置共享训练种子，控制初始化和样本顺序。
        np.random.seed(self.seed)
        random.seed(self.seed)
        _check_deadline(deadline)
        rows = self._splits[0]
        start = time.perf_counter()
        targets, normalization = self._normalized_targets
        image_options = {"paddle_preprocessing": self.preprocessing == "paddle_yuv",
                         "imagenet_normalization": self.preprocessing == "imagenet_rgb"}
        train_ds = SteeringDataset(rows, train_indices, self.image_size, targets=targets,
                                   augmentation_seed=self.seed if self.augment else None,
                                   steering_scale=normalization["steering"]["scale"] if normalization else 1.0,
                                   **image_options)

        def evaluation_loader(indices, name):
            if self.select_center_steering:
                indices = [i for i in indices if rows[i]["camera"] == "center"]
                if not indices:
                    raise ValueError(f"{name} split has no center images")
            dataset = SteeringDataset(rows, indices, self.image_size, targets=targets, **image_options)
            weights = None
            if self.turn_weight > 1:
                weights = np.array([self.turn_weight if abs(rows[i]["steering"]) >= self.turn_threshold else 1.0
                                    for i in indices], dtype=np.float64)
            return DataLoader(dataset, batch_size=32 if self.model != "tiny" else 64), indices, weights

        score_loader, score_indices, score_weights = evaluation_loader(score_indices, split)
        if refit_validation is not None:
            refit_loader, _, refit_weights = evaluation_loader(refit_validation, "val")
        batch_size = int(config["batch_size"])
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        if self.init_model is not None:
            model = Serializer.load_model(self.init_model)
        elif self.model == "resnet18":
            from eneuro.nn.resnet18_regression import ResNet18Regressor

            model = ResNet18Regressor(out_features=len(self.target_names))
        elif self.model == "pilotnet":
            model = _pilotnet(len(self.target_names))
        elif self.model == "paddle":
            from eneuro.nn.paddle_car import build_paddle_car

            model = build_paddle_car(self.seed)
        else:
            model = TinySteeringRegressor()
        # 先用 NumPy 的固定种子初始化延迟层，训练开始前再移动参数到 CUDA。
        # 初始化阶段禁用 BatchNorm 统计量更新。
        with nvtx_range("automl/initialize_model"):
            sample_x, _ = train_ds[0]
            with Config.no_grad(), Config.test_mode():
                output = model(as_Tensor(np.expand_dims(sample_x.data, axis=0)))
            if output.shape != (1, len(self.target_names)):
                raise ValueError("vehicle model output must match the configured targets")
        with nvtx_range("automl/model_to_device"):
            model.to(self.device)
        params = {}
        model._flatten_params(params)
        if self.init_model is not None and not any(param.requires_grad for param in params.values()):
            raise ValueError("initialization package has no trainable parameters")
        if self.device in {"cuda", "gpu"}:
            import cupy as cp

            if not all(isinstance(param.data, cp.ndarray) for param in params.values()):
                raise RuntimeError("车辆模型参数未移动到 CUDA")
        optimizer_name = str(config.get("optimizer", "adam")).lower()
        optimizer_cls = {"adam": Adam, "sgd": SGD, "momentum_sgd": MomentumSGD}.get(optimizer_name)
        if optimizer_cls is None:
            raise ValueError(f"unknown optimizer: {optimizer_name}")
        initial_lr = float(config["lr"])
        optimizer = optimizer_cls([params[name] for name in sorted(params)], lr=initial_lr)

        def check_training_batch(metrics: dict) -> None:
            # Trainer 在回调前将损失转为 float，当前批次的 GPU 工作已同步。
            _check_deadline(deadline)
            loss = metrics["batch_loss"]
            if loss is None or not isfinite(loss):
                raise _NonFiniteTrial("车辆训练损失出现非有限值")
            if self.on_batch is not None:
                batch = metrics["batch"] + 1
                self.on_batch({
                    "phase": "search" if split == "val" else "refit",
                    "epoch": metrics["epoch"], "epochs": epochs,
                    "batch": batch, "batches": len(train_loader),
                    "samples": min(batch * batch_size, len(train_ds)), "total_samples": len(train_ds),
                    "loss": loss / len(self.target_names), "elapsed_s": time.perf_counter() - start,
                })

        trainer = Trainer(model, meanSquaredError, optimizer,
                          on_batch_end=check_training_batch if deadline is not None or self.on_batch else None)
        profile = current_profile()
        cuda = self.device in {"cuda", "gpu"}

        def score(loader, weights, score_split):
            scoring_phase = "validation" if score_split == "val" else "automl.test"
            with profile_span(profile, scoring_phase, cuda=cuda):
                mse, mae, per_target, weighted_mse = self._evaluate(
                    model, loader, meanSquaredError, self.device, Config,
                    deadline=deadline, normalization=normalization, steering_weights=weights,
                )
            if profile is not None and score_split == "val":
                profile.count("validation_samples", len(loader.dataset))
            objective = per_target["steering"]["rmse"] ** 2 if self.select_center_steering else mse
            if weighted_mse is not None:
                objective = weighted_mse
            if not all(map(isfinite, (mse, mae, objective))):
                raise _NonFiniteTrial("车辆评估指标出现非有限值")
            return mse, mae, per_target, objective

        def model_metadata():
            model_config = {"type": "TinySteeringRegressor" if self.model == "tiny" else type(model).__name__,
                            "image_size": list(self.image_size)}
            if self.model != "tiny":
                model_config.update(out_features=len(self.target_names), target_names=list(self.target_names))
            if normalization:
                model_config["target_normalization"] = normalization
            if self.preprocessing != "rgb":
                model_config["preprocessing"] = self.preprocessing
            if self.init_model is not None:
                model_config.update(backbone_name=self.model_name, initialization=self.initialization)
            return model_config

        def save_checkpoint(epoch):
            with profile_span(profile, "automl.checkpoint"):
                Serializer.save_checkpoint_binary(model, optimizer, epoch, checkpoint, model_config=model_metadata())
                if split == "val":
                    write_training_state(checkpoint, epoch, context, _vehicle_rng_state(rngs))

        epochs = max(1, epochs)
        epochs_completed = 0
        if resume_from is not None or evaluate_from is not None or (split == "val" and checkpoint is not None):
            context = checkpoint_context(config, self.verification_protocol())
            rngs = _vehicle_generators(model, train_ds)
        if evaluate_from is not None:
            state = load_training_checkpoint(evaluate_from, model, optimizer, context)
            mse, mae, per_target, objective = score(score_loader, score_weights, split)
            return {"objective": objective, "epoch": state["epoch"], "val_mse": mse,
                    "val_mae": mae, "val_per_target": per_target, "val_samples": len(score_indices)}
        if resume_from is not None:
            state = load_training_checkpoint(resume_from, model, optimizer, context, before_epoch=epochs)
            _restore_vehicle_rng(rngs, state["rng"])
            epochs_completed = state["epoch"]
        train_mse_by_epoch = []
        refit_scores = []
        selected_epoch = None
        best_refit_objective = float("inf")
        best_schedule_objective = float("inf")
        stale_checks = lr_stale_checks = 0
        early_stopped = False
        scores = None
        validate_each_epoch = report_progress is not None or (split == "val" and checkpoint is not None)
        try:
            for epoch in range(epochs_completed + 1, epochs + 1):
                _check_deadline(deadline)
                trainer._epoch = epoch - 1
                train_mse, _ = trainer._one_step(train_loader, batch_size=batch_size,
                                                 training=True, verbose=False, device=self.device)
                epochs_completed = epoch
                # 框架的 MSE 按样本数归约，这里再按标签数平均供日志比较。
                train_mse = float(train_mse) / len(self.target_names)
                if not isfinite(train_mse):
                    raise _NonFiniteTrial("车辆训练损失出现非有限值")
                train_mse_by_epoch.append(train_mse)
                if on_epoch_metrics is not None:
                    norm = gradient_norm(params.values())
                    if norm is not None and not isfinite(norm):
                        raise _NonFiniteTrial("车辆训练梯度范数出现非有限值")
                    on_epoch_metrics(epoch, {"gradient_norm": norm})
                if validate_each_epoch:
                    scores = score(score_loader, score_weights, split)
                    if on_epoch is not None:
                        on_epoch(epoch, train_mse, scores[3])
                    _check_deadline(deadline)
                    if report_progress is not None and report_progress(epoch, scores[3]) and epoch < epochs:
                        break
                elif refit_validation is not None and (epoch % self.refit_validate_every == 0 or epoch == epochs):
                    validation = score(refit_loader, refit_weights, "val")[3]
                    rate = optimizer._state[LR_KEY]
                    refit_scores.append({"epoch": epoch, "objective": validation, "lr": rate})
                    if validation < best_refit_objective:
                        best_refit_objective = validation
                        selected_epoch = epoch
                        save_checkpoint(epoch)
                    if on_epoch is not None:
                        on_epoch(epoch, train_mse, validation)
                    if validation < best_schedule_objective - 1e-4:
                        best_schedule_objective = validation
                        stale_checks = lr_stale_checks = 0
                    else:
                        stale_checks += 1
                        lr_stale_checks += 1
                    if epoch < epochs and self.refit_early_stop_patience and stale_checks >= self.refit_early_stop_patience:
                        early_stopped = True
                        if on_epoch is not None:
                            print(f"  [重训] 早停于第 {epoch} 轮，采用第 {selected_epoch} 轮权重", flush=True)
                        break
                    if (epoch < epochs and self.refit_lr_patience and lr_stale_checks >= self.refit_lr_patience
                            and rate > initial_lr * 0.05):
                        new_rate = max(rate * 0.5, initial_lr * 0.05)
                        optimizer._state[LR_KEY] = new_rate
                        lr_stale_checks = 0
                        if on_epoch is not None:
                            print(f"  [重训] 第 {epoch} 轮验证后学习率 {rate:.4g} → {new_rate:.4g}", flush=True)
                elif on_epoch is not None and (split == "test" or epoch < epochs):
                    on_epoch(epoch, train_mse, None)
            if selected_epoch is not None:
                Serializer.load_checkpoint_binary(checkpoint, model, SimpleNamespace())
            if scores is None:
                scores = score(score_loader, score_weights, split)
                if on_epoch is not None and split == "val":
                    on_epoch(epochs, train_mse, scores[3])
            _check_deadline(deadline)
        except (_SearchDeadline, _NonFiniteTrial) as exc:
            exc.epochs_completed = epochs_completed
            raise
        mse, mae, per_target, objective = scores

        metrics = {
            "train_mse": train_mse,
            "train_mse_by_epoch": train_mse_by_epoch,
            "epochs": epochs,
            "epochs_completed": epochs_completed,
            f"{split}_mse": mse,
            f"{split}_mae": mae,
            "samples": len(rows),
            "train_samples": len(train_ds),
            f"{split}_samples": len(score_indices),
            "elapsed_s": time.perf_counter() - start,
            "device": self.device,
            "image_size": list(self.image_size),
        }
        if per_target is not None:
            metrics[f"{split}_per_target"] = per_target
        if self.select_center_steering:
            metrics[f"{split}_steering_mse"] = per_target["steering"]["rmse"] ** 2
            baseline = np.array([rows[i]["steering"] ** 2 for i in score_indices], dtype=np.float64)
            metrics[f"{split}_straight_baseline_mse"] = float(baseline.mean())
            if score_weights is not None:
                metrics[f"{split}_steering_weighted_mse"] = objective
                metrics[f"{split}_straight_baseline_weighted_mse"] = float(np.average(baseline, weights=score_weights))
                metrics[f"{split}_turn_samples"] = int((score_weights > 1).sum())
        if selected_epoch is not None:
            metrics.update(selected_epoch=selected_epoch, refit_validation_curve=refit_scores,
                           refit_validation_metric=f"val_{self.selection_metric}", refit_early_stopped=early_stopped)
        if checkpoint is not None:
            if selected_epoch is None:
                save_checkpoint(epochs_completed)
            metrics["checkpoint"] = str(checkpoint)
            if split == "test" and self.export_npz:
                from eneuro.utils.architecture import describe_model

                package = Path(checkpoint).with_name("best_model.npz")
                config = {**describe_model(model), **model_metadata(), "epoch": selected_epoch or epochs_completed}
                with profile_span(profile, "automl.model_export"):
                    Serializer.save(model, package, model_config=config)
                metrics["model_export"] = str(package)
        return metrics

    @staticmethod
    def _evaluate(model, loader, loss_fn, device: str, Config, *, deadline: float | None = None,
                  normalization: dict | None = None, steering_weights: np.ndarray | None = None):
        """报告归一化空间的平均误差，并按原始单位拆分四个目标。"""
        names = tuple(normalization) if normalization else ("steering",)
        squared = np.zeros(len(names), dtype=np.float64)
        absolute = np.zeros(len(names), dtype=np.float64)
        loss_sum = 0.0
        weighted_sum = 0.0
        count = 0
        with Config.using_config("enable_backprop", False), Config.using_config("train", False):
            for xb, yb in loader:
                _check_deadline(deadline)
                with nvtx_range("automl/score_to_device"):
                    xb = xb.to(device)
                    yb = yb.to(device)
                with nvtx_range("automl/score_forward"):
                    pred = model(xb)
                with nvtx_range("automl/score_metrics"):
                    diff = _as_numpy(pred.data - yb.data)
                    if normalization:
                        batch_squared = np.square(diff, dtype=np.float64)
                        squared += batch_squared.sum(axis=0)
                        if steering_weights is not None:
                            weighted_sum += float(steering_weights[count:count + len(diff)] @ batch_squared[:, 0])
                    else:
                        loss_sum += float(_as_numpy(loss_fn(pred, yb).data)) * len(diff)
                    absolute += np.abs(diff).sum(axis=0, dtype=np.float64)
                    count += len(diff)
        _check_deadline(deadline)
        mae = absolute / count
        if normalization is None:
            return loss_sum / count, float(mae[0]), None, None
        mse = squared / count
        per_target = {
            name: {"mae": float(mae[i] * normalization[name]["scale"]),
                   "rmse": float(np.sqrt(mse[i]) * normalization[name]["scale"])}
            for i, name in enumerate(names)
        }
        weighted_mse = None
        if steering_weights is not None:
            weighted_mse = weighted_sum / float(steering_weights.sum()) * normalization["steering"]["scale"] ** 2
        return float(mse.mean()), float(mae.mean()), per_target, weighted_mse

