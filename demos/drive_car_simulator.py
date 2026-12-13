"""用 EnNeuro 终训模型为 Udacity Windows 模拟器提供驾驶指令。"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import sys
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "artifacts" / "car_beyesian_full_20261110_005640" / "best_checkpoint.bin"
SCHEDULED_MODEL = (ROOT / "artifacts" / "automl-car-scheduled" / "resnet18-run-20261205-225110-859029"
                   / "results" / "best_model.npz")
REFIT_DIR = ROOT / "artifacts" / "car_simulator_refit_100"
REFIT_MODEL = REFIT_DIR / "checkpoint.bin"
REFIT_VERIFIED = REFIT_DIR / "simulator_verified.json"
HOST, PORT = "127.0.0.1", 4567
MAX_SPEED, MIN_SPEED = 25.0, 10.0
LOGGER = logging.getLogger(__name__)


def default_checkpoint() -> Path:
    if SCHEDULED_MODEL.is_file():
        return SCHEDULED_MODEL
    return REFIT_MODEL if REFIT_VERIFIED.is_file() else DEFAULT_MODEL


def inference_elu(x):
    from eneuro.base import Tensor
    from eneuro.base.functions import get_array_module

    values = x.data
    xp = get_array_module(values)
    output = xp.maximum(values, 0) + xp.expm1(xp.minimum(values, 0))
    return Tensor(output, device=x.device)


def build_driver_sequence(config: dict):
    from eneuro.nn.module import Sequential
    from eneuro.utils.architecture import build_model

    specs = config.get("layers")
    if not specs:
        raise ValueError("Sequential 驾驶模型需要包含层定义的 .npz 模型包")

    layers = []
    for spec in specs:
        if spec["type"] == "ELU" and not spec.get("params"):
            layer = inference_elu
        elif spec["type"] == "Dropout":
            # Dropout 在推理时是恒等映射。保留层索引以匹配导出的张量路径。
            layer = build_model({"type": "Identity"})
        else:
            layer = build_model(spec, defer_weights=True)
        layers.append(layer)
    return Sequential(*layers)


class DriverModel:
    def __init__(self, checkpoint: Path, *, device: str = "cpu"):
        sys.path.insert(0, str(ROOT / "code"))
        from eneuro.agent.car_executor import CAMERA_PREPROCESSORS
        from eneuro.base import Config, Tensor
        from eneuro.nn.resnet18_regression import ResNet18Regressor
        from eneuro.utils.model_archive import read_archive
        from eneuro.utils.model_state import load_model_state_dict
        from eneuro.utils.serializer import Serializer

        weights = None
        if checkpoint.suffix.lower() == ".npz":
            manifest, weights = read_archive(checkpoint)
            if manifest["uninitialized"]:
                raise ValueError("导出的驾驶模型包含未初始化的参数")
            config = manifest.get("model_config")
        else:
            config_file = checkpoint.with_suffix(".config.json")
            config = json.loads(config_file.read_text(encoding="utf-8"))["model_config"]
        if not isinstance(config, dict) or "steering" not in config.get("target_names", ()):
            raise ValueError("驾驶模型需要包含转向输出")
        model_type = config.get("type")
        if model_type == "ResNet18Regressor":
            self.model = ResNet18Regressor(out_features=config["out_features"])
        elif model_type == "Sequential":
            self.model = build_driver_sequence(config)
        else:
            raise ValueError(f"不支持的驾驶模型类型：{model_type}")
        self.image_size = tuple(config["image_size"])
        self.target_names = config["target_names"]
        normalization = config["target_normalization"]
        self.means = [normalization[name]["mean"] for name in self.target_names]
        self.scales = [normalization[name]["scale"] for name in self.target_names]
        input_format = config.get("preprocessing", "rgb")
        if input_format not in CAMERA_PREPROCESSORS:
            raise ValueError(f"不支持的图像预处理方式：{input_format}")
        self.preprocess = CAMERA_PREPROCESSORS[input_format]
        self.config = Config
        self.tensor = Tensor
        self.device = device
        if weights is None:
            self.epoch = Serializer.load_checkpoint_binary(checkpoint, self.model, SimpleNamespace())
        else:
            self.epoch = int(config["epoch"])
            load_model_state_dict(self.model, weights, preserve_dtype=True)
        self.model.to(device)

    def predict(self, image: bytes) -> dict[str, float]:
        frame = self.preprocess(image, self.image_size)
        with self.config.no_grad(), self.config.test_mode():
            batch = self.tensor(frame[None, ...], device=self.device)
            output = self.model(batch).to("cpu").data[0]
        values = {
            name: float(value) * scale + mean
            for name, value, scale, mean in zip(
                self.target_names, output, self.scales, self.means, strict=True
            )
        }
        if not all(map(isfinite, values.values())):
            raise ValueError("模型输出包含非有限值")
        return values


def event_packet(name: str, data: dict) -> str:
    return "42" + json.dumps([name, data], separators=(",", ":"))


def steer_packet(steering: float, throttle: float) -> str:
    return event_packet("steer", {"steering_angle": str(steering), "throttle": str(throttle)})


async def drive_session(websocket, model: DriverModel, image_folder: Path | None, heatmap=None):
    from websockets.exceptions import ConnectionClosed

    url = urlsplit(websocket.request.path)
    if url.path != "/socket.io/" or parse_qs(url.query).get("transport") != ["websocket"]:
        await websocket.close(code=1008, reason="Expected simulator Socket.IO WebSocket")
        return

    sid = uuid4().hex
    speed_limit = MAX_SPEED
    frame_number = 0
    LOGGER.info("模拟器已连接")
    try:
        # 此 Unity 客户端的 URL 使用 EIO=4，但心跳由客户端发起，且直接发送默认命名空间的事件。
        handshake = {"sid": sid, "upgrades": [], "pingInterval": 25000, "pingTimeout": 20000}
        await websocket.send("0" + json.dumps(handshake, separators=(",", ":")))
        async for packet in websocket:
            if packet == "2":
                await websocket.send("3")
            elif isinstance(packet, str) and packet.startswith("42"):
                try:
                    event, *args = json.loads(packet[2:])
                    if event != "telemetry":
                        continue
                    if not args or not args[0]:
                        await websocket.send(event_packet("manual", {}))
                        continue
                    data = args[0]
                    speed = float(data["speed"])
                    if not isfinite(speed):
                        raise ValueError("模拟器车速不是有限值")
                    image = base64.b64decode(data["image"], validate=True)
                    steering = max(-1.0, min(1.0, model.predict(image)["steering"]))
                    speed_limit = MIN_SPEED if speed > speed_limit else MAX_SPEED
                    throttle = max(0.0, 1.0 - steering**2 - (speed / speed_limit)**2)
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    LOGGER.warning("当前帧无法用于推理，油门归零：%s", exc)
                    await websocket.send(steer_packet(0.0, 0.0))
                    continue

                frame_number += 1
                await websocket.send(steer_packet(steering, throttle))
                if heatmap is not None:
                    heatmap.submit(sid, frame_number, image, steering, speed)
                if image_folder is not None:
                    (image_folder / f"{sid}_{frame_number:06d}.jpg").write_bytes(image)
                if frame_number == 1 or frame_number % 100 == 0:
                    LOGGER.info("第 %d 帧，转向 %.3f，油门 %.3f，车速 %.1f mph",
                                frame_number, steering, throttle, speed)
    except ConnectionClosed:
        pass
    finally:
        if heatmap is not None:
            heatmap.end_session(sid)
        LOGGER.info("模拟器已断开，共处理 %d 帧", frame_number)


async def serve_simulator(model: DriverModel, image_folder: Path | None, heatmap=None):
    from websockets.asyncio.server import serve

    async def handle(websocket):
        await drive_session(websocket, model, image_folder, heatmap)

    async with serve(handle, HOST, PORT, compression=None, ping_interval=None) as server:
        LOGGER.info("驾驶服务已启动，监听 %s:%d。请在模拟器中选择 Autonomous Mode。", HOST, PORT)
        if sys.platform == "win32":
            # In the track menu there may be no socket activity. Periodically
            # wake the Windows IOCP loop so Python can deliver a console Ctrl+C.
            while server.is_serving():
                await asyncio.sleep(.25)
        else:
            await server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="?",
                        help="终训模型包 .npz，或配有同名 .config.json 的旧版 .bin 权重")
    parser.add_argument("image_folder", type=Path, nargs="?", help="可选的摄像头图像保存目录")
    parser.add_argument("--check-image", type=Path, help="对一张图片推理并打印模型预测")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="模拟器推理设备")
    parser.add_argument("--heatmap", action="store_true", help="在模拟器窗口实时叠加当前相机画面的转向 Grad-CAM")
    parser.add_argument("--heatmap-view", choices=("overlay", "full"), default="overlay",
                        help="overlay 在右上角显示，full 以中心相机热力图铺满模拟器客户区")
    parser.add_argument("--heatmap-direction", choices=("auto", "left", "right"), default="auto",
                        help="auto 按该帧的实际转向指令选择方向，也可固定观察左转或右转")
    parser.add_argument("--heatmap-fps", type=float, default=4., help="热力图每秒最多更新次数（默认 4）")
    parser.add_argument("--heatmap-device", choices=("cpu", "cuda"), default="cpu", help="热力图独立进程的计算设备")
    args = parser.parse_args()
    if args.heatmap and args.check_image:
        parser.error("--heatmap 用于实时驾驶。离线相机帧验证请运行 verify_live_car_heatmap.py。")
    if args.heatmap and (not isfinite(args.heatmap_fps) or args.heatmap_fps <= 0):
        parser.error("--heatmap-fps 必须是正的有限数")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("websockets.server").setLevel(logging.WARNING)
    try:
        checkpoint = args.model or default_checkpoint()
        model = DriverModel(checkpoint, device=args.device)
        LOGGER.info("已加载第 %d 轮权重 %s", model.epoch, checkpoint)
        if args.check_image:
            print(json.dumps(model.predict(args.check_image.read_bytes()), indent=2))
            return
        if args.image_folder is not None:
            args.image_folder.mkdir(parents=True, exist_ok=True)
        heatmap = None
        if args.heatmap:
            from car_live_heatmap import LiveHeatmap

            heatmap = LiveHeatmap(checkpoint, device=args.heatmap_device, direction=args.heatmap_direction,
                                  fps=args.heatmap_fps, view=args.heatmap_view)
        try:
            if heatmap is not None:
                heatmap.start()
            asyncio.run(serve_simulator(model, args.image_folder, heatmap))
        finally:
            if heatmap is not None:
                heatmap.close()
    except KeyboardInterrupt:
        pass
    except (ImportError, OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"启动失败：{exc}\n")


if __name__ == "__main__":
    main()
