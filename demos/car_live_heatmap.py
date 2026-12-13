"""Latest-frame Grad-CAM display for the simulator, isolated from driving inference."""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import signal
import threading
import time
from math import isfinite
from pathlib import Path


LOGGER = logging.getLogger(__name__)


def _save_preview(path, rgb, metadata):
    """Headless replay output. Publish metadata after the corresponding PNG."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.png")
    Image.fromarray(rgb).save(temporary)
    temporary.replace(path)
    description = path.with_suffix(".tmp.json")
    description.write_text(json.dumps(metadata), encoding="utf-8")
    description.replace(path.with_suffix(".json"))


def _display_worker(pipe, stopped, ready, active_generation, checkpoint, device, direction, fps, view, preview):
    window = None
    try:
        # Ctrl+C in the driving console also reaches spawned processes on Windows.
        # Let the driver close this worker and its window once.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        # The driver and Grad-CAM have separate Config, hooks, and model parameters.
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            os.environ[name] = "1"
        import cv2
        from car_steering_cam import SteeringCAM

        cv2.setNumThreads(1)
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        cam = SteeringCAM(checkpoint, device=device, direction=direction)
        if preview is None:
            from car_heatmap_window import HeatmapWindow

            window = HeatmapWindow(view)
            window.idle("等待模拟器摄像头")
        ready.set()
        LOGGER.info("热力图已就绪（%s，每秒最多 %g 张）", device, fps)
        version, next_request, waiting, visible_generation = 0, 0., False, None
        displayed_at = 0.
        while not stopped.is_set():
            if window is not None:
                if not window.pump():
                    break
                if visible_generation is not None and (
                    active_generation.value != visible_generation or time.monotonic() - displayed_at > max(2., 2 / fps)
                ):
                    window.idle("等待模拟器摄像头")
                    visible_generation = None
            if not waiting and time.monotonic() >= next_request:
                pipe.send(("next", version))
                waiting = True
            if not waiting or not pipe.poll(0.02):
                if not waiting:
                    stopped.wait(.02)
                continue
            version, frame = pipe.recv()
            waiting = False
            if frame is None:
                continue
            generation, sid, number, image, steering, speed, submitted = frame
            if generation != active_generation.value:
                continue
            next_request = time.monotonic() + 1 / fps
            rgb, target, has_evidence = cam.render(image, steering)
            if generation != active_generation.value or stopped.is_set():
                continue
            delay_ms = (time.monotonic() - submitted) * 1000
            if window is not None:
                target_name = {"right": "右转", "left": "左转", "neutral": "直行"}[target]
                state = target_name if has_evidence else f"{target_name}（无正向热区）"
                caption = f"#{number}  {state}   转向 {steering:+.2f}   {speed:.1f} mph   延迟 {delay_ms:.0f} ms"
                window.show(rgb, caption)
                visible_generation = generation
                displayed_at = time.monotonic()
            else:
                _save_preview(preview, rgb, dict(session_id=sid, frame_number=number, steering=steering,
                                                 speed=speed, direction=target, has_evidence=bool(has_evidence),
                                                 latency_ms=delay_ms))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        LOGGER.exception("热力图进程出错")
        try:
            pipe.send(("error", str(exc)))
        except (EOFError, OSError):
            pass
    finally:
        if window is not None:
            window.close()
        pipe.close()


class LiveHeatmap:
    """The socket handler only replaces a local reference after sending its controls.

    A feeder thread transmits one snapshot when the renderer asks. During a slow
    backward pass newer camera frames overwrite one another in the parent.
    """

    def __init__(self, checkpoint, *, device="cpu", direction="auto", fps=4., view="overlay", preview_path=None):
        if not isfinite(fps) or fps <= 0:
            raise ValueError("热力图刷新率必须是正的有限数")
        self._context = mp.get_context("spawn")
        self._stopped = self._context.Event()
        self._ready = self._context.Event()
        self._generation = self._context.RawValue("I", 0)
        self._settings = (Path(checkpoint).resolve(), device, direction, fps, view,
                          Path(preview_path).resolve() if preview_path is not None else None)
        self._changed = threading.Condition()
        self._version = 0
        self._latest = None
        self._sid = None
        self._process = None
        self._thread = None
        self.error = None

    @property
    def ready(self):
        return self._ready.is_set() and not self._stopped.is_set()

    def start(self):
        parent, child = self._context.Pipe()
        self._process = self._context.Process(target=_display_worker, name="Steering Grad-CAM", daemon=True,
                                              args=(child, self._stopped, self._ready, self._generation,
                                                    *self._settings))
        try:
            self._process.start()
        except BaseException:
            parent.close()
            self._process = None
            raise
        finally:
            child.close()
        self._thread = threading.Thread(target=self._feed, args=(parent,), name="Heatmap frames", daemon=True)
        self._thread.start()

    def _feed(self, pipe):
        try:
            while not self._stopped.is_set():
                command, value = pipe.recv()
                if command == "error":
                    self.error = value
                    break
                with self._changed:
                    self._changed.wait_for(lambda: self._version != value or self._stopped.is_set())
                    if self._stopped.is_set():
                        break
                    snapshot = self._version, self._latest
                pipe.send(snapshot)
        except (EOFError, OSError):
            pass
        finally:
            if not self._stopped.is_set():
                LOGGER.warning("实时热力图已关闭，驾驶服务继续运行%s", f"（{self.error}）" if self.error else "")
            self._stopped.set()
            pipe.close()

    def submit(self, session_id, frame_number, image, steering, speed):
        if self._stopped.is_set():
            return
        with self._changed:
            if session_id != self._sid:
                self._generation.value += 1
                self._sid = session_id
            self._latest = (self._generation.value, session_id, frame_number, image,
                            steering, speed, time.monotonic())
            self._version += 1
            self._changed.notify()

    def end_session(self, session_id):
        with self._changed:
            if session_id == self._sid:
                self._generation.value += 1
                self._sid = self._latest = None
                self._version += 1
                self._changed.notify()

    def close(self):
        self._stopped.set()
        with self._changed:
            self._changed.notify_all()
        if self._process is not None:
            self._process.join(timeout=3)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join()
            self._process.close()
            self._process = None
        if self._thread is not None:
            self._thread.join(timeout=1)
