import io
import json
import os
import signal
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

if sys.platform != "linux":
    raise unittest.SkipTest("the cron launcher targets Linux")

import fcntl

from demos import launch_car_automl_when_idle as launcher


class CarAutoMLLauncherTests(unittest.TestCase):
    def test_requires_the_same_gpu_to_stay_idle_and_rejects_high_memory_at_zero_utilization(self):
        args = SimpleNamespace(gpu_index=None, samples=2, sample_interval=2, max_used_mib=1024,
                               min_free_mib=8192, max_utilization=5)
        idle_0 = ("GPU-idle-0", 24576, 512, 23614, 0)
        idle_2 = ("GPU-idle-2", 24576, 256, 23870, 3)
        busy_2 = ("GPU-idle-2", 24576, 22000, 2126, 0)
        busy_0 = ("GPU-idle-0", 24576, 512, 23614, 100)
        alternating = [{0: idle_0, 2: busy_2}, {0: busy_0, 2: idle_2}]
        with redirect_stdout(io.StringIO()), patch.object(launcher, "gpu_status", side_effect=alternating), \
                patch.object(launcher.time, "sleep") as confirm:
            self.assertIsNone(launcher.choose_gpu(args))
            confirm.assert_called_once_with(2)
        both = [{0: idle_0, 2: idle_2}] * 2
        with redirect_stdout(io.StringIO()), patch.object(launcher, "gpu_status", side_effect=both) as sample, \
                patch.object(launcher.time, "sleep") as confirm:
            self.assertEqual(launcher.choose_gpu(args), (2, "GPU-idle-2"))
            self.assertEqual(sample.call_count, 2)
            confirm.assert_called_once_with(2)

    def test_busy_cards_skip_without_waiting_for_confirmation(self):
        args = SimpleNamespace(gpu_index=None, samples=2, sample_interval=2, max_used_mib=1024,
                               min_free_mib=8192, max_utilization=5)
        busy = {0: ("GPU-0", 24576, 23150, 976, 0), 2: ("GPU-2", 24576, 300, 23826, 90)}
        with redirect_stdout(io.StringIO()), patch.object(launcher, "gpu_status", return_value=busy) as sample, \
                patch.object(launcher.time, "sleep") as confirm:
            self.assertIsNone(launcher.choose_gpu(args))
            sample.assert_called_once_with((0, 2))
            confirm.assert_not_called()

    def test_shared_launch_uses_reported_free_memory_on_the_requested_gpu(self):
        args = SimpleNamespace(gpu_index=2, samples=1, sample_interval=2, max_used_mib=12000,
                               min_free_mib=11264, max_utilization=65)
        with redirect_stdout(io.StringIO()), patch.object(launcher, "gpu_status") as sample:
            sample.return_value = {2: ("GPU-2", 24576, 11000, 11000, 30)}
            self.assertIsNone(launcher.choose_gpu(args))
            sample.assert_called_once_with((2,))

    def test_memory_guard_signals_its_training_child_at_low_free_memory(self):
        command = ["python", "train.py"]
        with redirect_stdout(io.StringIO()), patch.object(launcher.subprocess, "Popen") as popen, \
                patch.object(launcher, "gpu_status", return_value={2: ("GPU-2", 24576, 18000, 6000, 30)}) as sample:
            child = popen.return_value.__enter__.return_value
            child.wait.side_effect = [subprocess.TimeoutExpired(command, 2), 130]
            self.assertEqual(launcher.run_with_memory_guard(command, index=2, uuid="GPU-2", minimum_free=8192),
                             (130, True))
            sample.assert_called_once_with((2,))
            child.send_signal.assert_called_once_with(signal.SIGINT)
            child.terminate.assert_not_called()

    def test_secondary_requires_extra_headroom_until_the_primary_launcher_exits(self):
        args = SimpleNamespace(gpu_index=2, samples=1, sample_interval=2, max_used_mib=12000,
                               min_free_mib=11264, max_utilization=65)
        status = {2: ("GPU-2", 24576, 10800, 13300, 20)}
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(launcher, "gpu_status", return_value=status):
            path = Path(tmp) / "launcher.lock"
            self.assertFalse(launcher.peer_launcher_active(path))
            with path.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self.assertTrue(launcher.peer_launcher_active(path))
                self.assertEqual(launcher.choose_gpu(args), (2, "GPU-2"))
                self.assertIsNone(launcher.choose_gpu(args, extra_free_mib=3072))
            self.assertFalse(launcher.peer_launcher_active(path))

    def test_retries_after_memory_guard_using_latest_saved_search(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            data = directory / "data"
            (data / "IMG").mkdir(parents=True)
            (data / "driving_log.csv").touch()
            source = directory / "interrupted.json"
            source.touch()
            guarded_run = directory / "guarded"
            (guarded_run / "results").mkdir(parents=True)
            snapshot = guarded_run / "results" / "resume_state.json"
            snapshot.touch()
            argv = ["launcher", "--data-dir", str(data), "--output", str(directory / "runs"),
                    "--gpu-index", "2", "--resume-report", str(source), "--retry-interval", "60"]
            ready = (2, "GPU-2")
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), \
                    patch.object(launcher, "choose_gpu", side_effect=[None, ready, ready]), \
                    patch.object(launcher, "launch_training", side_effect=[
                        (guarded_run, 130, True), (directory / "done", 0, False),
                    ]) as launch, patch.object(launcher, "completed", return_value=True), \
                    patch.object(launcher.time, "sleep") as wait:
                self.assertEqual(launcher.main(), 0)
                self.assertEqual([c.args[-1] for c in launch.call_args_list], [source, snapshot])
                self.assertEqual([c.args for c in wait.call_args_list], [(60,), (60,)])

    def test_launch_limits_cuda_to_selected_uuid_and_does_not_repeat_after_success(self):
        def train(command, *, cwd, env, pass_fds):
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-idle-2")
            self.assertEqual(command[command.index("--device-id") + 1], "0")
            self.assertEqual(command[command.index("--trials") + 1], "1")
            self.assertEqual(cwd, launcher.ROOT)
            self.assertEqual(len(pass_fds), 1)
            os.fstat(pass_fds[0])
            results = Path(command[command.index("--output") + 1])
            results.mkdir()
            (results / "report.json").write_text(json.dumps({"outer_test": {"status": "completed"}}),
                                                 encoding="utf-8")
            (results / "best_checkpoint.bin").touch()
            (results / "best_checkpoint.config.json").touch()
            return subprocess.CompletedProcess(command, 0)

        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            (data / "IMG").mkdir(parents=True)
            (data / "driving_log.csv").touch()
            argv = ["launcher", "--data-dir", str(data), "--output", str(Path(tmp) / "runs"),
                    "--", "--trials", "1"]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), \
                    patch.object(launcher, "choose_gpu", return_value=(2, "GPU-idle-2")) as gpu, \
                    patch.object(launcher.subprocess, "run", side_effect=train) as launch:
                self.assertEqual(launcher.main(), 0)
                self.assertEqual(launcher.main(), 0)
                self.assertEqual(gpu.call_count, 1)
                self.assertEqual(launch.call_count, 1)


if __name__ == "__main__":
    unittest.main()
