"""Capture a bounded set of steady-state CUDA launches from the vehicle workload."""

import json
from pathlib import Path
import subprocess
from uuid import uuid4


SECTIONS = ("LaunchStats", "Occupancy", "SpeedOfLight")


def _capture_command(ncu, application, kernel, prefix, launch_count, launch_skip, nvtx_domain):
    nvtx_filter = f"{nvtx_domain}@enneuro_measure/" if nvtx_domain else "enneuro_measure/"
    command = [
        ncu, "--config-file", "off", "--nvtx",
        "--nvtx-include", nvtx_filter,
        "--kernel-name-base", "function", "--kernel-name", kernel,
        "--launch-skip", str(launch_skip), "--launch-count", str(launch_count),
    ]
    for section in SECTIONS:
        command.extend(("--section", section))
    return command + ["--export", str(prefix), *application]


def capture_compute(ncu: str, application: list[str], output_dir: Path, candidates: list[dict],
                    *, nvtx_domain: str | None = None, launch_count: int = 1,
                    launch_skip: int = 0) -> list[dict]:
    """Profile each Systems-selected kernel by its function name after warmup."""
    if launch_count < 1 or launch_skip < 0 or not candidates:
        raise ValueError("Supply a kernel candidate, a positive launch count, and a nonnegative skip count.")
    if any(not entry.get("name") or entry["name"].startswith(("regex:", "-")) for entry in candidates):
        raise ValueError("Nsight Compute candidates must have exact CUDA function names.")

    # Inherit the workspace permissions so a report captured from an elevated
    # PowerShell can also be opened by the normal desktop process on Windows.
    attempt_dir = (output_dir / f"attempt-{uuid4().hex[:12]}").resolve()
    attempt_dir.mkdir(parents=True)
    results = []
    permission_denied = False
    for index, candidate in enumerate(candidates, 1):
        prefix = attempt_dir / f"kernel_{index}"
        command = _capture_command(ncu, application, candidate["name"], prefix, launch_count, launch_skip,
                                   nvtx_domain)
        result = {"candidate": candidate, "command": command, "launch_count": launch_count,
                  "launch_skip": launch_skip, "sections": list(SECTIONS)}
        results.append(result)
        prefix.with_suffix(".command.json").write_text(json.dumps(command, ensure_ascii=False, indent=2) + "\n",
                                                      encoding="utf-8")
        if permission_denied:
            result["status"] = "skipped_permission_denied"
            continue

        log = prefix.with_suffix(".log")
        result["log"] = str(log)
        print(f"Compute: {candidate['name']}, log {log}", flush=True)
        capture = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 encoding="utf-8", errors="replace")
        log.write_text(capture.stdout, encoding="utf-8")
        result["returncode"] = capture.returncode
        if "ERR_NVGPUCTRPERM" in capture.stdout:
            permission_denied = True
            result["status"] = "permission_denied"
            continue

        report = prefix.with_suffix(".ncu-rep")
        if capture.returncode or not report.is_file() or not report.stat().st_size:
            result["status"] = "capture_failed"
            continue

        result["report"] = str(report)
        export = subprocess.run(
            [ncu, "--config-file", "off", "--import", str(report), "--page", "raw", "--csv"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
        )
        result["export_returncode"] = export.returncode
        if export.stderr or export.returncode:
            prefix.with_suffix(".export.log").write_text(export.stderr, encoding="utf-8")
        if export.returncode or not export.stdout.strip():
            result["status"] = "csv_export_failed"
            continue

        csv_file = prefix.with_suffix(".csv")
        csv_file.write_text(export.stdout, encoding="utf-8", newline="")
        result.update(status="captured", csv=str(csv_file))

    (attempt_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    return results
