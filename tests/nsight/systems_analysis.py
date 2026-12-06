"""Analyze the measured training window in an Nsight Systems SQLite export."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from contextlib import closing
import csv
import json
from math import ceil
from pathlib import Path
import sqlite3
from statistics import median, pstdev


SHORT_KERNEL_NS = 10_000
_MEASURE = "nsight/measure"
_STEP = "nsight/step"
_DRAIN = "nsight/drain"
_PHASES = ("data_wait", "transfer", "forward", "loss", "backward", "optimizer",
           "metrics", "metrics/accumulate")
_NVTX_QUERY = """
    SELECT e.start, e.end, e.globalTid, COALESCE(e.text, s.value) AS name
    FROM NVTX_EVENTS e LEFT JOIN StringIds s ON s.id = e.textId
    WHERE e.end > e.start
"""


def _merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _clip(intervals, start, end):
    return [(max(left, start), min(right, end))
            for left, right in intervals if right > start and left < end]


def _duration(intervals):
    return sum(end - start for start, end in intervals)


def _p95(values):
    if not values:
        return 0
    return sorted(values)[ceil(len(values) * 0.95) - 1]


def _activity(start, end, kernels, copies, memsets):
    kernel_ns = _duration(kernels)
    copy_ns = _duration(copies)
    kernel_or_copy = _merge(kernels + copies)
    busy = _merge(kernel_or_copy + memsets)
    busy_ns = _duration(busy)
    wall_ns = end - start
    gaps = [right[0] - left[1] for left, right in zip(busy, busy[1:])]
    if busy:
        gaps += [busy[0][0] - start, end - busy[-1][1]]
    else:
        gaps = [wall_ns]
    gaps = [gap for gap in gaps if gap > 0]
    return {
        "kernel_busy_pct": 100 * kernel_ns / wall_ns,
        "copy_busy_pct": 100 * copy_ns / wall_ns,
        "gpu_busy_pct": 100 * busy_ns / wall_ns,
        "gpu_idle_pct": 100 * (wall_ns - busy_ns) / wall_ns,
        "copy_kernel_overlap_pct": 100 * (kernel_ns + copy_ns - _duration(kernel_or_copy)) / wall_ns,
        "gpu_idle_gap_ms": {"count": len(gaps), "p95_ms": _p95(gaps) / 1e6,
                             "max_ms": max(gaps, default=0) / 1e6},
    }


def _kernel_summary(kernel_rows, start, end):
    groups = defaultdict(list)
    for left, right, name, _device in kernel_rows:
        groups[name].append(min(right, end) - max(left, start))
    details = []
    for name, durations in groups.items():
        details.append({
            "name": name,
            "count": len(durations),
            "total_ms": sum(durations) / 1e6,
            "median_us": median(durations) / 1e3,
            "p95_us": _p95(durations) / 1e3,
            "short_count": sum(value < SHORT_KERNEL_NS for value in durations),
        })
    details.sort(key=lambda row: (-row["total_ms"], row["name"]))
    candidates = [dict(details[0], reason="dominant_gpu_time")]
    short = [row for row in details[1:] if row["short_count"] and row["median_us"] < SHORT_KERNEL_NS / 1e3]
    if short:
        pick = max(short, key=lambda row: (row["short_count"], row["total_ms"]))
        candidates.append(dict(pick, reason="frequent_short"))
    gemm = next((row for row in details if "gemm" in row["name"].casefold()), None)
    if gemm is not None and all(row["name"] != gemm["name"] for row in candidates):
        candidates.append(dict(gemm, reason="representative_gemm"))
    return details, candidates


def _api_summary(api_rows):
    groups = {
        "launch": ("cuLaunchKernel", "cudaLaunchKernel", "cuLaunchCooperativeKernel",
                   "cudaLaunchCooperativeKernel", "cuGraphLaunch", "cudaGraphLaunch"),
        "sync": ("cuCtxSynchronize", "cuStreamSynchronize", "cuEventSynchronize",
                 "cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize"),
        "module_load": ("cuModuleLoad", "cuLibraryLoad"),
    }
    return {
        group: {
            "count": sum(row["count"] for row in api_rows if row["name"].startswith(prefixes)),
            "total_ms": sum(row["total_ms"] for row in api_rows if row["name"].startswith(prefixes)),
        }
        for group, prefixes in groups.items()
    }


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_systems(database: Path, output_dir: Path, *, batch_size: int | None = None) -> dict:
    """Write measured-window JSON/CSV and return the JSON summary."""
    if batch_size is not None and batch_size <= 0:
        raise ValueError("batch_size must be positive")
    database = Path(database).resolve()
    output_dir = Path(output_dir)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as trace:
        tables = {row[0] for row in trace.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        required = {"NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_RUNTIME"}
        if missing := required - tables:
            raise ValueError(f"{database} is missing Nsight tables: {', '.join(sorted(missing))}")

        windows = trace.execute(_NVTX_QUERY + " AND COALESCE(e.text, s.value) = ?", (_MEASURE,)).fetchall()
        if len(windows) != 1:
            raise ValueError(f"Expected one completed {_MEASURE} range, found {len(windows)}")
        start, end, thread, _ = windows[0]
        # Nsight globalTid encodes the thread ID in its low 24 bits.
        process = thread & ~0xFFFFFF
        ranges = defaultdict(list)
        for left, right, _, name in trace.execute(
            _NVTX_QUERY + " AND e.start >= ? AND e.end <= ? AND e.globalTid = ? ORDER BY e.start",
            (start, end, thread),
        ):
            ranges[name].append((left, right))
        windows_by_step = ranges[_STEP]
        if not windows_by_step or any(left[1] > right[0] for left, right in zip(windows_by_step, windows_by_step[1:])):
            raise ValueError(f"Expected non-overlapping {_STEP} ranges within {_MEASURE}")

        kernel_rows = trace.execute("""
            SELECT k.start, k.end, COALESCE(s.value, 'unknown'), k.deviceId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.shortName = s.id
            WHERE k.end > ? AND k.start < ? AND k.end > k.start AND k.globalPid = ?
            ORDER BY k.start
        """, (start, end, process)).fetchall()
        if not kernel_rows:
            raise ValueError(f"No CUDA kernels in {_MEASURE}")

        copy_rows = []
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            copy_rows = trace.execute("""
                SELECT m.start, m.end, COALESCE(k.label, CAST(m.copyKind AS TEXT)), m.bytes
                FROM CUPTI_ACTIVITY_KIND_MEMCPY m LEFT JOIN ENUM_CUDA_MEMCPY_OPER k ON m.copyKind = k.id
                WHERE m.end > ? AND m.start < ? AND m.end > m.start AND m.globalPid = ?
            """, (start, end, process)).fetchall()

        memset_rows = []
        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
            memset_rows = trace.execute("""
                SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMSET
                WHERE end > ? AND start < ? AND end > start AND globalPid = ?
            """, (start, end, process)).fetchall()

        api_rows = [
            {"name": name, "count": count, "total_ms": total_ns / 1e6}
            for name, count, total_ns in trace.execute("""
                SELECT s.value, COUNT(*), SUM(MIN(r.end, ?) - MAX(r.start, ?))
                FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id
                WHERE r.end > ? AND r.start < ? AND r.end > r.start
                  AND (r.globalTid & ~0xFFFFFF) = ?
                GROUP BY s.value ORDER BY 3 DESC, s.value
            """, (end, start, start, end, process))
        ]

    kernels = _merge(_clip([(left, right) for left, right, _, _ in kernel_rows], start, end))
    copies = _merge(_clip([(left, right) for left, right, _, _ in copy_rows], start, end))
    memsets = _merge(_clip(memset_rows, start, end))
    kernel_starts = [row[0] for row in kernel_rows]
    steps = []
    for index, (left, right) in enumerate(windows_by_step, start=1):
        activity = _activity(left, right, _clip(kernels, left, right), _clip(copies, left, right),
                             _clip(memsets, left, right))
        activity.pop("gpu_idle_gap_ms")
        row = {
            "step": index,
            "offset_ms": (left - start) / 1e6,
            "step_ms": (right - left) / 1e6,
            "kernel_count": bisect_left(kernel_starts, right) - bisect_left(kernel_starts, left),
            **activity,
        }
        for phase in _PHASES:
            row[phase.replace("/", "_") + "_ms"] = _duration(_clip(ranges[phase], left, right)) / 1e6
        steps.append(row)

    kernel_details, candidates = _kernel_summary(kernel_rows, start, end)
    copies_by_kind = defaultdict(lambda: {"count": 0, "bytes": 0})
    for _, _, kind, size in copy_rows:
        copies_by_kind[kind]["count"] += 1
        copies_by_kind[kind]["bytes"] += size
    step_ms = [step["step_ms"] for step in steps]
    short_count = sum(row["short_count"] for row in kernel_details)
    wall_ms = (end - start) / 1e6
    summary = {
        "wall_ms": wall_ms,
        "steps": len(steps),
        "median_step_ms": median(step_ms),
        "p95_step_ms": _p95(step_ms),
        "step_cv_pct": 100 * pstdev(step_ms) / (sum(step_ms) / len(step_ms)),
        "drain_ms": _duration(ranges[_DRAIN]) / 1e6,
        "cuda_device_ids": sorted({row[3] for row in kernel_rows}),
        **_activity(start, end, kernels, copies, memsets),
        "kernel_count": len(kernel_rows),
        "short_kernel_threshold_us": SHORT_KERNEL_NS / 1e3,
        "short_kernel_count": short_count,
        "short_kernel_pct": 100 * short_count / len(kernel_rows),
        "copies_by_kind": dict(copies_by_kind),
        "cuda_api": _api_summary(api_rows),
        "compute_candidates": candidates,
        "phase_totals_ms": {phase: _duration(ranges[phase]) / 1e6 for phase in _PHASES},
    }
    if batch_size is not None:
        samples = len(steps) * batch_size
        summary.update(batch_size=batch_size, samples=samples, samples_per_second=samples * 1000 / wall_ms,
                       kernels_per_sample=len(kernel_rows) / samples)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "steps.csv", steps[0].keys(), steps)
    _write_csv(output_dir / "kernels.csv", kernel_details[0].keys(), kernel_details)
    _write_csv(output_dir / "cuda_api.csv", ("name", "count", "total_ms"), api_rows)
    (output_dir / "systems_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    output = args.output_dir or args.database.parent
    summary = analyze_systems(args.database, output, batch_size=args.batch_size)
    print(f"{summary['steps']} steps, {summary['wall_ms']:.1f} ms, "
          f"kernel coverage {summary['kernel_busy_pct']:.1f}%, GPU idle {summary['gpu_idle_pct']:.1f}%")


if __name__ == "__main__":
    main()
