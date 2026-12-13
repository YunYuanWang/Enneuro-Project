"""Attribute Nsight Systems kernel activity to the CPU ranges that submitted it."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from systems_analysis import _MEASURE, _NVTX_QUERY, _PHASES, _STEP, _clip, _duration, _merge


def attribution(database):
    path = Path(database).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        windows = db.execute(_NVTX_QUERY + " AND COALESCE(e.text, s.value) = ?", (_MEASURE,)).fetchall()
        if len(windows) != 1:
            raise ValueError(f"Expected one completed {_MEASURE} window in {path}")
        begin, end, main_tid, _ = windows[0]
        pid = main_tid & ~0xFFFFFF
        ranges = db.execute(
            _NVTX_QUERY + " AND e.start >= ? AND e.end <= ? AND (e.globalTid & ~16777215) = ?"
            " ORDER BY e.start",
            (begin, end, pid),
        ).fetchall()
        kernels = db.execute("""
            SELECT k.correlationId, s.value, MAX(k.start, ?), MIN(k.end, ?),
                   k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ
            FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.shortName = s.id
            WHERE k.end > ? AND k.start < ? AND k.globalPid = ? ORDER BY k.start
        """, (begin, end, begin, end, pid)).fetchall()
        submissions = db.execute("""
            SELECT correlationId, start, globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME
            WHERE start >= ? AND start < ? AND (globalTid & ~16777215) = ?
            ORDER BY start
        """, (begin, end, pid)).fetchall()
        busy = [(row[2], row[3]) for row in kernels]
        tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if table in tables:
                busy.extend(db.execute(f"SELECT start, end FROM {table} WHERE end>? AND start<? AND globalPid=?",
                                       (begin, end, pid)))
        busy = _merge(busy)

    steps = sum(tid == main_tid and name == _STEP for _, _, tid, name in ranges)
    if not steps or not kernels:
        raise ValueError(f"No measured steps or GPU kernels in {path}")
    calls = {kernel[0] for kernel in kernels}
    scopes = [
        (start, finish, tid, name) for start, finish, tid, name in ranges
        if name and (name in _PHASES or name == "conv2d/forward/fft"
                     or name.startswith(("autograd/forward:", "autograd/backward:", "nn/optimizer:")))
    ]
    # CPU and GPU timestamps differ when the stream has queued work. Look up
    # the CPU call via its correlation ID, then use ranges on the submitting thread.
    by_call = {}
    next_scope = 0
    active = defaultdict(list)
    for corr, time, tid in submissions:
        if corr not in calls:
            continue
        while next_scope < len(scopes) and scopes[next_scope][0] <= time:
            start, finish, owner, name = scopes[next_scope]
            active[owner] = [r for r in active[owner] if r[1] > start]
            active[owner].append((start, finish, name))
            next_scope += 1
        enclosing = [name for _, finish, name in reversed(active[tid]) if finish > time]
        phase = next((name for name in enclosing if name in _PHASES), "unscoped")
        operator = next((name for name in enclosing if name not in _PHASES), "unscoped")
        main_phase = None
        if tid != main_tid and phase == "unscoped":
            main_phase = next((name for _, finish, name in reversed(active[main_tid])
                               if finish > time and name in _PHASES), None)
        by_call[corr] = (phase, operator, main_phase)

    phase_times = defaultdict(list)
    worker_times = defaultdict(list)
    op_times = defaultdict(list)
    shapes = defaultdict(list)
    seen_name = Counter()
    first_match = {}
    for corr, name, start, finish, *geometry in kernels:
        phase, operator, main_phase = by_call.get(corr, ("unscoped", "unscoped", None))
        duration = finish - start
        phase_times[phase].append(duration)
        if main_phase:
            worker_times[main_phase].append(duration)
        op_times[phase, operator].append(duration)
        key = (name, *geometry)
        first_match.setdefault(key, seen_name[name])
        seen_name[name] += 1
        shapes[key].append(duration)

    def summarize(durations):
        return {"launches_per_step": len(durations) / steps,
                "summed_gpu_ms_per_step": sum(durations) / (steps * 1e6)}

    def ranked(rows):
        return sorted(rows, key=lambda row: row["summed_gpu_ms_per_step"], reverse=True)

    # Compare the host-side waiting window to the actual GPU timeline.
    # This includes execution of older work that was queued before the window.
    main_ranges = defaultdict(list)
    for start, end, owner, name in scopes:
        if owner == main_tid:
            main_ranges[name].append((start, end))
    host_windows = []
    op_windows = []
    for name, intervals in main_ranges.items():
        intervals = _merge(intervals)
        host_ns = _duration(intervals)
        busy_ns = sum(_duration(_clip(busy, start, end)) for start, end in intervals)
        record = {"host_wall_ms_per_step": host_ns / (steps * 1e6),
                  "without_gpu_activity_ms_per_step": (host_ns - busy_ns) / (steps * 1e6)}
        if name in _PHASES:
            host_windows.append({"phase": name, **record})
        else:
            op_windows.append({"operator": name, **record})

    return {
        "steps": steps,
        "kernels": len(kernels),
        "kernels_with_matching_cpu_api": sum(row[0] in by_call for row in kernels),
        "phases": ranked({"phase": p, **summarize(ds)} for p, ds in phase_times.items()),
        # This subset of "unscoped" launches coincides with a host phase on
        # another thread. Keep it separate from direct thread-local NVTX attribution.
        "other_thread_submissions_during_main_phase": ranked(
            {"main_phase": p, **summarize(ds)} for p, ds in worker_times.items()),
        "operators": ranked({"phase": p, "operator": op, **summarize(ds)}
                            for (p, op), ds in op_times.items()),
        "main_thread_windows": host_windows,
        "main_thread_operator_windows_inclusive": op_windows,
        "launch_shapes": ranked({"kernel": key[0], "grid": key[1:4], "block": key[4:],
                                 "first_index_among_same_name": first_match[key], **summarize(ds)}
                                for key, ds in shapes.items()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to phase_attribution.json beside the SQLite file")
    args = parser.parse_args()
    output = args.output or args.database.parent / "phase_attribution.json"
    report = attribution(args.database)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Matched {report['kernels_with_matching_cpu_api']} of {report['kernels']} kernels. {output}")
