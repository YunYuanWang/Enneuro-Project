"""Optional profiling integrations and low-level measurements."""

ENTRIES = {}


def _add(name, usage, example):
    ENTRIES["eneuro.profiling." + name] = usage, example


_add("cuda.cuda_device_name",
     "用 CuPy 可见的逻辑设备编号查询 GPU 型号，返回字符串。需安装 CuPy 并连接可用的 CUDA 设备。",
     """from eneuro.profiling.cuda import cuda_device_name

print(cuda_device_name(device_id=0))""")
_add("cuda.cuda_allocator_memory",
     "按字节查询 torch、paddle 或 tensorflow 分配器的已用、预留和峰值显存。缺少框架或设备时返回 None，个别统计字段也可能为空。",
     """from eneuro.profiling.cuda import cuda_allocator_memory

stats = cuda_allocator_memory("torch", device=0)
if stats is not None:
    print(stats["allocated_bytes"], stats["peak_allocated_bytes"])""")

# A pair of small, self-contained worker logs makes the aggregation examples reproducible.
_LOGS = r'''import json
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    for rank, (count, loss) in enumerate([(3, 1.0), (1, 3.0)]):
        records = [
            {"event": "compute", "step": 0, "sample_count": count, "loss": loss,
             "duration_ms": 8, "bytes_sent": 0, "bytes_received": 0},
            {"event": "allreduce", "duration_ms": 2, "bytes_sent": 64, "bytes_received": 64},
            {"event": "step", "start_perf_ns": 0, "end_perf_ns": 10_000_000,
             "duration_ms": 10, "bytes_sent": 0, "bytes_received": 0},
        ]
        path = Path(directory) / f"worker-{rank}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
'''
for name, description, call in [
    ("summarize_timings",
     "按角色汇总 worker-<rank>.jsonl 中各阶段的次数、耗时与通信字节数。backend 为 ps 时还会读取 ps.jsonl。缺失或格式错误的日志列在 errors 中。",
     '''    report = summarize_timings(directory, backend="ring", world_size=2)
    print(report["roles"]["worker-0"]["timings"]["compute"]["mean_ms"])  # 8.0
    print(report["errors"])  # {}'''),
    ("benchmark_metrics",
     "从所有工作进程的首步开始到末步结束计算吞吐量。日志需包含完整的 step 起止时间。通信占比按 push 和 allreduce 总耗时除以 step 总耗时计算。",
     '''    metrics = benchmark_metrics(directory, world_size=2)
    print(metrics["train_samples_per_second"])  # 400.0
    print(metrics["communication_ratio"])  # 0.2'''),
    ("worker_loss_trace",
     "按样本数加权合并各进程的 compute 损失，返回从 1 开始的步号、平均损失和全局样本数。每步都需包含所有工作进程的记录。",
     '''    trace = worker_loss_trace(directory, world_size=2)
    print(trace)  # [(1, 1.5, 4)]'''),
]:
    _add("distributed." + name, description,
         f"from eneuro.profiling.distributed import {name}\n" + _LOGS + "\n" + call)

_add("mcp_server.create_server",
     "为性能报告目录创建只读的 FastMCP 服务。先安装 requirements-profiling.txt 中的 MCP SDK，再将 profile_dir 设为 ProfileConfig.output_dir 使用的目录。由 MCP 客户端通过标准输入输出启动脚本。",
     """from eneuro.profiling.mcp_server import create_server

if __name__ == "__main__":
    server = create_server(profile_dir="artifacts/profiles")
    server.run(transport="stdio")""")
_add("nsight.discover_nsight",
     "查找 Nsight Systems 和 Nsight Compute 的命令行程序。返回以 nsys 和 ncu 为键的字典，缺少对应程序时该项为 None。",
     """from eneuro.profiling.nsight import discover_nsight

tools = discover_nsight()
print(tools["nsys"], tools["ncu"])""")
_add("nsight.nsight_command",
     "构造可交给 subprocess 的参数列表。nsys 和 ncu 接收程序及参数列表，nsys_stats 接收现有报告路径。示例仅打印采集命令。",
     """import sys
from eneuro.profiling.nsight import nsight_command

application = [sys.executable, "-c", "import cupy as cp; print(cp.arange(16).sum())"]
argv = nsight_command("nsys", application, output="artifacts/demo-trace")
print(argv)""")
_add("nsight.cuda_profiler_capture",
     "在目标 CUDA 设备的上下文中标出需要采集的区间。用 nsight_command 构建 nsys 命令时配合 capture_cuda=True，默认在区间前后同步当前设备。",
     """import cupy as cp
from eneuro.profiling.nsight import cuda_profiler_capture

with cp.cuda.Device(0):
    values = cp.arange(4096, dtype=cp.float32)
    with cuda_profiler_capture():
        result = cp.sum(values ** 2)
    print(result.item())""")

_NVTX = """from eneuro.profiling.nsight import NVTX

markers = NVTX(enabled=True)
"""
_RANGE = """with markers.range("data_prepare"):
    batch = list(range(32))
print(len(batch))"""
_add("nsight.NVTX",
     "创建性能时间线标记器。启用后优先使用 nvtx 包，也可使用 CuPy 的标记功能。两者均不可用时仍可正常执行标记区间的代码。",
     _NVTX + _RANGE)
_add("nsight.NVTX.backend", "读取当前标记提供方，值为 nvtx、cupy 或 None。可在采集前确认标记功能是否可用。",
     _NVTX + "print(markers.backend)")
_add("nsight.NVTX.domain", "读取标记所在的命名域。nvtx 后端使用 eneuro，CuPy 使用默认域，返回 None。",
     _NVTX + "print(markers.domain)")
_add("nsight.NVTX.range",
     "用 with 为一段同步主机代码标注名称。区间退出时结束标记，GPU 工作的实际耗时可通过 CUDA 事件计时器测量。",
     _NVTX + _RANGE)
_add("nsight.NVTX_DOMAIN", "读取 nvtx 后端使用的域名，可用于构造 Nsight Compute 的 NVTX 过滤条件。",
     """from eneuro.profiling.nsight import NVTX_DOMAIN

print(f"{NVTX_DOMAIN}@forward/")  # eneuro@forward/""")

_add("perf.perf_stat",
     "在 Linux 上调用 perf stat 执行给定程序，返回整数计数器字典和程序的标准输出。需要 PATH 中可用的 perf 以及所选事件的访问权限。",
     """import sys
from eneuro.profiling.perf import perf_stat

command = [sys.executable, "-c", "print(sum(range(100000)))"]
counters, stdout = perf_stat(command, ["cycles", "instructions"])
print(counters, stdout.strip())""")

_TIMER = """import cupy as cp
from eneuro.profiling.timing import CudaEventTimer

with cp.cuda.Device(0):
    x = cp.arange(4096, dtype=cp.float32)
    cp.square(x)  # 先预热，避免首次编译影响计时
    timer = CudaEventTimer()
    y = cp.square(x)
    timer.stop()
"""
_add("timing.CudaEventTimer",
     "构造时在当前 CuPy 流记录起始事件。将待测运算提交到同一条流，再调用 stop 并读取毫秒数。timer.device 保存计时开始时的设备。",
     _TIMER + "    print(timer.device, timer.elapsed_ms())")
_add("timing.CudaEventTimer.stop",
     "在构造计时器时选中的流上记录结束事件。调用后仍可提交其他工作，到需要耗时结果时再等待结束事件。",
     _TIMER + "    total = y.sum()\n    print(timer.elapsed_ms(), total.item())")
_add("timing.CudaEventTimer.elapsed_ms",
     "在计时设备上读取两个事件之间的毫秒数。默认等待结束事件，传入 wait=False 时若仍在执行则返回 None。",
     _TIMER + """    elapsed = timer.elapsed_ms(wait=False)
    if elapsed is None:
        elapsed = timer.elapsed_ms()
    print(elapsed)""")
