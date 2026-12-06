# EnNeuro 车辆训练 Nsight 实验

## 实验设计

用 Car Behavioral Cloning 数据集的训练划分，实际解码 `IMG` 中的中心摄像头 JPEG，运行 EnNeuro 的 ResNet18 四目标回归和 Trainer。默认输入 96 × 48，Adam 学习率 0.001，CuPy 后端，DataLoader 在主线程读取。验证和 checkpoint 留在测量窗口外。

| 配置 | 预热 | 测量 | 变化项 |
| --- | ---: | ---: | --- |
| Batch 16 | 16 step / 256 张 | 48 step / 768 张 | 基线 |
| Batch 32 | 8 step / 256 张 | 24 step / 768 张 | 每批提交更多样本 |

两组从训练划分中用同一个种子选取并排序对应样本，运行后检查预热和测量样本顺序的 SHA-256。比较以样本吞吐和每样本开销为准，batch size 变化会改变优化器更新次数。记录的 loss 用于确认训练计算得到有限值。固定形状的完整批次与最后一次 GPU drain 都包含在设计中。

Systems 采集主机线程上的 NVTX 和 CUDA API，以及设备上的 kernel 与拷贝。统计仅覆盖预热后的 `nsight/measure`，末尾等待已提交的 GPU 工作完成。Compute 在各配置的同样预热之后复现最前面的两个测量 step，每个候选默认只抓一次 launch。候选来自 Systems 中累计 GPU 时间最高、短调用频次最高，以及累计 GPU 时间最高的 GEMM 三类。

## PowerShell 启动

进入 `agent` 分支的仓库根目录，在装有 CuPy 的 EnNeuro Python 环境中执行。在此机器上用 CUDA 12.6 采集。如需采集 Compute 硬件计数器，请在管理员 PowerShell 中运行。

```powershell
conda activate EnNeuro
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6'
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
$carData = 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data\data_merged'
$runDir = "tests/nsight/results/car_$(Get-Date -Format 'yyyyMMdd_HHmmss_fff')"

python tests/nsight/run_profile.py --mode all --data-dir $carData --run-dir $runDir
```

也可以先采 Systems，再在管理员 PowerShell 中复用同一个输出目录采 Compute。

```powershell
python tests/nsight/run_profile.py --mode systems --data-dir $carData --run-dir $runDir
python tests/nsight/run_profile.py --mode compute --run-dir $runDir
```

第二条命令从 `run.json` 恢复同一数据和配置。若在新开的 PowerShell 中执行，先激活同一 Python 环境，并将 `$runDir` 设为实际输出路径。若报 `ERR_NVGPUCTRPERM`，使用管理员 PowerShell 重试 Compute 即可复用已有时间线。[NVIDIA 计数器权限说明](https://developer.nvidia.com/ERR_NVGPUCTRPERM)

复跑时使用新目录。可用 `--batch-sizes 32 16` 交换运行次序，观察文件缓存和运行顺序的影响。若生产训练使用其他数据加载线程数，可用 `--workers` 固定线程数后复跑。扩大测量窗口用 `--samples`，延长预热用 `--warmup-samples`，两者都需要整除每个 batch size。若 Compute 的候选在前两个测量 step 内未出现，用 `--compute-steps` 扩大候选搜索窗口。

需要复核 Systems 采集开销时，在相同配置下直接运行负载，用结果中的 `measured_samples / elapsed_seconds` 计算吞吐。下例沿用默认配置并反向运行。

```powershell
foreach ($size in 32, 16) {
    python tests/nsight/car_workload.py --data-dir $carData --batch-size $size --warmup-steps (256 / $size) --steps (768 / $size) --result "$runDir/bs$size/control.json"
}
```

## 打开报告

1. **Nsight Systems** 中打开 `bs16/systems.nsys-rep` 或 `bs32/systems.nsys-rep`。在进程的 NVTX 轨道定位 `nsight/measure`，放大到几次连续的 `nsight/step`。展开 CUDA API、GPU CUDA stream 和拷贝行。对齐 `data_wait`、`transfer`、`forward`、`backward`、`optimizer` 检查每次空档是谁在等待或提交。
2. 看 `comparison.md` 对比吞吐、步时及每样本 kernel 数。用 `steps.csv` 检查长尾，用 `kernels.csv` 看内核持续时间和调用频次，用 `cuda_api.csv` 查模块加载、同步和提交开销。单步的设备活动按该时间窗切片，异步执行可跨越 CPU 步边界。整个 `nsight/measure` 包含尾部 drain，吞吐和 GPU 覆盖用整个窗口计算。
3. **Nsight Compute** 中打开相应 `bs*/compute/attempt-*/*.ncu-rep`。在 **Details** 查看 **GPU Speed Of Light Throughput**、**Launch Statistics** 和 **Occupancy**，对应原始指标也可以读同目录的 CSV。先核对 grid 和 block 大小，同一个内核名可能对应多种工作规模。用 GPU 时间、SM/内存吞吐及 occupancy 限制解释当前 launch。Compute 可能 replay 内核，训练整段的耗时和重叠取自 Systems。[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

重新采集的 Systems 报告会给 NVTX 阶段上色。读数据为橙色，传输为青色，前向为蓝色，损失为粉色，反向为紫色，优化器为绿色，整步为黄色。NVTX 颜色随采集记录。先让横轴显示一整个 `nsight/step`，再找目标阶段和同一时段的 `CUDA HW`。微秒级 kernel 在整步视图中常是细线，此时可以结合 `steps.csv` 的 `kernel_busy_pct` 和 `kernel_count` 读图。

实验输出默认放在忽略提交的 `tests/nsight/results/`。每组还保留用于复核的 `systems.sqlite`、`systems_summary.json`、`workload.json` 和日志。Compute 抓取状态在 `compute_status.json`。实验通过独立脚本运行，pytest 会跳过结果目录。

## 如何判断“摊得够薄”

| 观测 | 判断依据 |
| --- | --- |
| 加大 batch 后样本吞吐明显提高，每样本 kernel 数下降 | 原配置的每步固定开销仍有摊薄空间。继续对照相同样本量下的吞吐、步时和显存约束。 |
| GPU 空档反复贴着 CPU 上密集的短 kernel 提交 | 优先检查发射和 Python 调度。看每样本发射数、提交间隙及 CUDA API，比较减少发射后吞吐是否提高。 |
| 空档和 `data_wait`、拷贝或同步对齐 | 分别验证预取、传输重叠和同步路径。设备空档按已捕获的 kernel、拷贝和 memset 时间区间的并集计算。 |
| GPU stream 较满，或少量 kernel 占据大量 GPU 时间 | 看 Compute 的 SM/DRAM 吞吐及 occupancy 限制。高 DRAM 吞吐提示检查数据搬运量，低吞吐伴随小网格时检查并行度。 |

判断停止条件时，选两段相邻的稳态窗口核对样本吞吐、空档和 kernel 数。若还有 `cuModuleLoad*`、算法搜索或分配扩容，延长预热后复跑。优化效果用同样本量下的吞吐和每样本时间确认，并考虑 P95 步时与显存预算。CUDA API 累计时长可能重叠，不能直接加到 GPU 时长上。GPU 时间线覆盖率与内核的 SM 活跃度和 occupancy 使用各自的指标。[NVIDIA Compute Triage Guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/)
