# RTX 4060 上的 EnNeuro 与 PyTorch 训练性能

Car Behavioral Cloning 的 ResNet18 每训练 32 张图，当前 EnNeuro 用 **64.70 ms**，PyTorch 用 **29.72 ms**。两个框架在 GPU 上实际执行 kernel 的累计时间很接近。EnNeuro 有更多短任务，提交工作和读图期间有较长的 GPU 空档。现成的内核和加载器就能改善这个结果。在另一组配对复测中，四项调整一起使用，EnNeuro 从 **67.38 ms 降至 49.24 ms**，同样开启预取的 PyTorch 为 **28.36 ms**。所有调整都通过基准脚本选择，项目训练默认配置保持原值。

## 测试条件

- 同一张 NVIDIA GeForce RTX 4060（8 GB，24 个 SM），驱动 610.88。EnNeuro 使用 RawModule、CuPy 13.3.0、CUDA 12.6。PyTorch 使用 eager 2.4.1、CUDA 12.4、cuDNN 9.1。两边使用 FP32，关闭 TF32 和混合精度。采集工具为 Nsight Systems 2025.6.3 和 Nsight Compute 2026.1.1。
- 两边共用图像解码器、数据划分、采样顺序、输入尺寸 96×48 和批大小 32，训练相同的四输出回归模型。全部 76 个可训练张量和 34 个 BatchNorm 状态逐项映射，校验初始状态与样本顺序的 SHA-256。首批更新前的归一化 MSE 分别为 2.74718142、2.74718165。
- 两边都训练完整的前向、反向和 Adam 更新，学习率 0.001。PyTorch 使用原生多张量 Adam，epsilon 位于平方根外。EnNeuro 将 epsilon 放在平方根内。PyTorch 的第一层按正常规则省略无需求的输入图像梯度，EnNeuro 的卷积路径会计算它。模型训练时均使用当前批次的归一化统计，运行方差的保存约定有差异。短测验证训练吞吐和初值对齐，最终验证集精度仍需完整训练评估。
- 不挂分析器时，独立进程先预热 6 步，再运行 24 步。计时包含读图、传输、前后向、更新及末尾 GPU 同步。交错运行三轮，报告各轮平均步时的中位数。Systems 另采集预热后的 6 步，Compute 对选中的单次发射做硬件回放，性能表中的整步耗时始终使用独立计时。

## Nsight Systems 整步对照

| 每步指标 | EnNeuro | PyTorch |
| --- | ---: | ---: |
| 实际吞吐（张/秒，无追踪） | 494.6 | 1,076.8 |
| Kernel 发射次数 | 1,050 | 560 |
| 短于 10 微秒的 kernel 比例 | 78.7% | 69.3% |
| GPU 执行各 kernel 的时长之和 | 23.43 ms | 24.28 ms |
| 追踪窗口内，本进程有 kernel、复制或清零活动的时间占比 | 32.95% | 37.83% |
| CPU 等下一批数据、同时本进程 GPU 无活动 | 17.57 ms | 27.98 ms |
| 主机到 GPU 的复制 | 2 次，1.69 MiB | 2 次，1.69 MiB |

两边的 H2D 复制只占各自采集窗口的 0.20% 和 0.27%。对 EnNeuro，先改善读图与计算的重叠、减少小任务的提交，更值得投入。百分比描述这份时间线中的活动覆盖率。SM 的计算吞吐见下表。追踪改变了整步用时，尤其是 PyTorch，因此两张时间线适合定位工作发生在哪里，不能用阶段时长相减来分摊无追踪时的速度差。[EnNeuro 时间线](../artifacts/nsight_frameworks/systems/enneuro/systems.nsys-rep) · [PyTorch 时间线](../artifacts/nsight_frameworks/systems/pytorch/systems.nsys-rep)

**BatchNorm 是发射最密集的部分。** EnNeuro 的 17 个归一化层每步发射 340 个前向、306 个反向 kernel，合计占 61.5%。这些 kernel 的 GPU 执行时长合计 4.98 ms，但 CPU 处于这些算子的前后向调用期间，共有 12.86 ms 没观察到本进程的 GPU 活动。PyTorch 的 cuDNN 核心 BN 符号每层各发射一次前向和反向，共 34 次，执行时长合计 7.04 ms，该口径不含辅助布局转换。这个对比支持减少 EnNeuro 的调度开销。[EnNeuro 发射归因](../artifacts/nsight_frameworks/systems/enneuro/phase_attribution.json) · [PyTorch 发射归因](../artifacts/nsight_frameworks/systems/pytorch/phase_attribution.json)

**首层 FFT 有明显的数组搬运成本。** 这次 7×7、步长 2 的首层卷积，在频域处理完整网格再隔点取样。Systems 记录到该层前向每步 19 次发射，累计 5.00 ms GPU 时间，其中两次大复数布局复制合计 3.16 ms。现有选型规则在这组尺寸上直接选中了 FFT。[卷积选型与实现](../code/eneuro/base/functions.py)

## Nsight Compute 硬件实测

以下各取一个实际训练中的 kernel。SM 与 DRAM 数值表示各自吞吐量占持续峰值的比例。单项耗时受回放、缓存和时钟影响，不同框架的这些行承担的工作也不同。

| 框架与选中的工作 | 线程块数 | 单次耗时 | SM 吞吐 | DRAM 吞吐 |
| --- | ---: | ---: | ---: | ---: |
| EnNeuro 最大池化的窗口展开 | 20,736 | 0.214 ms | 78.44% | 36.21% |
| EnNeuro 首层 FFT 大复数复制 | 52,800 | 3.020 ms | 2.24% | 39.10% |
| EnNeuro 首层 BN 方差归约 | 2 | 1.230 ms | 1.93% | 8.55% |
| PyTorch cuDNN 的 BN 反向 | 48 | 0.315 ms | 10.74% | 10.15% |
| PyTorch cuDNN 的卷积输入梯度 | 2,304 | 0.971 ms | 73.84% | 6.44% |

BN 方差归约只分出了两个线程块，即使显卡有 24 个 SM，这一次也最多只能让两个 SM 分到工作。值得尝试让同一通道的多个块并行统计，再合并局部结果。FFT 复制的活跃线程占用率达 88.79%，算术吞吐却只有 2.24%。消除这次复制比继续提高它的线程占用率更有价值。PyTorch 的 BN 反向样本中，L2 吞吐达到持续峰值的 93.12%，其热点与 EnNeuro 这个方差 kernel 不同。[五份 Compute 报告、CSV 和完整采集命令](../artifacts/nsight_frameworks/compute/captures.json)

## 已验证的优化机会

| Car 训练实验 | 毫秒/步 | 与本组 EnNeuro 默认相比 |
| --- | ---: | ---: |
| 当前默认 | 64.70 | 基线 |
| DataLoader 启用 2 个预取线程 | 51.01 | 节省 13.69 ms |
| 仅让大张量 BN 使用已有 CUDA 前后向内核 | 56.20 | 节省 8.50 ms |
| 仅让首层使用 im2col 和矩阵乘法 | 57.60 | 节省 7.10 ms |
| 预取 + 首层 im2col | 48.08 | 节省 16.62 ms |

1. **先利用加载器预取。** 这是本次单项收益最大的改动，只需要把读取线程数从 0 改成 2。三轮预取步时为 64.96、51.01、49.38 ms，可见主机端计时有波动。[无追踪的逐轮结果](../artifacts/nsight_frameworks/timing.json)
2. **给 BatchNorm 单独做内核选择。** 当前的公共逐元素阈值为 4,096，训练特征图超过阈值后拆成多个 CuPy 表达式。仅对 BN 放宽阈值就得到表中的整步改善。下一步可将均值与方差统计合并，将运行统计的更新合并，并复用前向的逆标准差。应在几组常用形状上验证数值和步时，再决定调度条件。[BN 调度](../code/eneuro/base/cuda/dispatch.py)
3. **按输入形状和步长挑选首层卷积。** 对 96×48、7×7、步长 2 的这组输入，直接比较 FFT 与 im2col 的端到端结果已支持后者。可将两者都列入该形状的候选，缓存实测较快的选择。
4. **让大尺寸最大池化直接计算最大值及其位置。** 当前路径先生成一个 20.25 MiB 的窗口数组。已有直接池化 kernel 可以在同一次窗口遍历里求最大值和索引。取实际层的 FP32 形状、相同输入与上游梯度，预热后交替测试六轮，每轮 20 次前向加反向，中位耗时从 **1.529 ms 降到 0.125 ms**。该层快 **12.25 倍**。输出和索引完全相同，输入梯度最大绝对差为 **9.54×10⁻⁷**。前后向各省去一个 20.25 MiB 窗口缓冲区，大小由形状推算。[池化微基准原始数据](../artifacts/nsight_frameworks/pool_probe.json)

四项组合复测中，不预取的 EnNeuro 默认三轮为 65.54、67.38、69.46 ms。打开两线程预取、首层 im2col、大张量 BN、直接池化后为 51.06、49.24、46.28 ms。中位数减少 **26.9%**。同组 PyTorch 两线程预取为 28.36 ms，吞吐仍是实验组合的 **1.74 倍**。各项单独节省的时间不能直接相加。[组合复测](../artifacts/nsight_frameworks/confirmation/timing.json)

**剩余差距集中在提交工作。** 组合配置的时间线上，等数据的主线程区间从每步 18.63 ms 缩到 0.03 ms。总发射数从 1,050 降为 839，其中 BN 仍占 459 次。EnNeuro 每步的 kernel 时间合计 16.21 ms，开启同样预取的 PyTorch 合计 23.29 ms，但 EnNeuro 前向和反向主线程区间内仍分别有 15.78 和 17.19 ms 没有本进程的 GPU 活动。继续优化时，优先合并 BN 的统计与运行状态更新，再分析最慢的反向提交间隙。[组合时间线](../artifacts/nsight_frameworks/confirmation/systems/enneuro_combined/systems.nsys-rep) · [组合阶段归因](../artifacts/nsight_frameworks/confirmation/systems/enneuro_combined/phase_attribution.json)

另用 DonkeyCar 的实际转向图像做了相同规格的默认配置计时。EnNeuro 为 **54.81 ms/步**，PyTorch 为 **27.33 ms/步**。两者首批归一化 MSE 相差不到 0.000001。上面的硬件计数器和算子归因来自 Car 四输出训练。[DonkeyCar 对照结果](../artifacts/nsight_frameworks/donkey/timing.json)

## PowerShell 复现

```powershell
Set-Location 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent'
conda activate EnNeuro
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6'
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
$env:CUPY_CACHE_DIR = (New-Item -ItemType Directory -Force 'artifacts/cuda_fusion/.cupy-cache').FullName
$torchExe = 'D:\Anaconda3\envs\pytorch\python.exe'
$car = 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data'
$out = "artifacts/nsight_repro_$(Get-Date -Format 'yyyyMMdd_HHmmss_fff')"

python -m pytest -q code/tests/test_training_nsight.py code/tests/test_cuda_resnet18_extensions.py code/tests/test_cuda_kernels.py
python tests/nsight/compare_gpu_profiles.py --mode both --probes --data-dir $car --torch-python $torchExe --out $out
python tests/nsight/pool_probe.py --result "$out/pool_probe.json"
python tests/nsight/compare_gpu_profiles.py --mode both --variants enneuro enneuro_combined pytorch_prefetch --data-dir $car --torch-python $torchExe --out "$out/confirmation"
python tests/nsight/compare_gpu_profiles.py --mode timing --data-dir 'D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data' --torch-python $torchExe --out "$out/donkey"
```

在管理员 PowerShell 中可用下列命令重新采集两个框架各一个代表 kernel。先执行上面的环境设置。其余三个样本的内核名称、跳过次数和参数可在采集清单中查看。本机对单个 `ncu.exe` 进程临时提权后成功读取硬件计数器。

```powershell
$ncu = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.1.1\target\windows-desktop-win7-x64\ncu.exe'
$sections = @('--section','SpeedOfLight','--section','MemoryWorkloadAnalysis','--section','Occupancy','--section','LaunchStats')
$flags = @('--config-file','off','--nvtx','--nvtx-include','enneuro_measure/','--kernel-name-base','function','--launch-count','1','--clock-control','none')
$compute = (New-Item -ItemType Directory -Force "$out/compute").FullName
& $ncu @flags @sections --kernel-name cupy_var_core_float32 --launch-skip 0 --export "$compute/enneuro_bn" python tests/nsight/car_workload.py --data-dir $car --backend rawmodule --batch-size 32 --warmup-steps 4 --steps 2
conda activate pytorch
& $ncu @flags @sections --nvtx-push-pop-scope process --kernel-name bn_bw_1C11_singleread --launch-skip 12 --export "$compute/torch_bn" python tests/nsight/torch_car_workload.py --data-dir $car --batch-size 32 --warmup-steps 6 --steps 2
```

PyTorch 的反向计算有自动微分工作线程，Compute 使用进程范围的 NVTX 筛选。Systems 的归因脚本通过 CUDA API 的关联 ID 和提交线程匹配 kernel，并单独列出发生在主线程反向区间内的工作线程提交。EnNeuro 的 6,300 次、PyTorch 的 3,360 次发射均匹配到了提交调用。

## 本次分析文件

37 项相关测试全部通过。另核验了 36 次独立计时运行的样本和初始权重摘要、5 份 Systems 时间线的发射归因，以及 5 份 Compute 原始报告。[回归测试记录](../artifacts/nsight_frameworks/regression.xml)

| 文件 | 工作内容 |
| --- | --- |
| [car_workload.py](../tests/nsight/car_workload.py) | 在现有负载里记录首批 loss、环境版本，增加仅在基准进程生效的首层、BN、池化对照开关。 |
| [torch_car_workload.py](../tests/nsight/torch_car_workload.py) | 映射相同模型状态，复用车辆数据读取，执行原生 PyTorch 训练和 NVTX 标记。 |
| [compare_gpu_profiles.py](../tests/nsight/compare_gpu_profiles.py) | 顺序运行两个框架、轮换计时、校验初值及样本，采集并解析 Systems 时间线。 |
| [phase_attribution.py](../tests/nsight/phase_attribution.py) | 从 SQLite 还原 kernel 的提交阶段、算子及线程块形状，统计 CPU 区间与 GPU 空档的重叠。 |
| [pool_probe.py](../tests/nsight/pool_probe.py) | 对比两条池化路径并验证前向、索引和梯度。 |
