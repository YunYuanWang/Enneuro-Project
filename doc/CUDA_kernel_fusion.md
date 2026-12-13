# CUDA 训练中的小算子融合实测

在 RTX 4060 上，Car Behavioral Cloning 的 ResNet18 每训练一批 32 张图，GPU kernel 从 3,672 次发射降到 1,050 次，少了 71.4%。整步用时从 141.3 ms 降到 77.7 ms。DonkeyCar 用同样的模型骨干和批大小，整步从 149.0 ms 降到 65.8 ms。

## 改了哪两处

**Adam 参数更新。** Adam 要为每个参数维护两个量，一个记录梯度的移动平均，一个记录梯度平方的移动平均。旧实现将乘、加、偏差修正、开方和更新权重拆成多个 CuPy 表达式，还会为标量填值。实测 76 个参数张量，每个张量平均发射 26 次，总计 1,976 次。

现在一个 GPU 线程负责一个参数元素，在一次 kernel 内更新两个平均值和权重。中间结果留在线程内，结束时才把要保留的三个结果写回显存。同一步所有参数共用的偏差修正系数只在 CPU 算一次，首次更新直接使用零初值。本次训练的 Adam 每步只需 76 次发射。常规 FP32 CUDA 参数默认使用此路径。启用 L1/L2 时仍先做正则化；特殊精度、广播梯度或可能重叠的内存沿用原公式。[Adam 实现](../code/eneuro/nn/optim.py)

**卷积和最大池化的窗口处理。** 以 5×5 卷积为例，旧的大张量路径先填充图像，再用两层循环逐个处理 25 个窗口位置。每次只复制一片。反向传播回填梯度时，又分 25 次把重叠窗口的贡献加回输入图像。

现在，前向和卷积的权重梯度复用已有的 `im2col_f32`，把提取窗口和边界补零合在一次发射里。输入不连续时可能额外需要一次拷贝。反向新增 `col2im_f32`，让一个线程负责一个输入像素，按原来的顺序把所有覆盖它的窗口贡献相加，最后写回一次。不同线程写不同像素，无需原子加法。该修改用于 RawModule 和 auto 选中的相应 FP32 路径。卷积的矩阵乘法继续由原有实现执行。[窗口调度](../code/eneuro/base/cuda/dispatch.py) · [CUDA 内核](../code/eneuro/base/cuda/sources/kernels.cu) · [卷积调用处](../code/eneuro/base/functions.py)

每发射一个 kernel，CPU 都要向 GPU 提交一次工作。单次只处理一个简单操作时，提交和读写临时数组的开销可以很可观。融合减少了这些工作。整步还包含读图、传输、矩阵乘法等，所以发射次数减少 71.4% 时，Car 的整步耗时减少了 45.0%。

## 实测结果

同一张 NVIDIA GeForce RTX 4060，CuPy 13.3.0，CUDA 12.6，RawModule 后端。输入为 96×48 的 RGB 图像，模型为 ResNet18，优化器为 Adam，批大小为 32。Car 训练四个回归输出，DonkeyCar 训练一个转向输出。

| 同一后端上的配置 | Car kernel/步 | Car 毫秒/步 | Car 张/秒 | DonkeyCar 毫秒/步 | DonkeyCar 张/秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原实现 | 3,672 | 141.3 | 226.5 | 149.0 | 214.7 |
| 只融合 Adam | 1,772 | 105.9 | 302.1 | 105.5 | 303.4 |
| 再融合窗口处理 | 1,050 | 77.7 | 411.9 | 65.8 | 486.4 |

- 每种配置使用相同的初始权重、随机种子和图像顺序。脚本用 SHA-256 校验初始权重及预热、计时样本的顺序。
- 每轮预热 4 步，计时 12 步。整步包含读图、数据传输、前向、反向和参数更新，计时边界等待 GPU 完成。三轮轮换运行顺序，表中取三轮平均步时的中位数。Car 原实现三轮为 213.2、141.3、139.5 ms，融合后为 81.5、77.7、73.0 ms。
- 耗时来自关闭追踪的独立运行。kernel 数来自 Nsight Systems 单独采集的两个稳态训练步，包含 CuPy、自研内核和底层库。Car 两步合计分别为 7,344、3,544 和 2,100 次。DonkeyCar 单独测了耗时。
- 数值检查覆盖 Adam 多步更新和检查点恢复、非连续张量、池化并列最大值、卷积输出和梯度，以及 LeNet 完整一步的预测、损失、每个参数梯度和更新后的权重。60 项相关测试全部通过。LeNet 逐元素对照使用绝对容差 3×10⁻⁶、相对容差 10⁻⁴。
- 真实训练按相同批次逐步对照，12 个计时步中，新旧归一化训练损失的最大绝对差为 Car 0.02144、DonkeyCar 0.004615。两项融合都保持 FP32，但窗口内存布局和浮点运算细节会影响舍入，连续更新后轨迹可以出现差异。本次短程测试只验证单步数值和训练吞吐，完整训练后的验证集指标仍待单独测量。

## PowerShell 复现

```powershell
Set-Location 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent'
conda activate EnNeuro
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6'
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
$env:CUPY_CACHE_DIR = (New-Item -ItemType Directory -Force 'artifacts/cuda_fusion/.cupy-cache').FullName

python -m pytest -q code/tests/test_adam_fusion.py code/tests/test_cuda_kernels.py code/tests/test_cuda_lenet.py code/tests/test_cuda_autograd.py code/tests/test_cuda_backend_cpu.py code/tests/test_cuda_resnet18_extensions.py code/tests/test_m1_09_m1_11.py

python tests/nsight/compare_fusion.py --data-dir 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data' --nsight
python tests/nsight/compare_fusion.py --data-dir 'D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data'
```

`compare_fusion.py` 默认使用上表的预热、轮次和批大小，自动创建新的结果目录并打印汇总文件路径。`--nsight` 需要本机安装 Nsight Systems。此次实测保留了三组时间线、每轮原始 loss、耗时和测试记录。[Car 汇总](../artifacts/cuda_fusion/car/comparison.json) · [DonkeyCar 汇总](../artifacts/cuda_fusion/donkey/comparison.json) · [回归测试记录](../artifacts/cuda_fusion/regression.xml)

| 验证文件 | 本次变更 |
| --- | --- |
| [car_workload.py](../tests/nsight/car_workload.py) | 在同一训练入口选择融合配置、识别两个数据目录，记录样本与权重摘要、loss 和步时。 |
| [compare_fusion.py](../tests/nsight/compare_fusion.py) | 新增三组配对计时，可选采集 Nsight 时间线并统计实际 kernel 数。 |
| [test_adam_fusion.py](../code/tests/test_adam_fusion.py) | 新增 Adam 的 CPU、GPU、边界输入和检查点数值对照。 |
| [test_cuda_kernels.py](../code/tests/test_cuda_kernels.py) | 增加卷积、窗口提取、梯度回填和最大池化的正确性测试。 |
| [test_cuda_lenet.py](../code/tests/test_cuda_lenet.py) | 增加 LeNet 完整训练一步的数值对照。 |
