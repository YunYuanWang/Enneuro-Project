# 四框架单卡训练对照实验

在 agent 工作区运行。主进程需要 NumPy、Pillow、Matplotlib 和 Git。子进程分别调用 EnNeuro、pytorch、tf-gpu、paddle30 环境的 python.exe。可以用 BENCH_ENNEURO_PYTHON、BENCH_PYTORCH_PYTHON、BENCH_TENSORFLOW_PYTHON、BENCH_PADDLEPADDLE_PYTHON 覆盖解释器路径。默认 GPU 0，所有框架按顺序执行。

## 复现与检查

```powershell
Set-Location 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent'
python 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\framework_bench\run.py' --dataset car --data 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data' --samples 1024 --batch 32 --epochs 10 --seed 42 --lr 0.0003 --out 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\artifacts\framework_rerun'
python 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\framework_bench\verify.py' --out 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\artifacts\framework_rerun'
```

DonkeyCar 也支持独立运行，标签取自文件名末尾的转向值。

```powershell
python 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\framework_bench\run.py' --dataset donkey --data 'D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data' --samples 1024 --batch 32 --epochs 10 --out 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\artifacts\framework_donkey'
```

同一输出目录会复用 CUDA 编译缓存，首次启动旧版 TensorFlow 可能耗时数分钟。完整运行会重建数据并写入新的一组结果，保留旧结果请指定新目录。使用 --only prepare 仅准备数据。随后在同一个 --out 下分别使用 --only EnNeuro、--only PyTorch、--only TensorFlow、--only PaddlePaddle 重跑指定框架，最后 --only plot 校验并出图。分步运行以已保存的 config.json 和 shared.npz 为准。

## 控制变量

- Car 读取原始 data/driving_log.csv 中心相机图片和 steering。固定随机种子无放回抽样，RGB 整图双线性缩放至宽 128、高 64，映射到 [-1,1]。无增强、无重采样。--samples 0 使用所有完整批次。该实验只评估训练过程，没有保留验证集。
- 直接实例化 agent 的 ResNet18Regressor。其他框架按同一计算顺序实现，卷积均含偏置，下采样支路仅有 1×1 卷积。TensorFlow 显式对称补零，权重从 OIHW 转 HWIO。BN 的 epsilon 为 1e-5，当前批次统计权重为 0.1。训练态 BN 使用当前批次统计，各框架保存的滑动方差约定可能不同。
- 共 11,180,033 个可训练参数，卷积正态初始化标准差为 1/sqrt(fan_in)，线性头标准差为 0.002。统一 FP32、单输出、MSE、无动量 SGD，无权重衰减、AMP、学习率调度或图编译。四个进程读取完全相同的权重、像素、标签和批次索引。
- EnNeuro 进程使用 CUDA 12.6 与 cuda_c（内部名 rawmodule），保留大卷积的框架默认选择和 CuPy API。实验将 ENNEURO_RAW_CUSTOM_ELEMENTWISE_MAX_SIZE 设为 262144，让后两阶段的 BN、ReLU 等启动自研内核。改用 --elementwise-limit 4096 可检查原始阈值，若没有自研内核启动会报错。EnNeuro.json 记录计时段内的实际启动次数。
- 预热最多 3 个 batch 后重建模型和优化器。各轮先在主机内存按固定索引排列数据，再同步、开始计时。包含上传、前向、反向、SGD、循环调度与末尾同步。TensorFlow eager 通过回读末层偏置等待更新完成。计时排除文件读取、图像预处理、主机排列、预热、日志及绘图。
- 每轮 MSE 是各等长批次更新前 MSE 的平均值。相对差为 100 × (EnNeuro MSE − 对照 MSE) / 对照 MSE，单位为百分比。极小差别可能来自浮点运算顺序。时间比为 EnNeuro 用时除以对照用时。单次总耗时取各轮之和，包含各框架及其本机依赖版本的影响。

## 输出与验收

config.json 记录提交号、GPU、超参数和输入哈希。samples.csv 保存采样行号。shared.npz 保存预处理数据、批次顺序和初值。四个 JSON 保留分批损失及按轮计时。epochs.csv 和 summary.csv 可用来复核图表。loss 与 training_time 分别输出 PNG 和 SVG。

verify.py 复算 SHA-256，检查每轮排列、样本数、四个运行标识、首批 MSE、计时、汇总表及图片。首批 MSE 容许相对误差 1e-4、绝对误差 1e-7。未对后续训练强制施加曲线相同的条件。

## 本机 TensorFlow 对照的限制

tf-gpu 是 TensorFlow 2.1.0。GPU 原生 Conv2D 在全 1 输入、全 1 权重的测试中出现 0 或 NaN，关闭自动选型后仍有部分形状不通过。若卷积核边长为 k、输入通道数为 C、输出通道数为 D，VALID 卷积的每个输出应为 k²C，输出平方均值对每个权重的梯度应为 2k²C/D。check_tf_conv.py 独立检验这两个值，失败会返回非零退出码。

正式 TensorFlow 组在 GPU 上用 tf.gather 展开窗口后调用 tf.matmul，通过自动微分反传，BN 使用 fused=False。没有使用失效的原生 Conv2D 计时。该时间只代表这一实现。图中相对差仍按相同数学结构计算。跨框架还检查了第一步更新之后的第二个批次。

```powershell
conda activate tf-gpu
python 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\framework_bench\check_tf_conv.py'
```

## 三次独立测量

```powershell
python 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\framework_bench\repeat.py' --dataset car --data 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data' --samples 1024 --batch 32 --epochs 10 --out 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\artifacts\framework_rerun'
python 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\framework_bench\repeat.py' --verify-only --out 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\artifacts\framework_rerun'
```

first_run 和 second_run 存档前两次的记录，输出目录根部保存第三次。combined 中的 loss 曲线是各框架逐轮训练 MSE 的中位数，按照这些中位数计算相对差。training_time 柱高为各框架三次总耗时的中位数，误差线给出范围。repeats.csv 列出三次完整训练实测值。epochs.csv 中逐轮耗时中位数的和可能与总耗时中位数不同。对比时采用相同种子，反映本机重复执行的波动，不估计不同抽样或初始化造成的变化。
