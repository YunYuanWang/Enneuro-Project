# ResNet18、ResNet34 与 Paddle reference 的湖区驾驶诊断

**结论。** ResNet34 有较明显的后期过拟合迹象。ResNet18 继续训练时验证误差在低位波动，持续过拟合的证据较弱。实际驾驶用的三份权重都已经按验证集早停。重新加载这些权重后，两个 ResNet 在完整训练集、验证集和测试集上的平均转向误差都低于 Paddle Lake。现有证据不足以把过拟合列为分叉出界或压线的主要原因。

观察到的差异集中在两个地方。两个 ResNet 在原始录像的一些大幅左转上把转向压得过小，而总分受大量直行帧影响。两者也会随道路裁剪区外的图像内容改变转向，尤以 ResNet34 为甚。它们在真实侧相机视角下都能给出方向正确的修正。这些实验缩小了可能的原因范围，某次撞墙的具体触发因素仍需对应的闭环轨迹。

## 比较对象与实验口径

项目的 Paddle reference 指用 EnNeuro 在同一湖区数据上训练的 Paddle 参考架构，下文简称 Paddle Lake。主比较使用项目实测中明确指名的三份 `best_model.npz`。2026 年 12 月 8 日的模拟器记录显示，Paddle Lake 跑完全图，ResNet18 在分叉后出界，ResNet34 跑完全图但发生撞墙和压线。记录未给出重复次数、各模型的轨迹或碰撞率。本次实验重新计算离线预测和图像干预，没有新增闭环驾驶记录。[Paddle 记录](../artifacts/automl-car-scheduled/paddle-lake-track-run-20261207-232438-645672/simulator_full_map_passed.md) · [ResNet18 记录](../artifacts/automl-car-scheduled/resnet18/run-20261208-131051-106505/simulator_out_of_bounds.md) · [ResNet34 记录](../artifacts/automl-car-scheduled/resnet34/run-20261208-114144-210711/simulator_full_map_passed.md)

| 部署模型 | 输入和学习目标 | 训练配置 | 选中轮次 / 实际完成轮次 |
|---|---|---|---|
| Paddle Lake | 道路裁剪后转 YUV，200×66，单转向 | Adam，学习率 0.00005，批大小 40 | 3 / 15 |
| ResNet18 | 全幅 RGB，96×48，转向、油门、刹车、速度四目标 | Momentum SGD，0.0019，批大小 16 | 8 / 20 |
| ResNet34 | 全幅 ImageNet 归一化 RGB，128×64，迁移学习，单转向 | Adam，0.0002，批大小 24 | 4 / 16 |

三份训练报告使用相同 CSV 行区间、种子 42 和 60 行分隔设置。训练有 15,289 个时刻，验证有 1,933 个，测试有 2,661 个。复测时同一时刻取同一张中心图，各模型沿用自己的部署预处理和转向反归一化，关闭训练增强。三个集合共重放 **19,883** 张中心图。通过 SHA-256 核对，验证和测试的中心 JPEG 均未与训练中心 JPEG 字节重复。同赛道、邻近位置仍可在不同录像中出现。三份训练配置同时改变了输入、优化器、输出任务及骨干网络，不能从模型间对照单独归因于网络深度。[划分、权重哈希与复核记录](../artifacts/resnet_reference_diagnosis/predictions/summary.json)

## 过拟合出现在哪个阶段

下表是**实际部署权重**在未增强中心图上的原始转向误差。MSE 与 MAE 均是越低越好。零转向基线对每帧都预测直行。

| 模型 | 训练 MSE | 验证 MSE | 验证减训练 MSE | 测试 MSE | 测试 MAE |
|---|---:|---:|---:|---:|---:|
| Paddle Lake | 0.008840 | 0.011311 | +0.002471 | 0.020264 | 0.09729 |
| ResNet18 | 0.005861 | 0.006601 | +0.000740 | 0.009648 | 0.05396 |
| ResNet34 | 0.005514 | 0.006155 | +0.000641 | 0.009808 | 0.04976 |
| 零转向基线 | 0.020649 | 0.031344 | +0.010695 | 0.027309 | 0.09972 |

两个 ResNet 的测试 MSE 比 Paddle Lake 分别低 **52.4% 和 51.6%**。把同一帧的平方误差配对，在三个测试块内各自按连续 32 帧循环重采样 2,000 次，ResNet18 减 Paddle Lake 的 MSE 差为 −0.01062，95% 区间为 [−0.01440, −0.00724]。ResNet34 为 −0.01046，区间为 [−0.01425, −0.00703]。区间只描述这三个测试块和这些权重。进一步按来源和五档转向重加权训练帧，使其组成与测试集一致，测试减训练 MSE 仍以 Paddle Lake 最大（+0.01082），其次为 ResNet34（+0.00478）和 ResNet18（+0.00438）。[同帧误差明细](../artifacts/resnet_reference_diagnosis/predictions/error_slices.csv) · [按来源和转角调整的差值](../artifacts/resnet_reference_diagnosis/predictions/standardized_gaps.csv)

再比较同一次训练的验证最优轮次与末轮。下表的训练损失是各自训练日志中的标准化目标，百分比仅在同一模型内部计算。方向平衡验证 MSE 是当时挑选权重的指标，普通验证 MSE 是所有中心帧等权的原始转向误差。

| 模型 | 选中轮次 → 末轮 | 训练损失变化 | 方向平衡验证 MSE | 普通验证 MSE |
|---|---|---:|---|---|
| Paddle Lake | 3 → 15 | −20.8% | 0.013879 → 0.015067（+8.6%） | 0.011311 → 0.013261 |
| ResNet18 | 8 → 20 | −35.1% | 0.008624 → 0.008843（+2.5%） | 0.006601 → 0.006658 |
| ResNet34 | 4 → 16 | −37.6% | 0.008167 → 0.009161（+12.2%） | 0.006155 → 0.006854 |

ResNet18 后期普通验证 MSE 只升了 0.86%，ResNet34 升了 11.36%。Paddle Lake 在同一指标上也上升了 17.24%。三份导出权重的轮次均已与模型包内元数据核对。末轮只有历史验证轨迹，本次没有把末轮验证分数当作部署测试结果。[逐轮记录](../artifacts/resnet_reference_diagnosis/learning/epochs.csv)

由于起点取自验证集的最低分，最优轮次与末轮的差距容易高估退化。另将每份训练按时间顺序尽量均分为三段，比较中段和末段的平均普通验证 MSE。ResNet34 从 0.006665 升至 0.007191，同时平均训练损失从 0.1498 降至 0.1239，支持后期过拟合。ResNet18 从 0.006687 略降至 0.006619，Paddle Lake 从 0.013412 微升至 0.013521。这项核对只用到每个模型一个训练种子。[分段结果](../artifacts/resnet_reference_diagnosis/learning/summary.json)

![三模型训练损失、方向平衡验证指标及普通验证误差](../artifacts/resnet_reference_diagnosis/learning/learning_curves.png)

## 哪些路况改变了排名

| 测试子集 | 帧数 | Paddle Lake | ResNet18 | ResNet34 | 指标 |
|---|---:|---:|---:|---:|---|
| 原始录像 | 1,267 | 0.038369 | 0.019442 | 0.019992 | 中心 MSE |
| 新增湖区桥段 | 422 | 0.004756 | 0.001166 | 0.000697 | 中心 MSE |
| 新增湖区制动片段 | 972 | 0.003397 | 0.000564 | 0.000488 | 中心 MSE |
| 标签恰为零 | 933 | 0.1324 | 0.0593 | 0.0500 | 中心 MAE |
| 强左转，标签 ≤ −0.25 | 175 | 0.1607 | 0.1702 | 0.1649 | 中心 MAE |
| 强右转，标签 ≥ +0.25 | 142 | 0.1396 | 0.0961 | 0.1029 | 中心 MAE |
| 极左转，标签 ≤ −0.50 | 22 | 0.4725 | 0.5591 | 0.5614 | 中心 MAE |

恰好直行的 933 帧占测试集 35.1%，贡献了两种 ResNet 相对 Paddle Lake 总 MSE 优势的约 76% 和 79%。在 22 帧极左转中，真实转向均值为 −0.695，Paddle Lake 平均给出 −0.225，两种 ResNet 分别只给出 −0.136 和 −0.134。分方向看，强右转的平均绝对误差仍是两个 ResNet 更小。极端帧在原始录像中成簇出现，22 帧不等同于 22 个独立弯道。[分组配对差值](../artifacts/resnet_reference_diagnosis/predictions/paired_differences.csv)

把预测转向对记录转向做带截距的一元回归，斜率越低表示预测随记录转向变化得越少。原始录像上三者斜率依次为 0.366、0.250、0.231。新增湖区桥段上为 0.968、1.045、1.058，制动片段上为 0.982、0.977、0.977。响应幅度受录像来源影响很大。源数据的人工驾驶修正、逐帧标签时序以及同一画面可接受的不同转向，都可能影响这项比较。[逐帧预测](../artifacts/resnet_reference_diagnosis/predictions/center_predictions.csv)

![原始录像和新增湖区录像的预测与真实转向](../artifacts/resnet_reference_diagnosis/predictions/test_calibration.png)

## 热力图与等面积遮挡

从三个模型的共同测试集中沿用项目已标出的桥面、分叉和右弯各 6 帧，覆盖前两个测试块。在原始相机坐标上比较支持向左及向右转向的 Grad-CAM。Paddle Lake 使用第三个卷积层，ResNet 使用第二阶段末残差块的 BN 层。三者的图分别只有 5×22、6×12、8×16 个空间位置。每张图独立归一化，颜色表示该图内的相对位置，无法跨模型比较转向强度。

![原图和三个模型在桥面、分叉与强右转上的方向热力图](../artifacts/resnet_reference_diagnosis/heatmaps/gradcam_cases.png)

第 12054 行强右转的记录值为 **+0.668**。Paddle Lake 和 ResNet34 的右转热区都覆盖左侧红白路缘，两者却只输出 +0.197 和 +0.005。ResNet18 的热区延伸到车头附近，输出 +0.049。第 11946 行分叉左转的记录值为 −0.366，三个模型分别给出 −0.142、−0.181 和 −0.200，这次是两种 ResNet 更接近记录值。分叉录像中的专家视角与模型出界前的实际车载视角可能不同。[每一帧的热图和预测索引](../artifacts/resnet_reference_diagnosis/heatmaps/spatial_manifest.json)

为检验热图中的区域是否真会改变转向，把每个 320×160 的原图划成 24 个 80×25 像素块，用每块的平均颜色抹去内部纹理。道路裁剪区（纵向第 60 至 134 行）内外各 12 块，总面积相同，最上方 10 行保留。除了逐块遮挡，还分别同时遮挡区内或区外的 12 块。

| 模型 | 原图 MAE | 区外单块平均绝对转向变化 | 区外联合遮挡后 MAE | 区内联合遮挡后 MAE |
|---|---:|---:|---:|---:|
| Paddle Lake | 0.1259 | <0.000001 | 0.1259 | 0.1401 |
| ResNet18 | 0.0920 | 0.0155 | 0.0986 | 0.1175 |
| ResNet34 | 0.0955 | 0.0200 | 0.1242 | 0.1949 |

Paddle Lake 的裁剪天然隔绝了区外干预。两个 ResNet 对区外内容都有可测的依赖，ResNet34 对区内、区外遮挡都更敏感。其右转和左转 Grad-CAM 各约 55% 和 56% 的热量落在裁剪区外，而区外本身占画面 53.1%。仅凭这个面积占比无法认定它依赖背景捷径。遮挡证明输入变化能改变这些帧的预测，对实际事故的解释还需要闭环干预。[遮挡图](../artifacts/resnet_reference_diagnosis/heatmaps/occlusion_cases.png) · [按场景量化结果](../artifacts/resnet_reference_diagnosis/heatmaps/spatial_summary.csv)

## 侧相机与真实驾驶位置

对全部 2,661 个测试时刻换用同步左、中、右相机，场景和时间相同。训练对侧相机的转向标签分别加、减 0.20，并裁剪到合法范围。下表的双侧方向正确要求同一时刻同时满足“左图预测 > 中图预测 > 右图预测”。

| 模型 | 左图减中图 | 中图减右图 | 双侧方向正确 | 侧图对修正标签的 MAE |
|---|---:|---:|---:|---:|
| Paddle Lake | +0.079 | +0.079 | 94.0% | 0.1475 |
| ResNet18 | +0.202 | +0.204 | 99.8% | 0.0562 |
| ResNet34 | +0.175 | +0.214 | 99.5% | 0.0584 |

两个 ResNet 都学到了训练规定的左右修正，幅度更接近 0.20。这里的 0.20 是训练者指定的侧相机标签，不能据此判定车辆在分叉处需要多大的真实修正。再将 1,394 个新增湖区测试时刻与采集遥测按图像文件名逐一对齐。桥后急弯的 416 帧上，中心 MAE 依次为 0.0593、0.0236、0.0206。湖区留出录像的最大路线偏移为 0.929 米，只覆盖采集车辆走过的位置，无法观测驶出道路后会出现的画面。[三相机逐帧结果](../artifacts/resnet_reference_diagnosis/cameras/views.csv) · [按路段和位置分组](../artifacts/resnet_reference_diagnosis/cameras/scene_metrics.csv)

![同一段桥区录像上的中心转向、侧相机响应和采集车辆位置](../artifacts/resnet_reference_diagnosis/cameras/bridge_recovery.png)

## 同一幅画面的连续位移

侧相机只有三个固定视角。为测量更小的输入变化，在三个测试块中从各自首帧起每 10 行取一帧，共 268 帧。将同一幅中心图按模型训练时的图像尺寸水平移动 −6%、−3%、0、+3%、+6%，边界按训练方法复制。每个模型只改变图像平移量，不改变颜色、权重或标签基准。增强规则指定画面右移 1% 时转向增加 0.0064。

| 模型 | 实测平均增益（增强目标 0.64） | 五档均严格递增的帧占比 | 相对增强目标的增量 MAE |
|---|---:|---:|---:|
| Paddle Lake | 1.377 | 89.2% | 0.0392 |
| ResNet18 | 0.704 | 65.3% | 0.0194 |
| ResNet34 | 0.648 | 58.2% | 0.0162 |

Paddle Lake 对平移的响应更强，在三个录像块内都更常随位移逐步同向变化。两个 ResNet 的平均增益更接近训练目标，但对同一画面连续施加小位移时，有更多帧至少出现一次修正不增或反向。网络响应的一致性是闭环纠偏值得复核的差异。图像平移没有模拟真实车辆的航向变化、透视或反馈。[平移实验汇总](../artifacts/resnet_reference_diagnosis/heatmaps/translation/translation_summary.csv) · [平移响应曲线](../artifacts/resnet_reference_diagnosis/heatmaps/translation/translation_response.png)

## 上游 Paddle 权重的独立复核

为覆盖“reference”也可能指原始仓库权重的情况，另用上游 `car.model`、`car.utils.preprocess` 和 Paddle 原生 CPU 前向，在相同的 2,661 张中心图上测试其发布的三份权重。上游驾驶入口要求调用者指定权重。本机环境为 Paddle 3.0.0-rc1，上游 README 记录的依赖为 2.1.2。外部权重的原始训练划分未知，因此这些分数只用于比较同一组输入上的预测。

| 上游权重 | 来源 | 测试 MSE | 测试 MAE |
|---|---|---:|---:|
| model_paddle_test1.pdparams | 上游 Paddle 自训练 | 0.016479 | 0.09310 |
| model_paddle_test2.pdparams | 上游 Paddle 自训练 | 0.022935 | 0.11773 |
| model_keras.pdparams | 上游从 Keras 参考项目转换 | 0.197938 | 0.36270 |

两种 ResNet 在这个中心帧测试集上的 MSE 也低于上述三份权重。闭环排名引用的是本项目明确记录的 Paddle Lake，外部权重的闭环驾驶表现没有在这组实验中测量。[Paddle 版本、权重哈希与逐段复测结果](../artifacts/resnet_reference_diagnosis/learning/native_paddle/summary.json)

## 对两种 ResNet 的判断

- **ResNet18。** 第 8 轮以后验证误差在低位波动，部署时采用了第 8 轮。原始录像中明显偏小的极左转向，以及小幅水平位移时较低的逐步一致性，都能提出具体的分叉失误假设。模型在真实侧相机上却能给出充分修正，湖区桥后专家录像的平均误差也低。要检验分叉失误，应记录出界前连续帧的真实位置、朝向、车速与指令，定位首次偏离。
- **ResNet34。** 第 4 轮以后过拟合更明显，导出的第 4 轮在完整中心帧测试中仍有最低的 MAE。它对图像遮挡最敏感，连续平移的逐步一致性也最低，均可能影响偏移后的稳定性。现有数据不足以把撞墙单独归因到深度、ImageNet 特征或背景区域。
- **能区分这些原因的闭环实验。** 固定驾驶服务、车速策略、轨道和初始状态，对同一起点施加相同的横向偏置和航向偏置，分别记录三份权重的最大横向误差、分叉后出界次数和恢复时间。若要区分裁剪作用，可在同一 ResNet 上只改变训练和部署的裁剪范围，并保持输入尺寸、训练预算和数据划分一致。

## PowerShell 复现

下面的命令使用本项目的 Car Behavioral Cloning 湖区合并数据。三份已训练的模型及同名运行的 `results/report.json` 位于工作树的 `artifacts/automl-car-scheduled`。可通过 `-ModelsDir` 指向其他位置。默认结果写入 `artifacts/resnet_reference_diagnosis`，可通过 `-Output` 改到新的目录。原始图像和大权重是本地实验输入。

```powershell
$repo = 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent'
$data = 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data\data_merged_lake_track_20261206'
$verify = Join-Path $repo 'demos\verify_car_resnet_diagnosis.ps1'
conda activate EnNeuro
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6'
$env:PATH = "$env:CUDA_PATH\bin;" + $env:PATH
$env:CUPY_CACHE_DIR = Join-Path $env:TEMP 'eneuro-cupy-resnet-diagnosis'
& $verify -DataDir $data -Study Lake -Device cuda
```

单独验证时，保留上面的目录和环境设置，任选对应命令。三相机实验可通过 `-CaptureSegments` 指定原始采集目录中的 `capture_segments.csv`。上游 Paddle 的复核使用安装了 Paddle 的另一个 Python 环境。

```powershell
& $verify -DataDir $data -Study Curves
& $verify -DataDir $data -Study Centers -Device cuda
& $verify -DataDir $data -Study Heatmaps
& $verify -DataDir $data -Study Cameras -Device cuda
& $verify -DataDir $data -Study Translation -Device cuda

conda activate paddle30
& $verify -DataDir $data -Study Native -ReferenceDir 'D:\Undergraduate\WZH\EnNeuro\car-behavioral-cloning-paddle'
```

各部分均可直接用 `python` 运行，入口与参数见[PowerShell 验证脚本](../demos/verify_car_resnet_diagnosis.ps1)。[训练曲线](../demos/analyze_car_refit_curves.py) · [中心帧复测与分组](../demos/diagnose_car_steering_errors.py) · [热力图与遮挡](../demos/diagnose_car_spatial_evidence.py) · [同步三相机](../demos/diagnose_car_camera_recovery.py) · [采集轨迹分析](../demos/analyze_car_recovery_scenes.py) · [连续图像平移](../demos/diagnose_car_translation.py) · [上游 Paddle 复测](../demos/replay_paddle_reference.py)
