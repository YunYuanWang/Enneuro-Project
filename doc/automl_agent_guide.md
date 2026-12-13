# EnNeuro AutoML Agent 使用指南

常规调参入口都接受 `--strategy random|local|evolutionary|beyesian`，默认使用 `random`。策略决定下一次试验的超参数，启动脚本决定数据集、模型和训练预算。Python 调用方式与策略细节见 [Agent 接口](automl_agent_api.md)。

## 环境与快速验证

在包含 `demos/`、`code/` 和 `requirements.txt` 的 AutoML 工作树根目录运行。以下命令使用 PowerShell 和当前已激活的 Python 环境。

```powershell
python -m pip install -r requirements.txt
python -m pip install matplotlib
$env:PYTHONPATH = 'code'
```

可以先用内置的 MNIST 形状合成数据检查安装。这个命令的结果只用于检查运行流程。

```powershell
python demos/automl_mnist_agent.py --strategy random --trials 2 --epochs 1
```

运行 Agent 和 Pruner 回归时，从工作树根目录执行以下脚本。它使用当前环境的 `python`，并在工作树的 `.pytest_cache` 中为每次运行分配独立的临时目录，避开 Windows 用户临时目录的权限问题。

```powershell
& .\tests\run_agent_tests.ps1
```

CUDA 入口需要 NVIDIA GPU、与环境匹配的 CuPy 和 Matplotlib。若使用本项目的 CUDA 12.6 环境，在当前 PowerShell 设置工具包路径，再安装可选依赖。

```powershell
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6'
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
python -m pip install -r requirements-cuda.txt
```

## 中期汇报演示

以下命令在 PowerShell 中依次验证三项演示，输出保存在 `artifacts/agent_midterm/run-*`。默认使用脚本生成的少量样本，模型在 CPU 上用 EnNeuro 实际训练。训练演示依赖 NumPy、OpenCV 和 Matplotlib。

```powershell
$demo = 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\run_agent_midterm_demos.ps1'
& $demo
```

| 演示 | 现场观察 | 验证证据 |
| --- | --- | --- |
| `-Demo nonfinite` | 候选先正常完成第 1 轮。脚本在第 2 轮计算前向训练标签注入 NaN，训练器报告训练损失出现非有限值，Critic 给出 `nonfinite_metric` 和 `stop_trial`。 | `training.jsonl` 记录异常前的正常指标，`critic_history.jsonl` 记录判定及证据路径。Critic 定位到训练损失，演示脚本另行记录标签注入位置。 |
| `-Demo checkpoint` | 候选完成训练并生成检查点清单后，脚本改动当次检查点的一个字节。训练子进程正常退出，证据校验发现文件摘要与清单不一致，Critic 给出 `checkpoint_invalid` 和 `report`。默认样本中，这次候选的原始验证 MSE 更低，仍被排除出排名。 | 对照 `evidence.json`、检查点清单及 `critic_history.jsonl`，查看训练状态、校验原因和处理动作。 |
| `-Demo search` | 随机搜索与 Benchmark 专家引导搜索使用相同的当前试验次数、种子和验证划分。专家以历史报告中的候选替换首个提案，重新训练并评分。更换历史报告的验证划分后，搜索维持原有候选序列。 | `events.jsonl` 的 `expert_applied`、`decide` 和 `feedback` 串起建议、实际训练配置与实测结果。历史搜索有单独的试验成本，当前分数只代表这次固定种子的演示。 |

前两项会保留上一个通过 Critic 校验的检查点，随后由演示脚本显式加载该检查点，从第 3 轮继续训练。检查点损坏场景在独立子进程中续训和复评。`recovery_demo.json` 保存恢复来源、续训轮次、验证 MSE、模型参数和优化器状态的对照结论。任何验证条件失败都会让启动脚本以错误退出。

搜索演示中，历史报告的最佳配置来自 12 次试验。当前两组各训练 4 次，固定种子下最佳验证准确率分别为 65.83% 和 87.50%。如需生成按试验次数对比验证误差的 SVG，可直接给搜索脚本加 `--plot`。

```powershell
python -X utf8 -u 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\demos\demo_agent_expert_search.py' --plot
```

如需换成本机车辆样本，可直接指定数据集和绝对路径。Car Behavioral Cloning 数据根目录会自动解析其 `data` 子目录。

```powershell
& $demo -Demo nonfinite -VehicleDataset car `
    -VehicleData 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data'
& $demo -Demo checkpoint -VehicleDataset donkeycar `
    -VehicleData 'D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data'
```

如需介绍五个专家的分工，可接着运行现有的 [专家调用演示](../tests/demo_agent_experts_live.py)。它用模拟试验展示专家调用、反馈和候选变更。

```powershell
python -X utf8 -u 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\demo_agent_experts_live.py' --delay 0
```

## 用实验事件启动调参并启用 Critic

三个 CUDA 入口都接受 `--experiment-status` 和 `--event-inbox`。前者定时检查外部训练任务的 JSON 快照，后者接收训练任务或监控端追加的 JSONL 消息。消息格式如下。

```json
{"event_id":"train-42-loss-high","source":"trainer","type":"threshold","object":{"experiment_id":"train-42"},"summary":"validation loss crossed the threshold","artifacts":{"log":"train-42.jsonl"}}
```

训练端可用 `eneuro.agent.publish_event(inbox_path, message)` 推送。快照可用 `status` 表示同一个事件类型，建议采用写临时文件后替换的方式更新。监听器按 `event_id` 去重，状态保留到本次监听结束。同一次状态变化同时上报到两个入口时使用同一个 ID。默认只有 `anomaly` 和 `threshold` 触发搜索，`--event-types` 可配置其他类型。执行器、数据路径和预算都来自启动命令，事件中的配置或文件引用用于追溯。每次触发会在 `--output` 下建立独立运行目录，并把触发消息写入报告。

`--critic` 使用同进程的训练与校验。`--trial-tools` 启用 Critic，并为每次候选训练、独立验证评测和复跑串行启动子进程。父进程在 epoch 边界返回剪枝决定，并在搜索截止时终止当前子进程。候选、复跑和独立评测都计入搜索墙钟预算，外层留出集在选参结束后单独评分。

每次尝试写入 `training.jsonl`、`validation.json` 和 `evidence.json`。证据文件分别记录期望协议和实测协议，后者包含数据版本、划分指纹及种子。工具模式额外记录子进程退出码、stderr 文件、采集指标及独立评测结果。`critic_history.jsonl` 保存判定、原因码、证据引用和 `unknowns`。确认训练 OOM 后，如搜索空间中还有更小的未试批大小，后续候选以新 ID 重新排队。`rollback` 事件保留上一组验证通过的配置和检查点引用。

工具生成的检查点清单记录文件摘要、训练 epoch 和上下文。`TrialTools.start_training(..., resume_from=...)` 可在同一配置和数据上，从已完成或协作剪枝的轮次续训到更高的累计 epoch，输出写入新目录。CUDA 入口的 `--resume-report` 用于恢复搜索历史，选参过程中的失败仍由判定和动作处理。可通过下面的回归脚本验证模型、优化器、数据顺序及最终验证目标的恢复等价性。

```powershell
& 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\run_agent_tests.ps1'
```

在已激活 EnNeuro CUDA Python 环境的 PowerShell 中运行以下脚本。`-Dataset` 可选 `mnist`、`car` 或 `donkeycar`，`-InProcess` 可运行同进程路径。脚本检查事件去重、训练与独立评测的证据、候选复跑、检查点和独立测试。

```powershell
& 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\run_agent_course_cuda.ps1' `
    -Dataset all `
    -MnistData 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\code\tests\testdata\MNIST_data\mnist.pkl' `
    -CarData 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data' `
    -DonkeyData 'D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data'
```

## 让主循环读取专业 Agent 的反馈

CPU 和 CUDA 调参入口都接受 `--expert-report EXPERT=PATH`。每个专家配置一份本地产物。直接启动时读取已配置的专家，有外部触发时按事件来源、摘要和产物名称匹配专家。候选失败、超时或带原因早停后，主循环可重新查询相关专家。发生读取错误时，报告记录原因，搜索按当前策略继续。

| 专家参数 | 读取的产物 | 主流程对反馈的处理 |
| --- | --- | --- |
| `gpu_monitor` | Profiling 的 JSON 摘要或 `.samples.jsonl` | 记录耗时最高的训练阶段。设备编号与名称都匹配且读取到的显存占用达到 90% 时，优先为一个后续候选选用搜索空间内更小的 batch size。 |
| `operator_optimization` | M1-09 三方算子 benchmark CSV | 比较正确且后端可核验的同形状用例。有一致的 GPU 后端结果时，生成后续后端对照建议。 |
| `ps_training` | PS 的 `results.csv` 或实验目录，附可选 loss 曲线 | 比较相同负载下的吞吐、通信占比及收敛情况，为后续带相同条件的 PS 实验提供 Worker 数建议。 |
| `transfer_learning` | 同一协议、同种子的预训练与从零训练验证结果 JSON | 根据配对验证结果生成后续初始化建议。 |
| `benchmark` | `report.json`、`evaluation.json` 或 Pruner `comparison.json` | 评估协议一致且候选仍在搜索空间内时，优先复验已完成的内层验证配置。当前结果由重新训练取得。 |

`events.jsonl` 的 `expert_call` 记录专家开始读取的时机和原因，`expert_feedback` 记录证据来源与反馈，`expert_applied` 记录候选变更。运行报告的 `experts.follow_up_experiments` 保存后续实验建议。算子后端、PS Worker 数和初始化方式属于后续对照实验的条件。

课堂演示可以用下面的脚本在终端实时看调用、反馈和建议采用过程。脚本用模拟试验触发实际的专家分派和报告读取，在 CPU 环境即可运行。

```powershell
python -u 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\demo_agent_experts_live.py'
```

迁移学习报告示例。`direction` 使用 `maximize` 或 `minimize`，`weights` 可选，用于记录权重标识。

```json
{
  "protocol": {"dataset": "mnist", "model": "LeNet", "split": "fixed-val-v1", "epochs": 3,
               "validation_metric": "accuracy", "direction": "maximize"},
  "runs": [
    {"initialization": "scratch", "seed": 42, "validation_value": 0.75},
    {"initialization": "pretrained", "seed": 42, "validation_value": 0.79, "weights": "baseline-v1"}
  ]
}
```

这个 PowerShell 脚本先生成 MNIST 对照，再运行一次带五个专家的调参。省略 `-MnistData` 使用合成 MNIST 形状数据，省略 `-TransferReport` 使用配对格式示例。其他专家默认读取仓库已有实验产物。

```powershell
& 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\run_agent_experts.ps1' `
    -MnistData 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\code\tests\testdata\MNIST_data\mnist.pkl'
```

## 选择贝叶斯优化的 GP 核

设置 `--strategy beyesian` 启用贝叶斯优化。默认核是 Matérn-5/2（`matern52`），也可以通过 `--gp-kernel` 选择 `matern12`、`matern32` 或 `rbf`。核选项适用于各 CPU 和 CUDA 训练入口。搜索先收集 5 个成功试验，最早从第 6 次试验开始根据 GP 选择超参数。

下面用内置合成数据和 Matérn-3/2 验证切换流程。

```powershell
$repo = 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent'
$reportDir = Join-Path ([System.IO.Path]::GetTempPath()) "enneuro-gp-$([guid]::NewGuid())"
python (Join-Path $repo 'demos\automl_mnist_agent.py') --strategy beyesian --gp-kernel matern32 `
  --trials 8 --epochs 1 --output $reportDir
(Get-Content -Raw -LiteralPath (Join-Path $reportDir 'report.json') | ConvertFrom-Json).gp_kernel
```

## MNIST 分类

CPU 与 CUDA 入口可共用项目原有的 `mnist.pkl`。从 AutoML 工作树使用主工作区现成数据时，可以先检查文件内容。只读取信任来源的 pickle。
`prepare_automl_data.py` 读取已有本地数据。原始 MNIST 文件与车辆数据需要提前准备。

```powershell
$mnist = '../../code/tests/testdata/MNIST_data/mnist.pkl'
python demos/prepare_automl_data.py mnist --data $mnist
```

如果原始数据是 IDX 文件，将训练和测试各自的图像、标签共四个文件放入同一目录。文件名分别为 `train-images-idx3-ubyte`、`train-labels-idx1-ubyte`、`t10k-images-idx3-ubyte`、`t10k-labels-idx1-ubyte`，也可带 `.gz` 后缀。转换需要指定新文件作为输出。转换后把生成的路径传给 `--data`。

```powershell
$mnist = 'data/mnist.pkl'
python demos/prepare_automl_data.py mnist-idx --source-dir 'D:/datasets/mnist-idx' --output $mnist
```

CPU 入口使用内层验证错误率选参。下面的脚本用相同的样本数量和种子分别启动四种策略，结果写入不同目录。将它保存为工作树根目录下的 `run_mnist_strategies.ps1`，运行时通过 `-Data` 指定数据文件。

```powershell
param([Parameter(Mandatory=$true)][string]$Data)

foreach ($strategy in 'random', 'local', 'evolutionary', 'beyesian') {
    python demos/automl_mnist_agent.py --data $Data --strategy $strategy `
      --trials 12 --seed 42 --split-seed 0 --train-samples 256 --val-samples 64 `
      --test-samples 256 --epochs 1 --output "artifacts/mnist_cpu_${strategy}"
    if ($LASTEXITCODE -ne 0) { throw "MNIST Agent failed for $strategy" }
}
```

```powershell
.\run_mnist_strategies.ps1 -Data $mnist
```

CUDA 入口训练 EnNeuro LeNet。以下示例限制样本数来检查启动流程。删去三个样本数选项时，入口默认使用 55,000 个训练样本、5,000 个验证样本和 10,000 个测试样本。

```powershell
python -u demos/automl_mnist_cuda.py --data $mnist --strategy beyesian --backend cupy `
  --trials 12 --budget-minutes 20 --epochs 1 --train-samples 256 `
  --val-samples 128 --test-samples 128 --output artifacts/mnist_cuda_beyesian
```

MNIST CUDA 可通过 `--pruner median` 提前结束落后的试验。默认 `--pruner none`。首个可能的剪枝点在第 6 次试验的第 3 轮，因此至少需要 6 次试验、每次 4 轮和足够的墙钟预算。下面用相同的样本、种子和候选顺序比较两种设置。

```powershell
foreach ($pruner in 'none', 'median') {
    python -u demos/automl_mnist_cuda.py --data $mnist --strategy random --pruner $pruner `
      --trials 12 --epochs 6 --seed 42 --split-seed 0 --train-samples 384 `
      --val-samples 192 --test-samples 256 --output "artifacts/mnist_cuda_${pruner}"
    if ($LASTEXITCODE -ne 0) { throw "MNIST Agent failed for $pruner" }
}
```

`report.json` 的 `search` 段包含各状态的试验数、实际完成的训练轮数和搜索墙钟时间。剪枝详情和部分验证曲线记录在对应的试验结果及 `events.jsonl` 中。外层重训和测试的用时单独记录。

## 对比开启和关闭 Pruner

`compare_automl_pruner.py` 在 CUDA 上使用各数据集已有的模型。用 `--dataset mnist|car|donkeycar` 选择数据集，用 `--pruner none|median|both` 选择关闭剪枝、启用 Median 或依次运行两组。两组使用相同的数据划分、随机候选顺序和预算，都在每轮完成后执行一次完整的内层验证。

以下命令从 `agent` 工作树根目录运行小样本对照。

```powershell
python demos/compare_automl_pruner.py --dataset mnist --pruner both `
  --data 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\code\tests\testdata\MNIST_data\mnist.pkl' `
  --train-samples 384 --val-samples 192 --test-samples 256

python demos/compare_automl_pruner.py --dataset car --pruner both `
  --data-dir 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data' `
  --max-samples 48 --image-width 32 --image-height 32 --refit-epochs 1

python demos/compare_automl_pruner.py --dataset donkeycar --pruner both `
  --data-dir 'D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data' `
  --max-samples 48 --image-width 32 --image-height 32 --refit-epochs 1
```

终端和输出目录中的 `comparison.json` 汇总搜索和最终重训的已完成 epoch 数、各阶段耗时及合计，另列整个运行的墙钟用时。搜索用时包含验证，重训用时包含外层测试。未完成的 epoch 计入耗时。比较搜索轮数时，查看两组是否都达到 `--trials` 上限，报告也会列出尝试数和停止原因。默认搜索 12 个候选、每个最多 6 个 epoch，可通过 `--trials` 和 `--epochs` 调整。省略样本限制时使用对应入口的默认数据规模。

如果 Windows 用户临时目录或 CuPy 缓存不可写，可在当前 PowerShell 会话切换到工作树内的目录后再运行。

```powershell
$env:TEMP = Join-Path $PWD '.pytest_cache\cuda-temp'
$env:TMP = $env:TEMP
$env:CUPY_CACHE_DIR = Join-Path $env:TEMP 'cupy'
New-Item -ItemType Directory -Path $env:TEMP, $env:CUPY_CACHE_DIR -Force | Out-Null
```

## 车辆行为克隆

数据目录直接包含 `driving_log.csv` 和 `IMG/`。CSV 用 `center`、`left`、`right` 列引用三路摄像头图像。图片路径应相对数据目录，例如 `IMG/center_001.jpg`。CPU 转向示例需要 `steering` 标签。CUDA 四目标回归还需要 `throttle`、`brake` 和 `speed`。

如果项目的车辆 ZIP 内已经包含 `data/`，解压目标是工作树根目录。将示例中的 ZIP 路径替换为实际路径。已经解压的数据可直接指定给 `$car`。车辆和 DonkeyCar 的检查命令会读取标签、检查图像路径并汇总数据划分，图像像素在实际训练时读取。

```powershell
Expand-Archive -LiteralPath 'D:/datasets/car_behavioral_cloning_data.zip' -DestinationPath .
$car = 'data'
python demos/prepare_automl_data.py car --data-dir $car
python demos/prepare_automl_data.py car --data-dir $car --telemetry
```

CPU 入口使用验证转向 MSE 选参。

```powershell
python demos/automl_car_agent.py --data-dir $car --device cpu --strategy local `
  --trials 8 --epochs 1 --image-width 32 --image-height 16 --max-samples 120 `
  --output artifacts/car_cpu_local
```

ResNet18 入口默认从三路图像学习转向、油门、刹车和速度，用中心摄像头的验证转向 MSE 选参。外层测试也用中心图像，并报告各目标的误差和始终预测零转向的 MSE。用 `--selection normalized-mse` 可以复跑以三路图像和四项标准化验证 MSE 选参的旧协议。

`--augment` 在搜索和重训时随机水平翻转、平移和调整亮度。翻转反转原始转向角，平移按位移方向修正转向角，调整后再应用训练集的标准化。验证和测试图像沿用常规预处理。`--turn-weight 3 --turn-threshold 0.10` 对绝对转向值至少为 0.10 的中心样本赋予 3 倍权重。`--refit-validate-every 5` 每 5 轮比较内层验证分数并保存最佳检查点，最终用保存的权重评估外层留出集。此模式重训期间保留内层验证集。省略此选项时使用完整开发集重训并保存最后一轮。

```powershell
$car = 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data'
$run = Join-Path ([IO.Path]::GetTempPath()) "enneuro-car-$([guid]::NewGuid())"
$env:CUPY_CACHE_DIR = Join-Path ([IO.Path]::GetTempPath()) 'enneuro-cupy-cache'
$env:CUDA_VISIBLE_DEVICES = '-1'
python -X utf8 -u demos/automl_car_cuda.py --data-dir $car --device cpu `
  --trials 1 --epochs 1 --refit-epochs 2 --refit-validate-every 1 --max-samples 36 --batch-sizes 4 `
  --lr-min 3e-5 --lr-max 6e-5 --optimizers adam --augment --turn-weight 3 --budget-minutes 3 --export-npz `
  --log-file (Join-Path $run 'training.log') --output (Join-Path $run 'results')
Get-Content (Join-Path $run 'training.log') -Tail 10
```

正式训练用 `--device cuda`，去掉 `--max-samples`，并使用新输出目录。如果当前 PowerShell 会话隐藏了 GPU，先执行 `Remove-Item Env:CUDA_VISIBLE_DEVICES`。训练日志包含数据划分、选参指标、逐批进度、训练损失和测试分数。

`--model pilotnet` 使用保留空间位置的轻量卷积模型。`--steering-only` 可将该模型或 ResNet18 改为单转向输出。`--refit-lr-patience` 和 `--refit-early-stop-patience` 按验证次数计算，需启用 `--refit-validate-every`。前者在验证停滞后将学习率减半，最低为初始值的 5%。后者停止终训并恢复最低验证误差的权重。验证曲线记录每次评估使用的学习率。

下面用 PowerShell 对 PilotNet、Critic 和 Pruner 做小样本验证。

```powershell
$car = 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data'
$run = Join-Path ([IO.Path]::GetTempPath()) "enneuro-pilotnet-$([guid]::NewGuid())"
python -X utf8 -u demos/automl_car_cuda.py --data-dir $car --output $run --device cpu `
  --model pilotnet --steering-only --augment --turn-weight 3 --max-samples 36 --batch-sizes 4 `
  --lr-min 3e-5 --lr-max 6e-5 --optimizers adam --trials 2 --epochs 4 --budget-minutes 3 `
  --critic --pruner median --pruner-startup-trials 1 --pruner-min-trials 1 `
  --refit-epochs 5 --refit-validate-every 1 --refit-lr-patience 1 --refit-early-stop-patience 2
```

`--model paddle` 使用 EnNeuro 原生实现的单转向模型，包含五层卷积、ELU、Dropout 和四层全连接。输入裁剪道路区域、缩放到 200×66、转为 YUV 并归一化到 `[-1, 1]`。导出的 NPZ 会记录预处理方式，模拟器加载时自动应用。训练、导出和推理依赖 EnNeuro，无需安装 Paddle。 [网络结构](https://github.com/jm12138/car-behavioral-cloning-paddle/blob/main/car/model.py) · [参考预处理](https://github.com/jm12138/car-behavioral-cloning-paddle/blob/main/car/utils.py)

以下 PowerShell 命令完成优先候选的快速搜索、终训、导出及单帧推理。

```powershell
$car = 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data'
$run = Join-Path ([IO.Path]::GetTempPath()) "enneuro-car-reference-$([guid]::NewGuid())"
python -X utf8 -u demos/automl_car_cuda.py --data-dir $car --output $run --device cpu `
  --model paddle --augment --turn-weight 3 --max-samples 36 --batch-sizes 4 `
  --lr-min 3e-5 --lr-max 6e-5 --optimizers adam --trials 2 --epochs 4 --budget-minutes 3 `
  --critic --pruner median --pruner-startup-trials 1 --pruner-min-trials 1 `
  --refit-epochs 4 --refit-validate-every 1 --refit-lr-patience 1 --refit-early-stop-patience 2
$image = Get-ChildItem (Join-Path $car 'IMG') -Filter 'center*.jpg' |
    Select-Object -First 1 -ExpandProperty FullName
python -X utf8 demos/drive_car_simulator.py (Join-Path $run 'best_model.npz') --device cpu --check-image $image
```

Ubuntu 的 `demos/run_car_training_study.py` 比较参考架构单转向、ResNet18 四目标、PilotNet 单转向和 PilotNet 四目标。各组使用相同的时序划分、中心转向评估及终训策略，维护各自的 `training.log`、`report.json`、`events.jsonl`、`critic_history.jsonl` 和 `best_model.npz`。GPU 和算子专家参与各组搜索，基准专家为同协议的 ResNet18 提供历史配置。各组启用 Critic 复跑及中位数剪枝，终训最多 100 轮，每 2 轮验证一次，3 次验证无显著改善后降低学习率，10 次后早停并恢复最佳权重。

指定 `--parallel` 后，参考架构先在 GPU-2 启动，ResNet18 在显存充足时并行启动。两组结束后再运行两组 PilotNet。两路各限制 CuPy 显存池为 2,048 MiB。第二路启动需连续两次测得空余显存至少 14,336 MiB 和利用率不高于 65%。抢占时，第二路在低于 10,240 MiB 时优先暂停，第一路的暂停线为 8,192 MiB。一次显存不足后等 300 秒再检查，暂停后保留已完成的搜索试验。

### ResNet34 迁移训练

用 `demos/prepare_car_resnet34.py` 把公开的 TorchVision ImageNet 权重转成原生 NPZ。转换会核对两侧的前向输出。`--model pretrained --init-model` 从初始化包读取结构、权重和输入预处理，供 Agent 的每次试验和终训重新加载。ResNet34 冻结 stem 及前三个残差阶段，包括其 BatchNorm 统计量，训练第四阶段和单转向头。TorchVision 仅用于一次性转换。 [官方权重说明](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet34.html)

在工作树根目录运行以下 PowerShell 命令。已有初始化 NPZ 时可从训练命令开始。`--train-stride 6` 对训练集按驾驶记录抽样，各记录的摄像头图像一起保留，验证和测试保持完整。以下 `--max-samples 36` 用于端到端验证，正式训练可去掉。

```powershell
$car = 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data'
$run = Join-Path ([IO.Path]::GetTempPath()) "enneuro-transfer-$([guid]::NewGuid())"
New-Item -ItemType Directory -Path $run | Out-Null
$weights = Join-Path $run 'resnet34-b627a593.pth'
$init = Join-Path $run 'imagenet-initializer.npz'
Invoke-WebRequest 'https://download.pytorch.org/models/resnet34-b627a593.pth' -OutFile $weights
python -X utf8 demos/prepare_car_resnet34.py --weights $weights --output $init
python -X utf8 -u demos/automl_car_cuda.py --data-dir $car --output (Join-Path $run 'results') `
  --model pretrained --init-model $init --steering-only --device cpu --max-samples 36 `
  --augment --turn-weight 3 --batch-sizes 4 --optimizers adam --lr-min 8e-5 --lr-max 1e-4 `
  --trials 1 --epochs 1 --refit-epochs 1 --refit-validate-every 1 --budget-minutes 3
$image = Get-ChildItem (Join-Path $car 'IMG') -Filter 'center*.jpg' |
    Select-Object -First 1 -ExpandProperty FullName
python -X utf8 demos/drive_car_simulator.py (Join-Path $run 'results/best_model.npz') --device cuda --check-image $image
```

Ubuntu 定时任务每 30 分钟调用 `demos/launch_car_automl_when_idle.py` 检查 GPU-0 和 GPU-2，执行时间为每小时第 00 和 30 分钟。发现可用卡后等 2 秒，对同一张卡复核一次。两次读数均需满足显存已用量最多 1,024 MiB、空余至少 8,192 MiB、利用率不高于 5%。`--check-only` 执行本轮检查并显示读数。成功完成一次训练后，同一任务输出目录会跳过后续训练。当前部署的 cron 日志位于 `artifacts/automl_car_scheduled/watcher.log`，单次训练日志与模型分别位于 `run-*/training.log` 和 `run-*/results/`。

宿主机上的任务使用 CUDA 13.0 的 `CUDA_PATH` 和 `LD_LIBRARY_PATH`，从 `crontab -l` 可查看实际路径和参数。当前使用 Matérn-5/2 贝叶斯搜索和中位数剪枝，搜索预算 480 分钟，每组 8 轮，最多 24 组。学习率在 `3e-5` 到 `2e-3` 间按对数采样，批大小为 16 或 32，优化器为 Adam、MomentumSGD 或 SGD。重训运行 100 轮，每 5 轮验证并保留分数最好的检查点。

Windows 模拟器可以直接加载 `best_model.npz`。模型包内含输入尺寸、输出顺序、反标准化参数和所选轮次。本工作树默认加载 2026 年 12 月 5 日开始训练的 ResNet18，使用该次重训中验证分数最低的第 50 轮权重。可通过位置参数指定其他 `.npz` 文件，或传入配有同名 `.config.json` 的 `.bin` 文件。

先用一张外层留出集的中心摄像头帧验证权重和 WebSocket 接口，再启动驾驶服务。替换 `$dataDir` 可选择其他车辆数据目录，`$image` 应指向其中实际存在的中心摄像头帧。

```powershell
$repo = 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent'
$dataDir = 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data\data_merged'
$checkpoint = Join-Path $repo 'artifacts\automl-car-scheduled\resnet18-run-20261205-225110-859029\results\best_model.npz'
$image = Join-Path $dataDir 'IMG\center_2026_12_02_13_28_05_899.jpg'
python -X utf8 (Join-Path $repo 'demos\check_car_simulator.py') $checkpoint $image 50
if ($LASTEXITCODE -eq 0) {
    python -X utf8 (Join-Path $repo 'demos\drive_car_simulator.py')
}
```

服务开始监听 `127.0.0.1:4567` 后，在 Udacity 模拟器中选择 **Autonomous Mode**。驾驶服务使用模型的中心相机转向预测，并通过车速和转向计算油门。使用本机 RTX 4060 时，可激活已安装 CuPy 的 `EnNeuro` 环境，将缓存设为 `$env:CUPY_CACHE_DIR = Join-Path ([IO.Path]::GetTempPath()) 'enneuro-simulator-cupy'`，并在两条 Python 命令末尾追加 `--device cuda`。

RTX 3090 训练的单输出 Paddle 风格模型也可由同一服务加载。模型包指定 `200×66` 道路裁剪和 YUV 预处理，重训在第 24 轮早停并导出第 4 轮。沿用上面的 `$repo` 和 `$image`，停止正在监听 `4567` 的服务后，用以下命令切换到该权重。

```powershell
$checkpoint = Join-Path $repo 'artifacts\automl-car-scheduled\paddle-run-20261206-155843-771669\results\best_model.npz'
python -X utf8 (Join-Path $repo 'demos\check_car_simulator.py') $checkpoint $image 4
python -X utf8 (Join-Path $repo 'demos\drive_car_simulator.py') $checkpoint
```

**整图通过**。用户在 Udacity 模拟器中实测，使用增强湖区数据的 Paddle Lake 模型第 3 轮权重完整通过整张地图。 [实测记录](../artifacts/automl-car-scheduled/paddle-lake-track-run-20261207-232438-645672/simulator_full_map_passed.md)

**整图通过，容易压线**。用户在 Udacity 模拟器中实测，使用原 `data_merged` 数据集迁移训练的 ResNet34 第 2 轮权重完整通过整张地图，行驶时容易压线。 [实测记录](../artifacts/automl-car-scheduled/resnet34-transfer-run-20261207-232838-853943/simulator_full_map_passed.md)

**分叉后出界**。用户在 Udacity 模拟器中实测，使用增强湖区数据训练的 ResNet18 第 8 轮权重经过分叉后出界。 [实测记录](../artifacts/automl-car-scheduled/resnet18/run-20261208-131051-106505/simulator_out_of_bounds.md)

**整图通过，发生撞墙和踩线**。用户在 Udacity 模拟器中实测，使用增强湖区数据迁移训练的 ResNet34 第 4 轮权重完整通过整张地图，期间发生撞墙和踩线。 [实测记录](../artifacts/automl-car-scheduled/resnet34/run-20261208-114144-210711/simulator_full_map_passed.md)

### 在模拟器窗口观察实时转向热力图

在 PowerShell 中运行下面的命令，即可从指定目录启动模拟器和第 8 轮的湖区 ResNet18。已有的模拟器窗口可直接复用。Unity 启动配置中勾选 **Windowed**，点击 **Play!**，选择湖区赛道和 **Autonomous Mode**。将游戏窗口切到前台。

```powershell
conda activate EnNeuro
Set-Location 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent'
.\demos\start_car_heatmap.ps1 -SimulatorDir 'D:\Undergraduate\WZH\EnNeuro\simulator-windows-64' -Model ResNet18
```

右上角显示模型实际收到的**中心相机帧**，亮区表示 Grad-CAM 对所选转向方向给出的正向贡献。下方显示该帧的编号、解释方向、实际归一化转向指令、车速和从提交相机帧到完成热图计算的延迟。Unity 主视图可以使用车外追随视角，热图始终贴在生成它的中心相机原帧上。每帧颜色独立归一化。Paddle 的道路裁剪范围之外保留原图。

默认解释该帧指令的方向。精确零转向或所选方向的热图全零时会显示原图并标注。可用 `-Direction left` 或 `-Direction right` 固定解释一个方向，例如在分叉前持续观察左转证据。`-View full` 将叠加图在模拟器客户区内等比放大，仍可用鼠标和键盘操作游戏。切换到其他程序时显示层自动隐藏。

切换模型前，在驾驶服务的 PowerShell 中按 **Ctrl+C**。下例选用第 4 轮 ResNet34 并以全窗观察；将 `-Model` 改为 `Paddle` 即可观察第 3 轮 Paddle Lake。

```powershell
.\demos\start_car_heatmap.ps1 -SimulatorDir 'D:\Undergraduate\WZH\EnNeuro\simulator-windows-64' -Model ResNet34 -View full
```

驾驶默认用 GPU，Grad-CAM 用独立 CPU 进程，每秒最多更新 4 张。驾驶服务先发送转向和油门，热图进程空闲时再取最新的一帧。可用 `-Fps 2` 降低刷新率，也可用 `-HeatmapDevice cuda` 让热图和驾驶共享 GPU。直接运行自选权重时，在 `demos/drive_car_simulator.py` 的原命令上加 `--heatmap`，对应参数为 `--heatmap-view`、`--heatmap-direction`、`--heatmap-fps` 和 `--heatmap-device`。

[实际 Unity 游戏窗口截图](../artifacts/live_car_heatmap/unity_lake_live.jpg)

用已录制的中心相机序列可以独立复测 WebSocket 驾驶指令和热图。脚本比较同一批帧在热图开关前后的转向、油门和往返延迟，并用同帧直接计算的 Grad-CAM 核对异步生成图的方向和像素。下面使用湖区数据的分叉段，结果写入 `artifacts/live_car_heatmap/verification`。

```powershell
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6'
$env:PATH = "$env:CUDA_PATH\bin;" + $env:PATH
$env:CUPY_CACHE_DIR = Join-Path $env:TEMP 'eneuro-cupy-live-preview'
python demos/verify_live_car_heatmap.py --model 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\artifacts\automl-car-scheduled\resnet18\run-20261208-131051-106505\results\best_model.npz' --data-dir 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data\data_merged_lake_track_20261206' --start-row 11946 --frames 48 --device cuda --heatmap-device cpu
```

## 历史 DonkeyCar 转向数据

将历史数据的 JPEG 放在同一个目录中，文件名用 `数字ID_转向角.jpg`，例如 `42_-0.15.jpg`。至少需要三个不同的有效 ID。训练、验证和测试按 ID 顺序划分，相同 ID 的图像进入同一分区。启动脚本训练单输出 ResNet18，并用验证转向 MSE 选参。

```powershell
$donkey = 'D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data'
python demos/prepare_automl_data.py donkeycar --data-dir $donkey
python -u demos/automl_donkeycar_cuda.py --data-dir $donkey --strategy local `
  --trials 8 --budget-minutes 120 --epochs 1 --refit-epochs 1 `
  --output artifacts/donkeycar_cuda_local
```

要把车辆或 DonkeyCar 命令保存成批量启动脚本，可复用 MNIST 示例的循环，将循环内的命令换成相应入口。用 `--data-dir $Data` 接收目录参数，将 `$strategy` 传给 `--strategy`，并让输出目录包含策略名。接入其他数据格式时，可参照 [执行器接口](automl_agent_api.md#接入新数据集或模型) 将数据加载、训练和验证封装成一次试验。

## 预算与结果

- 每个命令只运行所选策略。比较策略时使用同一个入口，固定数据、种子、试验数和训练轮数。CPU 多次评估可加 `--runs`，每次使用连续的训练种子，并和固定超参数基线配对。
- 进化搜索的前 6 次尝试用于初始化种群，下一代至少需要 2 个成功父代。BO 需要先完成 5 个成功试验。CPU 的默认试验数只够初始化，选择这两种策略时应显式提高 `--trials`。CUDA 还需预留足够的搜索时间。
- CUDA 的 `--budget-minutes` 只计搜索，`--trials` 可额外限制尝试次数。到期前没有完成验证的试验不参与排名。最终重训和外层测试单独计时。CUDA 的 `--output` 必须是新目录，或者省略该选项使用带时间戳的默认路径。
- `report.json` 中的 `strategy`、`best_config` 和 `best_result` 分别记录所选策略、最优配置和验证结果。贝叶斯优化的 `report.json` 和 CPU 入口的 `evaluation.json` 还会在顶层记录 `gp_kernel`。`events.jsonl` 保存逐步事件。CPU 入口的 `evaluation.json` 记录各运行种子的外层测试结果，按 `random_search`、`local_search`、`evolutionary_search` 或 `beyesian_search` 区分策略，并用 `fixed_baseline` 标记固定基线。
- `anytime.svg` 显示截至每个预算点的最佳验证目标，横轴是 CPU 的尝试次数或 CUDA 的搜索用时。CUDA 最终重训成功后还会保存 `best_checkpoint.bin`。

原有实验配置与评估细节见 [基础 AutoML 调参实验说明](automl_basic_agent.md)。
