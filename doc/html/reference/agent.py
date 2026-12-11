"""Chinese examples for the Agent API. Each entry expands to a standalone snippet."""

ENTRIES = {}


def _add(name, usage, *parts):
    ENTRIES["eneuro.agent." + name] = (usage, "\n".join(part.strip() for part in parts))


_CONFIG = 'config = {"lr": 0.001, "batch_size": 16, "optimizer": "adam"}'
_SPACE = """from eneuro.agent import SearchSpace

space = SearchSpace(lr=(1e-4, 0.01), batch_size=(16, 32), optimizer=("sgd", "adam"))"""
_SEARCH = """from eneuro.agent import AutoMLAgent, SyntheticObjectiveExecutor

report = AutoMLAgent(SyntheticObjectiveExecutor(), n_trials=4, seed=7).run()"""

_add("SearchSpace", "用正数区间指定学习率上下界，用非空元组列出批大小和优化器。学习率在对数尺度上均匀采样。",
     _SPACE, "print(space.lr, space.optimizer)")
_add("SearchSpace.sample", "传入 NumPy 随机数生成器，返回包含 lr、batch_size、optimizer 的候选字典。复用生成器即可连续抽样。",
     "import numpy as np", _SPACE, "rng = np.random.default_rng(7)\nprint(space.sample(rng))")
_add("SearchSpace.contains", "检查配置的三个键、数值范围和候选类型。可在复用历史配置前调用。",
     _SPACE, _CONFIG, "assert space.contains(config)")
_add("SEARCH_STRATEGIES", "查询 create_search 接受的策略名，可直接用作命令行选项。",
     """import argparse
from eneuro.agent import SEARCH_STRATEGIES

parser = argparse.ArgumentParser()
parser.add_argument("--strategy", choices=SEARCH_STRATEGIES, default="random")
print(parser.parse_args(["--strategy", "local"]))""")
_add("GP_KERNELS", "查询贝叶斯搜索支持的高斯过程核名称，传给 gp_kernel 前可先校验。",
     'from eneuro.agent import GP_KERNELS\n\nassert "matern32" in GP_KERNELS\nprint(GP_KERNELS)')
_add("DEFAULT_GP_KERNEL", "读取贝叶斯搜索的默认核名称，用于记录实验参数或显式复用默认值。",
     """from eneuro.agent import DEFAULT_GP_KERNEL, SyntheticObjectiveExecutor, create_search

agent = create_search("beyesian", SyntheticObjectiveExecutor(), gp_kernel=DEFAULT_GP_KERNEL)
print(agent.gp_kernel)""")
_add("create_search", "按策略名创建搜索器，调用 run 后读取验证目标最小的配置。当前版本中贝叶斯搜索的策略名拼写为 beyesian。",
     "from eneuro.agent import MNISTExecutor, create_search", _SPACE,
     """agent = create_search("beyesian", MNISTExecutor(), space, n_trials=8, seed=7)
print(agent.run().best_config)""")

# Each strategy exposes the same step-by-step interface, including the two aliases.
_STRATEGIES = {
    "AutoMLAgent": "逐次随机采样并调用执行器，按最小验证目标选择配置。与 SequentialRandomSearch 指向同一个类。",
    "SequentialRandomSearch": "从搜索空间逐次随机采样。传入固定 seed 可复现候选序列。",
    "SequentialRandomSearcher": "SequentialRandomSearch 的兼容名称。用 n_trials 控制尝试总数，失败的配置也计入预算。",
    "LocalSearch": "先随机探索，再围绕当前最优配置调整一项超参数。适合在较小预算内细调。",
    "EvolutionarySearch": "每六次尝试为一代，从上一代的优秀配置中选择父代并交叉、变异。设置超过六次试验可进入下一代。",
    "BayesianOptimizationSearch": "先收集五个成功试验，再用高斯过程和期望改进选择候选。可用 gp_kernel 指定核函数。",
}
for name, usage in _STRATEGIES.items():
    options = ', gp_kernel="matern32"' if name == "BayesianOptimizationSearch" else ""
    setup = f"""from eneuro.agent import {name}, SyntheticObjectiveExecutor

task = SyntheticObjectiveExecutor()
agent = {name}(task, n_trials=8, seed=7{options})"""
    choose = "config = agent.decide()"
    execute = "trial = agent.execute(config)"
    feedback = "agent.feedback(config, trial)"
    _add(name, usage, setup, "report = agent.run()\nprint(report.best_config)")
    _add(name + ".run", "串行执行观察、决策、评估和反馈，返回 SearchResult。n_trials 为 None 时须传入 should_stop 停止条件。",
         setup, "report = agent.run(should_stop=lambda: len(agent.trials) >= 6)\nprint(len(report.trials))")
    _add(name + ".observe", "读取已记录的试验数和当前最优目标，同时追加一条 observe 事件。首次观察的 best_objective 为 None。",
         setup, "print(agent.observe())")
    _add(name + ".decide", "生成并登记下一组候选超参数。手动驱动搜索时，将返回的配置交给 execute。",
         setup, choose, "print(config)")
    _add(name + ".execute", "对候选配置执行一次评估，返回 TrialResult。调用 feedback 后该结果才进入搜索历史。",
         setup, choose, execute, "print(trial.status, trial.objective)")
    _add(name + ".feedback", "将配置和结果一起写入试验历史，供后续决策和汇总使用。每次评估提交一次。",
         setup, choose, execute, feedback, 'print(agent.trials[0]["result"])')
    _add(name + ".result", "汇总当前已反馈的试验。尚无成功结果时，best_config 和 best_result 均为 None。",
         setup, choose, execute, feedback, "print(agent.result().best_config)")
    _add(name + ".restore_trials", "在新实例上按顺序回放历史，恢复随机状态和已试配置。保持策略、种子和空间一致，n_trials 表示恢复后的总预算。",
         setup, f"""previous = {name}(task, n_trials=3, seed=7{options}).run()
agent.restore_trials(previous.trials)
print(len(agent.run().trials))  # 8""")

_TRIAL = """from eneuro.agent import TrialResult

accuracy = 0.92
trial = TrialResult(objective=1 - accuracy, metrics={"accuracy": accuracy})"""
_add("TrialResult", "封装一次配置的评估结果。搜索器最小化 objective，因此可将准确率转换为错误率，并在 metrics 里保留原始指标。",
     _TRIAL, "print(trial.status, trial.objective)")
_add("TrialResult.to_dict", "把试验结果转成字典。无穷大和 NaN 目标会转为 None，便于写入 JSON。",
     """from eneuro.agent import TrialResult

trial = TrialResult(float("inf"), status="failed", error="loss overflow")
print(trial.to_dict())""")
_add("SearchResult", "通过 run 获取本次搜索的试验列表、事件、种子和最优结果。使用最优配置前先确认存在成功试验。",
     "from eneuro.agent import SearchResult", _SEARCH,
     """result: SearchResult = report
if result.best_result is not None:
    print(result.best_config, result.best_result.objective)""")
_add("SearchResult.to_dict", "把事件与最优结果展开成字典，可用于序列化或进一步分析。",
     "import json", _SEARCH, "print(json.dumps(report.to_dict(), ensure_ascii=False))")
_EXECUTOR = """from eneuro.agent import Executor, SyntheticObjectiveExecutor

task: Executor = SyntheticObjectiveExecutor(target_lr=0.001)"""
_add("Executor", "自定义执行器需提供 execute(config)，返回 TrialResult 或包含 objective 的字典。可以用此协议标注内置执行器。",
     _EXECUTOR, _CONFIG, "print(task.execute(config))")
_add("Executor.execute", "接收一组超参数并返回单次评估。自定义任务可将模型训练和验证放在此方法中。",
     """from eneuro.agent import Executor, TrialResult

class BatchCost:
    def execute(self, config):
        return TrialResult(abs(config["batch_size"] - 32))

task: Executor = BatchCost()""", _CONFIG, "print(task.execute(config).objective)")
_PROGRESS = """from eneuro.agent import ProgressExecutor, TrialResult

class CurveTask:
    epochs = 3

    def execute(self, config):
        return self.execute_with_progress(config, lambda epoch, value: False)

    def execute_with_progress(self, config, report_progress):
        for epoch in range(1, self.epochs + 1):
            error = abs(config["lr"] - 0.01) + 1 / epoch
            if report_progress(epoch, error) and epoch < self.epochs:
                return TrialResult(float("inf"), status="pruned")
        return TrialResult(error)

task: ProgressExecutor = CurveTask()"""
_add("ProgressExecutor", "支持按轮剪枝的执行器需声明正整数 epochs，并实现 execute 和 execute_with_progress。轮号从 1 开始。",
     _PROGRESS, _CONFIG, "print(task.execute(config))")
_add("ProgressExecutor.execute", "按基本执行器协议运行完整试验，在这个入口中可使用始终继续的进度回调。",
     _PROGRESS, _CONFIG, "print(task.execute(config).objective)")
_add("ProgressExecutor.execute_with_progress", "每轮验证后上报轮号与最小化目标。回调返回 True 时，在下一轮开始前结束试验并标记 pruned。",
     _PROGRESS, _CONFIG,
     "result = task.execute_with_progress(config, lambda epoch, error: error > 0.9)\nprint(result.status)")
_PRUNER = """from eneuro.agent import MedianPruner

pruner = MedianPruner(startup_trials=2, warmup_epochs=1, min_trials=2)"""
_add("MedianPruner", "将当前试验迄今最好的目标与同轮历史中位数比较。传给搜索器的 pruner 参数时，执行器须支持按轮上报。",
     "from eneuro.agent import AutoMLAgent", _PRUNER, _PROGRESS,
     "report = AutoMLAgent(task, n_trials=5, pruner=pruner).run()\nprint(report.pruner)")
_add("MedianPruner.to_dict", "返回包含策略名称、启动试验数、预热轮数、检查间隔和最少参考数量的字典。",
     _PRUNER, "print(pruner.to_dict())")
_add("MedianPruner.evaluate", "用字符串轮号保存曲线。当前最佳值高于同轮中位数时返回剪枝详情，继续训练时返回 None。末轮跳过剪枝。",
     _PRUNER, """current = {"1": 0.6, "2": 0.5}
completed = [{"2": 0.2}, {"2": 0.4}]
print(pruner.evaluate(2, 4, current, completed))""")
_add("pruner.resolve_pruner", "把 median、none 或已有的 MedianPruner 统一转换为策略对象或 None。",
     'from eneuro.agent.pruner import resolve_pruner\n\nprint(resolve_pruner("median"))')
_add("pruner.pruning_epochs", "检查执行器的按轮回调能力，并返回正整数轮数。不符合协议时抛出 ValueError。",
     "from eneuro.agent.pruner import pruning_epochs", _PROGRESS, "print(pruning_epochs(task))")

_SYNTHETIC = """from eneuro.agent import SyntheticObjectiveExecutor

task = SyntheticObjectiveExecutor(target_lr=0.001, target_batch_size=16)"""
_add("SyntheticObjectiveExecutor", "构造具有已知最优配置的合成目标，用来调试搜索与日志。noise 为零时，同一配置的得分固定。",
     _SYNTHETIC, _CONFIG, "print(task.execute(config).objective)  # 0.0")
_add("SyntheticObjectiveExecutor.execute", "按学习率、批大小和优化器与目标配置的距离计算损失，越小越接近目标。",
     _SYNTHETIC, _CONFIG, 'print(task.execute({**config, "batch_size": 32}).metrics)')
_MNIST = """from eneuro.agent import MNISTExecutor, make_tiny_mnist

x, y = make_tiny_mnist(seed=7, samples=120)
task = MNISTExecutor(x[:100], y[:100], x_test=x[100:], y_test=y[100:], epochs=2)"""
_add("make_tiny_mnist", "为每类随机原型加入噪声，生成 float32 特征矩阵和 int64 标签。默认每个样本有 784 个特征，适合离线调试。",
     "from eneuro.agent import make_tiny_mnist\n\nx, y = make_tiny_mnist(seed=7, samples=120)\nprint(x.shape, y.shape)")
_add("MNISTExecutor", "使用 NumPy 训练线性 softmax 分类器。省略验证集时取训练输入的末尾约 20% 验证，inner_folds 大于 1 时改用固定折交叉验证。",
     _MNIST, "print(task.x_train.shape, task.x_val.shape)")
for method in ("execute", "fit"):
    _add("MNISTExecutor." + method, "用给定配置训练并返回验证错误率和准确率。fit 与 execute 等价，可选优化器为 sgd 和 adam。",
         _MNIST, _CONFIG, f"result = task.{method}(config)\nprint(result.objective, result.metrics)")
_add("MNISTExecutor.evaluate_final", "配置选定后，用训练集和验证集合并重训，再对初始化时提供的独立测试集评分。",
     "from eneuro.agent import AutoMLAgent", _MNIST,
     """best = AutoMLAgent(task, n_trials=3, seed=7).run().best_config
if best is not None:
    print(task.evaluate_final(best)["test_accuracy"])""")

_EVENT = """from eneuro.agent import AgentEvent

event = AgentEvent(index=0, event="observe", trial_id=0, payload={"completed_trials": 0})"""
_add("AgentEvent", "记录搜索循环中的一次操作。index 是事件序号，trial_id 关联试验，payload 保存本次操作的具体数据。",
     _EVENT, "print(event.event, event.payload)")
_add("AgentEvent.to_dict", "将搜索事件展开为包含 index、event、trial_id 和 payload 的字典。",
     _EVENT, "print(event.to_dict())")
for name in ("EventLogger", "JSONReporter"):
    logger = f"from eneuro.agent import {name}\n\nlogger = {name}()"
    emit = 'event = logger.emit("epoch_end", trial_id=0, epoch=1, objective=0.2)'
    _add(name, "在内存中按顺序记录搜索事件，按需写出 JSON 报告与 JSONL 事件流。JSONReporter 是 EventLogger 的别名。",
         logger, emit, "print(len(logger.events))")
    _add(name + ".emit", "按当前列表长度分配事件序号，返回新建的 AgentEvent。额外关键字参数保存在 payload 中。",
         logger, emit, "print(event.index, event.payload)")
    _add(name + ".write_json", "将 SearchResult 或字典写到指定文件，自动创建父目录，返回输出路径。",
         _SEARCH, logger, 'print(logger.write_json("runs/demo/report.json", report))')
    _add(name + ".write_jsonl", "逐行写出事件并返回文件路径。默认使用当前记录器的事件，也可显式传入事件序列。重复写同一路径会覆盖文件。",
         logger, emit, 'print(logger.write_jsonl("runs/demo/events.jsonl"))')
    _add(name + ".write_report", "将同一份搜索结果写入目录下的 report.json 和 events.jsonl，返回这两个文件的路径。",
         _SEARCH, logger, 'print(logger.write_report("runs/demo", report))')

_MESSAGE = """from eneuro.agent import ExperimentEvent

message = {
    "source": "trainer", "type": "completed",
    "object": {"experiment_id": "run-07"}, "summary": "训练完成",
}
event = ExperimentEvent.from_dict(message)"""
_add("ExperimentEvent", "描述外部实验发来的触发消息。直接构造时传入唯一标识、来源、事件类型、实验对象、摘要和产物路径映射。",
     """from eneuro.agent import ExperimentEvent

event = ExperimentEvent(
    "run-07-end", "trainer", "completed", {"experiment_id": "run-07"},
    "训练完成", {"benchmark": "runs/demo/report.json"},
)
print(event.experiment_id)""")
_add("ExperimentEvent.experiment_id", "从 subject 中读取实验标识，用于把消息路由到对应实验。", _MESSAGE, "print(event.experiment_id)")
_add("ExperimentEvent.from_dict", "校验外部消息，省略 event_id 时按消息内容生成标识。type 可取 started、anomaly、threshold、completed。",
     _MESSAGE, "print(event.event_id)")
_add("ExperimentEvent.to_dict", "将事件还原为可写入 JSON 的外部消息，使用 type 和 object 字段。",
     _MESSAGE, "print(event.to_dict())")
_PUBLISH = """inbox = "runs/demo/inbox.jsonl"
publish_event(inbox, event)"""
_add("publish_event", "把一条事件或消息字典追加到 UTF-8 JSONL 收件箱，返回文件路径。",
     "from eneuro.agent import publish_event", _MESSAGE, _PUBLISH, "print(inbox)")
_LISTENER = "from eneuro.agent import EventListener, publish_event"
_WATCH = 'listener = EventListener(inbox=inbox)'
_add("EventListener", "监听 JSON 状态快照或 JSONL 收件箱。实例在内存中保存读取位置和已成功处理的事件 ID。",
     _LISTENER, _MESSAGE, _PUBLISH, _WATCH, "print(listener.run_once(print))")
_add("EventListener.run_once", "轮询一次并依次调用处理函数，返回新处理的事件数。重复 ID 只在首次成功处理时计数。",
     _LISTENER, _MESSAGE, _PUBLISH, _WATCH, "print(listener.run_once(print))\nprint(listener.run_once(print))  # 0")
_add("EventListener.run", "立即轮询，然后按 interval_s 指定的秒数等待。传入 polls 可限制总轮询次数，返回累计处理数。",
     _LISTENER, _MESSAGE, _PUBLISH, _WATCH, "print(listener.run(print, interval_s=0.1, polls=2))")
_add("EventListener.errors", "查询解析快照和收件箱时累计的错误信息，返回字符串元组。",
     _LISTENER, _MESSAGE, _PUBLISH, _WATCH, "listener.run_once(print)\nprint(listener.errors)")

_CAR_PATH = r'data_dir = r"D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data\data"'
_DONKEY_PATH = r'data_dir = r"D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data"'
_ROWS = """from eneuro.agent import read_steering_rows

""" + _CAR_PATH + """
rows = read_steering_rows(data_dir, camera="center", max_samples=32)"""
_add("read_steering_rows", "传入含 driving_log.csv 和图像的目录，返回图像路径、来源行号及转向标签。可同时选择多路相机，左右图像分别加减 camera_correction。",
     _ROWS, 'print(rows[0]["image_path"], rows[0]["steering"])')
_add("SteeringDataset", "传入行记录和当前划分的索引，按需用 OpenCV 解码图像。image_size 按宽、高填写，取样返回 CHW 图像张量和目标张量。",
     "from eneuro.agent import SteeringDataset", _ROWS,
     "dataset = SteeringDataset(rows, range(len(rows)), image_size=(64, 32))\nx, y = dataset[0]\nprint(x.shape, y.shape)")
for name, size, description in (
    ("preprocess_camera_image", (64, 32), "将编码后的相机图像字节解码为 RGB，调整宽高并缩放到 [0, 1]，返回 CHW 格式的 float32 数组。"),
    ("preprocess_paddle_camera_image", (200, 66), "按原图高度比例裁取道路区域，调整尺寸，转为 YUV 并缩放到 [-1, 1]，用于 Paddle 车道回归模型。"),
    ("preprocess_imagenet_camera_image", (224, 224), "解码为 RGB 并按 ImageNet 各通道的均值、标准差归一化，输出 CHW 数组。"),
):
    _add("car_executor." + name, description, f"from eneuro.agent.car_executor import {name}", _ROWS,
         f'encoded = rows[0]["image_path"].read_bytes()\nimage = {name}(encoded, {size})\nprint(image.shape)')
_add("car_executor.TinySteeringRegressor", "构建一个将图像展平后接单输出全连接层的轻量回归模型。首次前向时从图像推断输入维度。",
     """import numpy as np
from eneuro.agent.car_executor import TinySteeringRegressor
from eneuro.base import Tensor

model = TinySteeringRegressor()
images = Tensor(np.zeros((2, 3, 32, 64), dtype=np.float32))
print(model(images).shape)  # (2, 1)""")

_CAR = """from eneuro.agent import CarBehavioralCloningExecutor

""" + _CAR_PATH + """
task = CarBehavioralCloningExecutor(data_dir, max_samples=32, epochs=2, device="cpu")"""
_DONKEY = """from eneuro.agent.donkeycar_executor import DonkeyCarSteeringExecutor

""" + _DONKEY_PATH + """
task = DonkeyCarSteeringExecutor(
    data_dir, max_samples=8, epochs=1, image_size=(48, 32), device="cpu",
)"""
_CUDA = """# 需要 CUDA 设备和兼容的 CuPy。这里用合成输入演示数据布局。
from eneuro.agent import make_tiny_mnist
from eneuro.agent.mnist_cuda_executor import CudaMNISTExecutor

x, y = make_tiny_mnist(samples=60)
x = x.reshape(-1, 1, 28, 28)
x = (x - x.min()) / (x.max() - x.min())
task = CudaMNISTExecutor(
    x[:40], y[:40], x[40:50], y[40:50], x[50:], y[50:], epochs=2, seed=7,
)"""
_CAR_CLASS = "CarBehavioralCloningExecutor"
_DONKEY_CLASS = "donkeycar_executor.DonkeyCarSteeringExecutor"
_CUDA_CLASS = "mnist_cuda_executor.CudaMNISTExecutor"
_add(_CAR_CLASS, "在 Car Behavioral Cloning 上运行回归试验。指定含 driving_log.csv 的目录，默认 tiny 模型预测转向角，同一驾驶记录的图像划入同一集合。",
     _CAR, "print(task.split_metadata())")
_add(_DONKEY_CLASS, "用单输出 ResNet18 回归 DonkeyCar 的转向角。目录中的 JPG 文件按“数字ID_转向角.jpg”命名，按 ID 顺序划分训练、验证、测试集。",
     _DONKEY, "print(task.split_metadata())")
_add(_CUDA_CLASS, "用 CuPy 和 CUDA 在 GPU 上训练 LeNet。传入三个非空数据划分，图像形状为 (N, 1, 28, 28)，标签形状为 (N,)。",
     _CUDA, "print(task.device_name)")
for name, setup in ((_CAR_CLASS, _CAR), (_DONKEY_CLASS, _DONKEY)):
    _add(name + ".selection_metric", "读取选择最优配置所用的回归指标名。验证结果中的对应字段以 val_ 开头。",
         setup, 'print("val_" + task.selection_metric)')
    _add(name + ".device_name", "读取当前训练设备名称。CUDA 模式会检查设备编号并缓存查询结果。",
         setup, "print(task.device_name)")
    _add(name + ".initialization", "查询初始化模型文件名及 SHA-256 摘要。使用随机初始化时该属性为 None。",
         setup, "print(task.initialization)")
    _add(name + ".split_metadata", "读取训练、验证和测试划分的样本数量与来源范围，检查分组边界。",
         setup, 'print(task.split_metadata()["validation"])')
    _add(name + ".target_normalization", "读取各目标在内层训练集上估计的均值和缩放系数。使用原始转向角回归时返回 None。",
         setup, "print(task.target_normalization())")
for name, setup, metric in ((_CAR_CLASS, _CAR, "验证回归误差"), (_DONKEY_CLASS, _DONKEY, "验证转向角均方误差"),
                            (_CUDA_CLASS, _CUDA, "验证分类错误率")):
    _add(name + ".verification_protocol", "导出执行器实际使用的数据指纹、模型、设备和评估设置，可交给 TrialCritic 核对。",
         setup, 'protocol = task.verification_protocol()\nprint(protocol["objective"], protocol["split_fingerprint"])')
    _add(name + ".execute", f"按配置训练并返回以{metric}为目标的 TrialResult。检查 status 后再使用分数，checkpoint 可指定保存路径。",
         setup, _CONFIG, "trial = task.execute(config)\nprint(trial.status, trial.objective, trial.error)")
    _add(name + ".execute_with_progress", f"把每轮的{metric}交给回调。返回 True 可提前结束，示例仅记录进度。",
         setup, _CONFIG, """curve = {}

def record(epoch, objective):
    curve[epoch] = objective
    return False

trial = task.execute_with_progress(config, record)
print(trial.status, curve)""")
    _add(name + ".evaluate_checkpoint", "在原验证集上复评候选检查点。保留同目录下的 .state.json，并使用与保存时一致的配置和数据。",
         setup, _CONFIG, """path = "runs/demo/candidate.bin"
trial = task.execute(config, checkpoint=path)
if trial.status == "completed":
    print(task.evaluate_checkpoint(config, path)["objective"])""")
    _add(name + ".evaluate_final", "固定超参数后独立重训并评估外层测试集。示例把最终权重保存到指定文件。",
         setup, _CONFIG, 'metrics = task.evaluate_final(config, checkpoint="runs/demo/final.bin")\nprint(metrics)')

_DECISION = """from eneuro.agent import CriticDecision

decision = CriticDecision(status="failed", reason="缺少训练日志", reason_code="evidence_missing")"""
_add("CriticDecision", "表示试验核验结论。status 为 passed、early_stop 或 failed，可用 reason_code 汇总失败原因。",
     _DECISION, "print(decision.status, decision.reason_code)")
_add("CriticDecision.to_dict", "将检查项、证据引用、未知字段及判断依据转为报告字典。",
     _DECISION, "print(decision.to_dict())")
_CRITIC = """from eneuro.agent import TrialCritic, TrialResult

critic = TrialCritic({"objective": "val_mse"}, abs_tolerance=1e-6)"""
_add("TrialCritic", "指定预期评估协议和复现容差，检查训练记录、异常、指标一致性及复跑结果。可通过 reason_code 判断失败原因。",
     _CRITIC, "decision = critic.validate(TrialResult(0.2), None)\nprint(decision.reason_code)  # evidence_missing")
_EVIDENCE = """import json
from pathlib import Path
from tempfile import mkdtemp
from eneuro.agent import TrialCritic, TrialEvidence

protocol = task.verification_protocol()
critic = TrialCritic(protocol)

def train_once():
    folder = Path(mkdtemp(dir="."))
    evidence = TrialEvidence(
        protocol, folder / "train.jsonl", folder / "curve.json", folder / "model.bin",
    )
    rows = []

    def record(epoch, loss, validation):
        rows.append({"epoch": epoch, "loss": loss, "validation": validation})

    result = task.execute(config, on_epoch=record, checkpoint=evidence.checkpoint)
    curve = {str(row["epoch"]): row["validation"] for row in rows}
    evidence.log.write_text("\\n".join(map(json.dumps, rows)), encoding="utf-8")
    evidence.curve.write_text(json.dumps(curve), encoding="utf-8")
    return result, evidence"""
_add("TrialEvidence", "记录一次训练实际使用的协议以及日志、验证曲线和检查点路径。日志按轮写 JSONL，曲线键是从 1 开始的字符串轮号。",
     _CAR, _CONFIG, _EVIDENCE, "trial, evidence = train_once()\nprint(evidence.log)")
_add("TrialCritic.validate", "校验执行结果与证据，检查轮数、协议、数值及末轮目标。示例用一次 CPU 车辆回归训练生成所需文件。",
     _CAR, _CONFIG, _EVIDENCE, "trial, evidence = train_once()\nprint(critic.validate(trial, evidence).status)")
_add("TrialCritic.compare", "分别校验同一配置的原始训练与复跑，再比较两个验证目标是否在容差范围内。",
     _CAR, _CONFIG, _EVIDENCE, """trial, evidence = train_once()
repeat, repeated_evidence = train_once()
print(critic.compare(trial, evidence, repeat, repeated_evidence).to_dict())""")

_add("EXPERT_IDS", "列出可读报告的专家标识。构建 ExpertAdvisor 或按名称读取报告时可用于校验配置。",
     'from eneuro.agent import EXPERT_IDS\n\nassert "benchmark" in EXPERT_IDS\nprint(EXPERT_IDS)')
_FEEDBACK = """from eneuro.agent import ExpertFeedback

feedback = ExpertFeedback("benchmark", "完成 4 组验证", {"completed_validation_trials": 4})"""
_add("ExpertFeedback", "保存专家名称、摘要、结构化发现和可选候选配置。candidate 为 None 时可直接读取 findings。",
     _FEEDBACK, "print(feedback.summary, feedback.findings)")
_add("ExpertFeedback.to_dict", "将专家反馈及嵌套字段转换成字典，便于写入实验报告。",
     _FEEDBACK, "print(feedback.to_dict())")
_REPORT_FILE = """from eneuro.agent import EventLogger

protocol = {"data": "synthetic-demo", "objective": "loss"}
logger = EventLogger()
path = logger.write_json("runs/demo/history.json", {**report.to_dict(), "protocol": protocol})"""
_add("read_expert_report", "按专家标识读取本地报告，返回 ExpertFeedback。示例从带评估协议的历史报告提取内层验证最优配置。",
     "from eneuro.agent import read_expert_report", _SEARCH, _REPORT_FILE,
     'feedback = read_expert_report("benchmark", path)\nprint(feedback.candidate)')
_ADVISOR = """from eneuro.agent import ExpertAdvisor, SearchSpace

space = SearchSpace()
advisor = ExpertAdvisor({"benchmark": path}, protocol, space, logger)"""
_add("ExpertAdvisor", "把本地报告、评估协议、搜索空间和日志器绑定。历史候选须与当前协议匹配并位于搜索空间内，才有机会用于下一次评估。",
     _SEARCH, _REPORT_FILE, _ADVISOR,
     """agent = AutoMLAgent(SyntheticObjectiveExecutor(), space, n_trials=2,
                    logger=logger, expert_advisor=advisor)
print(agent.run().experts["applications"])""")
_add("ExpertAdvisor.begin", "启动时读取已配置报告。传入触发消息可按消息来源和内容选择相关专家。",
     _SEARCH, _REPORT_FILE, _ADVISOR, 'advisor.begin()\nprint(advisor.summary()["consultations"])')
_add("ExpertAdvisor.after_trial", "结合失败、超时或剪枝原因重新检查相关报告。已读取且未变化的文件会跳过。",
     "from eneuro.agent import TrialResult", _SEARCH, _REPORT_FILE, _ADVISOR,
     """advisor.after_trial(0, TrialResult(float("inf"), status="failed", error="benchmark unavailable"))
print(advisor.summary()["consultations"])""")
_add("ExpertAdvisor.choose", "将算法提议与可用建议合并。is_unseen 接收候选字典，返回是否尚未试过。示例是首轮，所有候选均可用。",
     _SEARCH, _REPORT_FILE, _ADVISOR, _CONFIG, "advisor.begin()\nprint(advisor.choose(0, config, lambda candidate: True))")
_add("ExpertAdvisor.summary", "读取专家咨询记录、实际采纳的配置变更和建议后续实验三部分数据。",
     _SEARCH, _REPORT_FILE, _ADVISOR, "advisor.begin()\nprint(advisor.summary())")
_add("ExpertAdvisor.restore_summary", "恢复历史咨询和后续实验建议。completed_trials 用来过滤尚未完成试验的采纳记录。",
     _SEARCH, _REPORT_FILE, _ADVISOR, """advisor.begin()
saved = advisor.summary()
resumed = ExpertAdvisor({"benchmark": path}, protocol, space, EventLogger())
resumed.restore_summary(saved, completed_trials=0)
print(resumed.summary())""")

_add("experts.benchmark.read_benchmark", "从搜索报告、配对评估或剪枝对比报告读取验证结果，返回基准专家反馈。",
     "from eneuro.agent.experts.benchmark import read_benchmark", _SEARCH, _REPORT_FILE, "print(read_benchmark(path).summary)")
_PROFILE = 'profile = {"timings": {"forward": {"wall_ms": {"mean": 3.5, "count": 10}}}}'
_add("experts.gpu.analyze_gpu_profile", "传入性能采集报告字典和可选采样序列，按设备分析显存压力并汇总主要耗时阶段。",
     "from eneuro.agent.experts.gpu import analyze_gpu_profile", _PROFILE,
     'print(analyze_gpu_profile(profile).findings["bottleneck"])')
_add("experts.gpu.read_gpu_monitor", "从 JSON 性能报告或 JSONL 采样流读取设备资源与阶段计时，返回 GPU 监控专家反馈。",
     "from eneuro.agent import EventLogger\nfrom eneuro.agent.experts.gpu import read_gpu_monitor", _PROFILE,
     'path = EventLogger().write_json("runs/demo/profile.json", profile)\nprint(read_gpu_monitor(path).summary)')
_add("experts.operators.read_operator_optimization", "读取算子基准 CSV，仅比较条件匹配且通过正确性与后端校验的记录。示例构造两条示意测量值。",
     r'''from pathlib import Path
from eneuro.agent.experts.operators import read_operator_optimization

path = Path("demo-operators.csv")
path.write_text(
    "case_id,op,backend,effective_backend,status,correct,avg_ms\n"
    "1,relu,numpy,numpy,ok,true,1.2\n"
    "1,relu,cupy,cupy,ok,true,0.6\n", encoding="utf-8",
)
print(read_operator_optimization(path).findings["matched_cases"])''')
_add("experts.ps.read_ps_training", "读取参数服务器基准的 results.csv 或所在目录，按相同工作负载比较各个 worker 数的端到端吞吐率中位数。",
     r'''from pathlib import Path
from eneuro.agent.experts.ps import read_ps_training

path = Path("demo-ps.csv")
path.write_text(
    "dataset,model,dataset_size,global_batch_size,epochs,steps,workers,run,"
    "job_samples_per_second,train_samples_per_second,communication_ratio\n"
    "demo,LeNet,128,32,1,4,1,0,90,100,0.02\n"
    "demo,LeNet,128,32,1,4,2,0,140,160,0.1\n", encoding="utf-8",
)
print(read_ps_training(path).summary)''')
_add("experts.transfer.read_transfer_learning", "在相同验证协议下按随机种子配对，比较随机初始化与预训练权重的验证指标。示例写入一对示意记录。",
     """from eneuro.agent import EventLogger
from eneuro.agent.experts.transfer import read_transfer_learning

report = {
    "protocol": {"dataset": "demo", "model": "LeNet", "split": "fold-1",
                 "validation_metric": "accuracy", "direction": "maximize", "epochs": 3},
    "runs": [
        {"initialization": "scratch", "seed": 7, "validation_value": 0.8},
        {"initialization": "pretrained", "seed": 7, "validation_value": 0.9},
    ],
}
path = EventLogger().write_json("runs/demo/transfer.json", report)
print(read_transfer_learning(path).findings["pairs"])""")

_EVALUATOR = """from eneuro.agent.evaluation import EvaluationExecutor

evaluator: EvaluationExecutor = task"""
_add("evaluation.EvaluationExecutor", "需要与固定基线比较时，提供 execute 用于内层验证，evaluate_final 用于独立测试。",
     _MNIST, _EVALUATOR, _CONFIG, "print(evaluator.execute(config).objective)")
_add("evaluation.EvaluationExecutor.execute", "使用训练数据与验证数据评估候选配置，返回要最小化的目标。",
     _MNIST, _EVALUATOR, _CONFIG, "print(evaluator.execute(config).metrics)")
_add("evaluation.EvaluationExecutor.evaluate_final", "配置选定后重训并返回外层指标字典，其中必须包含评估协议指定的 test_metric。",
     _MNIST, _EVALUATOR, _CONFIG, 'print(evaluator.evaluate_final(config)["test_accuracy"])')
_add("evaluation.run_evaluation", "对每个种子分别运行搜索和固定配置基线，写出配对评估、事件与曲线。返回首个种子的搜索结果，完整比较见 evaluation.json。",
     """from eneuro.agent import MNISTExecutor, SearchSpace, make_tiny_mnist
from eneuro.agent.evaluation import run_evaluation

x, y = make_tiny_mnist(seed=7, samples=120)

def make_task(seed):
    return MNISTExecutor(x[:100], y[:100], x_test=x[100:], y_test=y[100:], seed=seed)""",
     _CONFIG, """report = run_evaluation(
    make_task, SearchSpace(), baseline_config=config, n_trials=3, seed=7, runs=2,
    output="runs/comparison",
    protocol={"objective": "validation_error", "test_metric": "test_accuracy"},
)
print(report.best_config)""")
_add("evaluation.plot_anytime", "按评估次数绘制当前最优目标的均值与标准误阶梯图。传入 SVG 路径和各方法的数据点，成功时返回 True。",
     """from pathlib import Path
from eneuro.agent.evaluation import plot_anytime

points = [
    {"evaluations": 1, "mean": 0.35, "se": 0.04},
    {"evaluations": 2, "mean": 0.21, "se": 0.02},
]
print(plot_anytime(Path("demo-anytime.svg"), {"random_search": points}, "Error rate", 2))""")
_add("timed_search.run_timed_search", "按秒数和试验数双重限制搜索，选定配置后单独重训并测试。output 必须指向新目录，需安装 Matplotlib。返回 0 表示成功。",
     """from pathlib import Path
from tempfile import mkdtemp
from eneuro.agent import SearchSpace
from eneuro.agent.timed_search import run_timed_search""", _CAR,
     """output = Path(mkdtemp(dir=".")) / "search"
status = run_timed_search(
    task, SearchSpace(lr=(1e-5, 1e-3)), budget_s=60, trials=2, seed=7,
    output=output, protocol=task.verification_protocol(), plot_ylabel="Validation MSE",
    format_validation=str, format_epoch_validation=str,
    format_test=lambda metrics: str(metrics["test_mse"]),
)
print(status, output / "report.json")""")

_add("training_metrics.gradient_norm", "在 backward 之后计算所有非空参数梯度的联合 L2 范数。尚无梯度时返回 None。",
     """import numpy as np
from eneuro.agent.training_metrics import gradient_norm
from eneuro.base import Tensor
from eneuro.nn import Linear

layer = Linear(1, in_size=3)
layer(Tensor(np.ones((2, 3), dtype=np.float32))).sum().backward()
print(gradient_norm(layer.params()))""")
_CHECKPOINT = """from eneuro.agent.training_state import checkpoint_context, write_training_state
from eneuro.nn import Linear
from eneuro.nn.optim import SGD
from eneuro.utils import Serializer
import numpy as np

model = Linear(1, in_size=3)
optimizer = SGD(model.get_params_list(), lr=0.01)
context = checkpoint_context({"lr": 0.01}, {"model": "Linear", "epochs": 1})
rng = np.random.default_rng(7)
path = "runs/demo/linear.bin"
Serializer.save_checkpoint_binary(model, optimizer, epoch=1, path=path)
write_training_state(path, 1, context, {"shuffle": rng.bit_generator.state})"""
_add("training_state.file_sha256", "分块读取文件并返回 SHA-256 十六进制摘要，可用于比对数据或模型版本。",
     """from pathlib import Path
from eneuro.agent.training_state import file_sha256

path = Path("demo-config.json")
path.write_text('{"lr": 0.001}', encoding="utf-8")
print(file_sha256(path))""")
_add("training_state.checkpoint_context", "把配置和评估协议绑定到检查点。省略 epochs 和 refit_epochs 字段，以便在续训时增加轮数。",
     "from eneuro.agent.training_state import checkpoint_context", _CONFIG,
     'print(checkpoint_context(config, {"model": "LeNet", "epochs": 3}))')
_add("training_state.validate_resume_paths", "比较输出路径与续训来源的绝对路径，相同时抛出 ValueError，以免覆盖起始检查点。",
     """from eneuro.agent.training_state import validate_resume_paths

validate_resume_paths(checkpoint="next.bin", resume_from="prior.bin")""")
_add("training_state.write_training_state", "在二进制检查点旁写入 .state.json，记录轮号、摘要、上下文和可序列化的随机状态。示例演示保存格式。",
     _CHECKPOINT, 'print(path + ".state.json")')
_add("training_state.load_training_checkpoint", "校验本地检查点的上下文、摘要和轮号，将参数与优化器状态加载到对象中并返回元数据。before_epoch 必须大于已保存轮号。",
     "from eneuro.agent.training_state import load_training_checkpoint", _CHECKPOINT,
     """state = load_training_checkpoint(path, model, optimizer, context, before_epoch=2)
rng.bit_generator.state = state["rng"]["shuffle"]
print(state["epoch"])""")
_add("trial_tools.build_mnist_executor", "对本地可信的 MNIST pickle 数据做固定种子划分，创建 CUDA LeNet 执行器。需有兼容的 CuPy 和 CUDA 设备。",
     r'''from eneuro.agent.trial_tools import build_mnist_executor

task = build_mnist_executor(
    data=r"D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\code\tests\testdata\MNIST_data\mnist.pkl",
    train_samples=128, val_samples=32, test_samples=32, split_seed=7,
    epochs=2, seed=7, backend="cupy",
)
print(task.verification_protocol()["train_samples"])''')
_TOOLS = """from eneuro.agent.trial_tools import TrialTools

""" + _CAR_PATH + """
tools = TrialTools("car", {"data_dir": data_dir, "device": "cpu", "max_samples": 32})"""
_WORKER = """from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

directory = Path(mkdtemp(dir="."))
checkpoint = directory / "model.bin"
outcome = tools.start_training(
    config, deadline=perf_counter() + 60, directory=directory, checkpoint=checkpoint,
    on_epoch=print, report_progress=lambda epoch, objective: False,
)"""
_add("trial_tools.TrialTools", "选择 mnist、car 或 donkey 并传入对应执行器选项。工具在独立 Python 进程中运行训练或评估，用绝对截止时刻限制耗时。",
     _TOOLS, "print(tools.kind, tools.options)")
_add("trial_tools.WorkerOutcome", "读取子进程返回的结果、实测协议、退出码、资源样本和清单路径。可根据 failure_code 和 stderr 诊断异常。",
     "from eneuro.agent.trial_tools import WorkerOutcome", _TOOLS, _CONFIG, _WORKER,
     "record: WorkerOutcome = outcome\nprint(record.result.status, record.exit_code, record.stderr)")
_add("trial_tools.TrialTools.start_training", "在新目录中启动训练，检查点必须是该目录下尚不存在的文件。以 perf_counter() 加可用秒数指定 deadline。",
     _TOOLS, _CONFIG, _WORKER, "print(outcome.result.status, outcome.manifest)")
_add("trial_tools.read_checkpoint", "核对检查点、同目录清单、训练状态、配置和协议，返回验证后的元数据。expected_epochs 指定预期轮号。",
     "from eneuro.agent.trial_tools import read_checkpoint", _TOOLS, _CONFIG, _WORKER,
     """if outcome.result.status == "completed":
    record = read_checkpoint(checkpoint, outcome.manifest, config=config,
                             protocol=outcome.protocol, expected_epochs=1)
    print(record["checkpoint"]["sha256"])""")
_add("trial_tools.TrialTools.run_evaluation", "用独立进程复核清单和评估协议，再按原验证划分为已训练的候选评分。",
     _TOOLS, _CONFIG, _WORKER,
     """if outcome.result.status == "completed":
    checked = tools.run_evaluation(
        config, deadline=perf_counter() + 60, directory=directory,
        checkpoint=checkpoint, manifest=outcome.manifest, protocol=outcome.protocol,
    )
    print(checked.result.status, checked.result.objective)""")
_add("trial_worker.collect_metrics", "读取当前进程和设备的资源快照。cuda=True 时额外请求 CUDA 显存测量。",
     """from eneuro.agent.trial_worker import collect_metrics
from eneuro.profiling import SystemCollector

collector = SystemCollector(gpu=False)
try:
    print(collect_metrics(collector, cuda=False)["pid"])
finally:
    collector.close()""")

_VERIFY = """from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from eneuro.agent import EventLogger, SearchSpace, TrialCritic
from eneuro.agent.verification import TrialVerification

protocol = task.verification_protocol()
output = Path(mkdtemp(dir="."))

def make_verifier():
    return TrialVerification(
        TrialCritic(protocol), task, output, protocol, EventLogger(),
        perf_counter() + 60, print, space=SearchSpace(),
    )

verifier = make_verifier()"""
_ATTEMPT = "trial = verifier.execute(config, lambda epoch, value: False, trial_id=0)"
_add("verification.TrialVerification", "为按轮上报的执行器配置训练证据目录、截止时刻和核验规则。核验通过后，将在剩余预算内尝试同配置复跑。",
     _CAR, _VERIFY, "print(verifier.summary())")
_add("verification.TrialVerification.execute", "运行候选并归档日志、验证曲线、模型与核验结果。每次调用要为新试验指定独立 trial_id。",
     _CAR, _CONFIG, _VERIFY, _ATTEMPT, "print(trial.status, trial.objective)")
_add("verification.TrialVerification.select_candidate", "若上次内存不足且已安排重试，则选择尚未尝试的更小批次。没有可用重试时返回 None，继续使用原提议。",
     _CAR, _CONFIG, _VERIFY, "retry = verifier.select_candidate(0, config, lambda candidate: True)\nprint(retry or config)")
_add("verification.TrialVerification.summary", "读取当前核验历史路径、已通过的配置、复跑开销与待重试状态。",
     _CAR, _CONFIG, _VERIFY, _ATTEMPT, 'print(verifier.summary()["history"])')
_add("verification.TrialVerification.restore", "把已保存的核验摘要恢复到新实例，继续追踪已验证配置、复跑开销和待重试项。",
     _CAR, _CONFIG, _VERIFY, _ATTEMPT, """resumed = make_verifier()
resumed.restore(verifier.summary())
print(resumed.summary()["active"])""")
