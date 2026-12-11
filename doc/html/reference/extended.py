"""Chinese API notes and self-contained examples for the optional framework modules."""

ENTRIES = {}


def add(name, description, example):
    ENTRIES["eneuro." + name] = description, example.strip()


# Graph capture and optimization
conv = """import numpy as np
from eneuro import ao, nn
from eneuro.base import Tensor, functions as F

x = Tensor(np.ones((1, 1, 6, 6), dtype=np.float32))
model = nn.Sequential(nn.Conv2d(2, 3, in_channels=1), F.relu)
"""
cast_model = """import numpy as np
from eneuro import ao, nn
from eneuro.base import Tensor, functions as F

class Demo(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 3, in_channels=1)

    def forward(self, x):
        # 跟踪图用弱引用存储张量，转换期间保留样本输出。
        self.output = F.relu(self.conv(x))
        return self.output

model = Demo()
x = Tensor(np.ones((1, 1, 6, 6), dtype=np.float32))
"""
cast_graph = conv + """with ao.trace_context() as tracer:
    sample_output = model(x)
graph = tracer.get_graph()
"""
graph = conv + "graph = ao.model_to_graph(model, x)\n"
executor = graph + "runner = ao.GraphExecutor(graph)\n"
quant = """import numpy as np
from eneuro import ao
from eneuro.base import Tensor, functions as F

x = Tensor(np.array([-1., 0., 1.], dtype=np.float32))
with ao.trace_context() as tracer:
    y = F.fake_dequantize(F.fake_quantize(x))
graph = tracer.get_graph()
"""
add("ao.trace_context", "在 with 块内记录实际执行的算子和张量边。退出时恢复原来的跟踪状态，用 get_graph() 取出记录。",
    conv + """with ao.trace_context() as tracer:
    y = model(x)
graph = tracer.get_graph()
print(len(graph.nodes))""")
add("ao.GraphOptimizer", "通过静态方法跟踪一次前向，再选择融合、精度转换或执行。样本形状和设备应与真实输入一致。",
    cast_model + "runner = ao.GraphOptimizer.auto_optimize(model, x)\nprint(runner.forward(x).shape)")
for method, description, prefix, expression in [
    ("model_to_graph", "传入可调用模型和一个样本张量，运行一次前向并返回 Graph。分支取决于本次输入。",
     conv, "graph = {api}(model, x)\nprint(len(graph.nodes))"),
    ("graph_to_executor", "为已跟踪的图创建执行器。图结构修改完毕后再构造，随后通过 forward 传入数据张量。",
     graph, "runner = {api}(graph)\nprint(runner.forward(x).shape)"),
    ("graph_apply_fuse", "按注册模式匹配卷积与激活等连续算子，优先替换较大的无重叠子图。返回原地更新的图。",
     graph, "fused = {api}(graph)\nprint(ao.GraphExecutor(fused).forward(x).shape)"),
    ("graph_apply_cast", "给允许低精度的算子插入降精度节点，按需在敏感算子前恢复 float32。返回更新后的图。",
     cast_graph, 'mixed = {api}(graph, dtype="float16")\nprint(ao.GraphExecutor(mixed).forward(x).data.dtype)'),
    ("auto_optimize", "依次执行前向跟踪、算子融合和混合精度转换，返回 GraphExecutor。用 forward 执行优化后的图。",
     cast_model, "runner = {api}(model, x)\nprint(runner.forward(x).shape)  # (1, 2, 4, 4)"),
    ("executor_apply_quantize", "把执行器图中成对的伪量化和伪反量化节点转换为实际量化边界。每条路径都需闭合，转换会更新原执行器。",
     quant, "runner = {api}(ao.GraphExecutor(graph))\nprint(runner.forward(x).data)"),
]:
    for namespace in ("ao.", "ao.GraphOptimizer."):
        api = namespace + method
        add(api, description, prefix + expression.format(api=api))

for name, description, code in [
    ("GraphExecutor", "缓存计算图的拓扑序，区分参数节点与外部数据输入。构造时传入已完成优化的图。",
     "print(len(runner.data_input_nodes))"),
    ("GraphExecutor.forward", "按 data_input_nodes 的顺序传入张量。单个输出返回 Tensor，多个输出返回列表。",
     "print(runner.forward(x).shape)"),
    ("GraphExecutor.params", "返回图中作为输入的 Parameter 列表，可交给优化器训练。",
     "optimizer = nn.optim.SGD(runner.params(), lr=0.01)"),
    ("GraphExecutor.to_dict", "提取参数值、梯度和图连接信息，按节点编号组织。可通过 metadata 查看参数数量。",
     'state = runner.to_dict()\nprint(state["metadata"]["param_count"])'),
    ("GraphExecutor.from_dict", "在已有执行器中按节点编号或名称恢复匹配的参数和梯度。先用相同的模型和输入构造图。",
     "state = runner.to_dict()\nrunner.from_dict(state)\nprint(runner.forward(x).shape)"),
]:
    add("ao." + name, description, executor + code)

for key, note in [
    ("AutoCastManager", "通过静态方法为图配置混合精度。可先对比转换前后的输出类型。"),
    ("AutoCastManager.apply_cast", "根据算子精度规则在图中插入类型转换。dtype 指定低精度算子的目标数据类型。"),
]:
    add("ao." + key, note, cast_graph + """mixed = ao.AutoCastManager.apply_cast(graph, dtype="float16")
print(ao.GraphExecutor(mixed).forward(x).data.dtype)""")
for key, note in [
    ("QuantizeManager", "检查伪量化边界并转换执行器。先通过样本前向为 FakeQuantize 计算缩放因子和零点。"),
    ("QuantizeManager.apply_quantize", "以 FakeQuantize 与 FakeDequantize 划分待量化区域，替换边界并重建执行顺序。图中的参数也可能原地转换。"),
]:
    add("ao." + key, note, quant + """runner = ao.QuantizeManager.apply_quantize(ao.GraphExecutor(graph))
print(runner.forward(x).data)""")
add("ao.QuantizeManager.get_sub_quantize_nodes", "从一个伪量化节点沿输出边查找，依次返回中间算子、未闭合的输出和匹配的伪反量化节点集合。",
    quant + """start = next(n for n in graph.nodes.values() if isinstance(n.true_obj, F.FakeQuantize))
ops, open_ends, ends = ao.QuantizeManager.get_sub_quantize_nodes(graph, start)
print(len(open_ends), len(ends))  # 0 1""")
scale = """import numpy as np
from eneuro import nn
from eneuro.ao import GradScaler
from eneuro.base import Tensor

net = nn.Sequential(nn.Linear(1, in_size=2))
optimizer = nn.optim.SGD(net.get_params_list(), lr=0.01)
x = Tensor(np.ones((2, 2), dtype=np.float32))
target = Tensor(np.zeros((2, 1), dtype=np.float32))
scaler = GradScaler(init_scale=1024.0)
optimizer.zero_grad()
loss = nn.loss.meanSquaredError(net(x), target)
scaler.scale(loss).backward()
scaler.step(optimizer)"""
for key, note in [
    ("GradScaler", "在混合精度训练中动态调整损失倍率。对缩放后的损失反向传播，再由同一个缩放器更新优化器。"),
    ("GradScaler.scale", "返回损失乘以当前倍率得到的张量，随后调用 backward()。保留原始 loss 记录训练指标。"),
    ("GradScaler.step", "检测梯度中的 NaN 或无穷值。发现溢出时清空梯度、降低倍率并跳过更新，否则还原梯度并调用优化器。"),
]:
    add("ao." + key, note, scale)

pattern = """from eneuro import ao
from eneuro.base import functions as F

pattern = ao.FusionPattern("conv_relu", [
    ao.NodeMatcher(F.Conv2d),
    ao.NodeMatcher(F.ReLU),
], fused_class=F.FusedConvReLU)
"""
add("ao.FusionPattern", "按执行顺序列出待匹配的算子类型，并指定融合后使用的 Function 类。至少需要一个匹配器。", pattern)
add("ao.FusionPattern.match_start", "从给定算子节点尝试匹配整条线性链。匹配成功返回 MatchResult，遇到分支或条件不满足时返回 None。",
    graph + pattern[pattern.index("pattern ="):] + """node = next(n for n in graph.nodes.values() if isinstance(n.true_obj, F.Conv2d))
print(pattern.match_start(graph, node) is not None)""")
add("ao.NodeMatcher", "用 Function 类和可选参数约束描述一个算子。默认精确匹配类型，参数按跟踪时记录的值比较。",
    "from eneuro.ao import NodeMatcher\nfrom eneuro.base import functions as F\n\nmatcher = NodeMatcher(F.Conv2d, params={'stride': (1, 1)})")
add("ao.NodeMatcher.matches", "测试单个图节点是否满足类型与参数条件。对张量节点返回 False。",
    graph + "matcher = ao.NodeMatcher(F.ReLU)\nprint([n.id for n in graph.nodes.values() if matcher.matches(n)])")
add("ao.FusionRegistry.register", "把模式及其融合算子加入当前进程的全局注册表。生产代码通常在初始化时注册一次。",
    pattern + """if not any(p.name == pattern.name for p in ao.FusionRegistry.get_patterns()):
    ao.FusionRegistry.register(pattern, F.FusedConvReLU)""")
for key, note in [
    ("FusionRegistry", "管理融合模式，默认包含卷积接 ReLU、卷积接批归一化再接 ReLU 两种模式。"),
    ("FusionRegistry.get_patterns", "读取当前注册的模式列表。需要修改列表时先复制，避免影响后续图优化。"),
]:
    add("ao." + key, note, "from eneuro.ao import FusionRegistry\n\nprint([p.name for p in FusionRegistry.get_patterns()])")

# Model interpretation
image = """import numpy as np
from eneuro import nn
from eneuro.base import Tensor

net = nn.LeNet()
x = Tensor(np.random.default_rng(42).random((1, 1, 28, 28), dtype=np.float32))
"""
explain = image.replace("from eneuro import nn", "from eneuro import nn, explainability as ex")
for name, note, args, output in [
    ("GradCAM", "指定模型及目标卷积层，使用类别得分的梯度给特征通道加权。示例用随机输入演示调用，实际解释时加载已训练权重。",
     "net, net.conv2", "首个样本在目标层分辨率下的二维热力图"),
    ("GuidedBackpropagation", "通过引导反向传播查看输入像素对指定类别的正向贡献。输入保留 NCHW 四个维度。",
     "net", "首个样本的通道级显著图，形状为 (C, H, W)"),
    ("GuidedGradCAM", "将目标层的类别热力图上采样到输入大小，再与引导反向传播结果相乘。",
     "net, net.conv2", "与单幅输入通道数和空间尺寸一致的 (C, H, W) 数组"),
]:
    prefix = explain + f"explainer = ex.{name}({args})\n"
    add("explainability." + name, note, prefix + "print(explainer(x).shape)")
    add(f"explainability.{name}.generate", f"传入单张带批维的图像，返回{output}。省略 class_idx 时使用预测得分最高的类别。",
        prefix + "result = explainer.generate(x, class_idx=3)\nprint(result.shape)")
    if name != "GuidedGradCAM":
        add(f"explainability.{name}.generate_batch", "按列表顺序逐张生成结果，返回 NumPy 数组列表。class_indices 与输入列表一一对应，可比较同一输入的多个类别。",
            prefix + "maps = explainer.generate_batch([x, x], class_indices=[2, 3])\nprint([m.shape for m in maps])")
for name, note, call in [
    ("get_all_conv_layers", "获取可发现的卷积层名称和对象列表，便于手动选择目标层。", "print([name for name, layer in ex.get_all_conv_layers(net)])"),
    ("suggest_target_layer", "返回发现的最后一个卷积层。模型没有可识别的卷积层时返回 None。", "print(ex.suggest_target_layer(net) is net.conv2)"),
    ("create_gradcam", "创建 GradCAM 实例。省略 target_layer 时自动选层，若找不到则需提供具体层对象。", "cam = ex.create_gradcam(net)\nprint(cam(x, class_idx=1).shape)"),
    ("create_guided_gradcam", "自动选层或传入指定卷积层，返回可直接调用的 GuidedGradCAM。", "cam = ex.create_guided_gradcam(net, target_layer=net.conv2)\nprint(cam(x).shape)"),
]:
    add("explainability." + name, note, explain + call)

# Profiling and distributed training
profile = """from eneuro import profiling as p

with p.ProfileSession({"system_metrics": False}, name="demo") as session:
"""
add("profiling.ProfileConfig", "指定采样间隔（秒）、GPU 采集与输出目录。将配置传给 ProfileSession 或支持 profiling 的训练入口。",
    """from eneuro.profiling import ProfileConfig, ProfileSession

config = ProfileConfig(output_dir="profiles", sample_interval=0.5, gpu=False)
with ProfileSession(config) as session:
    session.mark("start")
print(session.report_path)""")
add("profiling.ProfileConfig.coerce", "把布尔值、映射、已有配置或 None 统一为 ProfileConfig。传入 None 或 False 会关闭采集。",
    'from eneuro.profiling import ProfileConfig\n\nconfig = ProfileConfig.coerce({"gpu": False})\nprint(config.enabled)')
for key, note, body in [
    ("ProfileSession", "用 with 管理一次采集并在退出后读取报告。显式传入 True、配置对象或字典开启，每个实例仅进入一次。",
     '    session.mark("ready")\nprint(session.report["status"])'),
    ("ProfileSession.offset_ns", "读取自进入会话以来的单调时钟偏移量，单位为纳秒。会话结束后该值固定。", "    print(session.offset_ns)"),
    ("ProfileSession.report", "读取当前统计快照。会话结束后可查阅总耗时、阶段计时、峰值和错误，采集关闭时返回 None。",
     '    session.count("samples", 16)\nprint(session.report["metrics"])'),
    ("ProfileSession.mark", "在时间线上记录一个事件及附加字段。max_marks 限制保留的最近事件数。",
     '    session.mark("epoch_end", epoch=1, loss=0.18)\nprint(session.report["marks"])'),
    ("ProfileSession.count", "按名称累加数值，省略 value 时增加 1。训练阶段可用 train_samples 记录处理的样本数。",
     '    session.count("train_samples", 32)\nprint(session.report["metrics"])'),
    ("ProfileSession.observe", "记录命名指标的最新值和采样时间，同名观测会更新之前的值。",
     '    session.observe("validation", {"accuracy": 0.94})\nprint(session.report["observations"])'),
    ("ProfileSession.sample_cupy_pool", "在有 CuPy 和 CUDA 的环境中记录当前设备默认内存池的已用和预留字节数。采集失败可查看报告的 errors 字段。",
     '    session.sample_cupy_pool()\nprint(session.report["peaks"]["cupy_default_pool"])'),
    ("ProfileSession.span", "包裹待测代码，按名称汇总墙钟与线程 CPU 耗时。额外记录 CUDA 时间需同时开启 cuda_timing 和 cuda 参数。",
     '    with session.span("prepare"):\n        values = list(range(1000))\nprint(session.report["timings"]["prepare"])'),
    ("current_profile", "在当前执行上下文获取活动的性能会话，可供嵌套代码复用。未启用采集时返回 None。",
     "    print(p.current_profile() is session)\nprint(p.current_profile())"),
]:
    add("profiling." + key, note, profile + body)
for key, note, call in [
    ("SystemCollector", "复用采集器连续读取系统与进程资源，结束时调用 close() 释放采集资源。", 'print(collector.sample()["sources"])'),
    ("SystemCollector.sample", "一次采集主机、当前进程、GPU 和数据源信息。指定 gpu=False 可仅采集 CPU 侧信息。", 'print(collector.sample()["host"])'),
    ("SystemCollector.sample_process", "只读取当前进程的 CPU 与内存指标。", 'print(collector.sample_process())'),
    ("SystemCollector.close", "关闭采集器及其 GPU 后端。可重复关闭，之后若要采样需新建实例。", 'print(collector.sample_process()["pid"])'),
]:
    add("profiling." + key, note, f"""from eneuro.profiling import SystemCollector

collector = SystemCollector(gpu=False)
try:
    {call}
finally:
    collector.close()""")
for key, note, call in [
    ("system_snapshot", "短暂建立 CPU 利用率基线并返回一次系统快照，无需管理采集器生命周期。", 'system_snapshot(gpu=False)["process"]'),
    ("process_snapshot", "立即返回当前进程的内存与 CPU 时钟信息，适合在训练前后分别记录。", "process_snapshot()"),
    ("cuda_device_memory", "通过 CuPy 查询当前逻辑设备的总显存、已用和剩余字节数。设备不可用时返回 None。", "cuda_device_memory()"),
]:
    add("profiling." + key, note, f"from eneuro.profiling import {key}\n\nprint({call})")

add("distributed.DistributedConfig", "配置单机同步训练。backend 可取 ps 或 ring，world_size 是工作进程数，global_batch_size 是所有进程合计的批量大小。",
    """from eneuro.distributed import DistributedConfig

config = DistributedConfig(backend="ring", world_size=2, global_batch_size=8, epochs=2)
print(config.metrics_dir)""")
add("distributed.launch", "把代码保存为 Python 脚本执行。子进程通过可导入的工厂创建模型、数据集和优化器，主进程返回最终参数、模型版本及优化器状态。示例使用框架内置的 CPU 回归数据。",
    """from eneuro.distributed import DistributedConfig, launch
from eneuro.distributed.demo import make_model, make_dataset, make_optimizer
from eneuro.nn.loss import meanSquaredError

if __name__ == "__main__":
    config = DistributedConfig(backend="ps", port=0, world_size=2, global_batch_size=4)
    result = launch(make_model, make_dataset, meanSquaredError, make_optimizer, config)
    print(result["model_version"])  # 4""")

for alias, original in [("DistributedConfig", "DistributedConfig"), ("launch_distributed", "launch")]:
    description, example = ENTRIES["eneuro.distributed." + original]
    example = example.replace("from eneuro.distributed import", "from eneuro.train import")
    add("train." + alias, description, example.replace(original, alias))

# Model serialization, import and checkpoints
simple = """from eneuro import nn, utils

model = nn.Sequential(nn.Linear(2, in_size=4))
"""
saved = simple + 'utils.Serializer.save(model, "classifier.npz")\n'
for key, note, prefix, code in [
    ("StateDict", "为可保存对象约定 to_dict 和 from_dict。以实现该接口的模型、优化器或图执行器读写具体状态。",
     simple, "print(isinstance(model, utils.StateDict))"),
    ("StateDict.to_dict", "通过具体实现导出当前状态。模型字典中的 params 按参数路径组织。",
     simple, 'state = model.to_dict()\nprint(state["params"].keys())'),
    ("StateDict.from_dict", "把字典恢复到结构相同的现有对象中。模型应先创建对应的参数。",
     simple, "state = model.to_dict()\ncopy = nn.Sequential(nn.Linear(2, in_size=4))\ncopy.from_dict(state)"),
    ("Serializer", "通过静态方法保存或加载模型、外部权重和训练断点。内置结构可使用 NPZ 保存配置及参数。",
     saved, 'restored = utils.Serializer.load_model("classifier.npz")'),
    ("Serializer.save", "按文件扩展名选择格式。内置模型使用 .npz 保存结构和权重，.json 可保存模型、优化器或图执行器的字典状态。",
     simple, 'utils.Serializer.save(model, "classifier.npz", model_id="demo")'),
    ("Serializer.load_model", "从模型包重建网络并加载参数。自定义前向或纯权重文件可传入无参 model_factory，或用 model_config 提供结构。",
     saved, 'restored = utils.Serializer.load_model("classifier.npz", device="cpu")\nprint(restored.l0.W.shape)'),
    ("Serializer.load", "针对已有对象原地恢复状态。使用相同模型结构加载 NPZ，或给匹配的优化器和图执行器加载 JSON。",
     saved, 'other = nn.Sequential(nn.Linear(2, in_size=4))\nutils.Serializer.load(other, "classifier.npz")'),
    ("Serializer.load_weights", "将模型包、外部文件或命名数组加载到目标模型，返回 LoadReport。迁移学习可将 strict 设为 False 并检查形状不匹配的项。",
     saved, 'target = nn.Sequential(nn.Linear(3, in_size=4))\nreport = utils.Serializer.load_weights(target, "classifier.npz", strict=False)\nprint(report.mismatched_keys)'),
]:
    add("utils." + key, note, prefix + code)

checkpoint = simple + "optimizer = nn.optim.SGD(model.get_params_list(), lr=0.01)\n"
for namespace in ("utils.", "utils.Serializer."):
    save_cmd = namespace + 'save_checkpoint(model, optimizer, epoch=3, path="resume.json")'
    load_cmd = namespace + 'load_checkpoint("resume.json", model, optimizer)'
    add(namespace + "save_checkpoint", "保存模型、优化器状态和已完成的轮数。使用 .json 便于检查内容，.pkl、.pickle 或 .bin 会启用二进制格式。",
        checkpoint + save_cmd)
    add(namespace + "load_checkpoint", "传入文件路径以及已构建的同构模型和优化器，原地恢复状态并返回已完成轮数。二进制断点应来自可信来源。",
        checkpoint + save_cmd + "\nepoch = " + load_cmd + '\nprint("下一轮", epoch + 1)')
binary = checkpoint + 'utils.Serializer.save_checkpoint_binary(model, optimizer, epoch=3, path="resume.pkl")\n'
add("utils.Serializer.save_checkpoint_binary", "通过临时文件原子写入二进制训练断点。数组移到 CPU 保存，梯度在下一批重新计算。", binary)
add("utils.Serializer.load_checkpoint_binary", "读取可信的二进制断点，按当前模型所在设备恢复参数和优化器状态，并返回已训练的轮数。",
    binary + 'epoch = utils.Serializer.load_checkpoint_binary("resume.pkl", model, optimizer)\nprint(epoch)')
keras = """import keras
from eneuro import utils

source = keras.Sequential([keras.Input(shape=(4,)), keras.layers.Dense(2, activation="relu")])
"""
keras_note = "需要 Keras 和可用的计算后端。导入已构建的单输入二维 Dense 序列网络，复制权重并转换支持的激活函数。"
add("utils.Serializer.from_keras", keras_note, keras + "model = utils.Serializer.from_keras(source)")
add("utils.keras_import.from_keras", keras_note, keras.replace("from eneuro import utils", "from eneuro.utils.keras_import import from_keras") + "model = from_keras(source)")
torch_source = """import torch.nn as tnn
from eneuro import utils

source = tnn.Sequential(tnn.Linear(4, 2), tnn.ReLU())
"""
add("utils.Serializer.from_pytorch", "需要 PyTorch。传入已实例化的模型，转换受支持的结构并复制权重。自定义模型会通过 FX 跟踪单输入的静态前向。",
    torch_source + "model = utils.Serializer.from_pytorch(source)\nprint(model.l0.W.shape)")

# Portable model structure and named weight arrays
add("utils.architecture.describe_model", "将支持的内置模型或层转成可保存为 JSON 的结构配置。权重数组单独通过 model_state_dict 导出。",
    """from eneuro import nn
from eneuro.utils.architecture import describe_model

model = nn.Sequential(nn.Linear(2, in_size=4))
config = describe_model(model)
print(config["layers"])""")
add("utils.architecture.build_model", "按配置字典构造一层或整个网络。layers 顺序决定执行顺序，weight_init 可以统一覆盖可训练层的权重初始化方案。",
    """from eneuro.utils.architecture import build_model

config = {"layers": [
    {"type": "Linear", "params": {"in_size": 4, "out_size": 8}},
    {"type": "ReLU"},
    {"type": "Linear", "params": {"in_size": 8, "out_size": 2}},
]}
net = build_model(config, weight_init="kaiming_normal")
print(net.l0.W.shape)  # (4, 8)""")
add("utils.architecture.from_torch_structure", "需要 PyTorch。转换受支持的 Sequential 或单层并返回名称映射，用映射将源 state_dict 加载到新模型。",
    torch_source.replace("from eneuro import utils", "from eneuro.utils import Serializer\nfrom eneuro.utils.architecture import from_torch_structure") +
    "net, names = from_torch_structure(source)\nreport = Serializer.load_weights(net, source.state_dict(), key_map=names)\nprint(report.loaded_keys)")
for name, constructor, note, effect in [
    ("TorchMaxPool2d", "kernel_size=3, stride=2, pad=1", "按 PyTorch 语义执行最大池化，浮点输入的边界用负无穷填充。", "输出的空间尺寸为 4 × 4。"),
    ("TorchBatchNorm2d", "out_channels=3", "迁移批归一化层时按 PyTorch 的运行方差估计规则更新统计值。", "训练时每通道需要多个数值，推理时使用固定统计值。"),
]:
    code = f"""import numpy as np
from eneuro.base import Tensor
from eneuro.utils.architecture import {name}

x = Tensor(np.ones((2, 3, 8, 8), dtype=np.float32))
layer = {name}({constructor})
print(layer(x).shape)"""
    add("utils.architecture." + name, note, code)
    add(f"utils.architecture.{name}.forward", "通过 layer(x) 对 NCHW 张量执行前向传播。" + effect, code)

add("utils.model_archive.atomic_path", "在目标目录生成临时路径，with 块正常结束后原子替换目标文件。异常退出时清理临时文件。",
    """from eneuro.utils.model_archive import atomic_path

with atomic_path("metrics.json") as path:
    path.write_text('{"epoch": 3}', encoding="utf-8")""")
archive = simple.replace("from eneuro import nn, utils", "from eneuro import nn\nfrom eneuro.utils import model_archive")
archive += 'model_archive.save_archive(model, "classifier.npz", model_id="demo")\n'
add("utils.model_archive.save_archive", "保存带版本清单的 NumPy 模型包，记录可重建结构、冻结参数及待初始化参数。自定义结构可传入 config。", archive)
add("utils.model_archive.read_manifest", "仅读取 NPZ 的清单，可快速查看模型标识、配置和冻结参数路径。",
    archive + 'meta = model_archive.read_manifest("classifier.npz")\nprint(meta["model_id"])')
add("utils.model_archive.read_archive", "读取并校验模型包，返回清单和按路径组织的数组字典。未初始化参数的值为 None。",
    archive + 'meta, state = model_archive.read_archive("classifier.npz")\nprint(state["l0/W"].shape)')

state = simple.replace("from eneuro import nn, utils", "from eneuro import nn\nfrom eneuro.utils import model_state")
arrays = state + "state = model_state.model_state_dict(model)\n"
for name, note, prefix, use in [
    ("StateEntry", "表示参数所属层、层内名称及 Parameter 引用。通过 state_entries 取得实例。",
     state, 'entry = model_state.state_entries(model)["l0/W"]\nprint(entry.name, entry.parameter.shape)'),
    ("state_entries", "列出按斜杠路径命名的参数和冻结统计量。可据此构造外部权重到原生键名的映射。",
     state, "for path, entry in model_state.state_entries(model).items():\n    print(path, entry.parameter.requires_grad)"),
    ("model_state_dict", "导出命名的 CPU 数组字典。NumPy 数组可能与模型共享内存，需要独立快照时逐项复制。延迟初始化的层需先前向一次或启用 allow_uninitialized。",
     arrays, "snapshot = {key: value.copy() for key, value in state.items()}"),
    ("load_model_state_dict", "将原生数组字典写入已有参数。默认先校验全部键和形状，strict=False 时仅加载兼容项并返回具体报告。",
     arrays, "target = nn.Sequential(nn.Linear(2, in_size=4))\nreport = model_state.load_model_state_dict(target, state)\nprint(report.loaded_keys)"),
    ("LoadReport", "保存本次加载中成功、缺失、多余、形状不匹配和忽略的参数路径。迁移训练前可据此检查实际加载范围。",
     arrays, 'del state["l0/b"]\nreport = model_state.load_model_state_dict(model, state, strict=False)\nprint(report.missing_keys)'),
]:
    add("utils.model_state." + name, note, prefix + use)
add("utils.pretrained.load_weights", "按 pytorch、keras 或 native 布局解析命名数组。key_map 将外部键映射到原生路径，值为 None 时忽略该键。",
    """import numpy as np
from eneuro import nn
from eneuro.utils.pretrained import load_weights

layer = nn.Linear(2, in_size=4)
weights = {"head.weight": np.ones((2, 4), dtype=np.float32)}
report = load_weights(layer, weights, key_map={"head.weight": "W"}, strict=False)
print(report.loaded_keys, report.missing_keys)""")
add("utils.pretrained.save_weights", "以 PyTorch 命名和轴顺序导出纯权重。示例需安装 safetensors，使用 .pt、.pth 或 .bin 则需 PyTorch。",
    simple.replace("from eneuro import nn, utils", "from eneuro import nn\nfrom eneuro.utils.pretrained import save_weights") +
    'save_weights(model, "classifier.safetensors")')

torch_graph = """from eneuro import nn
from eneuro.utils.torch_graph import TorchGraph

layers = {"head": nn.Linear(2, in_size=4)}
steps = [("layer", "head", 0), ("relu", 1)]
graph = TorchGraph(layers, steps)
"""
for key, note, code in [
    ("TorchGraph", "用层路径和执行步骤描述静态前向。编号 0 表示原始输入，后续编号依次引用每一步的输出。", "print(graph.config())"),
    ("TorchGraph.forward", "通过 graph(x) 顺序执行层和函数步骤，返回最后一步的张量。", "import numpy as np\nfrom eneuro.base import Tensor\n\nx = Tensor(np.ones((1, 4), dtype=np.float32))\nprint(graph(x).shape)"),
    ("TorchGraph.config", "导出层与执行步骤组成的结构字典，供 from_config 或 build_model 重建。", 'print(graph.config()["steps"])'),
    ("TorchGraph.get_layer", "用点分路径定位已注册的层，以检查或替换其权重。", 'print(graph.get_layer("head").W.shape)'),
    ("TorchGraph.from_config", "从已导出的结构字典构造新图。需要复现训练结果时再加载对应权重。", "copy = TorchGraph.from_config(graph.config())"),
]:
    add("utils.torch_graph." + key, note, torch_graph + code)
add("utils.torch_graph.from_torch_graph", "需要 PyTorch。跟踪单输入静态前向，返回原生图和参数键映射。训练与推理分支的运算需要一致。",
    torch_source.replace("from eneuro import utils", "from eneuro.utils.torch_graph import from_torch_graph") +
    "graph, names = from_torch_graph(source)\nprint(graph.config(), names)")

# Hooks, diagnostics and visualization
layer_input = """import numpy as np
from eneuro import nn, utils
from eneuro.base import Tensor

layer = nn.Linear(1, in_size=2)
x = Tensor(np.ones((3, 2), dtype=np.float32))
"""
manager = """from eneuro.utils import HookManager

manager = HookManager()
"""
fw = """handle = manager.register_forward_hook(lambda x: print("output", x))
manager.trigger_forward_hooks(3.5)
handle.remove()"""
bw = """handle = manager.register_backward_hook(lambda gi, go: print("grad", go[0]))
manager.trigger_backward_hooks((0.2,), (1.0,))
handle.remove()"""
for key, note, example in [
    ("HookManager", "为自定义组件管理多组回调。注册函数后保存返回的句柄，触发时将实参交给所有对应的回调。", fw),
    ("HookManager.register_forward_hook", "注册前向回调并返回可移除的句柄。管理器会按触发时提供的参数直接调用回调。", fw),
    ("HookManager.register_backward_hook", "注册接收输入梯度和输出梯度两组值的反向回调，返回 HookHandle。", bw),
    ("HookManager.trigger_forward_hooks", "将传入的位置参数和关键字参数依次交给所有前向回调。", fw),
    ("HookManager.trigger_backward_hooks", "给每个反向回调传入 grad_inputs 与 grad_outputs。用于自定义组件在完成梯度计算后通知观察者。", bw),
    ("HookManager.clear_all_hooks", "移除当前管理器中全部前向与反向回调。", "manager.register_forward_hook(print)\nmanager.clear_all_hooks()"),
]:
    add("utils." + key, note, manager + example)
add("utils.HookHandle", "注册层钩子后取得的句柄，可用 with 限定回调生效的范围，退出时自动移除。",
    layer_input + """handle = layer.register_forward_hook(lambda module, inputs, out: print(out.shape))
with handle:
    y = layer(x)""")
add("utils.HookHandle.remove", "注销单个回调。重复调用 remove() 安全，其他句柄仍可使用。",
    layer_input + """handle = layer.register_forward_hook(lambda module, inputs, out: print(out.shape))
y = layer(x)
handle.remove()""")
add("utils.add_hooks_to_module", "为 Layer 和 Function 安装钩子支持。框架在导入时自动执行一次，手动初始化前应先检查是否已经安装，防止回调重复触发。",
    """from eneuro.nn.module import Layer
from eneuro.utils import add_hooks_to_module

if not hasattr(Layer, "register_forward_hook"):
    add_hooks_to_module()""")
add("utils.capture_features", "返回句柄和存储字典。执行前向后，通过 input 与 output 读取捕获的 NumPy 输入列表和输出数组。",
    layer_input + """handle, features = utils.capture_features(layer)
with handle:
    y = layer(x)
print(features["output"].shape)  # (3, 1)""")
add("utils.capture_gradients", "对目标层注册反向钩子，执行 backward() 后通过 grad_output 和 grad_input 读取梯度。",
    layer_input + """handle, gradients = utils.capture_gradients(layer)
with handle:
    layer(x)[0, 0].backward()
print(gradients["grad_output"].shape)""")
add("utils.hooks.backward_hook", "用装饰器向层注册梯度回调。装饰后的名称绑定到句柄，可调用 remove() 解除注册。",
    layer_input.replace("from eneuro import nn, utils", "from eneuro import nn\nfrom eneuro.utils.hooks import backward_hook") + """
@backward_hook(layer)
def watch(grad_inputs, grad_outputs):
    print(grad_outputs[0].shape)

layer(x)[0, 0].backward()
watch.remove()""")
registry = """from eneuro import nn
from eneuro.utils.hooks import HookRegistry

registry = HookRegistry()
first = nn.Linear(3, in_size=2)
second = nn.Linear(1, in_size=3)
"""
sequence = """registry.start_recording_sequence()
registry.record_layer_call(first)
registry.record_layer_call(second)
registry.stop_recording_sequence()
print(registry.get_successor_layer(first) is second)"""
mapping = """from eneuro.base.functions import Linear

op = Linear()
registry.register_function_layer_mapping(op, first)
print(registry.get_layer_for_function(op) is first)"""
current = """previous = registry.get_current_layer()
try:
    registry.set_current_layer(first)
    print(registry.get_current_layer() is first)
finally:
    registry.set_current_layer(previous)"""
for key, note, example in [
    ("HookRegistry", "获取共享钩子注册表。在自定义跟踪工具中用它关联算子和层，或追踪层的实际调用顺序。", sequence),
    ("HookRegistry.start_recording_sequence", "清空上一轮的调用序列，开启新一次记录。", sequence),
    ("HookRegistry.stop_recording_sequence", "停止追加层调用，保留本轮序列供后续查询。", sequence),
    ("HookRegistry.record_layer_call", "在已开启记录的序列中追加一次层调用。常规层前向会自动记录。", sequence),
    ("HookRegistry.get_successor_layer", "查找记录中指定层首次出现后紧跟的层。没有后继层或对象已被释放时返回 None。", sequence),
    ("HookRegistry.register_function_layer_mapping", "在共享注册表中把 Function 实例与调用它的层关联，便于反向时定位所属层。", mapping),
    ("HookRegistry.get_layer_for_function", "查找算子实例对应的层，若尚未建立映射则返回 None。", mapping),
    ("HookRegistry.set_current_layer", "在自定义层调用包装器中设置当前层，完成调用后恢复上层上下文。", current),
    ("HookRegistry.get_current_layer", "读取当前正在调用的层，未进入层时通常返回 None。", current),
]:
    add("utils.hooks." + key, note, registry + example)

visual = """from eneuro.utils import Visualizer

history = Visualizer(num_classes=2)
"""
epoch = """history.update_train(loss=0.31, acc=0.88, batch_size=16)
history.update_val(loss=0.37, acc=0.81, batch_size=8)
history.update_epoch(epoch_time=1.5)"""
predictions = "history.update_predictions(y_true=[0, 1, 1], y_pred=[0, 1, 0])"
for key, note, code in [
    ("Visualizer", "按批次汇总训练、验证数据，并在每轮结束时记录加权平均值与耗时。num_classes 用于绘制混淆矩阵。", epoch),
    ("Visualizer.update_train", "记录一个训练批次的平均损失和准确率，以实际批量大小作为权重。", "history.update_train(loss=0.31, acc=0.88, batch_size=16)"),
    ("Visualizer.update_val", "按验证批次的样本数加权更新损失和准确率。", "history.update_val(loss=0.37, acc=0.81, batch_size=8)"),
    ("Visualizer.update_epoch", "把当前训练和验证均值写入历史并重置分批计数器，epoch_time 的单位为秒。", epoch + "\nprint(history.val_acc)"),
    ("Visualizer.update_predictions", "将真实类别与预测类别编号追加到历史，用来绘制混淆矩阵。先把类别分数转成编号。", predictions),
    ("Visualizer.plot_all", "把损失、准确率、每轮耗时和混淆矩阵画在同一张图中。show=False 适合无窗口运行。",
     epoch + "\n" + predictions + '\nhistory.plot_all(save_path="training.png", show=False)'),
    ("Visualizer.reset", "开始独立实验之前清空历史曲线、标签和所有累积计数器。", epoch + "\nhistory.reset()"),
]:
    add("utils." + key, note, visual + code)
cam = image.replace("from eneuro import nn", "from eneuro import nn\nfrom eneuro.utils.visualization import GradCAMVisualizer")
cam += "view = GradCAMVisualizer(net, target_layer=net.conv2)\n"
for key, note, code in [
    ("GradCAMVisualizer", "为分类器绑定目标卷积层，统一生成原图、热力图、引导反向传播图和组合图。下面用随机输入演示接口。", 'print(view.visualize_single(x, show=False)["predicted_class"])'),
    ("GradCAMVisualizer.visualize", "保存单张图像的四种视图，返回热力图、显著性图、组合图及目标类别。", 'result = view.visualize(x, class_idx=3, save_path="cam.png", show=False)'),
    ("GradCAMVisualizer.visualize_single", "获得已归一化的原图及解释结果字典，便于自行绘图。热力图会调整到输入尺寸。", 'result = view.visualize_single(x, show=False)\nprint(result["heatmap"].shape)'),
    ("GradCAMVisualizer.visualize_comparison", "用多行网格展示多个输入及其目标类别，每个输入保留长度为 1 的批维。", 'view.visualize_comparison([x, x], class_indices=[2, 3], save_path="compare.png", show=False)'),
    ("GradCAMVisualizer.visualize_layer_comparison", "固定输入和类别，比较两个或更多卷积层的热力图。", 'view.visualize_layer_comparison(x, layers=[net.conv1, net.conv2], class_idx=2,\n                                save_path="layers.png", show=False)'),
    ("GradCAMVisualizer.visualize_class_comparison", "固定输入与目标层，为多个类别分别计算热力图。", 'view.visualize_class_comparison(x, classes=[0, 2, 5], save_path="classes.png", show=False)'),
    ("GradCAMVisualizer.generate_overlay", "将彩色热力图叠加到归一化图像上，返回 RGB 数组。alpha 是代码中原图的混合权重。",
     'rgb = view.generate_overlay(x, alpha=0.6, save_path="overlay.png", show=False)\nprint(rgb.shape)'),
]:
    add("utils.visualization." + key, note, cam + code)

monitor = """from eneuro.utils.monitor_client import MonitorClient

client = MonitorClient(host="localhost", port=8000, run_name="demo")
"""
for key, note, code in [
    ("MonitorClient", "启动后台线程推送训练指标，在 Web 应用的外部监控页查看 run_id 对应的运行。", 'print(client.run_id)'),
    ("MonitorClient.on_epoch_end", "传给 Trainer 的 on_epoch_end，或手动推送单轮汇总字典。", 'client.on_epoch_end({"epoch": 1, "train_loss": 0.32})'),
    ("MonitorClient.on_batch_end", "传给 Trainer 的 on_batch_end，或手动推送一个批次的指标。", 'client.on_batch_end({"epoch": 1, "batch": 2, "loss": 0.29})'),
    ("MonitorClient.on_train_end", "发送结束事件及可选的最终指标，再短暂等待后台队列处理。", 'client.on_train_end({"epoch": 3})'),
    ("MonitorClient.push", "将自定义事件的字段作为关键字参数排入推送队列。客户端会补入运行标识、名称和时间戳。", 'client.push(type="batch", epoch=1, batch=4, loss=0.28)'),
    ("MonitorClient.close", "请求后台线程停止并等待其退出。完成最后一次指标上报后调用。", 'client.on_train_end()'),
]:
    tail = "" if "on_train_end" in code or key == "MonitorClient" else "\n    client.on_train_end()"
    add("utils.monitor_client." + key, "先在本机启动 EnNeuro Web 服务。" + note,
        monitor + "try:\n    " + code + tail + "\nfinally:\n    client.close()")

# Native CUDA bridge and explicit buffer management
cuda_lib = "需要 NVIDIA GPU 和已编译的算子动态库。Windows 下可在配置好 nvcc 和 MSVC 的终端中运行 code/eneuro/cuda/build.bat。"
ops = "from eneuro.utils import cuda_ops as ops\n\n"
array = "import numpy as np\n" + ops + "x = np.arange(4, dtype=np.float32)\n"
device_array = "import cupy as cp\n" + ops + "x = cp.arange(4, dtype=cp.float32)\n"
for key, note, prefix, body in [
    ("OpSpec", "描述算子名称、动态库、主机和设备入口、参数种类及参考实现。内置规格由 get_op 按名称查找。",
     ops, 'spec = ops.get_op("axpy")\nprint(isinstance(spec, ops.OpSpec), spec.kind, spec.scalar)'),
    ("get_op", "查找内置算子的 OpSpec。名称区分大小写，未注册的名称会抛出 KeyError。",
     ops, 'print(ops.get_op("add").dev_fn)'),
    ("signature", "按算子种类和 host 标记返回用于 ctypes 的参数类型表与返回类型。设备版本的最后一个参数是流指针。",
     ops, 'args, result = ops.signature(ops.get_op("dot").kind, host=True)\nprint(args, result)'),
    ("np_ptr", "把连续 float32 主机数组转成 ctypes 浮点指针。使用指针的整个期间都需保留原数组。",
     array, "ptr = ops.np_ptr(x)\nprint(ptr[1])"),
    ("device_ptr", "提取设备指针。示例使用当前设备上 C 连续的 CuPy float32 数组，数组需存活到所有相关操作完成。",
     device_array, "ptr = ops.device_ptr(x)\nprint(ptr.value == x.data.ptr)"),
    ("stream_ptr", "将流对象或整数句柄转成原始整数。传入 0 选择默认流，省略参数时优先使用 CuPy 当前流。",
     ops, "print(ops.stream_ptr(0))"),
    ("CudaOps", cuda_lib + "通过 ops 参数选择要加载的算子，默认加载完整的内置列表。",
     ops, 'bridge = ops.CudaOps(ops=[ops.get_op("relu")])\nprint(bridge.lib_dir)'),
    ("CudaOps.missing", cuda_lib + "检查已构造的桥接实例中缺失的库名。构造器加载不到指定库会先抛出 FileNotFoundError。",
     ops, 'bridge = ops.CudaOps(ops=[ops.get_op("add")])\nprint(bridge.missing)'),
    ("CudaOps.host", cuda_lib + "对 C 连续且长度一致的 NumPy float32 数组执行计算。逐元素算子写入预分配的 out，归约算子返回浮点数。",
     array, 'bridge = ops.CudaOps(ops=[ops.get_op("add")])\nout = np.empty_like(x)\nbridge.host("add", x, x, out=out)\nprint(out)'),
    ("CudaOps.dev", cuda_lib + "在设备上执行，调用方提供连续 float32 输入和输出。归约时使用单元素 d_out，读结果前同步对应流。",
     device_array, 'bridge = ops.CudaOps(ops=[ops.get_op("sum")])\nresult = cp.empty(1, dtype=cp.float32)\nbridge.dev("sum", x, d_out=result)\ncp.cuda.get_current_stream().synchronize()\nprint(result.get())'),
    ("CudaOps.numpy_ref", "使用算子规格中的 NumPy 参考实现计算期望值，可独立验证输入和标量。",
     array, 'print(ops.CudaOps.numpy_ref("scale", x, scalar=2.0))'),
    ("CudaOps.cupy_ref", "在 GPU 上执行算子的 CuPy 参考实现，用于与自定义 CUDA 内核对照。",
     device_array, 'print(ops.CudaOps.cupy_ref("add", x, x))'),
]:
    add("utils.cuda_ops." + key, note, prefix + body)

memory = "from eneuro.utils import dev_memory as dm\n\n"
allocator = memory + "with dm.DeviceAllocator() as mem:\n"
buffer = allocator + '    with mem.alloc(4, name="features") as buf:\n'
upload = "import numpy as np\n" + memory + """x = np.arange(4, dtype=np.float32)
with dm.DeviceAllocator() as mem:
    with mem.alloc_like(x) as buf:
"""
download = upload + "        buf.upload(x)\n"
pin = allocator + "    with mem.pinned(4) as pin:\n"
stream = allocator + """    stream = mem.new_stream()
    try:
        mem.sync(stream)
    finally:
        mem.destroy_stream(stream)"""
pool = allocator + "    with mem.alloc(16) as buf:\n        print(buf.size)\n"
for key, note, prefix, body in [
    ("stream_ptr", "把可选的流句柄规范化成整数。None 和 0 均指向默认流。", memory, "print(dm.stream_ptr(None))"),
    ("load_library", "从默认目录或 lib_dir 加载 dev_memory 动态库。文件缺失时返回 None。", memory, "print(dm.load_library() is not None)"),
    ("cupy_available", "检查当前解释器能否导入 CuPy。GPU 与驱动的可用性需另行查询。", memory, "print(dm.cupy_available())"),
    ("require_cupy", "取得 CuPy 模块。如果导入失败，异常信息会包含传入的用途名称。",
     memory, 'if dm.cupy_available():\n    cp = dm.require_cupy("设备视图")\n    print(cp.__version__)'),
    ("cai_ptr", "读取 CUDA Array Interface v3 对象的设备地址和字节数，默认要求连续 float32 数据。示例需要 CuPy 和 CUDA。",
     "import cupy as cp\n" + memory, "x = cp.arange(4, dtype=cp.float32)\nptr, nbytes = dm.cai_ptr(x)\nprint(nbytes)"),
    ("DeviceAllocator", "管理一张设备上的缓冲区、内存池与传输。缺少动态库时可回退到主机内存，force_host=True 可显式选择该模式。",
     buffer, "        print(mem.mode, buf.nbytes)"),
    ("DeviceAllocator.available", "判断本次分配是否使用真实显存。在调用设备算子、事件和双缓冲接口前检查。",
     allocator, "    print(mem.available)"),
    ("DeviceAllocator.device", "读取分配器绑定的设备编号，主机回退模式为 -1。", allocator, "    print(mem.device)"),
    ("DeviceAllocator.mode", "查看分配器运行模式，如 cuda:0 或 host-fallback。", allocator, "    print(mem.mode)"),
    ("DeviceAllocator.current_device", "查询当前线程实际选择的 CUDA 设备编号。主机回退模式返回 -1。", allocator, "    print(mem.current_device())"),
    ("DeviceAllocator.cached_device", "读取本线程缓存的设备编号，外部代码切换设备后可与 current_device() 对比。",
     allocator, "    print(mem.cached_device(), mem.current_device())"),
    ("DeviceAllocator.alloc", "按元素数分配一维缓冲区，默认元素类型为 float32。退出内层 with 时归还缓冲区。",
     buffer, "        print(buf.size, buf.nbytes)  # 4 16"),
    ("DeviceAllocator.alloc_bytes", "按字节数申请缓冲区，默认使用 uint8。指定其他类型时应保证字节数能被元素大小整除。",
     allocator, "    with mem.alloc_bytes(64) as buf:\n        print(buf.dtype, buf.nbytes)"),
    ("DeviceAllocator.alloc_like", "按 NumPy 数组的元素个数和类型分配缓冲区，调用 upload 传入数据。", upload, "        buf.upload(x)"),
    ("DeviceAllocator.sync", "等待指定流完成，并回收已完成传输占用的暂存内存。省略流参数时同步默认流。",
     upload, "        buf.upload_async(x)\n        mem.sync()\n        print(buf.to_numpy())"),
    ("DeviceAllocator.new_stream", "创建非阻塞 CUDA 流并取得整数句柄。主机回退模式返回 0。", stream, ""),
    ("DeviceAllocator.destroy_stream", "用完自建流后释放其句柄。配合 finally 确保异常路径也能清理。", stream, ""),
    ("DeviceAllocator.pinned", "按元素个数申请锁页主机缓冲区，用于异步传输。with 块结束后归还给池。",
     pin, "        pin.array.fill(1.0)\n        print(pin.array)"),
    ("DeviceAllocator.trim", "释放池中的空闲块，返回块数与字节数。older_than 可限制仅清理已空闲指定秒数的块。", pool, "    print(mem.trim())"),
    ("DeviceAllocator.live_blocks", "列出当前仍在使用的内存块，便于对照正在持有的句柄。", buffer, "        print(len(mem.live_blocks))"),
    ("DeviceAllocator.free_blocks", "查看池中可复用的空闲块。缓冲句柄归还后，符合池策略的块会出现在这里。", pool, "    print(len(mem.free_blocks))"),
    ("DeviceAllocator.deferred_blocks", "查看句柄已释放但外部零拷贝视图仍在引用的块。", allocator, "    print(len(mem.deferred_blocks))"),
    ("DeviceAllocator.close", "关闭分配器并清理资源。应先结束所有外部视图的使用，常规代码可通过 with 自动关闭。",
     memory, "mem = dm.DeviceAllocator()\ntry:\n    print(mem.mode)\nfinally:\n    mem.close()"),
    ("DeviceAllocator.stats", "返回活动字节、峰值、池命中率、传输量等统计信息。", pool, '    print(mem.stats()["peak_live_bytes"])'),
    ("DeviceAllocator.leak_report", "生成可读的未释放块、外部引用与空闲块清单，适合定位仍存活的缓冲句柄。",
     buffer, "        print(mem.leak_report())"),
    ("PinnedBuffer", "通过分配器获取锁页内存句柄。array 是共享存储的 NumPy 视图，退出 with 前如需保留内容应复制。",
     pin, "        pin.array.fill(3)\n        values = pin.array.copy()"),
    ("PinnedBuffer.ptr", "在句柄有效期内读取锁页主机内存地址。", pin, "        print(pin.ptr == pin.array.ctypes.data)"),
    ("PinnedBuffer.as_numpy", "获得共享底层内存的 NumPy 视图。需要在句柄释放后继续访问时先调用 copy()。",
     pin, "        pin.as_numpy().fill(2)\n        values = pin.as_numpy().copy()"),
    ("PinnedBuffer.release", "显式归还锁页缓冲区。每个句柄只归还一次。", allocator, "    pin = mem.pinned(4)\n    pin.release()"),
    ("DeviceBuffer", "由分配器创建的缓冲句柄，支持同步传输、异步传输和上下文管理。", download, "        print(buf.to_numpy())"),
    ("DeviceBuffer.assert_current_device", "在跨设备调用前校验缓冲区和当前线程的设备是否一致。", buffer, '        buf.assert_current_device(what="forward")'),
    ("DeviceBuffer.upload", "将类型和字节数一致、C 连续的主机数组复制到当前缓冲区，返回句柄本身。", upload, "        buf.upload(x)\n        print(buf.to_numpy())"),
    ("DeviceBuffer.download", "把缓冲区内容复制到调用方提供的同类型、等字节、C 连续数组，并返回目标数组。", download, "        result = np.empty_like(x)\n        buf.download(result)\n        print(result)"),
    ("DeviceBuffer.to_numpy", "新建一维 NumPy 数组并同步复制缓冲区内容，必要时自行 reshape。", download, "        print(buf.to_numpy().reshape(2, 2))"),
    ("DeviceBuffer.upload_async", "发起异步上传。普通 NumPy 输入会先经锁页暂存，读取结果前应同步传输流。",
     upload, "        buf.upload_async(x)\n        mem.sync()\n        print(buf.to_numpy())"),
    ("DeviceBuffer.download_async", "异步下载到锁页目标。在同步完成前保持源和目标存活，随后读取目标数组。",
     download, "        with mem.pinned(x.size) as pin:\n            buf.download_async(pin.array)\n            mem.sync()\n            print(pin.array)"),
    ("DeviceBuffer.as_cupy", "需要 CuPy 和真实设备内存。取得带租约的零拷贝视图，在释放缓冲区前结束对视图的使用。",
     download, "        if mem.available and dm.cupy_available():\n            view = buf.as_cupy()\n            print(view.get())\n            del view"),
    ("DeviceBuffer.release", "显式归还一次缓冲句柄。外部视图仍持有租约时需先结束视图使用。",
     allocator, "    buf = mem.alloc(4)\n    buf.release()\n    print(buf.released)"),
]:
    add("utils.dev_memory." + key, note, prefix + body)
for key, note in [
    ("nbytes", "读取请求的有效字节数，上传和下载按此值检查长度。"),
    ("capacity", "读取分配器实际保留的容量，池化分配时可能大于 nbytes。"),
    ("size", "读取元素个数，等于有效字节数除以单个元素字节数。"),
    ("dtype", "读取缓冲区元素的 NumPy 数据类型。"),
    ("device", "读取缓冲区所属设备编号，主机回退模式为 -1。"),
    ("name", "读取分配时指定的名称，用于对应内存报告中的条目。"),
    ("released", "判断句柄是否已归还，归还后应停止使用其内存。"),
    ("leases", "读取当前仍持有这段内存的外部租约数。"),
    ("allocator", "取得创建该缓冲区的分配器实例，便于查询统计或执行同步。"),
    ("ptr", "获取当前有效地址。只有 mem.available 为真时才可作为设备地址提供给 CUDA。"),
]:
    add("utils.dev_memory.DeviceBuffer." + key, note, buffer + f"        print(buf.{key})")

event = allocator + """    if mem.available:
        event = mem.create_event()
        try:
            mem.record_event_on(event)
            mem.event_sync(event)
            print(mem.event_done(event))
        finally:
            mem.destroy_event(event)"""
for key, note in [
    ("create_event", "创建事件句柄，默认只用于同步。计时场景需设置 timed=True。"),
    ("record_event_on", "把事件插入指定流，省略流时记录在默认流。"),
    ("event_sync", "阻塞主机线程直到指定事件完成。"),
    ("event_done", "以非阻塞方式查询事件是否完成，返回布尔值。"),
    ("destroy_event", "释放已创建的事件句柄。使用 finally 确保正常和异常路径都能清理。"),
]:
    add("utils.dev_memory.DeviceAllocator." + key, "需要 CUDA 设备与 dev_memory 动态库。" + note, event)
add("utils.dev_memory.DeviceAllocator.wait_event", "在目标 CUDA 流中建立对已记录事件的依赖，使其后续任务等待源流到达该事件。",
    allocator + """    if mem.available:
        event = mem.create_event()
        stream = mem.new_stream()
        try:
            mem.record_event_on(event)
            mem.wait_event(event, stream)
            mem.sync(stream)
        finally:
            mem.destroy_stream(stream)
            mem.destroy_event(event)""")
add("utils.dev_memory.DeviceAllocator.event_elapsed", "返回两个 CUDA 计时事件之间经过的毫秒数。先等待结束事件，再读取结果。",
    allocator + """    if mem.available:
        start = mem.create_event(timed=True)
        end = mem.create_event(timed=True)
        try:
            mem.record_event_on(start)
            mem.record_event_on(end)
            mem.event_sync(end)
            print(mem.event_elapsed(start, end))
        finally:
            mem.destroy_event(end)
            mem.destroy_event(start)""")
pipeline = "import numpy as np\n" + allocator + """    if mem.available:
        with mem.double_buffer(4, slots=2) as pipe:
            for i in range(3):
                slot = pipe.next()
                slot.upload_async(np.full(4, i, dtype=np.float32))
                # 在此向 slot.compute_stream 提交使用 slot.buffer 的计算。
                slot.done()
            pipe.sync()"""
for key, note in [
    ("DeviceAllocator.double_buffer", "按单槽元素数创建多槽流水线，让复制和计算使用不同的流。slots 至少为 2。"),
    ("DoubleBuffer", "通过分配器创建双缓冲流水线。依次取槽、异步上传、提交计算、调用 done 标记本轮完成。"),
    ("DoubleBuffer.next", "轮转取得下一个槽。每次提交后调用 slot.done()，供下次复用时等待计算完成。"),
    ("DoubleBuffer.sync", "等待复制流和计算流全部完成，之后可读取流水线的最终结果。"),
]:
    add("utils.dev_memory." + key, "需要 CUDA 设备与 dev_memory 动态库。" + note, pipeline)
add("utils.dev_memory.DoubleBuffer.close", "同步并释放流水线的事件、槽缓冲和自建流。使用 with 时自动调用。",
    allocator + """    if mem.available:
        pipe = mem.double_buffer(4)
        try:
            print(pipe.next().index)
        finally:
            pipe.close()""")

for key, note, example in [
    ("DevMemError", "捕获分配、设备操作和传输中的显存管理异常。异常的 code 字段用于诊断底层错误。",
     """with dm.DeviceAllocator() as mem:
    try:
        mem.alloc(0)
    except dm.DevMemError as err:
        print(err.code, str(err))"""),
    ("InvalidArgumentError", "处理非法大小、类型不一致或数组非连续等参数错误。样例故意使用零长度。",
     """with dm.DeviceAllocator() as mem:
    try:
        mem.alloc(0)
    except dm.InvalidArgumentError as err:
        print(err)"""),
    ("BufferReleasedError", "在使用或再次归还已释放的缓冲区时捕获此异常。",
     """with dm.DeviceAllocator() as mem:
    buf = mem.alloc(4)
    buf.release()
    try:
        print(buf.ptr)
    except dm.BufferReleasedError:
        print("已归还")"""),
    ("AllocatorClosedError", "当代码试图在已关闭的分配器中申请缓冲区时捕获此异常。",
     """mem = dm.DeviceAllocator()
mem.close()
try:
    mem.alloc(4)
except dm.AllocatorClosedError:
    print("需创建新分配器")"""),
    ("DeviceError", "处理跨设备调用或主机缓冲区无法导出 CUDA 视图的情况。示例显式使用主机回退模式。",
     """with dm.DeviceAllocator(force_host=True) as mem:
    with mem.alloc(4) as buf:
        try:
            dm.cai_ptr(buf)
        except dm.DeviceError:
            print("当前为主机内存")"""),
    ("BufferLeasedError", "存在外部视图时显式释放缓冲区会触发此异常。先结束视图的使用，再由上下文归还缓冲区。",
     """with dm.DeviceAllocator() as mem:
    if mem.available and dm.cupy_available():
        with mem.alloc(4) as buf:
            view = buf.as_cupy()
            try:
                buf.release()
            except dm.BufferLeasedError:
                print(buf.leases)
            finally:
                del view"""),
    ("MemoryCorruptionError", "开启 debug 时，归还缓冲区会检查边界哨兵。捕获异常后可记录出错的缓冲名称。",
     """with dm.DeviceAllocator(debug=True) as mem:
    buf = mem.alloc(4, name="features")
    try:
        buf.release()
    except dm.MemoryCorruptionError:
        print(buf.name)
        raise"""),
    ("OutOfMemoryError", "在设备内存不足时捕获分配错误，可检查池和活动块统计。",
     """with dm.DeviceAllocator() as mem:
    try:
        with mem.alloc(1024) as buf:
            print(buf.capacity)
    except dm.OutOfMemoryError:
        print(mem.stats())
        raise"""),
    ("LibraryNotFoundError", "严格要求原生库的应用可在 load_library() 返回 None 时抛出该异常。",
     """def require_native():
    lib = dm.load_library()
    if lib is None:
        raise dm.LibraryNotFoundError("请先编译 dev_memory")
    return lib

try:
    native = require_native()
except dm.LibraryNotFoundError as err:
    print(err)"""),
]:
    add("utils.dev_memory." + key, note, memory + example)
