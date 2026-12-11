"""Model, data, loss, optimization, and training API examples."""

ENTRIES = {}


def add(name, text, code):
    ENTRIES["eneuro." + name] = text, code.strip()


NN = """import numpy as np
from eneuro import nn
from eneuro.base import Tensor, functions as F

"""
MODEL = NN + """model = nn.Sequential(nn.Linear(8, in_size=2), F.relu, nn.Linear(3, in_size=8))
x = Tensor(np.ones((4, 2), np.float32))
"""
CUSTOM = NN + """class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, in_size=2)

    def forward(self, x):
        return self.head(x)

model = Classifier()
print(model(Tensor([[1., 2.]])).shape)  # (1, 3)
"""
add("nn.Module", "继承模型基类，在构造函数中注册子层，在 forward 中连接各层。使用 model(x) 执行前向传播。", CUSTOM)
add("nn.module.Layer", "所有层的基类。继承后实现 forward，作为实例属性赋值的 Parameter 和子层会自动注册。", NN + """class Scale(nn.module.Layer):
    def forward(self, x):
        return x * 2

print(Scale()(Tensor([3.])))""")
add("nn.Module.forward", "在子类中定义输入到输出的映射。调用模型实例时框架会执行该方法并触发已注册的钩子。", CUSTOM)
for name, desc, code in [
    ("params", "按层名递归迭代已注册参数。包括冻结参数和批归一化的运行统计量。", "for p in model.params():\n    print(p.name, p.shape)"),
    ("named_parameters", "迭代完整路径和参数对象，路径使用斜杠分隔，适合核对待保存的权重。", "for name, p in model.named_parameters():\n    print(name, p.shape)"),
    ("get_params_list", "将注册参数收集为列表，交给优化器按 requires_grad 筛选。", "opt = nn.optim.Adam(model.get_params_list(), lr=0.001)"),
    ("cleargrads", "清空模型下所有参数的梯度。手写训练循环时，可在每批反向传播之前调用。", "model(x).backward()\nmodel.cleargrads()\nprint(model.l0.W.grad)"),
    ("to", "递归迁移模型参数并返回模型实例。使用 cuda 时需要 CuPy 和可用的 GPU。", 'model.to("cpu")\nprint(model(x).device)'),
    ("initialize_weights", "在训练或加载权重之前统一初始化可训练的全连接及卷积权重。未推断输入大小的层会在首次前向时使用新方案。", 'model.initialize_weights("kaiming_normal")\nprint(model.l0.W.shape)'),
    ("to_dict", "返回包含模型信息和参数值的字典。先执行前向传播可初始化所有延迟创建的权重。", "model(x)\nstate = model.to_dict()\nprint(state['params'].keys())"),
    ("from_dict", "按路径把已保存的参数字典载入同结构模型。应事先构造好子层。", "state = model.to_dict()\nmodel.from_dict(state)\nprint(model(x).shape)"),
    ("register_forward_hook", "注册前向回调，参数依次为层、输入元组和输出。结束观察后用句柄移除。", "handle = model.l0.register_forward_hook(lambda layer, xs, y: print(y.shape))\nmodel(x)\nhandle.remove()"),
    ("register_backward_hook", "注册反向回调，接收输入梯度和输出梯度序列。需要在前向调用之前安装。", "handle = model.l0.register_backward_hook(lambda dx, dy: print(dy[0].shape))\nmodel(x).backward()\nhandle.remove()"),
]:
    add("nn.Module." + name, desc, MODEL + code)

for name, desc, init, shape in [
    ("Linear", "对每个样本执行仿射变换。第一个参数是输出宽度，输入宽度可由首批数据推断。示例把 4 个特征映射成 3 个分数。", 'Linear(3, in_size=4, weight_init="xavier_uniform")', (2, 4)),
    ("Conv2d", "对 NCHW 图像做二维卷积。第一个参数是输出通道数，pad=1 与 3×3 卷积核配合可保持高宽。", "Conv2d(8, 3, in_channels=3, pad=1)", (2, 3, 16, 16)),
    ("Deconv2d", "用可训练的转置卷积上采样。4×4 核配合步幅 2 和填充 1 可把高宽翻倍。", "Deconv2d(3, 4, stride=2, pad=1, in_channels=8)", (2, 8, 8, 8)),
    ("BatchNorm", "按特征通道做批归一化。矩阵用 num_dims=2，图像使用默认值 4。推理时进入 Config.test_mode()。", "BatchNorm(4, num_dims=2)", (4, 4)),
    ("BatchNorm2d", "对 NCHW 特征图做通道归一化。训练时维护 running_mean 和 running_var，输出形状与输入一致。", "BatchNorm2d(8)", (2, 8, 4, 4)),
    ("Sequential", "按传入顺序执行各层和可调用函数。当前层的输出作为下一层的输入，最后一层输出原始分数。", "Sequential(nn.Linear(8), F.relu, nn.Linear(3))", (2, 4)),
    ("MLP", "用列表指定各全连接层的输出宽度。仅隐藏层应用 activation，末层输出原始分数。", "MLP([16, 3], activation=F.relu)", (2, 4)),
    ("ResidualBlock", "将两层卷积的结果与跳连相加。通道数或空间分辨率变化时用 downsample=True 对齐两条路径。", "ResidualBlock(8, 16, stride=2, downsample=True)", (2, 8, 8, 8)),
    ("CNNWithPooling", "两组卷积和池化后接全连接分类头。末层已经执行 Softmax，输出每类概率。", "CNNWithPooling(in_channels=3, num_classes=5)", (2, 3, 16, 16)),
    ("LeNet", "构造两层卷积的 LeNet 分类器。单通道 28×28 图像输入后，每个样本得到 10 个类别分数。", "LeNet(in_channels=1, num_classes=10)", (2, 1, 28, 28)),
    ("AlexNet", "面向小图像的 AlexNet 变体。使用 in_channels 匹配图像通道，num_classes 指定输出宽度。", "AlexNet(in_channels=3, num_classes=5)", (1, 3, 32, 32)),
    ("VGG", "用 cfg 选择 VGG11、VGG13 或 VGG16。五次池化要求输入高宽至少为 32。", 'VGG(cfg="VGG11", num_classes=5)', (1, 3, 32, 32)),
    ("ResNet18", "四个残差阶段后做全局平均池化和分类。输出形状为 (批量, 类别数)。", "ResNet18(in_channels=3, num_classes=5)", (1, 3, 32, 32)),
    ("module.FrozenBackbone", "冻结传入骨干网络的参数，并在推理模式下提取特征。适合仅训练新分类头。", "module.FrozenBackbone(nn.Linear(8, in_size=4))", (2, 4)),
    ("module.FusedConvReLU", "把卷积和激活封装成一层。普通卷积使用融合算子，分组卷积走分步计算。", "module.FusedConvReLU(8, 3, pad=1)", (2, 3, 8, 8)),
    ("module.FusedConvBNReLU", "把卷积、归一化和 ReLU 组合成一层，保留可训练参数和通道运行统计量。", "module.FusedConvBNReLU(8, 3, pad=1)", (2, 3, 8, 8)),
]:
    add("nn." + name, desc, NN + f"layer = nn.{init}\nx = Tensor(np.ones({shape}, np.float32))\nprint(layer(x).shape)")

add("nn.init.WEIGHT_INITS", "获取完整的权重初始化方案名称，可用于校验配置。", "from eneuro.nn.init import WEIGHT_INITS\n\nprint(WEIGHT_INITS)")
add("nn.init.normalize", "校验初始化名称并展开别名。kaiming、xavier 和 lecun 分别映射到标准方案。", 'from eneuro.nn import init\n\nprint(init.normalize("xavier"))  # xavier_uniform')
add("nn.init.make_weight", "指定数组模块和形状生成权重。fan_in 和 fan_out 表示每个单元的输入和输出连接数。", 'import numpy as np\nfrom eneuro.nn import init\n\nw = init.make_weight(np, (4, 8), "float32", "kaiming", fan_in=4, fan_out=8)\nprint(w.shape)')
for path, desc, call in [
    ("paddle_car.elu", "对负值应用 exp(x) - 1，非负值直接通过。", "elu(Tensor([-1., 0., 1.]))"),
    ("paddle_car.Dropout", "训练时按指定概率丢弃元素并缩放保留值。Config.test_mode() 下原样返回。", "Dropout(probability=0.2, seed=7)(Tensor(np.ones((2, 4), np.float32)))"),
    ("paddle_car.build_paddle_car", "构建五层卷积的转向角回归网络。传入 NCHW 图像，每张图输出一个连续值。", "build_paddle_car()(Tensor(np.zeros((1, 3, 66, 200), np.float32)))"),
    ("resnet18_regression.ResNet18Regressor", "对 RGB 图像执行回归。out_features 控制每张图预测的连续值数量。", "ResNet18Regressor(out_features=2)(Tensor(np.zeros((1, 3, 32, 32), np.float32)))"),
]:
    module, name = path.split(".")
    add("nn." + path, desc, f"import numpy as np\nfrom eneuro.base import Tensor\nfrom eneuro.nn.{module} import {name}\n\ny = {call}\nprint(y.shape)")

for fn, cls, desc, logits, targets in [
    ("meanSquaredError", "MSELoss", "用于回归，将所有输出的平方误差求和后除以批量大小。单输出回归可传入一维目标。", "[[1.], [3.]]", "[1., 2.]"),
    ("softmaxCrossEntropy", "SoftmaxWithLoss", "将原始类别分数转换成概率后计算平均负对数似然。用一维整数类别索引作标签。", "[[2., -1.], [0., 1.]]", "[0, 1]"),
    ("crossEntropyError", "CrossEntropyLoss", "对原始分数计算数值稳定的对数 Softmax 和交叉熵。标签可为一维类别索引或同形状的独热编码。", "[[2., -1.], [0., 1.]]", "[0, 1]"),
    ("sigmoidCrossEntropy", "SigmoidWithLoss", "用于二分类或多标签任务。分数与 0/1 标签形状一致，按样本数平均各输出的损失总和。", "[[1.], [-2.]]", "[[1.], [0.]]"),
]:
    for name, call in [(fn, fn), (cls, cls + "()")]:
        add("nn.loss." + name, desc, f"""from eneuro.base import Tensor
from eneuro.nn.loss import {name}

x = Tensor({logits}, requires_grad=True)
target = Tensor({targets})
loss = {call}(x, target)
loss.backward()
print(loss.data, x.grad.data)""")

OPT = """from eneuro.base import Parameter
from eneuro.nn import optim

w = Parameter([2.0])
"""
for opt, desc, args in [
    ("SGD", "沿梯度反方向更新参数。lr 控制步长，l1_lambda 和 l2_lambda 默认为 0。", "lr=0.05, l2_lambda=0.001"),
    ("MomentumSGD", "累积带动量的梯度更新。momentum 控制上一步速度的保留比例。", "lr=0.01, momentum=0.9"),
    ("Adam", "根据一阶和二阶矩估计自适应调整步长。训练期间持续复用同一个优化器实例。", "lr=0.001"),
]:
    code = OPT + f"opt = optim.{opt}([w], {args})\nopt.zero_grad()\n(w * w).backward()\nopt.step()\nprint(w.data)"
    add("nn.optim." + opt, desc, code)
    add("nn.optim." + opt + ".step", "用当前批次的梯度更新可训练参数。" + desc, code)
for suffix, desc, code in [
    ("", "优化器基类负责筛选可训练参数及保存状态。使用具体子类实现更新规则。", "print(isinstance(opt, optim.Optimizer))"),
    (".step", "在子类中实现一次参数更新。调用前先从损失执行反向传播。", "(w * w).backward()\nopt.step()\nprint(w.data)"),
    (".zero_grad", "将优化器管理的梯度置为 None。每批计算开始前执行一次。", "(w * w).backward()\nopt.zero_grad()\nprint(w.grad)"),
    (".to_dict", "导出学习率、正则化系数及累积状态，用于恢复训练。", "print(opt.to_dict())"),
    (".from_dict", "把保存的状态载入同类型、参数顺序一致的优化器。模型参数需要独立恢复。", "saved = opt.to_dict()\nopt.from_dict(saved)"),
]:
    add("nn.optim.Optimizer" + suffix, desc, OPT + "opt = optim.Adam([w], lr=0.001)\n" + code)

DATA = """import numpy as np
from eneuro.data import Dataset, DataLoader

class Points(Dataset):
    def prepare(self):
        self.data = np.array([[1, 0], [0, 1], [2, 1], [1, 2]], np.float32)
        self.label = np.array([0, 1, 0, 1])

"""
add("data.Dataset", "继承 Dataset 并在 prepare 中设置 data 和 label。索引时依次对样本和标签应用对应的变换。", DATA + "ds = Points(transform=lambda x: x / 2)\nprint(len(ds), ds[0])")
add("data.Dataset.prepare", "基类构造函数会自动调用此方法。可根据 self.train 决定加载哪个划分。无标签数据保留 label=None。", DATA + "print(Points(train=True)[0])")
add("data.DataLoader", "把样本对堆叠为 Tensor 批次。shuffle 控制打乱顺序，drop_last 丢弃不足一批的尾部。num_workers 大于 0 时启用线程预取。", DATA + "loader = DataLoader(Points(), batch_size=2, shuffle=True, num_workers=2)\nfor x, y in loader:\n    print(x.shape, y.shape)")
add("data.dataset.identity_transform", "默认的恒等变换，直接返回原样本或标签。", "from eneuro.data.dataset import identity_transform\n\nprint(identity_transform(3))")
IMAGE = """import numpy as np
from eneuro.base import Tensor
from eneuro.data import transform as T

img = Tensor(np.arange(192, dtype=np.uint8).reshape(8, 8, 3))
"""
for name, desc, args in [
    ("normalize", "按通道减去均值并除以标准差。对 HWC 图像分别传入每个通道的均值和标准差。", "img, [100, 100, 100], [50, 50, 50]"),
    ("to_range", "按图像实际最小值和最大值线性缩放。常量图像会填充为 min_out。", "img, min_out=-1, max_out=1"),
    ("hflip", "以概率 p 左右翻转 HWC 图像。p=1 表示每次都执行。", "img, p=1"),
    ("vflip", "以概率 p 上下翻转图像。", "img, p=1"),
    ("rotate", "绕图像中心旋转指定角度并保持原尺寸。省略 angle 时从 -15° 到 15° 采样。", "img, angle=10, p=1"),
    ("random_crop", "随机裁取指定高宽的区域。裁剪范围应小于等于原图大小。", "img, size=(6, 4), p=1"),
    ("adjust_hsv", "对 uint8 RGB 图像随机调整色调、饱和度和亮度。三个 gain 控制扰动范围。", "img, h_gain=0.1, s_gain=0.2, v_gain=0.1, p=1"),
    ("gaussian_blur", "用奇数尺寸的高斯核平滑图像，sigma 指定标准差。", "img, kernel_size=(3, 3), sigma=1, p=1"),
    ("random_noise", "为像素添加高斯噪声，裁剪到 0 至 255 后输出 uint8 图像。", "img, mean=0, std=5, p=1"),
]:
    add("data.transform." + name, desc, IMAGE + f"out = T.{name}({args})\nprint(out.shape, out.dtype)")
add("data.transform.compose", "将多个单参数变换按顺序组合，返回可传给 Dataset 的函数。", IMAGE + "augment = T.compose(lambda x: T.hflip(x, p=1), T.to_range)\nprint(augment(img).shape)")

TRAIN = DATA + """from eneuro import nn, train

model = nn.Sequential(nn.Linear(2, in_size=2))
opt = nn.optim.SGD(model.get_params_list(), lr=0.05)
trainer = train.Trainer(model, nn.loss.crossEntropyError, opt)
loader = DataLoader(Points(), batch_size=2)
"""
FIT = """# 这里用一批新样本验证
val = Points(train=False)
val.data = np.array([[3, 0], [0, 3]], np.float32)
val.label = np.array([0, 1])
valid = DataLoader(val, batch_size=2)
trainer.fit(loader, valid, epochs=2, batch_size=2, verbose=False)"""
add("train.Trainer", "将模型、损失函数和优化器组合成训练器。可传入 on_batch_end、on_epoch_end、on_train_end 接收进度。", TRAIN + FIT)
add("train.Trainer.fit", "按轮迭代训练和验证加载器，原地更新模型。批次由 DataLoader 划分。start_epoch 是起始下标，epochs 是结束上界。", TRAIN + FIT)
add("train.Trainer.compute_batch_gradients", "计算单批梯度，返回损失、样本数和按参数路径索引的梯度字典。权重更新由调用方执行。", TRAIN + "x, y = next(iter(loader))\nloss, n, grads = trainer.compute_batch_gradients(x, y)\nprint(loss, n, grads.keys())")
add("train.Trainer.init_early_stop", "设置早停条件。监控 loss 时越小越好，监控 acc 时越大越好。启用后按 patience 判断连续未改善轮数。", TRAIN + 'trainer.enable_early_stop = True\ntrainer.init_early_stop(patience=2, mode="loss", min_delta=0.001)\n' + FIT)
add("train.Trainer.request_stop", "请求训练器在当前轮结束时停止。可在训练回调或外部控制线程中调用。", TRAIN + "def stop(metrics):\n    trainer.request_stop()\n\ntrainer = train.Trainer(model, nn.loss.crossEntropyError, opt, on_epoch_end=stop)\n" + FIT)
for name, desc in [
    ("Evaluator", "传入已训练的模型和对应损失函数来创建评估器。需要记录曲线时可附加 visualizer。"),
    ("Evaluator.evaluate", "在评估模式遍历数据，返回按样本加权的损失与准确率。回归任务的准确率为 NaN。"),
]:
    add("train." + name, desc, TRAIN + FIT + "\nevaluator = train.Evaluator(model, nn.loss.crossEntropyError)\nprint(evaluator.evaluate(valid, verbose=False))")
for method, desc, code in [
    ("", "维护最近一次的值和加权平均值，可分别通过 val 和 avg 访问。", "print(meter)"),
    (".update", "把当前批次的平均值与样本数 n 计入总和及计数。", "meter.update(0.2, n=2)\nprint(meter.avg)"),
    (".reset", "清空历史值、累计和与样本计数，用于开始新一轮统计。", "meter.reset()\nprint(meter.count)"),
]:
    add("train.AverageMeter" + method, desc, 'from eneuro.train import AverageMeter\n\nmeter = AverageMeter("loss")\nmeter.update(0.5, n=4)\n' + code)
for name, desc, call in [
    ("accuracy", "以 K 为键返回 Top-K 准确率字典。多列分数可计算多个 K，一维预测类别用于 Top-1。", "accuracy(pred, target)[1]"),
    ("confusion_matrix", "按真实类别为行、预测类别为列累计样本数。两个输入均为一维类别索引。", "confusion_matrix(pred, target, num_classes=2)"),
    ("precision_recall_f1", "依次返回精确率、召回率和 F1。average 可取 macro、micro、weighted 或 none。", 'precision_recall_f1(pred, target, average="macro")'),
    ("ClassificationReport", "格式化每类的精确率、召回率、F1 和样本数，并统计多种平均值。", 'ClassificationReport(pred, target, class_names=["A", "B"])'),
    ("ClassificationReport.to_dict", "导出按类别名称及汇总方式索引的指标字典。", "ClassificationReport(pred, target).to_dict()"),
]:
    add("train." + name, desc, "from eneuro import train\n\npred = [0, 1, 1, 1]\ntarget = [0, 1, 0, 1]\nprint(train." + call + ")")

add("train.trainer.progress_bar", "在当前终端刷新训练进度。current、total 使用相同的计数单位，epoch 从 0 开始。",
    "from eneuro.train.trainer import progress_bar\n\nprogress_bar(32, 128, epoch=0, loss=0.31, acc=0.88)")
add("global_config.VISUAL_CONFIG", "读取全局特征图显示开关。具体算子还需启用自身的 visualize 选项。",
    'from eneuro.global_config import VISUAL_CONFIG\n\nprint(VISUAL_CONFIG["ENABLE_ALL_LAYERS"])')
add("global_config.visualize_model_first_batch",
    "在支持 OpenCV 窗口的桌面环境，对首批样本执行前向并显示已启用可视化的层。按键继续，结束后恢复全局开关。",
    """import numpy as np
from eneuro import nn
from eneuro.base import Tensor
from eneuro.global_config import visualize_model_first_batch

model = nn.Sequential(nn.Conv2d(4, 3, visualize=True))
batch = Tensor(np.ones((1, 1, 16, 16), np.float32))
visualize_model_first_batch(model, [(batch, None)])""")
