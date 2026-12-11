"""Tensor, autograd and functional operators. Each example has its own inputs."""

ENTRIES = {}


def add(name, text, code):
    ENTRIES["eneuro.base." + name] = text, code.strip()


TENSOR = """from eneuro.base import Tensor

x = Tensor([[1., 2.], [3., 4.]], requires_grad=True)
"""
add("Tensor", "把数组、列表或标量包装成张量。用 data 读取数值，反向传播后从 grad 读取梯度。默认设备为 CPU。", TENSOR + """
y = x * x
y.backward()
print(x.grad.data)  # [[2., 4.], [6., 8.]]
""")
for name, text in {
    "data": "读取底层 NumPy 或 CuPy 数组。直接修改数组会改变张量的值。",
    "shape": "返回各维长度组成的元组，本例是 (2, 2)。",
    "ndim": "读取维度数。矩阵有两个轴。",
    "size": "读取所有轴的长度之积，本例共有 4 个元素。",
    "stride": "读取每个轴前进一步所跨越的字节数，单位为字节。",
    "dtype": "读取底层数组的元素类型。需要控制精度时可在构造前指定 NumPy dtype。",
    "T": "返回轴顺序反转后的张量，二维输入会交换行和列。",
    "grad": "反向传播产生的梯度张量。首次反向传播前以及清空梯度后为 None。",
    "device": "读取张量所在设备的名称。CPU 张量返回字符串 cpu。",
    "requires_grad": "读取梯度标记。优化器据此筛选可训练参数，计算图记录由 Config.enable_backprop 控制。",
    "creator": "读取生成该结果的算子。直接构造的叶张量默认没有创建者。",
}.items():
    setup = {"grad": "(x * x).backward()\n", "creator": "x = x * 2\n"}.get(name, "")
    add("Tensor." + name, text, TENSOR + setup + f"print(x.{name})")

for method, description, call in [
    ("to", "将数据移到目标设备并返回张量。跨设备移动时要接收返回值，cuda 需要 CuPy 和可用的 GPU。", 'x = x.to("cpu")\nprint(x.device)'),
    ("reshape", "按新形状排列元素。一个维度可以写成 -1，由总元素数推算。", "print(x.reshape(1, -1).shape)  # (1, 4)"),
    ("transpose", "按轴编号重排维度。例如 1, 0 表示将第二个轴放到最前面。", "print(x.transpose(1, 0).data)"),
    ("stack", "沿新增的第 0 轴堆叠同形状、同设备的非空张量序列，常用于组装批次。", "print(Tensor.stack([x, x]).shape)  # (2, 2, 2)"),
    ("sum", "按轴求和并重新包装数组。需要沿求和运算反传时使用 F.sum(x, keepdims=None)。", "print(x.sum(axis=0).data)  # [4. 6.]"),
    ("mean", "沿指定轴取平均值。当前实现把 keepdims 传入 NumPy 的 dtype 位置，CPU 上显式传 None，再用 reshape 恢复单维。", "print(x.mean(axis=1, keepdims=None).reshape(-1, 1).shape)  # (2, 1)"),
    ("argmax", "返回最大元素的索引。分类任务对每行分数使用 axis=1，结果是底层数组或标量。", "print(x.argmax(axis=1))  # [1 1]"),
    ("matmul", "执行矩阵乘法，左矩阵的列数应与右矩阵的行数一致。", "print(x.matmul(x.T).data)"),
    ("dot", "矩阵乘法 matmul 的别名，可用来计算特征与权重的乘积。", "print(x.dot(Tensor([[1.], [2.]])).data)"),
    ("backward", "从结果反向累加梯度。默认用全 1 张量作为起始梯度，retain_grad=True 保留中间节点梯度。", "y = x * x\ny.backward(retain_grad=True)\nprint(x.grad.data, y.grad.data)"),
    ("cleargrad", "把当前张量的梯度重置为 None，避免下一批累加上一次的结果。", "(x * 2).backward()\nx.cleargrad()\nprint(x.grad)"),
    ("set_creator", "手动绑定创建算子并更新代数。自定义算子通过 Function 调用时会自动完成此步骤。", "y = x * 2\nop = y.creator\ny.unchain()\ny.set_creator(op)\nprint(y.generation)"),
    ("unchain", "断开当前张量与创建算子的连接，保留当前数值。", "y = x * 2\ny.unchain()\nprint(y.creator)  # None"),
    ("unchain_backward", "断开当前算子输入与其前驱的连接，用于限定梯度传播范围。", "y = x * 2\nz = y * 3\nz.unchain_backward()\nprint(y.creator)"),
    ("using_config", "当前版本的实例方法是空实现。需要临时切换计算图记录时，使用 Config.using_config 上下文。", 'from eneuro.base import Config\nx.using_config("enable_backprop", False)\nwith Config.using_config("enable_backprop", False):\n    print((x * 2).creator)'),
]:
    add("Tensor." + method, description, TENSOR + call)

PARAM = """from eneuro.base import Parameter

w = Parameter([2.0], name="weight")
"""
add("Parameter", "用可训练张量保存权重或偏置。作为 Layer 属性赋值后会被自动注册。", PARAM + "print(w.name, w.requires_grad)")
add("Parameter.backward", "对参数本身启动反向传播，默认起始梯度为全 1。训练通常从损失张量调用 backward。", PARAM + "w.backward()\nprint(w.grad.data)")

# These two module-level stubs call super() without a bound instance.
STATE = """from eneuro import nn
from eneuro.base import core

model = nn.Sequential(nn.Linear(2, in_size=3))
"""
add("core.to_dict", "这个旧的模块级函数会触发 RuntimeError。导出模型时请使用已构建实例的 to_dict 方法。", STATE + """try:
    state = core.to_dict()
except RuntimeError:
    state = model.to_dict()
print(state["params"].keys())""")
add("core.from_dict", "这个旧的模块级函数会触发 RuntimeError。使用同结构模型的 from_dict 方法恢复权重。", STATE + """state = model.to_dict()
try:
    core.from_dict(state)
except RuntimeError:
    model.from_dict(state)""")
for name, text, code in [
    ("Config", "读取全局训练和计算图开关。临时设置会在退出对应上下文时恢复。", "print(Config.train, Config.enable_backprop)"),
    ("Config.using_config", "在 with 代码块内替换一个现有配置属性，退出时还原原值。", 'with Config.using_config("train", False):\n    print(Config.train)'),
    ("Config.test_mode", "让 Dropout、BatchNorm 等读取推理模式。评估时通常与 no_grad 一起使用。", "with Config.test_mode(), Config.no_grad():\n    print(Config.train, Config.enable_backprop)"),
    ("Config.no_grad", "暂停记录反向传播图以节省推理内存。返回结果的 creator 为 None。", "with Config.no_grad():\n    print((Tensor([2.]) * 3).creator)"),
]:
    add(name, text, "from eneuro.base import Config, Tensor\n\n" + code)
add("as_array", "取出 Tensor 的原始数组，或把数值标量变成零维数组。", "from eneuro.base import as_array, Tensor\n\nprint(as_array(Tensor([1, 2])))")
add("as_Tensor", "把 NumPy 或 CuPy 数组包装到对应设备。传入 Tensor 时直接返回原对象。", "import numpy as np\nfrom eneuro.base import as_Tensor\n\nprint(as_Tensor(np.eye(2)).shape)")
add("setup_tensor", "为 Tensor 绑定算术运算符、切片、dot 和 matmul。导入 base 时已调用。", "from eneuro.base import setup_tensor, Tensor\n\nsetup_tensor()\nprint((Tensor([1.]) + 2).data)")

CUSTOM = """from eneuro.base import Tensor
from eneuro.base.core import Function

class Double(Function):
    def forward(self, x):
        return x * 2

    def backward(self, gy):
        return gy * 2

x = Tensor([3.], requires_grad=True)
y = Double()(x)
y.backward()
print(y.data, x.grad.data)  # [6.] [2.]
"""
for name, text in [
    ("Function", "继承 Function 实现新算子。每次前向创建一个算子实例，通过调用实例自动记录输入和输出。"),
    ("Function.forward", "在子类中接收解包后的数组，返回数组或数组元组，框架负责包装为 Tensor。"),
    ("Function.backward", "为每个可微输入返回对应梯度 Tensor，顺序与前向输入一致。示例把上游梯度乘以 2。"),
]:
    add("core." + name, text, CUSTOM)
for name, desc, args in [
    ("square", "逐元素平方。", "x"), ("exp", "逐元素计算自然指数。", "x"),
    ("neg", "逐元素取相反数，等价于 -x。", "x"), ("add", "逐元素相加，支持广播。", "x, 2"),
    ("sub", "逐元素计算第一个参数减第二个参数。", "x, 2"), ("rsub", "反向减法，本例计算 2 - x。", "x, 2"),
    ("mul", "逐元素相乘，矩阵乘法使用 matmul。", "x, 2"), ("div", "逐元素相除，本例计算 x / 2。", "x, 2"),
    ("rdiv", "反向除法，本例计算 2 / x。", "x, 2"), ("pow", "逐元素求幂，第二个参数是指数。", "x, 3"),
    ("is_array", "判断对象是否为 NumPy 或 CuPy 数组。", "x.data"),
    ("is_tensor", "判断对象是否为 Tensor 或其子类实例。", "x"),
    ("get_array_module", "根据输入设备选择 NumPy 或 CuPy 数组模块。", "x"),
]:
    add("core." + name, desc, f"from eneuro.base import Tensor, core\n\nx = Tensor([1., 2.])\nprint(core.{name}({args}))")

F = """import numpy as np
from eneuro.base import Tensor, functions as F

"""
MATRIX = F + "x = Tensor(np.array([[1., 2.], [3., 4.]], dtype=np.float32))\n"
IMAGE = F + "x = Tensor(np.arange(32, dtype=np.float32).reshape(1, 2, 4, 4))\n"
KERNEL = IMAGE + "w = Tensor(np.ones((2, 2, 3, 3), dtype=np.float32))\n"
BN = IMAGE + """gamma = Tensor(np.ones(2, dtype=np.float32))
beta = Tensor(np.zeros(2, dtype=np.float32))
mean = Tensor(np.zeros(2, dtype=np.float32))
var = Tensor(np.ones(2, dtype=np.float32))
"""
for name, text, example in [
    ("Sin", "按弧度逐元素求正弦。", "x"), ("Cos", "按弧度逐元素求余弦。", "x"),
    ("Exp", "逐元素计算 e 的 x 次幂。", "x"), ("Tanh", "逐元素计算双曲正切，将结果映射到 -1 和 1 之间。", "x"),
    ("Log", "对正数逐元素取自然对数。", "x"),
]:
    add("functions." + name, text, MATRIX + f"print(F.{name}()({example}).data)")

for name, desc, args in [
    ("get_array_module", "获取与当前张量或数组匹配的 NumPy 或 CuPy 模块。", "x"),
    ("to_xp", "将张量的底层数组转换到指定的数组模块，示例取回 CPU 数组。", "x, np"),
    ("reshape", "保留总元素数并转换形状，可用一个 -1 自动推算维度。", "x, (1, -1)"),
    ("transpose", "按 axes 给出的顺序排列轴，默认反转全部轴。", "x, (1, 0)"),
    ("get_item", "按索引或切片取值，等价于本例的 x[:, 0]。", "x, (slice(None), 0)"),
    ("expand_dims", "在指定位置插入长度为 1 的轴。", "x, axis=1"),
    ("flatten", "保留第 0 维批次，将其余维度展平为特征向量。", "x.reshape(2, 1, 2)"),
    ("sum", "按指定轴求和并保留梯度路径。当前 NumPy 路径将 keepdims 传给 dtype，需显式传 None。", "x, axis=0, keepdims=None"),
    ("mean", "按给定轴计算均值。当前 NumPy 路径将 keepdims 传给 dtype，需显式传 None。", "x, axis=1, keepdims=None"),
    ("average", "先求和，再按约简的元素数取平均。当前 NumPy 路径需显式传 keepdims=None。", "x, axis=0, keepdims=None"),
    ("sum_to", "沿广播扩展过的维度求和，恢复目标形状。", "x, (1, 2)"),
    ("broadcast_to", "将长度为 1 的维度广播到目标形状。", "x[:1], (3, 2)"),
    ("matmul", "将 (N, D) 与 (D, K) 两个矩阵相乘，输出 (N, K)。", "x, x.T"),
    ("linear", "计算 x 与权重 W 的矩阵乘积，再加可选偏置 b。W 按输入维、输出维排列。", "x, Tensor([[1.], [2.]]), Tensor([0.5])"),
    ("sigmoid", "将每个分数映射到 0 和 1 之间，适合计算独立二分类概率。", "x"),
    ("relu", "把负数截断到 0，正数原样通过。可以直接作为 Sequential 的一层。", "x - 2"),
    ("softmax", "沿类别轴归一化分数，每行概率和为 1。使用交叉熵损失时直接传入原始分数。", "x, axis=1"),
    ("max", "沿给定轴取最大值，分类索引用 Tensor.argmax 获取。", "x, axis=1"),
    ("min", "沿给定轴取最小值，keepdims=True 保留该轴。", "x, axis=0, keepdims=True"),
    ("cast", "将输入转换为 float16 张量。", "x"), ("downcast", "将精度高于 float16 的张量降到 float16。", "x"),
    ("upcast", "将低精度张量提升到 float32。", "F.downcast(x)"),
    ("fake_quantize", "模拟整数量化及反量化的舍入误差，输出仍为浮点值。", 'x, dtype="int8"'),
    ("fake_dequantize", "保持伪量化后的浮点值，用作量化感知训练中的反量化边界。", "F.fake_quantize(x)"),
    ("quantize", "按 scale 和 zero_point 将浮点输入映射到整数范围，超界值会截断。", 'x, 0.05, 0, dtype="int8"'),
    ("dequantize", "用量化时相同的比例和零点还原浮点近似值。", "F.quantize(x, 0.05, 0), 0.05, 0"),
]:
    add("functions." + name, desc, MATRIX + f"print(F.{name}({args}))")

for name, desc, args in [
    ("get_backend_capabilities", "查询当前环境中算子后端的支持情况，返回能力字典。", ""),
    ("type_precedence", "按数据类型类别和字节数计算类型的排序键。", 'np.dtype("float32")'),
    ("compare_dtype_greater", "判断第一种类型的优先级是否高于第二种类型。", '"float32", "float16"'),
    ("compare_dtype_equal", "比较两种类型的类别优先级和元素字节数。", 'np.dtype("float32"), "float32"'),
    ("get_qmin_qmax", "返回量化目标整数类型的最小值和最大值。", '"int8"'),
    ("get_conv_outsize", "根据单个空间轴的输入尺寸、核、步幅、填充和膨胀系数计算卷积输出长度。", "28, 3, 2, 1"),
    ("get_deconv_outsize", "推算转置卷积在单个空间轴上的输出长度。", "14, 4, 2, 1"),
    ("pair", "将单个整数扩展为高宽二元组，元组输入可分别指定两个方向。", "3"),
]:
    add("functions." + name, desc, F + f"print(F.{name}({args}))")

for name, desc, inputs, args in [
    ("pooling", "对 NCHW 输入做二维最大池化。本例用不重叠的 2×2 窗口将高宽减半。", IMAGE, "x, 2, stride=2"),
    ("average_pooling", "取每个窗口的平均值进行下采样。", IMAGE, "x, 2, stride=2"),
    ("global_average_pooling", "对高、宽同时取平均，将 (N, C, H, W) 变为 (N, C, 1, 1)。", IMAGE, "x"),
    ("conv2d", "卷积核形状为 (输出通道, 输入通道, 核高, 核宽)。本例以 1 像素填充保留空间尺寸。", KERNEL, "x, w, pad=1"),
    ("deconv2d", "二维转置卷积。权重前两维依次为输入、输出通道，可显式传入 outsize。", KERNEL, "x, w, stride=2, pad=1"),
    ("grouped_conv2d", "将通道等分为 groups 组。每个卷积核只连接同组的输入通道。", KERNEL, "x, w[:, :1], groups=2"),
    ("depthwise_conv2d", "每个输入通道单独卷积，卷积核第二维为 1。", KERNEL, "x, w[:, :1]"),
    ("fused_conv_relu", "连续执行卷积与 ReLU，输出为激活后的特征图。", KERNEL, "x, w, Tensor(np.zeros(2, np.float32)), pad=1"),
    ("batch_norm", "为二维特征或 NCHW 特征按通道归一化。使用 Config.test_mode() 切换推理统计量。", BN, "x, gamma, beta, mean, var"),
    ("batch_norm2d", "第一个参数是输入、缩放和偏移组成的三元组。训练时更新通道运行均值和方差。", BN, "(x, gamma, beta), mean, var"),
    ("fused_conv_bn_relu", "顺序融合卷积、批归一化与 ReLU。偏置、仿射参数和运行统计量长度均等于输出通道数。", BN + "w = Tensor(np.ones((2, 2, 3, 3), np.float32))\n", "x, w, beta, gamma, beta, mean, var, pad=1"),
    ("im2col", "展开滑动窗口，每行包含一个窗口的所有通道和像素。", IMAGE, "x, 2"),
    ("col2im", "按原输入形状把窗口数据叠加回图像，重叠位置会累加。", IMAGE, "F.im2col(x, 2), x.shape, 2"),
    ("im2col_array", "直接对原生数组展开卷积窗口，返回数组。", IMAGE, "x.data, (2, 2), (1, 1), (0, 0)"),
    ("col2im_array", "将数组形式的窗口梯度加回 NCHW 输入形状。", IMAGE + "col = F.im2col_array(x.data, (2, 2), (1, 1), (0, 0))\n", "col, x.shape, (2, 2), (1, 1), (0, 0)"),
    ("conv2d_backward_input_array", "从上游梯度和卷积核计算输入梯度。带步幅时可指定原始空间大小 out_h、out_w。", KERNEL, "x.data, w.data, pad=1"),
]:
    add("functions." + name, desc, inputs + f"print(F.{name}({args}).shape)")
