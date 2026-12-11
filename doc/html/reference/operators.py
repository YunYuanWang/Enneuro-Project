"""Class forms of the functional API, for users extending the computation graph."""

from .core import BN, F, IMAGE, KERNEL, MATRIX, ENTRIES as FUNCTIONS

ENTRIES = {}
for name, args in [
    ("Square", "()(x)"), ("Add", "()(x, x)"), ("Sub", "()(x, x)"), ("Mul", "()(x, x)"),
    ("Div", "()(x, x)"), ("Neg", "()(x)"), ("Exp", "()(x)"), ("Pow", "(3)(x)"),
]:
    desc = FUNCTIONS["eneuro.base.core." + name.lower()][0]
    ENTRIES["eneuro.base.core." + name] = desc, f"from eneuro.base import Tensor, core\n\nx = Tensor([1., 2.])\nprint(core.{name}{args})"

POOL = IMAGE + "pool = F.Pooling(2, stride=2)\ny = pool(x)\n"
for name, fn, inputs, call in [
    ("Reshape", "reshape", MATRIX, "((1, 4))(x)"),
    ("Transpose", "transpose", MATRIX, "((1, 0))(x)"),
    ("GetItem", "get_item", MATRIX, "(0)(x)"),
    ("Sum", "sum", MATRIX, "(axis=0, keepdims=None)(x)"),
    ("Mean", "mean", MATRIX, "(axis=1, keepdims=None)(x)"),
    ("SumTo", "sum_to", MATRIX, "((1, 2))(x)"),
    ("BroadcastTo", "broadcast_to", MATRIX, "((3, 2))(x[:1])"),
    ("MatMul", "matmul", MATRIX, "()(x, x.T)"),
    ("Linear", "linear", MATRIX, "()(x, x.T, Tensor([1., 0.]))"),
    ("Sigmoid", "sigmoid", MATRIX, "()(x)"),
    ("ReLU", "relu", MATRIX, "()(x - 2)"),
    ("Softmax", "softmax", MATRIX, "(axis=1)(x)"),
    ("Max", "max", MATRIX, "(axis=1)(x)"),
    ("Min", "min", MATRIX, "(axis=1)(x)"),
    ("Im2col", "im2col", IMAGE, "(2, 1, 0, True)(x)"),
    ("Col2im", "col2im", IMAGE, "(x.shape, 2, 1, 0, True)(F.im2col(x, 2))"),
    ("Conv2d", "conv2d", KERNEL, "(pad=1)(x, w, None)"),
    ("GroupedConv2d", "grouped_conv2d", KERNEL, "(groups=2)(x, w[:, :1], None)"),
    ("Deconv2d", "deconv2d", KERNEL, "(stride=2)(x, w, None)"),
    ("Pooling", "pooling", IMAGE, "(2, stride=2)(x)"),
    ("AveragePooling", "average_pooling", IMAGE, "(2, stride=2)(x)"),
    ("GlobalAveragePooling", "global_average_pooling", IMAGE, "()(x)"),
    ("BatchNorm2d", "batch_norm2d", BN, "(mean, var)(x, gamma, beta)"),
    ("FusedConvReLU", "fused_conv_relu", KERNEL, "(pad=1)(x, w, Tensor([0., 0.]))"),
    ("FusedConvBNReLU", "fused_conv_bn_relu", BN + "w = Tensor(np.ones((2, 2, 3, 3), np.float32))\n",
     "(running_mean=mean, running_var=var)(x, w, beta, gamma, beta)"),
    ("Cast", "cast", MATRIX, '("float16")(x)'),
    ("UpCast", "upcast", MATRIX, "()(F.downcast(x))"),
    ("DownCast", "downcast", MATRIX, "()(x)"),
    ("Quantize", "quantize", MATRIX, "(0.05, 0)(x)"),
    ("Dequantize", "dequantize", MATRIX, "(0.05, 0)(F.quantize(x, 0.05, 0))"),
    ("FakeQuantize", "fake_quantize", MATRIX, "()(x)"),
    ("FakeDequantize", "fake_dequantize", MATRIX, "()(F.fake_quantize(x))"),
]:
    desc = FUNCTIONS["eneuro.base.functions." + fn][0]
    if name == "BatchNorm2d":
        desc = "构造时绑定运行均值、方差，调用时依次传入特征图、缩放和偏移张量。"
    ENTRIES["eneuro.base.functions." + name] = desc, inputs + f"print(F.{name}{call})"

for name, desc, example in [
    ("GetItemGrad", "根据原张量的形状和切片位置，把切片梯度填回相应位置。", MATRIX + "print(F.GetItemGrad(0, x.shape)(x[0]))"),
    ("Pooling2DGrad", "通过已完成前向的池化实例，把梯度散射回每个最大值所在位置。", POOL + "print(F.Pooling2DGrad(pool)(Tensor(np.ones_like(y.data))))"),
    ("Pooling2DWithIndexes", "重用一次池化保存的索引，从同形状输入取出相应位置的值。", POOL + "print(F.Pooling2DWithIndexes(pool)(x))"),
    ("Conv2DGradW", "将前向卷积实例、输入和输出梯度组合起来求卷积核梯度。", KERNEL + "op = F.Conv2d()\ny = op(x, w, None)\nprint(F.Conv2DGradW(op)(x, Tensor(np.ones_like(y.data))))"),
    ("BatchNormFunction", "旧版批归一化实现。新模型优先用 nn.BatchNorm。", MATRIX + "print(F.BatchNormFunction()(x, Tensor([1., 1.]), Tensor([0., 0.])))"),
    ("CastRegistry", "检查哪些算子可以使用低精度，哪些算子需要提升精度。", F + "print(F.Linear in F.CastRegistry.cancast, F.Log in F.CastRegistry.resist_cast)"),
    ("QuantizeRegistry", "读取允许量化的算子类列表，检查线性算子能否进入量化流程。", F + "print(F.Linear in F.QuantizeRegistry.can_quantize)"),
]:
    ENTRIES["eneuro.base.functions." + name] = desc, example

ENTRIES["eneuro.nn.optim.is_array"] = "检查传入对象是否为 NumPy 或 CuPy 数组。", "import numpy as np\nfrom eneuro.nn.optim import is_array\n\nprint(is_array(np.ones(2)))"
ENTRIES["eneuro.nn.loss.to_xp"] = "将损失函数接收的目标转换到指定数组模块。", "import numpy as np\nfrom eneuro.nn.loss import to_xp\n\nprint(to_xp(np.array([0, 1]), np))"

for method, description in [
    ("winograd", "对步幅 1、膨胀系数 1 的 3×3 核执行 Winograd 卷积。"),
    ("gemm", "通过滑动窗口视图和张量收缩计算卷积结果。"),
    ("fft", "用频域乘法计算卷积，膨胀卷积会改用 im2col。"),
    ("im2col", "将滑动窗口展开后与卷积核做张量收缩。"),
]:
    name = method + "_conv2d_forward"
    ENTRIES["eneuro.base.functions.Conv2d." + name] = (
        description + "这里直接传入数组，返回 NCHW 数组。",
        KERNEL + f"op = F.Conv2d(pad=1)\ny = op.{name}(x.data, w.data, None)\nprint(y.shape)",
    )
ENTRIES["eneuro.base.functions.Conv2d.winograd_conv2d_backward"] = (
    "根据输出梯度、输入和 3×3 核计算 Winograd 卷积的梯度，参数顺序与前向保持一致。",
    KERNEL + """op = F.Conv2d(pad=1)
gy = Tensor(np.ones_like(x.data))
gx, gw, gb = op.winograd_conv2d_backward(gy, x, w, None)
print(gx.shape, gw.shape)""",
)
