"""Device-level operators expect CuPy arrays, not wrapped tensors."""

ENTRIES = {}
IMPORT = "from eneuro.base import cuda\n\n"
for name, desc, call in [
    ("set_backend", "选择进程内的算子后端。cupy 走通用实现，rawmodule 要求自研内核，auto 允许回退。", 'cuda.set_backend("auto")\nprint(cuda.get_backend())'),
    ("get_backend", "查看当前选择的后端名称。单次调用实际使用的实现可通过 diagnostics 查询。", "print(cuda.get_backend())"),
    ("diagnostics", "读取后端诊断字典，包含最近一次记录的实际后端、回退原因和错误。reset=True 在读取后清空。", "print(cuda.diagnostics(reset=True))"),
    ("launch_counts", "按内核名读取发射次数。可在一段训练前清零，结束后再次读取。", "print(cuda.launch_counts(reset=True))"),
    ("is_available", "检查指定后端是否可用。对 rawmodule 还会尝试加载一个自研内核。", 'print(cuda.is_available("rawmodule"))'),
    ("compiler.available", "探测 CuPy 能否访问至少一块 CUDA 设备，结果在本进程内缓存。", "print(cuda.compiler.available())"),
    ("compiler.clear_cache", "清空当前进程缓存的 RawModule 对象，修改内核源码后可重新编译。", "cuda.compiler.clear_cache()"),
    ("compiler.module", "将 CUDA C 源码交给 NVRTC 创建模块。参数相同且设备计算能力相同时可复用缓存。", """source = 'extern "C" __global__ void noop() {}'
kernel = cuda.compiler.module(source).get_function("noop")
kernel((1,), (1,), ())"""),
]:
    ENTRIES["eneuro.base.cuda." + name] = desc, IMPORT + call

ARRAY = "import cupy as cp\n" + IMPORT + "x = cp.arange(1, 33, dtype=cp.float32).reshape(1, 2, 4, 4)\n"
CONV = ARRAY + "w = cp.ones((2, 2, 3, 3), dtype=cp.float32)\n"
NORM = ARRAY + """mean = x.mean(axis=(0, 2, 3))
var = x.var(axis=(0, 2, 3))
gamma = cp.ones(2, dtype=cp.float32)
"""
for name, desc, prelude, args in [
    ("add_forward", "同形状数组逐元素相加。", ARRAY, "x, x"),
    ("sub_forward", "同形状数组逐元素相减。", ARRAY, "x, cp.ones_like(x)"),
    ("mul_forward", "同形状数组逐元素相乘。", ARRAY, "x, x"),
    ("div_forward", "同形状数组逐元素相除。", ARRAY, "x, cp.full_like(x, 2)"),
    ("pow_forward", "逐元素计算标量指数指定的幂。", ARRAY, "x, 2.0"),
    ("neg_forward", "逐元素取相反数。", ARRAY, "x"),
    ("exp_forward", "逐元素计算自然指数。", ARRAY, "x"),
    ("log_forward", "逐元素计算正数的自然对数。", ARRAY, "x"),
    ("sigmoid_forward", "用 Sigmoid 将分数映射到 0 和 1 之间。", ARRAY, "x - 16"),
    ("relu_forward", "把负值截断到 0。", ARRAY, "x - 16"),
    ("relu_backward", "用前向输入的正值掩码筛选上游梯度。", ARRAY, "x - 16, cp.ones_like(x)"),
    ("bias_add_forward", "沿通道维给矩阵或 NCHW 特征图加偏置。", ARRAY, "x, cp.ones(2, cp.float32)"),
    ("im2col_forward", "按给定的核尺寸和步幅把 NCHW 窗口展开成矩阵。", ARRAY, "x, 2, stride=2"),
    ("conv2d_forward", "按输出通道、输入通道、核高、核宽排列权重并执行卷积。", CONV, "x, w, pad=1"),
    ("winograd_conv2d_forward", "直接调用 Winograd 内核。要求 RawModule、3×3 卷积核和连续 float32 数据。", CONV, "x, w"),
    ("conv2d_backward", "计算卷积的输入、权重和可选偏置梯度。首个参数是输出梯度。", CONV, "cp.ones_like(x), x, w, pad=1"),
    ("batchnorm_forward", "使用每个通道的均值、方差、缩放和偏移归一化 NCHW 数组。", NORM, "x, mean, var, gamma, cp.zeros_like(gamma)"),
    ("batchnorm_backward", "使用本批次统计量，依次返回输入、缩放和偏移的梯度。", NORM, "x, cp.ones_like(x), mean, var, gamma"),
    ("global_average_pool_forward", "对空间轴求均值，每个通道保留一个数值。", ARRAY, "x"),
    ("global_average_pool_backward", "将每个通道的梯度按原空间面积平均分配给各位置。", ARRAY, "cp.ones((1, 2, 1, 1), cp.float32), x.shape"),
    ("maxpool_forward", "返回窗口最大值和对应的索引数组。反向传播时复用索引。", ARRAY, "x, 2, stride=2"),
    ("maxpool_backward", "按前向保存的最大值位置将上游梯度写回输入尺寸。", ARRAY + "y, idx = cuda.maxpool_forward(x, 2, stride=2)\n", "cp.ones_like(y), idx, x.shape, 2, stride=2"),
]:
    ENTRIES["eneuro.base.cuda." + name] = desc, prelude + f"print(cuda.{name}({args}))"
