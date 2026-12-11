"""单机多进程训练的数据、状态和通信接口。"""

from textwrap import dedent

ENTRIES = {}


def _add(name, summary, code):
    ENTRIES["eneuro.distributed." + name] = (summary, dedent(code).strip())


_add("demo.ToyDataset", "创建 16 个确定性回归样本。每个样本含两个输入特征和一个标量目标，二者均为 Tensor。", """
    from eneuro.distributed.demo import ToyDataset

    data = ToyDataset()
    x, y = data[0]
    print(len(data), x.shape, y.shape)  # 16 (2,) (1,)
""")
_add("demo.make_dataset", "返回 ToyDataset 实例。分布式训练时把工厂函数本身交给 launch，让每个进程独立创建相同的数据。", """
    from eneuro.distributed.demo import make_dataset

    data = make_dataset()
    print(data[0][0].data)
""")
_add("demo.make_model", "固定 NumPy 随机种子为 42，创建两维输入、单输出的线性回归模型。工厂返回时所有参数都已初始化。", """
    from eneuro.base import Tensor
    from eneuro.distributed.demo import make_model

    model = make_model()
    print(model(Tensor([[1., 2.]])).shape)  # (1, 1)
""")

_MNIST_PATH = r'path = r"D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\testdata\MNIST_data\mnist.pkl"'
_CAR_DIR = r'data_dir = r"D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data\data"'

_add("mnist.MNISTTrainDataset",
     "读取本地 MNIST pickle 字典的 train_img 和 train_label。limit 取前 N 个样本。返回形状为 (1, 28, 28) 的 float32 图像与 int64 类别。按本机位置修改 path。",
     f'''from eneuro.distributed.mnist import MNISTTrainDataset

{_MNIST_PATH}
data = MNISTTrainDataset(path=path, limit=16)
image, label = data[0]
print(image.shape, label)''')
_add("mnist.make_mnist_dataset",
     "用 partial 绑定本机 mnist.pkl 路径和样本数，得到可传给 launch 的无参数数据工厂。省略 path 时可在导入前设置 ENNEURO_MNIST_DATA。",
     f'''from functools import partial
from eneuro.distributed.mnist import make_mnist_dataset

{_MNIST_PATH}
factory = partial(make_mnist_dataset, limit=128, path=path)
print(len(factory()))''')
_add("autodrive.SteeringDataset",
     "data_dir 指向含 driving_log.csv 和 IMG 的行为克隆数据目录。按 CSV 的 center 列读取图像，按 steering 列读取标签。limit 会在整段记录中等距抽样。按本机位置调整目录。",
     f'''from eneuro.distributed.autodrive import SteeringDataset

{_CAR_DIR}
data = SteeringDataset(data_dir=data_dir, limit=8)
image, angle = data[0]
print(image.shape, angle.shape)  # (3, 120, 160) (1,)''')
_add("autodrive.make_steering_dataset",
     "将本机数据目录和抽样数绑定为可跨进程导入的工厂。每个 Worker 需能访问同一份 driving_log.csv 和图像。",
     f'''from functools import partial
from eneuro.distributed.autodrive import make_steering_dataset

{_CAR_DIR}
factory = partial(make_steering_dataset, limit=16, data_dir=data_dir)
print(len(factory()))''')

for _module, _cls, _factory, _shape, _output, _description in [
    ("mnist", "LeNetMNIST", "make_lenet", (2, 1, 28, 28), (2, 10),
     "构建适合参数服务器的 LeNet。输入为单通道 28×28 图像，输出为每张图的 10 个类别分数。"),
    ("autodrive", "PSAutoDriveNet", "make_autodrive_model", (1, 3, 120, 160), (1, 1),
     "构建五层卷积转向角回归器。输入为通道在前的 120×160 RGB 图像，每张图输出一个角度预测值。"),
]:
    _model_code = f"""import numpy as np
from eneuro.base import Tensor
from eneuro.distributed.{_module} import {_cls}

model = {_cls}()
x = Tensor(np.zeros({_shape}, dtype=np.float32))
print(model(x).shape)  # {_output}"""
    _add(f"{_module}.{_cls}", _description, _model_code)
    _add(f"{_module}.{_cls}.forward", "通过模型实例调用前向传播，以便触发层钩子。" + _description, _model_code)
    _add(f"{_module}.{_factory}", "将 NumPy 随机种子设为 42，返回已初始化的 " + _cls + "，可直接用于分布式模型工厂。",
         _model_code.replace(_cls, _factory))

for _module, _model, _factory, _optimizer, _lr in [
    ("demo", "make_model", "make_optimizer", "SGD", 0.05),
    ("demo", "make_model", "make_adam_optimizer", "Adam", 0.01),
    ("mnist", "make_lenet", "make_optimizer", "SGD", 0.01),
    ("autodrive", "make_autodrive_model", "make_optimizer", "SGD", 0.01),
]:
    _add(f"{_module}.{_factory}",
         f"接收模型参数列表，创建学习率为 {_lr} 的 {_optimizer}。传给 launch 时传入工厂本身。",
         f"""from eneuro.distributed.{_module} import {_model}, {_factory}

model = {_model}()
optimizer = {_factory}(model.get_params_list())
print(type(optimizer).__name__)""")

_add("partition.worker_batches",
     "将全局批次按 rank 交错切分。各进程须使用相同的 seed 和 epoch。默认丢弃不足一批的尾部。若保留尾批，样本数须至少等于进程数。",
     """
    from eneuro.distributed.partition import worker_batches

    for rank in range(2):
        batches = worker_batches(8, 4, 2, rank, seed=42, epoch=0, shuffle=False)
        print(rank, batches)  # 0 [[0, 2], [4, 6]]，1 [[1, 3], [5, 7]]
""")
_add("aggregator.aggregate",
     "传入各 Worker 的样本数和局部平均梯度，以及目标参数形状。按样本数加权平均，参数名和形状必须一致，梯度必须为有限值。",
     """
    import numpy as np
    from eneuro.distributed.aggregator import aggregate

    contributions = [(3, {"W": np.array([2.])}), (1, {"W": np.array([6.])})]
    mean = aggregate(contributions, {"W": (1,)})
    print(mean["W"])  # [3.]
""")
_add("state.named_state", "将 CPU 模型的命名参数复制为独立的 NumPy 字典，可用于参数广播或对比更新前后的权重。", """
    from eneuro.distributed.demo import make_model
    from eneuro.distributed.state import named_state

    snapshot = named_state(make_model())
    print({name: value.shape for name, value in snapshot.items()})
""")
_add("state.load_state", "按名称复制参数并清除旧梯度。参数名集合、已有形状和数据类型须与快照一致。", """
    from eneuro.distributed.demo import make_model
    from eneuro.distributed.state import load_state, named_state

    source, replica = make_model(), make_model()
    load_state(replica, named_state(source))
""")
_add("state.install_gradients", "把聚合后的梯度写入全部可训练参数，并转换到各参数的数据类型。随后调用优化器的 step 更新模型。", """
    import numpy as np
    from eneuro.distributed.demo import make_model, make_optimizer
    from eneuro.distributed.state import install_gradients

    model = make_model()
    optimizer = make_optimizer(model.get_params_list())
    gradients = {k: np.ones_like(p.data) for k, p in model.named_parameters() if p.requires_grad}
    install_gradients(model, gradients)
    optimizer.step()
""")

_BUFFER = """import numpy as np
from eneuro.distributed.demo import make_model
from eneuro.distributed.ring import GradientBuffer

model = make_model()
buffer = GradientBuffer(model)
"""
_PACK = _BUFFER + """gradients = {k: np.ones_like(p.data) for k, p in model.named_parameters() if p.requires_grad}
buffer.pack(gradients, count=4)
"""
_add("ring.GradientBuffer",
     "为已经初始化的模型建立连续的 float64 缓冲区。每个可训练参数对应一个视图，末位存储样本数。",
     _BUFFER + "print(buffer.values.shape, list(buffer.views))")
_add("ring.GradientBuffer.pack",
     "把各参数的局部平均梯度乘以本批样本数并写入缓冲区。count 必须为正，键集合和梯度形状须与模型一致。",
     _PACK + "print(buffer.values)")
_add("ring.GradientBuffer.mean",
     "对已求和的缓冲区按总样本数原地归一化，返回参数名到梯度视图的字典。每步在归约后调用一次。示例用单个 Worker 演示。",
     _PACK + "print(buffer.mean())")
_add("ring.launch_ring",
     "底层 Ring 启动入口。将示例保存为脚本运行，传入 spawn 上下文与可导入工厂。各 Worker 交换梯度分块，返回 rank 0 的更新步数、权重和优化器状态。",
     """
    import multiprocessing as mp
    from pathlib import Path
    from eneuro.distributed import DistributedConfig
    from eneuro.distributed.demo import make_model, make_dataset, make_optimizer
    from eneuro.distributed.ring import launch_ring
    from eneuro.nn.loss import meanSquaredError

    if __name__ == "__main__":
        config = DistributedConfig(backend="ring", world_size=2, global_batch_size=4,
                                   metrics_dir=Path("metrics/ring-example"))
        result = launch_ring(mp.get_context("spawn"), make_model, make_dataset,
                             meanSquaredError, make_optimizer, config)
        print(result["model_version"])  # 4
""")

_MONITOR = """import time
from eneuro.distributed.monitor import Monitor

monitor = Monitor("metrics/example/worker-0.jsonl", role="worker", rank=0)
"""
_add("monitor.Monitor", "为单个进程创建 JSONL 计时器。构造时会清空目标文件，给每个角色和 rank 指定独立路径。",
     _MONITOR + "print(monitor.path)")
_add("monitor.Monitor.log",
     "用 perf_counter_ns 记录阶段起点，阶段结束时调用 log 追加耗时、字节数和自定义指标。step 从 0 开始。",
     _MONITOR + """start = time.perf_counter_ns()
value = sum(range(1000))
monitor.log("compute", start, step=0, sample_count=1000, total=value)
print(monitor.path.read_text(encoding="utf-8"))""")
_add("worker.run_with_nvtx",
     "在指定的 NVTX 采集范围内调用目标函数并返回它的结果。Worker 启动器用它向子进程传递采集开关。示例关闭采集。",
     """
    from eneuro.distributed.worker import run_with_nvtx

    print(run_with_nvtx(sum, False, [1, 2, 3]))  # 6
""")
_add("worker.gradient_steps",
     "遍历当前 rank 的训练批次，每步依次产出步号、计时起点、局部样本数和平均梯度。汇总及优化器更新由外层后端完成。",
     """
    from eneuro.distributed import DistributedConfig
    from eneuro.distributed.demo import make_model, make_dataset
    from eneuro.distributed.monitor import Monitor
    from eneuro.distributed.worker import gradient_steps
    from eneuro.nn.loss import meanSquaredError
    from eneuro.train import Trainer

    trainer = Trainer(make_model(), meanSquaredError, optimizer=None)
    config = DistributedConfig(world_size=2, global_batch_size=4)
    monitor = Monitor("metrics/example/worker-0.jsonl", "worker", 0)
    step, start, count, gradients = next(gradient_steps(0, trainer, make_dataset(), config, monitor))
    print(step, count, list(gradients))
""")

_WIRE = """import socket
import numpy as np
from eneuro.distributed.protocol import send_message, recv_message

left, right = socket.socketpair()
with left, right:
    sent = send_message(left, {"type": "UPDATE"}, {"W": np.array([1., 2.])})
    header, arrays, received = recv_message(right)
"""
_add("protocol.send_message",
     "在已连接的套接字上发送 JSON 元数据和命名数值数组，返回总字节数。示例使用一对本机套接字传输小消息。",
     _WIRE + "    print(sent, sent == received)")
_add("protocol.recv_message",
     "从连接中读取一条完整消息，返回元数据、NumPy 数组字典和收到的字节数。读取会等待对端发送完整数据。",
     _WIRE + '    print(header["type"], arrays["W"], received)')

_CLIENT = """from eneuro.distributed.client import PSClient

client = PSClient("127.0.0.1", port=29500, timeout=5)
"""
_add("client.PSClient",
     "创建本机参数服务器客户端。首次 request 才建立 TCP 连接。host、port 对应当前 PS 的实际监听地址，timeout 单位为秒。",
     _CLIENT + "print(client.host, client.port)")
_add("client.PSClient.close", "关闭当前连接并清空连接引用。用 with 管理客户端时，退出上下文会自动调用 close。",
     _CLIENT + "client.close()")
_add("client.PSClient.request",
     "需要运行中的参数服务器，示例假定端口为 29500。RESULT 读取当前模型和优化器快照。返回消息头、数组字典、发送及接收字节数。",
     _CLIENT + """with client:
    reply, arrays, sent, received = client.request({"type": "RESULT"})
    print(reply["model_version"], list(arrays), sent, received)""")

_STATE = """from eneuro.distributed.demo import make_model, make_optimizer
from eneuro.distributed.monitor import Monitor
from eneuro.distributed.server import ServerState

model = make_model()
optimizer = make_optimizer(model.get_params_list())
monitor = Monitor("metrics/example/ps.jsonl", "ps")
state = ServerState(model, optimizer, world_size=1, timeout=5, monitor=monitor)
"""
_add("server.ServerState",
     "为参数服务器创建同步更新状态，传入初始化完成的模型、绑定该模型的优化器、参与进程数、超时秒数和监控器。",
     _STATE + "print(state.version, state.manifest)")
_add("server.ServerState.handle",
     "在服务端分派消息。示例在同一进程先注册 Worker，再拉取参数。提交 PUSH 时，各 rank 需并发提交相同步号和模型版本。",
     _STATE + """state.handle({"type": "REGISTER", "worker_id": 0, "world_size": 1,
              "manifest": state.manifest}, {})
reply, arrays = state.handle({"type": "PULL", "worker_id": 0}, {})
print(reply["model_version"], list(arrays))""")

_PS_JOB = """import multiprocessing as mp
from pathlib import Path
from eneuro.distributed import DistributedConfig
from eneuro.distributed.client import PSClient
from eneuro.distributed.demo import make_dataset, make_model, make_optimizer
from eneuro.distributed.server import run_server
from eneuro.distributed.worker import run_worker
from eneuro.nn.loss import meanSquaredError

if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    ready, errors = ctx.Event(), ctx.Queue()
    port = ctx.RawValue("i", 0)
    config = DistributedConfig(world_size=1, global_batch_size=4, port=0,
                               metrics_dir=Path("metrics/ps-example"))
    server = ctx.Process(target=run_server,
                         args=(make_model, make_optimizer, config, ready, errors, port))
    server.start()
    try:
        if not ready.wait(config.timeout_s) or not port.value:
            raise RuntimeError("参数服务器启动失败")
        config.port = port.value
        with PSClient(config.host, config.port, config.timeout_s) as client:
            try:
                run_worker(0, make_model, make_dataset, meanSquaredError, config, errors)
                reply, arrays, _, _ = client.request({"type": "RESULT"})
                print(reply["model_version"])  # 4
            finally:
                client.request({"type": "SHUTDOWN"})
    finally:
        server.join(2)
        if server.is_alive():
            server.terminate()
            server.join()
"""
_add("server.run_server",
     "参数服务器进程入口。将示例保存为脚本运行。ready 通知启动过程结束，bound_port 返回系统分配的端口，异常写入 errors。示例完成一次训练后显式关闭服务。",
     _PS_JOB)
_add("worker.run_worker",
     "连接已就绪的 PS，注册当前 rank，拉取初始参数并逐步提交梯度。示例保存为脚本运行，用一个 Worker 完成 4 次更新。多个 Worker 须并发启动，异常通过 errors 队列传回。",
     _PS_JOB)
