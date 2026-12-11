"""One fresh process per GPU framework. Compatible with tf-gpu's Python 3.7."""
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def conv_specs():
    yield "conv1", 3, 64, 7, 2
    c = 64
    for i, d in enumerate((64, 128, 256, 512), 1):
        for j in range(2):
            prefix = "layer%d/l%d/" % (i, j)
            stride = 2 if c != d else 1
            yield prefix + "conv1", c, d, 3, stride
            yield prefix + "conv2", d, d, 3, 1
            if stride == 2:
                yield prefix + "conv3", c, d, 1, 2
            c = d


def initial_weights(seed):
    rng = np.random.RandomState(seed)
    weights = {}
    for name, c, d, k, _ in conv_specs():
        weights[name + "/W"] = (rng.randn(d, c, k, k) / np.sqrt(c*k*k)).astype("f")
        weights[name + "/b"] = np.zeros(d, "f")
        if k != 1:
            bn = name.replace("conv", "bn")
            weights[bn + "/gamma"] = np.ones(d, "f")
            weights[bn + "/beta"] = np.zeros(d, "f")
    weights["fc/W"] = (rng.randn(512, 1) * 0.002).astype("f")
    weights["fc/b"] = np.zeros(1, "f")
    return weights


def forward(x, layers, relu, pool, gap):
    # Mirror agent's ResidualBlock, including biased projections without BN.
    def conv_bn(z, key):
        return layers[key.replace("conv", "bn")](layers[key](z))
    x = pool(relu(conv_bn(x, "conv1")))
    for i in range(1, 5):
        for j in range(2):
            p = "layer%d/l%d/" % (i, j)
            y = conv_bn(relu(conv_bn(x, p+"conv1")), p+"conv2")
            if p+"conv3" in layers:
                x = layers[p+"conv3"](x)
            x = relu(x + y)
    return layers["fc"](gap(x))


def enneuro(weights, lr):
    sys.path.insert(0, str(ROOT / "code"))
    import cupy as cp
    from eneuro.base import Tensor, Config
    from eneuro.base.cuda import dispatch
    from eneuro.nn.resnet18_regression import ResNet18Regressor
    from eneuro.nn.loss import meanSquaredError
    from eneuro.nn.optim import SGD
    cp.cuda.Device(0).use()
    dispatch.set_backend("cuda_c")
    if dispatch.get_backend() != "rawmodule" or not dispatch.is_available("cuda_c"):
        raise RuntimeError("EnNeuro CUDA C backend unavailable")
    Config.train = Config.enable_backprop = True
    model = ResNet18Regressor().to("cuda")
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if params.keys() != weights.keys():
        raise ValueError(params.keys() ^ weights.keys())
    for key, param in params.items():
        param.data = cp.asarray(weights[key])
        assert isinstance(param.data, cp.ndarray)
    opt = SGD(list(params.values()), lr=lr)
    def step(x, y):
        opt.zero_grad()
        pred = model(Tensor(x, device="cuda"))
        loss = meanSquaredError(pred, Tensor(y, device="cuda"))
        loss.backward()
        opt.step()
        return loss.data
    def audit():
        counts = dispatch.launch_counts()
        if not counts or any(p.grad is None for p in params.values()):
            raise RuntimeError("No CUDA C launches or missing gradients")
        return dict(backend=dispatch.get_backend(), kernels=counts, cupy=cp.__version__,
                    elementwise_limit=dispatch._RAW_CUSTOM_ELEMENTWISE_MAX_SIZE)
    dispatch.launch_counts(reset=True)
    return step, cp.asarray, cp.cuda.runtime.deviceSynchronize, audit


def dynamic(weights, lr, torch_mode):
    if torch_mode:
        import torch as lib
        lib.cuda.set_device(0)
        lib.backends.cuda.matmul.allow_tf32 = False
        lib.backends.cudnn.allow_tf32 = False
        def upload(a):
            return lib.as_tensor(a, device="cuda")
        def assign(p, a):
            p.data.copy_(upload(a))
        sync = lib.cuda.synchronize
    else:
        import paddle as lib
        lib.set_device("gpu:0")
        upload = lib.to_tensor
        sync = lib.device.synchronize
        def assign(p, a):
            p.set_value(a)
    nn = lib.nn
    layers = {}
    for name, c, d, k, s in conv_specs():
        if torch_mode:
            conv = nn.Conv2d(c, d, k, s, k//2).cuda()
        else:
            conv = nn.Conv2D(c, d, k, s, k//2)
        layers[name] = conv
        assign(conv.weight, weights[name+"/W"])
        assign(conv.bias, weights[name+"/b"])
        if k != 1:
            key = name.replace("conv", "bn")
            bn = (nn.BatchNorm2d(d, eps=1e-5, momentum=0.1).cuda() if torch_mode
                  else nn.BatchNorm2D(d, epsilon=1e-5, momentum=0.9))
            layers[key] = bn
            assign(bn.weight, weights[key+"/gamma"])
            assign(bn.bias, weights[key+"/beta"])
    fc = nn.Linear(512, 1)
    if torch_mode:
        fc = fc.cuda()
    layers["fc"] = fc
    assign(fc.weight, weights["fc/W"].T.copy() if torch_mode else weights["fc/W"])
    assign(fc.bias, weights["fc/b"])
    params = [p for layer in layers.values() for p in layer.parameters()
              if (p.requires_grad if torch_mode else not p.stop_gradient)]
    assert sum(int(np.prod(p.shape)) for p in params) == sum(a.size for a in weights.values())
    opt = (lib.optim.SGD(params, lr=lr) if torch_mode
           else lib.optimizer.SGD(learning_rate=lr, parameters=params))
    pool = nn.MaxPool2d(3, 2, 1) if torch_mode else nn.MaxPool2D(3, 2, 1)
    def step(x, y):
        if torch_mode:
            opt.zero_grad(set_to_none=True)
        else:
            opt.clear_grad()
        pred = forward(x, layers, nn.functional.relu, pool, lambda z: z.mean((2, 3)))
        loss = ((pred - y)**2).mean()
        loss.backward()
        opt.step()
        return loss.detach()
    return step, upload, sync, lambda: dict(version=lib.__version__, device=str(fc.weight.device if torch_mode else fc.weight.place))


def tensorflow(weights, lr):
    import tensorflow as tf
    print("TensorFlow", tf.__version__, "initializing GPU", flush=True)
    gpu = tf.config.list_physical_devices("GPU")[0]
    tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.set_soft_device_placement(False)
    # tf-gpu 2.1 / cuDNN 7 produces invalid Conv2D outputs on the local GPU.
    # Spatial gather is im2col. Its gradient accumulates overlapping patches.
    indices = {}
    def convolution(z, conv, k, s):
        n, h, w, c = z.shape.as_list()
        oh, ow = (h+s-1)//s, (w+s-1)//s
        if k == 1:
            patches = z[:, ::s, ::s, :]
        else:
            p = k//2
            key = h,w,k,s
            if key not in indices:
                rows = np.arange(oh)[:,None]*s + np.arange(k)
                cols = np.arange(ow)[:,None]*s + np.arange(k)
                index = rows[:,None,:,None]*(w+2*p) + cols[None,:,None,:]
                indices[key] = tf.constant(index.astype(np.int32).ravel())
            padded = tf.pad(z, [[0,0],[p,p],[p,p],[0,0]])
            patches = tf.gather(tf.reshape(padded,[n,-1,c]), indices[key], axis=1)
        y = tf.matmul(tf.reshape(patches,[-1,k*k*c]),tf.reshape(conv.kernel,[k*k*c,-1]))
        return tf.reshape(tf.nn.bias_add(y,conv.bias),[n,oh,ow,conv.filters])

    L = tf.keras.layers
    layers = {}
    for name, c, d, k, s in conv_specs():
        conv = L.Conv2D(d, k, strides=s, padding="valid")
        layers[name] = lambda z, conv=conv, k=k, s=s: convolution(z, conv, k, s)
        conv.build((None, None, None, c))
        conv.set_weights([weights[name+"/W"].transpose(2,3,1,0), weights[name+"/b"]])
        if k != 1:
            key = name.replace("conv", "bn")
            bn = L.BatchNormalization(momentum=0.9, epsilon=1e-5, fused=False)
            bn.build((None, None, None, d))
            bn.set_weights([weights[key+"/gamma"], weights[key+"/beta"], np.zeros(d,"f"), np.ones(d,"f")])
            layers[key] = lambda z, bn=bn: bn(z, training=True)
    fc = layers["fc"] = L.Dense(1)
    fc.build((None, 512))
    fc.set_weights([weights["fc/W"], weights["fc/b"]])
    pad1, maxpool = L.ZeroPadding2D(1), L.MaxPool2D(3, 2)
    opt = tf.keras.optimizers.SGD(learning_rate=lr)
    def step(x, y):
        with tf.device("/GPU:0"), tf.GradientTape() as tape:
            pred = forward(x, layers, tf.nn.relu, lambda z: maxpool(pad1(z)),
                           lambda z: tf.reduce_mean(z, axis=(1, 2)))
            loss = tf.reduce_mean(tf.square(pred - y))
        variables = tape.watched_variables()
        grads = tape.gradient(loss, variables)
        if any(g is None for g in grads):
            raise RuntimeError("Missing TensorFlow gradients")
        opt.apply_gradients(zip(grads, variables))
        return loss
    def sync():
        fc.bias.numpy()
    def audit():
        assert "GPU:0" in fc.kernel.device
        return dict(version=tf.__version__, device=fc.kernel.device, convolution="gather+matmul")
    return step, tf.convert_to_tensor, sync, audit


def train(name, folder):
    cfg = json.loads((folder/"config.json").read_text())
    with np.load(folder/"shared.npz") as data:
        x, y, orders = data["x"], data["y"], data["orders"]
        weights = {k: data[k] for k in data.files if k not in ("x", "y", "orders")}
    if name != "TensorFlow":
        x = np.ascontiguousarray(x.transpose(0,3,1,2))
    factories = {"EnNeuro": enneuro, "TensorFlow": tensorflow,
                 "PyTorch": lambda w, lr: dynamic(w, lr, True),
                 "PaddlePaddle": lambda w, lr: dynamic(w, lr, False)}
    def build():
        return factories[name](weights, cfg["lr"])
    # Throw away all warm-up weights, BN buffers and optimizer state.
    step, upload, sync, audit = build()
    for ids in orders[0][:3]:
        step(upload(x[ids]), upload(y[ids]))
    sync()
    print(name, "warmup", audit(), flush=True)
    del step, upload, sync, audit
    step, upload, sync, audit = build()
    rows = []
    for epoch, order in enumerate(orders, 1):
        # Gather in host RAM before the clock starts. H2D is part of training.
        xx, yy = x[order], y[order]
        sync()
        start = time.perf_counter()
        losses = [step(upload(a), upload(b)) for a, b in zip(xx, yy)]
        sync()
        elapsed = time.perf_counter()-start
        values = [float(v.numpy() if name == "TensorFlow" else v.item()) for v in losses]
        if not np.all(np.isfinite(values)):
            raise ValueError("Nonfinite loss")
        row = dict(epoch=epoch, mse=float(np.mean(values)), seconds=elapsed, batches=values)
        rows.append(row)
        print(name, epoch, row["mse"], elapsed, "first", values[0], flush=True)
    info = dict(run=cfg["run"], name=name, rows=rows, audit=audit(),
                parameters=sum(a.size for a in weights.values()))
    (folder/(name+".json")).write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    train(sys.argv[1], Path(sys.argv[2]))




