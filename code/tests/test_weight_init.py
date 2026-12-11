"""Run from the project root with python -m pytest code/tests/test_weight_init.py -q."""

import json

import numpy as np
import pytest

from eneuro import nn
from eneuro.base import Tensor
from eneuro.nn.module import FrozenBackbone, FusedConvReLU
from eneuro.nn.paddle_car import build_paddle_car
from eneuro.nn.resnet18_regression import ResNet18Regressor
from eneuro.utils.architecture import build_model, describe_model
from eneuro.utils.model_state import load_model_state_dict, model_state_dict


@pytest.fixture(autouse=True)
def seeded():
    state = np.random.get_state()
    np.random.seed(71)
    yield
    np.random.set_state(state)


@pytest.mark.parametrize("family,variance", [
    ("kaiming", 2 / 256), ("xavier", 2 / (256 + 512)), ("lecun", 1 / 256),
])
@pytest.mark.parametrize("distribution", ["normal", "uniform"])
def test_linear_distribution(family, variance, distribution):
    layer = nn.Linear(512, in_size=256, weight_init=f"{family}_{distribution}")
    w = layer.W.data
    assert w.dtype == np.float32
    assert abs(w.mean()) < 0.01 * np.sqrt(variance)
    assert w.var() == pytest.approx(variance, rel=0.02)
    if distribution == "uniform":
        assert np.abs(w).max() <= np.sqrt(3 * variance)
    else:
        assert np.abs(w).max() > 3 * np.sqrt(variance)
    assert not layer.b.data.any()


def test_default_preserves_seeded_draws():
    expected = np.random.randn(23, 7).astype("float32") * np.sqrt(np.float32(1 / 23))
    np.random.seed(71)
    np.testing.assert_array_equal(nn.Linear(7, in_size=23).W.data, expected)


@pytest.mark.parametrize("factory,shape,fan_in,fan_out", [
    (lambda **kw: nn.Conv2d(64, (3, 5), in_channels=32, groups=4, **kw), (64, 8, 3, 5), 120, 240),
    (lambda **kw: nn.Conv2d(32, 3, in_channels=16, depthwise=True, **kw), (32, 1, 3, 3), 9, 18),
    (lambda **kw: nn.Deconv2d(16, 3, in_channels=8, **kw), (8, 16, 3, 3), 72, 144),
])
def test_convolution_fans(factory, shape, fan_in, fan_out):
    for scheme, variance in [("kaiming_normal", 2 / fan_in), ("xavier_normal", 2 / (fan_in + fan_out))]:
        np.random.seed(8)
        expected = np.random.randn(*shape) * np.sqrt(variance)
        np.random.seed(8)
        layer = factory(weight_init=scheme, dtype="float64", nobias=True)
        assert layer.b is None and layer.W.data.dtype == np.float64
        np.testing.assert_allclose(layer.W.data, expected)


def test_depthwise_multiplier_has_no_random_forward_weights():
    layer = nn.Conv2d(4, 3, in_channels=2, depthwise=True, weight_init="ones")
    x = Tensor(np.ones((2, 2, 6, 6), dtype="float32"))
    first = layer(x)
    assert first.shape == (2, 4, 4, 4)
    np.testing.assert_array_equal(first.data, 9)
    np.testing.assert_array_equal(layer(x).data, first.data)
    first.backward()
    assert layer.W.grad is not None


def test_sequential_and_lazy_layers_preserve_parameters():
    frozen = nn.Linear(3, in_size=3, weight_init="ones")
    head = nn.Linear(2)
    bn = nn.BatchNorm2d(3)
    eager = nn.Linear(3, in_size=3)
    param = eager.W
    eager.b.data.fill(4)
    model = nn.Sequential(FrozenBackbone(frozen), nn.Sequential(eager, head), bn, weight_init="zeros")
    assert eager.W is param and not eager.W.data.any()
    assert head.W.data is None
    np.testing.assert_array_equal(eager.b.data, 4)
    np.testing.assert_array_equal(frozen.W.data, 1)
    np.testing.assert_array_equal(bn.gamma.data, 1)
    x = Tensor(np.ones((2, 3), dtype="float32"))
    np.testing.assert_array_equal(head(x).data, 0)
    assert model.initialize_weights("ones") is model
    np.testing.assert_array_equal(head(x).data, 3)


@pytest.mark.parametrize("factory,path", [
    (nn.ResNet18, "l2a.conv3"), (ResNet18Regressor, "layer2.l0.conv1"),
    (nn.AlexNet, "fc3"), (nn.VGG, "conv_0"), (nn.CNNWithPooling, "l0"),
    (build_paddle_car, "l0"), (lambda **kw: nn.MLP([4, 2], **kw), "l1"),
])
def test_constructor_propagation(factory, path):
    layer = factory(weight_init="Xavier")
    for key in path.split("."):
        layer = getattr(layer, key)
    assert layer.weight_init == "xavier_uniform"


def test_config_roundtrip_and_loaded_weights_win():
    model = nn.LeNet(weight_init="kaiming")
    config = json.loads(json.dumps(describe_model(model)))
    restored = build_model(config)
    assert restored.fc3.weight_init == restored.conv1.weight_init == "kaiming_normal"
    target = build_model(config, weight_init="zeros")
    assert target.fc3.W.data is None and not target.conv1.W.data.any()
    x = Tensor(np.ones((2, 1, 28, 28), dtype="float32"))
    expected = model(x)
    load_model_state_dict(target, model_state_dict(model))
    actual = target(x)
    np.testing.assert_allclose(actual.data, expected.data)
    actual.backward()
    assert np.isfinite(target.conv1.W.grad.data).all()


def test_config_override_and_deferred_weights():
    config = {"weight_init": "ones", "layers": [
        {"type": "Linear", "params": {"out_size": 2, "in_size": 3, "weight_init": "zeros"}}
    ]}
    model = build_model(config, defer_weights=True)
    assert model.l0.W.data is None
    x = Tensor(np.ones((1, 3), dtype="float32"))
    np.testing.assert_array_equal(model(x).data, 3)
    np.testing.assert_array_equal(build_model(config, weight_init="zeros")(x).data, 0)


def test_fused_lazy_conv():
    layer = FusedConvReLU(4, 3, weight_init="ones")
    x = Tensor(np.ones((2, 2, 6, 6), dtype="float32"))
    np.testing.assert_array_equal(layer(x).data, 18)


def test_web_preset():
    pytest.importorskip("pydantic")
    from web_server.schemas import BuildModelRequest
    from web_server.services.model_registry import build_model_from_config, _model_store, _model_configs

    req = BuildModelRequest(preset="LeNet", weight_init="zeros")
    key, model = build_model_from_config(req.model_dump(exclude_none=True))
    try:
        assert not model.conv1.W.data.any() and model.fc1.weight_init == "zeros"
    finally:
        _model_store.pop(key)
        _model_configs.pop(key)


def test_invalid_scheme_rejected_before_lazy_forward():
    with pytest.raises(ValueError, match="weight_init"):
        nn.Linear(3, weight_init="typo")


@pytest.mark.cuda
def test_cuda_lazy_weights():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = nn.LeNet(weight_init="kaiming_uniform").to("cuda")
    x = Tensor(cp.ones((2, 1, 28, 28), dtype=cp.float32), device="cuda")
    model(x).backward()
    assert isinstance(model.fc1.W.data, cp.ndarray)
    assert model.fc1.W.dtype == cp.float32
    assert bool(cp.isfinite(model.fc1.W.grad.data).all())
    model.initialize_weights("xavier_normal")
    assert isinstance(model.conv2.W.data, cp.ndarray)
    assert model.conv2.W.dtype == cp.float32
