"""Validate fused Adam through its normal optimizer and checkpoint interfaces."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eneuro.base import Tensor
from eneuro.nn import optim


@pytest.fixture
def gpu():
    cp = pytest.importorskip("cupy")
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        devices = 0
    if not devices:
        pytest.skip("CUDA device unavailable")
    return cp


def test_cpu_adam_with_default_fusion():
    value = np.array([-1, 0, 2], dtype=np.float32)
    param = Tensor(value.copy(), requires_grad=True)
    param.grad = Tensor(np.array([1, -1, 0], dtype=np.float32))
    opt = optim.Adam([param], lr=0.125)
    opt.step()
    np.testing.assert_allclose(param.data, [-1.125, 0.125, 2], atol=1e-6)


@pytest.mark.parametrize("shape", [(3, 7), (), (0, 7)])
def test_gpu_adam_matches_reference_through_checkpoint(gpu, monkeypatch, shape):
    rng = np.random.default_rng(903)
    initial = rng.normal(size=shape).astype(np.float32)
    params = [Tensor(initial, requires_grad=True, name="W", device="cuda") for _ in range(2)]
    kwargs = dict(lr=0.003, l1_lambda=0.015, l2_lambda=0.01, eps=1e-8)
    fused = optim.Adam(params[:1], **kwargs)
    reference = optim.Adam(params[1:], fused=False, **kwargs)
    kernel = optim._adam_update_f32
    calls = []

    def counted(*args):
        calls.append(1)
        kernel(*args)

    monkeypatch.setattr(optim, "_adam_update_f32", counted)
    for step in range(8):
        # Rebuild one optimizer from a legacy checkpoint partway through.
        if step == 3 and initial.size:
            fused.from_dict(reference.to_dict())
        if step == 5:
            params[0].grad = params[1].grad = None
        else:
            grad = rng.normal(size=shape).astype(np.float32)
            for param in params:
                param.grad = Tensor(grad, device="cuda")
        fused.step()
        reference.step()
        assert fused._state["t"] == reference._state["t"] == step + 1
        gpu.testing.assert_allclose(params[0].data, params[1].data, rtol=2e-6, atol=2e-7)
        if params[0].grad is not None:
            gpu.testing.assert_allclose(params[0].grad.data, params[1].grad.data, rtol=2e-6, atol=2e-7)
        for moment in ("s", "v"):
            gpu.testing.assert_allclose(fused._state[moment]["0"], reference._state[moment]["0"],
                                        rtol=2e-6, atol=1e-8)
    assert calls


@pytest.mark.parametrize("case", ["float64", "broadcast", "overlap", "strided_weight"])
def test_unsupported_gpu_input_keeps_reference_semantics(gpu, monkeypatch, case):
    def fail(*args):
        pytest.fail(f"unexpected fused kernel for {case}")

    monkeypatch.setattr(optim, "_adam_update_f32", fail)
    params = []
    for fused in (True, False):
        arr = gpu.arange(8, dtype=np.float64 if case == "float64" else np.float32)
        w = arr[::2] if case == "strided_weight" else arr[:4]
        g = arr[1:5] if case == "overlap" else gpu.ones(1 if case == "broadcast" else 4, dtype=w.dtype)
        param = Tensor(w, requires_grad=True, device="cuda")
        param.grad = Tensor(g, device="cuda")
        optim.Adam([param], fused=fused).step()
        params.append(param)
    gpu.testing.assert_array_equal(params[0].data, params[1].data)
