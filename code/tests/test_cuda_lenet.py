"""Minimal LeNet fast-route smoke test; full comparison is run by the benchmark CLI."""
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
cp = pytest.importorskip("cupy")

from eneuro.base import Tensor
from eneuro.nn.module import LeNet
from eneuro.nn.loss import CrossEntropyLoss
from eneuro.nn import optim
from eneuro.base.cuda import dispatch as cuda


@pytest.mark.cuda
def test_lenet_forward_backward_smoke():
    if not cuda.is_available("rawmodule"):
        pytest.skip("CUDA/NVRTC unavailable")
    previous_backend = cuda.get_backend()
    cuda.set_backend("rawmodule")
    cuda.launch_counts(reset=True)
    try:
        model = LeNet(in_channels=1, num_classes=10).to("cuda")
        x = Tensor(cp.zeros((2, 1, 28, 28), dtype=cp.float32), device="cuda")
        t = Tensor(cp.asarray([0, 1], dtype=cp.int32), device="cuda")
        y = model(x)
        assert y.shape == (2, 10)
        loss = CrossEntropyLoss()(y, t)
        loss.backward()
        assert np.isfinite(float(cp.asnumpy(loss.data)))
        assert any(p.grad is not None for p in model.params())
        counts = cuda.launch_counts()
        assert counts.get("conv_bwd_x_f32", 0) > 0
        assert counts.get("pool_bwd_f32", 0) > 0
    finally:
        cuda.set_backend(previous_backend)


@pytest.mark.cuda
def test_lenet_fused_training_step_matches_unfused(monkeypatch):
    if not cuda.is_available("rawmodule"):
        pytest.skip("CUDA/NVRTC unavailable")
    monkeypatch.setattr(cuda, "_BACKEND", "rawmodule")
    adam_kernel = Mock(wraps=optim._adam_update_f32)
    monkeypatch.setattr(optim, "_adam_update_f32", adam_kernel)
    rng = np.random.default_rng(7234)
    x = Tensor(rng.normal(0, 0.4, (8, 1, 28, 28)).astype(np.float32), device="cuda")
    labels = Tensor(np.array([0, 3, 4, 7, 8, 2, 1, 9], dtype=np.int32), device="cuda")
    model = LeNet(in_channels=1, num_classes=10).to("cuda")
    model(x)  # Materialize lazy layers to obtain all parameter shapes.
    params = dict(model.named_parameters())
    initial = {name: cp.asarray(rng.normal(0, 0.08, p.shape).astype(np.float32))
               for name, p in params.items()}
    reference = {}
    for fused in (False, True):
        monkeypatch.setattr(cuda, "_FUSE_PATCH_TRANSFORMS", fused)
        for name, p in params.items():
            cp.copyto(p.data, initial[name])
        model.cleargrads()
        optimizer = optim.Adam(model.params(), lr=0.001, eps=1e-8, fused=fused)
        cuda.launch_counts(reset=True)
        logits = model(x)
        loss = CrossEntropyLoss()(logits, labels)
        loss.backward()
        values = {"logits": logits.data.get(), "loss": loss.data.get()}
        for name, p in params.items():
            assert p.grad is not None, name
            values[f"{name} gradient"] = p.grad.data.get()
        optimizer.step()
        values.update({f"{name} weight": p.data.get() for name, p in params.items()})
        counts = cuda.launch_counts()
        if fused:
            assert counts.get("im2col_f32", 0) > 0 and counts.get("col2im_f32", 0) > 0, counts
            assert adam_kernel.call_count > 0
            for name, actual in values.items():
                expected = reference[name]
                error = np.max(np.abs(actual - expected))
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=3e-6, equal_nan=False,
                                           err_msg=f"{name}: max absolute difference {error:.3g}")
        else:
            assert counts.get("col2im_f32", 0) == 0
            assert adam_kernel.call_count == 0
            reference = values
