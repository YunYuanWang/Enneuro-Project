"""Profile eager PyTorch training on the same vehicle batches as car_workload.py."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

from car_workload import DEFAULT_DATA, ROOT, sample_digest, vehicle_executor

sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tests/framework_bench"))
from worker import conv_specs, forward


def torch_layers(reference):
    """Copy every EnNeuro parameter and running statistic into its PyTorch counterpart."""
    import torch
    from torch import nn

    layers = nn.ModuleDict()
    copied = {}
    for name, in_c, out_c, kernel, stride in conv_specs():
        conv = nn.Conv2d(in_c, out_c, kernel, stride, kernel // 2, bias=True)
        layers[name] = conv
        copied[name + "/W"] = conv.weight
        copied[name + "/b"] = conv.bias
        if kernel != 1:
            bn_name = name.replace("conv", "bn")
            bn = nn.BatchNorm2d(out_c, momentum=0.1, eps=1e-5)
            layers[bn_name] = bn
            copied.update({bn_name + "/gamma": bn.weight, bn_name + "/beta": bn.bias,
                           bn_name + "/running_mean": bn.running_mean, bn_name + "/running_var": bn.running_var})
    fc = layers["fc"] = nn.Linear(*reference["fc/W"].data.shape)
    copied.update({"fc/W": fc.weight.T, "fc/b": fc.bias})
    if reference.keys() != copied.keys():
        raise ValueError(f"Model state mapping differs at {reference.keys() ^ copied.keys()}")
    digest = sha256()
    with torch.no_grad():
        for name in sorted(reference):
            array = reference[name].data
            target = copied[name]
            if target.shape != array.shape or target.dtype != torch.float32:
                raise ValueError(f"Shape or precision differs at {name}")
            target.copy_(torch.from_numpy(array))
            digest.update(np.ascontiguousarray(target.numpy()))
    return layers, digest.hexdigest()


def predict(x, layers):
    from torch.nn import functional as F

    return forward(x, layers, F.relu, lambda t: F.max_pool2d(t, 3, 2, 1),
                   lambda t: t.mean((2, 3)))


def run(args):
    import cv2
    import torch
    from eneuro.agent.car_executor import SteeringDataset
    from eneuro.base import Config, as_Tensor
    from eneuro.data import DataLoader
    from eneuro.nn.resnet18_regression import ResNet18Regressor

    torch.cuda.set_device(args.device_id)
    device = torch.device("cuda", args.device_id)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    span = (lambda _name: nullcontext()) if args.no_nvtx else torch.cuda.nvtx.range
    with span("nsight/setup"):
        dataset_name, executor = vehicle_executor(
            args.data_dir, device="cpu", seed=args.seed, image_size=(args.image_width, args.image_height),
        )
        rows, train_indices, _, _ = executor._splits
        warm_samples = args.warmup_steps * args.batch_size
        measured_samples = args.steps * args.batch_size
        limit = warm_samples + measured_samples
        if len(train_indices) < limit:
            raise ValueError(f"Requested {limit} distinct rows from a {len(train_indices)}-row training split")
        indices = list(train_indices)
        random.Random(args.seed).shuffle(indices)
        indices = indices[:limit]
        targets, _ = executor._normalized_targets
        dataset = SteeringDataset(rows, indices, executor.image_size, targets=targets)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            drop_last=True, num_workers=args.workers)
        n_targets = len(executor.target_names)
        model = ResNet18Regressor(out_features=n_targets)
        sample = np.expand_dims(dataset[0][0].data, axis=0)
        with Config.no_grad(), Config.test_mode():
            expected = model(as_Tensor(sample)).data
        layers, initial_digest = torch_layers(dict(model.named_parameters()))
        del model
        layers.eval()
        with torch.no_grad():
            actual = predict(torch.from_numpy(sample), layers).numpy()
        np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-5)
        eval_error = float(np.max(np.abs(expected - actual)))
        layers.train().to(device)
        optimizer = torch.optim.Adam(layers.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-10)

    batches = iter(loader)

    def step():
        with span("data_wait"):
            xb, yb = next(batches)
        with span("transfer"):
            x = torch.from_numpy(xb.data).to(device, non_blocking=True)
            target = torch.from_numpy(yb.data).to(device, non_blocking=True)
        with span("forward"):
            prediction = predict(x, layers)
        with span("loss"):
            # EnNeuro sums squared errors over all outputs and divides by batch.
            loss = torch.nn.functional.mse_loss(prediction, target.view_as(prediction),
                                                reduction="sum") / x.shape[0]
        with span("backward"):
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
        with span("optimizer"):
            optimizer.step()
        return loss.detach()

    losses = []
    try:
        with span("nsight/warmup"):
            initial_loss = step()
            for _ in range(args.warmup_steps - 1):
                step()
            torch.cuda.synchronize(device)
            initial_loss = initial_loss.item() / n_targets
        with span("enneuro_measure"), span("nsight/measure"):
            start = perf_counter()
            for _ in range(args.steps):
                with span("nsight/step"):
                    losses.append(step())
            with span("nsight/drain"):
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - start
    finally:
        batches.close()
    values = torch.stack(losses).cpu().numpy() / n_targets
    if not np.isfinite(values).all() or not np.isfinite(initial_loss):
        raise RuntimeError("Non-finite training loss")
    return {
        "dataset": dataset_name, "data_dir": str(executor.data_dir), "gpu": torch.cuda.get_device_name(device),
        "device_id": args.device_id, "image_width": args.image_width, "image_height": args.image_height,
        "seed": args.seed, "initial_weights_sha256": initial_digest, "initial_eval_max_abs_error": eval_error,
        "backend": "pytorch", "optimizer": "adam", "learning_rate": args.lr,
        "precision": "FP32", "tf32": False, "torch_version": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "opencv": cv2.__version__, "numpy": np.__version__,
        "batch_size": args.batch_size, "workers": args.workers, "train_records": len(train_indices),
        "selected_records": limit, "warmup_steps": args.warmup_steps, "warmup_samples": warm_samples,
        "warmup_sample_sha256": sample_digest(rows, indices[:warm_samples], executor.data_dir),
        "measured_steps": args.steps, "measured_samples": measured_samples,
        "measured_sample_sha256": sample_digest(rows, indices[warm_samples:], executor.data_dir),
        "nvtx_domain": None, "nvtx_backend": None if args.no_nvtx else "torch.cuda.nvtx",
        "elapsed_seconds": elapsed, "ms_per_step": elapsed * 1000 / args.steps,
        "samples_per_second": measured_samples / elapsed, "initial_loss": initial_loss,
        "losses": values.tolist(), "first_loss": float(values[0]), "last_loss": float(values[-1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--image-width", type=int, default=96)
    parser.add_argument("--image-height", type=int, default=48)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-nvtx", action="store_true")
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    if min(args.warmup_steps, args.steps, args.batch_size, args.image_width, args.image_height) < 1:
        parser.error("Workload dimensions and step counts must be positive")
    if min(args.workers, args.device_id, args.seed) < 0 or args.seed >= 2**32:
        parser.error("Invalid workers, device ID or seed")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be positive and finite")
    result = run(args)
    if args.result:
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PyTorch {result['torch_version']} on {result['gpu']}, {result['ms_per_step']:.2f} ms/step", flush=True)


if __name__ == "__main__":
    main()
