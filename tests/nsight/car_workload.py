"""Run a fixed number of real EnNeuro vehicle training batches for CUDA profiling."""

import argparse
from hashlib import sha256
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path(r"D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data\data_merged")


def sample_digest(rows, indices, data_dir):
    """Record the selected records and their order independently of batching."""
    digest = sha256()
    for index in indices:
        row = rows[index]
        identity = (row["group"], row["image_path"].relative_to(data_dir).as_posix(), row["targets"])
        digest.update(json.dumps(identity, separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


def run(args):
    os.environ["ENEURO_NVTX"] = "1"
    sys.path.insert(0, str(ROOT / "code"))

    import cupy as cp
    import numpy as np

    from eneuro._nvtx import NVTX, nvtx_range
    from eneuro.agent.car_executor import CarBehavioralCloningExecutor, SteeringDataset
    from eneuro.base import Config, as_Tensor
    from eneuro.data import DataLoader
    from eneuro.nn.loss import meanSquaredError
    from eneuro.nn.optim import Adam, MomentumSGD, SGD
    from eneuro.nn.resnet18_regression import ResNet18Regressor
    from eneuro.train.trainer import Trainer

    nvtx = NVTX(enabled=True)
    if nvtx.backend is None:
        raise RuntimeError("NVTX is unavailable. Install nvtx or use an NVTX-enabled CuPy build.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    warm_samples = args.warmup_steps * args.batch_size
    measured_samples = args.steps * args.batch_size
    executor = CarBehavioralCloningExecutor(
        args.data_dir, device="cuda", device_id=args.device_id, backend=args.backend,
        seed=args.seed, image_size=(args.image_width, args.image_height),
        cameras=("center",), model="resnet18",
    )

    with nvtx_range("nsight/setup"):
        rows, training_indices, _, _ = executor._splits
        sample_count = warm_samples + measured_samples
        if len(training_indices) < sample_count:
            raise ValueError(
                f"Need {sample_count} distinct training records, but {executor.data_dir} "
                f"has {len(training_indices)} records in its train split."
            )
        # One sample permutation per seed, independent of the batch boundaries.
        indices = list(training_indices)
        random.Random(args.seed).shuffle(indices)
        indices = indices[:sample_count]
        targets, _ = executor._normalized_targets
        dataset = SteeringDataset(rows, indices, executor.image_size, targets=targets)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            drop_last=True, num_workers=args.workers)
        model = ResNet18Regressor(out_features=len(executor.target_names))
        x, _ = dataset[0]
        with Config.no_grad(), Config.test_mode():
            model(as_Tensor(np.expand_dims(x.data, axis=0)))

    with executor._device_scope():
        with nvtx_range("nsight/setup_cuda"):
            model.to("cuda")
            parameters = [param for _, param in model.named_parameters()]
            if not all(isinstance(param.data, cp.ndarray) for param in parameters):
                raise RuntimeError("Some trainable parameters did not move to the CUDA device.")
            optimizer_class = {"adam": Adam, "momentum_sgd": MomentumSGD, "sgd": SGD}[args.optimizer]
            trainer = Trainer(model, meanSquaredError, optimizer_class(parameters, lr=args.lr))

        stream = cp.cuda.get_current_stream()
        batches = iter(loader)
        losses = []
        try:
            with nvtx_range("nsight/warmup"):
                trainer._one_step(islice(batches, args.warmup_steps), batch_size=args.batch_size,
                                  training=True, verbose=False, device="cuda")
                stream.synchronize()

            with nvtx_range("enneuro_measure"), nvtx_range("nsight/measure"):
                start = perf_counter()
                for _ in range(args.steps):
                    with nvtx_range("nsight/step"):
                        loss, _ = trainer._one_step(islice(batches, 1), batch_size=args.batch_size,
                                                    training=True, verbose=False, device="cuda")
                        losses.append(loss)
                with nvtx_range("nsight/drain"):
                    stream.synchronize()
                elapsed_seconds = perf_counter() - start
        finally:
            # DataLoader iterators (including the async prefetch iterator) support close().
            batches.close()

        values = cp.asnumpy(cp.stack(losses)) / len(executor.target_names)
        if not np.isfinite(values).all():
            raise RuntimeError("Measured vehicle training contains a non-finite loss.")

    return {
        "data_dir": str(executor.data_dir),
        "gpu": executor.device_name,
        "device_id": args.device_id,
        "image_width": args.image_width,
        "image_height": args.image_height,
        "seed": args.seed,
        "optimizer": args.optimizer,
        "learning_rate": args.lr,
        "backend": args.backend,
        "nvtx_backend": nvtx.backend,
        "nvtx_domain": nvtx.domain,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "train_records": len(training_indices),
        "selected_records": sample_count,
        "warmup_steps": args.warmup_steps,
        "warmup_samples": warm_samples,
        "warmup_sample_sha256": sample_digest(rows, indices[:warm_samples], executor.data_dir),
        "measured_steps": args.steps,
        "measured_samples": measured_samples,
        "measured_sample_sha256": sample_digest(rows, indices[warm_samples:], executor.data_dir),
        "elapsed_seconds": elapsed_seconds,
        "first_loss": float(values[0]),
        "last_loss": float(values[-1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                        help="Dataset directory containing driving_log.csv and IMG.")
    parser.add_argument("--result", type=Path, help="Optional path for JSON run metadata.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--steps", type=int, default=24, help="Number of measured training steps.")
    parser.add_argument("--workers", type=int, default=0, help="Number of DataLoader prefetch threads.")
    parser.add_argument("--image-width", type=int, default=96)
    parser.add_argument("--image-height", type=int, default=48)
    parser.add_argument("--optimizer", choices=("adam", "momentum_sgd", "sgd"), default="adam")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--backend", choices=("cupy", "rawmodule"), default="cupy")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.batch_size, args.warmup_steps, args.steps, args.image_width, args.image_height) < 1:
        parser.error("Batch size, window lengths and image dimensions must be positive.")
    if min(args.device_id, args.workers, args.seed) < 0 or args.seed >= 2**32:
        parser.error("Device ID and worker count must be nonnegative, and the seed must be in [0, 2**32).")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be finite and positive.")
    result = run(args)
    if args.result is not None:
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Completed {result['warmup_steps']} warmup and {result['measured_steps']} measured steps "
          f"on {result['gpu']}. Last normalized loss: {result['last_loss']:.6g}.", flush=True)


if __name__ == "__main__":
    main()
