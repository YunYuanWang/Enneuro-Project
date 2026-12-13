"""Run a fixed number of real EnNeuro vehicle training batches for CUDA profiling."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from hashlib import sha256
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path(r"D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data\data_merged")


def vehicle_executor(data_dir, **options):
    from eneuro.agent.car_executor import CarBehavioralCloningExecutor
    from eneuro.agent.donkeycar_executor import DonkeyCarSteeringExecutor

    data_dir = Path(data_dir)
    for directory in (data_dir, data_dir / "data_merged"):
        if (directory / "driving_log.csv").is_file():
            return "car", CarBehavioralCloningExecutor(directory, cameras=("center",), model="resnet18", **options)
    if next(data_dir.glob("*_*.jpg"), None) is not None:
        return "donkey", DonkeyCarSteeringExecutor(data_dir, **options)
    raise ValueError(f"Expected a driving_log.csv dataset or DonkeyCar ID_steering.jpg files in {data_dir}")


def sample_digest(rows, indices, data_dir):
    """Record the selected records and their order independently of batching."""
    digest = sha256()
    for index in indices:
        row = rows[index]
        labels = row["targets"] if "targets" in row else (row["steering"],)
        identity = (row["group"], row["image_path"].relative_to(data_dir).as_posix(), labels)
        digest.update(json.dumps(identity, separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


@contextmanager
def native_for_large_inputs(names):
    """Raise the dispatch limit only inside selected operators during this workload."""
    from eneuro.base import cuda
    from eneuro.base.cuda import dispatch

    def allow_large_inputs(function):
        def call(x, *args, **kwargs):
            with patch.object(dispatch, "_RAW_CUSTOM_ELEMENTWISE_MAX_SIZE", x.size):
                return function(x, *args, **kwargs)
        return call

    with ExitStack() as stack:
        for name in names:
            stack.enter_context(patch.object(cuda, name, allow_large_inputs(getattr(cuda, name))))
        yield


def run(args):
    os.environ["ENEURO_NVTX"] = "0" if args.no_nvtx else "1"
    sys.path.insert(0, str(ROOT / "code"))

    import cupy as cp
    import numpy as np

    from eneuro._nvtx import NVTX, nvtx_range
    from eneuro.agent.car_executor import SteeringDataset
    from eneuro.base import Config, as_Tensor
    from eneuro.base.cuda import dispatch
    from eneuro.base.functions import Conv2d
    from eneuro.data import DataLoader
    from eneuro.nn.loss import meanSquaredError
    from eneuro.nn.optim import Adam, MomentumSGD, SGD
    from eneuro.nn.resnet18_regression import ResNet18Regressor
    from eneuro.train.trainer import Trainer

    nvtx = NVTX(enabled=not args.no_nvtx)
    if nvtx.enabled and nvtx.backend is None:
        raise RuntimeError("NVTX is unavailable. Install nvtx or use an NVTX-enabled CuPy build.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    warm_samples = args.warmup_steps * args.batch_size
    measured_samples = args.steps * args.batch_size
    dataset_name, executor = vehicle_executor(
        args.data_dir, device="cuda", device_id=args.device_id, backend=args.backend,
        seed=args.seed, image_size=(args.image_width, args.image_height),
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
        initial_weights = sha256()
        for _, param in model.named_parameters():
            initial_weights.update(np.ascontiguousarray(param.data))

    # Turn off both optimizations for a like-for-like old implementation on the same backend.
    unfused_transforms = args.unfused or args.unfused_transforms
    transforms = patch.object(dispatch, "_FUSE_PATCH_TRANSFORMS", False) if unfused_transforms else nullcontext()
    # This ResNet's stem is its only 7x7 convolution. Raising the FFT
    # threshold for this run makes its normal path selector use im2col.
    stem = patch.object(Conv2d, "FFT_MIN_KERNEL_SIZE", 8) if args.stem_im2col else nullcontext()
    native_names = ["batchnorm_forward", "batchnorm_backward"] if args.native_bn else []
    if args.native_pool:
        native_names.extend(["maxpool_forward", "maxpool_backward"])
    with executor._device_scope(), transforms, stem, native_for_large_inputs(native_names):
        with nvtx_range("nsight/setup_cuda"):
            cp.random.seed(args.seed)
            model.to("cuda")
            parameters = [param for _, param in model.named_parameters()]
            if not all(isinstance(param.data, cp.ndarray) for param in parameters):
                raise RuntimeError("Some trainable parameters did not move to the CUDA device.")
            optimizer_class = {"adam": Adam, "momentum_sgd": MomentumSGD, "sgd": SGD}[args.optimizer]
            options = {"fused": False} if args.unfused and args.optimizer == "adam" else {}
            trainer = Trainer(model, meanSquaredError, optimizer_class(parameters, lr=args.lr, **options))

        stream = cp.cuda.get_current_stream()
        batches = iter(loader)
        losses = []
        try:
            with nvtx_range("nsight/warmup"):
                first_batch_loss, _ = trainer._one_step(islice(batches, 1), batch_size=args.batch_size,
                                                         training=True, verbose=False, device="cuda")
                if args.warmup_steps > 1:
                    trainer._one_step(islice(batches, args.warmup_steps - 1), batch_size=args.batch_size,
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
        "dataset": dataset_name,
        "data_dir": str(executor.data_dir),
        "gpu": executor.device_name,
        "device_id": args.device_id,
        "image_width": args.image_width,
        "image_height": args.image_height,
        "seed": args.seed,
        "cupy": cp.__version__,
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "initial_loss": float(first_batch_loss) / len(executor.target_names),
        "stem_im2col": args.stem_im2col,
        "native_bn": args.native_bn,
        "native_pool": args.native_pool,
        "initial_weights_sha256": initial_weights.hexdigest(),
        "unfused": args.unfused,
        "unfused_transforms": unfused_transforms,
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
        "ms_per_step": 1e3 * elapsed_seconds / args.steps,
        "samples_per_second": measured_samples / elapsed_seconds,
        "losses": values.tolist(),
        "first_loss": float(values[0]),
        "last_loss": float(values[-1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                        help="Car directory with driving_log.csv (or its parent containing data_merged), "
                             "or DonkeyCar directory with ID_steering.jpg files.")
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
    parser.add_argument("--unfused", action="store_true",
                        help="Benchmark the original Adam update and patch transforms on the selected backend.")
    parser.add_argument("--unfused-transforms", action="store_true",
                        help="Use the original patch transforms while keeping the production optimizer.")
    parser.add_argument("--stem-im2col", action="store_true",
                        help="Compare im2col with the default FFT for this ResNet's 7x7 stem.")
    parser.add_argument("--native-bn", action="store_true",
                        help="Use the existing RawModule BatchNorm kernels for large FP32 inputs.")
    parser.add_argument("--native-pool", action="store_true",
                        help="Use the existing direct max-pool kernels for large FP32 inputs.")
    parser.add_argument("--no-nvtx", action="store_true",
                        help="Disable NVTX annotations for a timing run outside Nsight.")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.native_bn or args.native_pool) and args.backend != "rawmodule":
        parser.error("Native BatchNorm and pooling probes require --backend rawmodule")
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
