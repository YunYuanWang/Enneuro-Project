"""Convert downloaded TorchVision ResNet34 ImageNet weights to an EnNeuro steering initializer."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz":
        parser.error("--output must be an EnNeuro .npz package")

    import numpy as np
    import torch
    from torchvision.models import resnet34

    from eneuro.base import Config, Tensor
    from eneuro.nn.module import FrozenBackbone, Sequential
    from eneuro.utils.architecture import describe_model
    from eneuro.utils.serializer import Serializer

    class TraceableSequence(torch.nn.Module):
        def __init__(self, *layers):
            super().__init__()
            self.layers = torch.nn.Sequential(*layers)

        def forward(self, x):
            return self.layers(x)

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    source = resnet34(weights=None)
    source.load_state_dict(torch.load(args.weights, weights_only=True, map_location="cpu"), strict=True)
    source.fc = torch.nn.Linear(source.fc.in_features, 1)
    backbone = TraceableSequence(source.conv1, source.bn1, source.relu, source.maxpool,
                                 source.layer1, source.layer2, source.layer3)
    tail = TraceableSequence(source.layer4, source.avgpool, torch.nn.Flatten(1), source.fc)
    model = Sequential(FrozenBackbone(Serializer.from_pytorch(backbone)), Serializer.from_pytorch(tail))
    width, height = 128, 64
    probe = np.random.default_rng(args.seed).normal(size=(2, 3, height, width)).astype(np.float32)
    with torch.no_grad(), Config.no_grad(), Config.test_mode():
        expected = source.eval()(torch.from_numpy(probe)).numpy()
        actual = model(Tensor(probe)).data
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Serializer.save(model, args.output, model_config={
        **describe_model(model), "backbone_name": "ResNet34", "initialization": args.weights.name,
        "image_size": [width, height], "target_names": ["steering"], "preprocessing": "imagenet_rgb",
    })
    trainable = sum(param.data.size for param in model.params() if param.requires_grad)
    print(f"Saved {args.output} | trainable parameters {trainable:,} | conversion verified")


if __name__ == "__main__":
    main()
