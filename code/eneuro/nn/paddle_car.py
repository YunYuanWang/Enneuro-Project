"""Native counterpart of the Apache-2.0 jm12138 Paddle steering network.

Architecture reference: https://github.com/jm12138/car-behavioral-cloning-paddle/blob/main/car/model.py
"""

import numpy as np

from ..base import functions as F
from ..base.core import Config, Function
from .module import Conv2d, Layer, Linear, Sequential


class _ELU(Function):
    def forward(self, x):
        xp = F.get_array_module(x)
        return xp.maximum(x, 0) + xp.expm1(xp.minimum(x, 0))

    def backward(self, dy):
        x = self.inputs[0].data
        xp = F.get_array_module(x)
        return dy * xp.exp(xp.minimum(x, 0))


def elu(x):
    return _ELU()(x)


class Dropout(Layer):
    def __init__(self, probability: float = 0.5, seed: int = 0):
        super().__init__()
        if not 0 <= probability < 1:
            raise ValueError("dropout probability must be in [0, 1)")
        self.probability = probability
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def forward(self, x):
        if not Config.train or not self.probability:
            return x
        keep = self.rng.random(x.shape, dtype=np.float32) >= self.probability
        xp = F.get_array_module(x.data)
        mask = xp.asarray(keep, dtype=x.dtype) / (1 - self.probability)
        return x * mask


def build_paddle_car(seed: int = 0, *, weight_init=None):
    layers = []
    for channels, kernel, stride in ((24, 5, 2), (36, 5, 2), (48, 5, 2), (64, 3, 1), (64, 3, 1)):
        layers.extend((Conv2d(channels, kernel, stride=stride), elu))
    layers.extend((Dropout(seed=seed), F.flatten))
    for units in (100, 50, 10):
        layers.extend((Linear(units), elu))
    return Sequential(*layers, Linear(1), weight_init=weight_init)
