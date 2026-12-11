"""Weight initialization for NumPy and CuPy, with explicit logical fan sizes."""

import math

WEIGHT_INITS = (
    "default", "kaiming_normal", "kaiming_uniform", "xavier_normal",
    "xavier_uniform", "lecun_normal", "lecun_uniform", "zeros", "ones",
)


def normalize(name):
    if name is None:
        return "default"
    if isinstance(name, str):
        name = name.strip().lower()
        name = {"kaiming": "kaiming_normal", "xavier": "xavier_uniform",
                "lecun": "lecun_normal"}.get(name, name)
        if name in WEIGHT_INITS:
            return name
    raise ValueError(f"Invalid weight_init {name!r}. Choose from {', '.join(WEIGHT_INITS)}")


def make_weight(xp, shape, dtype, name, *, fan_in, fan_out):
    """Draw weights using ReLU gain for Kaiming and unit gain for Xavier/LeCun."""
    name = normalize(name)
    if name == "zeros":
        return xp.zeros(shape, dtype=dtype)
    if name == "ones":
        return xp.ones(shape, dtype=dtype)
    if name.startswith("kaiming"):
        variance = 2 / fan_in
    elif name.startswith("xavier"):
        variance = 2 / (fan_in + fan_out)
    else:
        variance = 1 / fan_in

    if name.endswith("_uniform"):
        bound = math.sqrt(3 * variance)
        return xp.random.uniform(-bound, bound, size=shape).astype(dtype)
    # Preserve the historical float32 calculation and seeded draws for default.
    scale = xp.sqrt(xp.asarray(variance, dtype=dtype)) if name == "default" else math.sqrt(variance)
    weights = xp.random.randn(*shape).astype(dtype)
    weights *= scale
    return weights
