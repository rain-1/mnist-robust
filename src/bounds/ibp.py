"""Differentiable interval propagation."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def input_box(x, epsilon):
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    return (x - epsilon).clamp(0, 1), (x + epsilon).clamp(0, 1)


def affine(layer, x, weight, bias=None):
    if isinstance(layer, nn.Linear):
        return F.linear(x, weight, bias)
    if isinstance(layer, nn.Conv2d) and layer.padding_mode == "zeros":
        return F.conv2d(x, weight, bias, layer.stride, layer.padding, layer.dilation, layer.groups)
    raise TypeError(f"Unsupported affine layer: {layer!r}")


def positive(x):
    return x.clamp_min(0)


def negative(x):
    return x.clamp_max(0)


def intervals(model, lower, upper):
    """Return endpoints at the input and after each operation."""
    trace = [(lower, upper)]
    for layer in model:
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            plus, minus = positive(layer.weight), negative(layer.weight)
            lo = affine(layer, lower, plus, layer.bias) + affine(layer, upper, minus)
            hi = affine(layer, upper, plus, layer.bias) + affine(layer, lower, minus)
        elif isinstance(layer, nn.ReLU):
            lo, hi = lower.relu(), upper.relu()
        elif isinstance(layer, nn.Flatten):
            lo, hi = layer(lower), layer(upper)
        else:
            raise TypeError(f"Unsupported layer: {layer!r}")
        lower, upper = lo, hi
        trace.append((lo, hi))
    return trace


def competitors(labels, classes):
    all_classes = torch.arange(classes, device=labels.device)
    return all_classes.expand(labels.numel(), -1)[all_classes != labels[:, None]].reshape(
        labels.numel(), classes - 1
    )


def upper_margins(model, lower, upper, labels, trace=None):
    lower, upper = (intervals(model, lower, upper) if trace is None else trace)[-1]
    return upper.gather(1, competitors(labels, upper.shape[1])) - lower.gather(1, labels[:, None])


def stability_per_example(model, trace):
    """Return the number of stable ReLUs per image and the number of ReLUs per image."""
    lower, _ = trace[0]
    stable, total = torch.zeros(len(lower), dtype=torch.long, device=lower.device), 0
    for layer, (lower, upper) in zip(model, trace):
        if isinstance(layer, nn.ReLU):
            mask = ((lower >= 0) | (upper <= 0)).flatten(1)
            stable = stable + mask.sum(1)
            total += mask.shape[1]
    return stable, total


def stability(model, trace):
    """Count stable and total ReLUs over all examples in the batch."""
    stable, total = stability_per_example(model, trace)
    return int(stable.sum()), total * len(stable)
