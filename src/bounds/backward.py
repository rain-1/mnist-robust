"""Backward upper bounds for pairwise logit differences."""

import torch
from torch import nn
from torch.nn import functional as F

from .ibp import competitors, intervals, negative, positive


def relu_parameters(lower, upper, slope=None):
    inactive = upper <= 0
    active = (lower >= 0) & ~inactive
    unstable = ~(inactive | active)
    gap = torch.where(unstable, upper - lower, 1)
    upper_slope = torch.where(unstable, upper / gap, active.to(lower.dtype))
    intercept = torch.where(unstable, -lower * upper_slope, 0)
    if slope is None:
        slope = (upper >= -lower).to(lower.dtype)
    lower_slope = torch.where(unstable, slope, active.to(lower.dtype))
    return upper_slope, intercept, lower_slope


def upper_margins(model, lower, upper, labels, trace=None, slopes=None):
    trace = intervals(model, lower, upper) if trace is None else trace
    classes = trace[-1][0].shape[1]
    basis = torch.eye(classes, device=lower.device, dtype=lower.dtype)
    coeff = basis[competitors(labels, classes)] - basis[labels, None]
    offset = lower.new_zeros(coeff.shape[:2])
    for index in reversed(range(len(model))):
        layer = model[index]
        lo, hi = trace[index]
        if isinstance(layer, nn.Linear):
            if layer.bias is not None:
                offset = offset + coeff @ layer.bias
            coeff = coeff @ layer.weight
        elif isinstance(layer, nn.Conv2d):
            if layer.bias is not None:
                offset = offset + (coeff.sum(dim=(-1, -2)) * layer.bias).sum(-1)
            output_padding = tuple(
                size - ((out - 1) * stride - 2 * pad + dilation * (kernel - 1) + 1)
                for size, out, stride, pad, dilation, kernel in zip(
                    lo.shape[-2:], coeff.shape[-2:], layer.stride, layer.padding,
                    layer.dilation, layer.kernel_size,
                )
            )
            coeff = F.conv_transpose2d(
                coeff.flatten(0, 1), layer.weight, stride=layer.stride,
                padding=layer.padding, output_padding=output_padding, groups=layer.groups,
                dilation=layer.dilation,
            ).unflatten(0, offset.shape)
        elif isinstance(layer, nn.Flatten):
            coeff = coeff.reshape(*offset.shape, *lo.shape[1:])
        elif isinstance(layer, nn.ReLU):
            slope = None if slopes is None else slopes.get(index)
            if slope is not None:
                slope = slope.clamp(0, 1)
            up, intercept, down = relu_parameters(lo, hi, slope)
            plus, minus = positive(coeff), negative(coeff)
            offset = offset + (plus * intercept.unsqueeze(1)).flatten(2).sum(-1)
            coeff = plus * up.unsqueeze(1) + minus * down.unsqueeze(1)
        else:
            raise TypeError(f"Unsupported layer: {layer!r}")
    return offset + (
        positive(coeff) * upper.unsqueeze(1) + negative(coeff) * lower.unsqueeze(1)
    ).flatten(2).sum(-1)
