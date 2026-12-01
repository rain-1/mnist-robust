"""Exact dyadic model exports and rational interval/backward calculations."""

from fractions import Fraction
import math

from torch import nn

ZERO, ONE = Fraction(0), Fraction(1)


def rational(number, bits=None):
    if not math.isfinite(float(number)):
        raise ValueError("Only finite weights can be exported")
    value = Fraction(float(number))
    if bits is None:
        return value
    if not 0 <= bits <= 30:
        raise ValueError("Quantisation bits must be between 0 and 30")
    denominator = 1 << bits
    return Fraction(round(denominator * value), denominator)


def model_rows(model, bits=None):
    layers = []
    flattened = False
    expect_affine = True
    for layer in model:
        if isinstance(layer, nn.Flatten) and not flattened and not layers:
            flattened = True
        elif isinstance(layer, nn.Linear) and expect_affine:
            weights = layer.weight.detach().cpu().tolist()
            bias = [0] * layer.out_features if layer.bias is None else layer.bias.detach().cpu().tolist()
            layers.append([([rational(v, bits) for v in row], rational(b, bits))
                           for row, b in zip(weights, bias)])
            expect_affine = False
        elif isinstance(layer, nn.ReLU) and not expect_affine:
            expect_affine = True
        else:
            raise TypeError(f"Exact export supports alternating dense affine/ReLU layers: {layer!r}")
    if not layers or expect_affine:
        raise ValueError("The network must end in a dense affine layer")
    return layers


def box_at(center, epsilon):
    if epsilon < 0:
        raise ValueError("epsilon must be nonnegative")
    return [(max(ZERO, pixel - epsilon), min(ONE, pixel + epsilon)) for pixel in center]


def affine_interval(row, box):
    weights, bias = row
    lo, hi = bias, bias
    for weight, (left, right) in zip(weights, box, strict=True):
        if weight:
            if weight < 0:
                left, right = right, left
            lo += weight * left
            hi += weight * right
    return lo, hi


def forward_bounds(layers, box):
    trace = []
    for layer in layers[:-1]:
        pre = [affine_interval(row, box) for row in layer]
        trace.append(pre)
        box = [(max(ZERO, lo), max(ZERO, hi)) for lo, hi in pre]
    return trace


def relu_line(lo, hi, slope, coeff):
    if hi <= 0:
        return ZERO, ZERO
    if lo >= 0:
        return ONE, ZERO
    if coeff < 0:
        return slope, ZERO
    upper = hi / (hi - lo)
    return upper, -lo * upper


def backward_margin(layers, box, trace, slopes, label, competitor):
    output = layers[-1]
    true_row, true_bias = output[label]
    other_row, other_bias = output[competitor]
    coeffs = [a - b for a, b in zip(other_row, true_row, strict=True)]
    bias = other_bias - true_bias
    stages = []
    for layer, pre, layer_slopes in reversed(list(zip(layers[:-1], trace, slopes, strict=True))):
        factors = []
        for coeff, (lo, hi), slope in zip(coeffs, pre, layer_slopes, strict=True):
            m, c = relu_line(lo, hi, slope, coeff)
            factors.append(coeff * m)
            bias += coeff * c
        for factor, (_, row_bias) in zip(factors, layer, strict=True):
            bias += factor * row_bias
        coeffs = [
            sum((factor * w for factor, w in zip(factors, column, strict=True) if factor and w), ZERO)
            for column in zip(*(w for w, _ in layer), strict=True)
        ]
        stages.append((coeffs, bias))
    result = affine_interval((coeffs, bias), box)[1]
    return result, stages


def exact_evaluate(layers, x):
    for index, layer in enumerate(layers):
        x = [bias + sum((w * v for w, v in zip(row, x, strict=True) if w and v), ZERO)
             for row, bias in layer]
        if index < len(layers) - 1:
            x = [max(ZERO, v) for v in x]
    return x
