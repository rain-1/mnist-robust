"""Projection onto representable points within the declared threat model."""

from fractions import Fraction
import math

import torch


def attack_box(x, epsilon):
    radius = float(epsilon)
    if not math.isfinite(radius) or radius < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    if radius == 0:
        return x, x
    if isinstance(epsilon, Fraction) and Fraction(radius) > epsilon:
        radius = math.nextafter(radius, 0)
    center = x.double()
    lower = (center - radius).clamp(0, 1).to(x.dtype)
    upper = (center + radius).clamp(0, 1).to(x.dtype)
    lower = torch.where(center - lower.double() > radius, torch.nextafter(lower, x), lower)
    upper = torch.where(upper.double() - center > radius, torch.nextafter(upper, x), upper)
    return lower, upper


def assert_valid(x, adversarial, epsilon):
    lower, upper = attack_box(x, epsilon)
    valid = (adversarial >= lower) & (adversarial <= upper) & (adversarial >= 0) & (adversarial <= 1)
    if not bool(valid.all()):
        raise AssertionError("Attack returned a point outside the projected box")
    if isinstance(epsilon, Fraction):
        original = x.detach().cpu().reshape(-1).tolist()
        changed = adversarial.detach().cpu().reshape(-1).tolist()
        if any(abs(Fraction(a) - Fraction(b)) > epsilon for a, b in zip(original, changed)):
            raise AssertionError("Attack returned a point outside the exact declared radius")
