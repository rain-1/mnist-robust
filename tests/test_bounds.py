from fractions import Fraction

import numpy as np
import pytest
import torch
from torch import nn

from src.bounds import backward, ibp, lp
from src.bounds.losses import robust_cross_entropy
from src.certificates.rational import backward_margin, exact_evaluate, forward_bounds, model_rows
from src.models import make_model

torch.set_num_threads(2)


def network(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(2, 5), nn.ReLU(), nn.Linear(5, 4),
                         nn.ReLU(), nn.Linear(4, 3)).double()


@pytest.mark.parametrize("seed", range(6))
def test_lp_and_sampled_margins(seed):
    model = network(seed)
    x = torch.rand(1, 2, dtype=torch.float64)
    lower, upper = ibp.input_box(x, 0.35)
    y = torch.tensor([seed % 3])
    naive = ibp.upper_margins(model, lower, upper, y).detach()[0]
    dual = backward.upper_margins(model, lower, upper, y).detach()[0]
    reference = lp.encode(model, lower, upper)
    points = lower + (upper - lower) * torch.rand(1024, 2, dtype=x.dtype)
    predictions = model(points).detach()
    for k, j in enumerate(ibp.competitors(y, 3)[0].tolist()):
        optimum, multipliers, objective = reference.solve(y.item(), j)
        assert (multipliers >= -1e-9).all()
        assert optimum <= min(naive[k], dual[k]) + 1e-7
        assert (predictions[:, j] - predictions[:, y.item()]).max() <= optimum + 1e-7
        residual = objective - reference.matrix.T @ multipliers
        corrected = (reference.rhs @ multipliers +
                     (np.maximum(residual, 0) * reference.upper + np.minimum(residual, 0) * reference.lower).sum())
        assert optimum <= corrected + 1e-7


@pytest.mark.parametrize(("name", "count"), [("TinyMLP", 25450), ("SmallMLP", 109386), ("SmallCNN", None)])
def test_radius_zero_and_finite_gradients(name, count):
    torch.manual_seed(23)
    model = make_model(name).double()
    if count is not None:
        assert sum(w.numel() for w in model.parameters()) == count
    x = torch.rand(2, 1, 28, 28, dtype=torch.float64)
    y = torch.tensor([0, 4])
    logits = model(x)
    objective = logits.gather(1, ibp.competitors(y, 10)) - logits.gather(1, y[:, None])
    for method in (ibp, backward):
        point = method.upper_margins(model, x, x, y)
        assert point.shape == (2, 9)
        torch.testing.assert_close(point, objective, atol=1e-12, rtol=1e-10)
        loss = robust_cross_entropy(method.upper_margins(model, *ibp.input_box(x, 0.1), y))
        gradients = torch.autograd.grad(loss, tuple(model.parameters()))
        assert all(torch.isfinite(g).all() and g.abs().max() > 0 for g in gradients)


def test_backward_gradient_by_finite_difference():
    model = network(42)
    lower = torch.tensor([[0.1, 0.4]], dtype=torch.float64)
    upper = torch.tensor([[0.4, 0.9]], dtype=torch.float64)
    y = torch.tensor([1])

    def loss():
        return robust_cross_entropy(backward.upper_margins(model, lower, upper, y))

    weight = model[0].weight
    gradient = torch.autograd.grad(loss(), weight)[0][0, 0].item()
    delta = 1e-6
    with torch.no_grad():
        original = weight[0, 0].item()
        weight[0, 0] = original + delta
        plus = loss().item()
        weight[0, 0] = original - delta
        minus = loss().item()
        weight[0, 0] = original
    assert gradient != 0
    assert gradient == pytest.approx((plus - minus) / (2 * delta), abs=1e-7)


def activation_breakpoints(layers, lo, hi):
    points = {lo, hi}
    for depth, layer in enumerate(layers[:-1]):
        previous = sorted(points)
        for left, right in zip(previous, previous[1:]):
            def inputs(v):
                if depth == 0:
                    return [v]
                return [max(0, item) for item in exact_evaluate(layers[:depth], [v])]

            for weights, bias in layer:
                a = sum(w * v for w, v in zip(weights, inputs(left))) + bias
                b = sum(w * v for w, v in zip(weights, inputs(right))) + bias
                if a * b < 0:
                    points.add(left + (right - left) * a / (a - b))
    return points


@pytest.mark.parametrize("seed", range(8))
def test_exact_enumeration(seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(1, 5), nn.ReLU(), nn.Linear(5, 4),
                          nn.ReLU(), nn.Linear(4, 3))
    layers = model_rows(model, 4)
    lo, hi = Fraction(0), Fraction(1)
    points = activation_breakpoints(layers, lo, hi)
    box = [(lo, hi)]
    trace = forward_bounds(layers, box)
    slopes = [[Fraction(int(left + right >= 0)) for left, right in group] for group in trace]
    with torch.no_grad():
        for layer in model:
            if isinstance(layer, nn.Linear):
                layer.weight.copy_((layer.weight * 16).round() / 16)
                layer.bias.copy_((layer.bias * 16).round() / 16)
    oracle = lp.encode(model.double(), torch.tensor([[0.]], dtype=torch.float64),
                       torch.tensor([[1.]], dtype=torch.float64))
    for competitor in (1, 2):
        values = [exact_evaluate(layers, [point]) for point in points]
        actual = max(value[competitor] - value[0] for value in values)
        bound, _ = backward_margin(layers, box, trace, slopes, 0, competitor)
        lp_bound, _, _ = oracle.solve(0, competitor)
        assert actual <= bound
        assert float(actual) <= lp_bound + 1e-8 <= float(bound) + 2e-8


def test_zero_relu_and_tied_logits():
    model = nn.Sequential(nn.Linear(1, 2), nn.ReLU(), nn.Linear(2, 10))
    with torch.no_grad():
        for weight in model.parameters():
            weight.zero_()
    lower, upper = torch.zeros(1, 1), torch.ones(1, 1)
    y = torch.tensor([2])
    for method in (ibp, backward):
        assert torch.equal(method.upper_margins(model, lower, upper, y), torch.zeros(1, 9))


def test_convolutional_reference_lp_matches_sampled_enclosure():
    torch.manual_seed(9)
    model = nn.Sequential(
        nn.Conv2d(2, 4, 2, stride=2, padding=1, groups=2), nn.ReLU(),
        nn.Flatten(), nn.Linear(4 * 2 * 2, 3),
    ).double()
    x = torch.rand(1, 2, 3, 3, dtype=torch.float64)
    lower, upper = ibp.input_box(x, 0.2)
    relaxation = lp.encode(model, lower, upper)
    label = torch.tensor([1])
    bounds = backward.upper_margins(model, lower, upper, label)[0]
    with torch.no_grad():
        images = lower + torch.rand(256, 2, 3, 3, dtype=torch.float64) * (upper - lower)
        logits = model(images)
    for i, competitor in enumerate((0, 2)):
        optimum, _, _ = relaxation.solve(1, competitor)
        assert (logits[:, competitor] - logits[:, 1]).max() <= optimum + 1e-7
        assert optimum <= bounds[i] + 1e-7
