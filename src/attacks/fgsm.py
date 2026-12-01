import torch
from torch.nn import functional as F

from src.attacks.projection import assert_valid, attack_box


def fgsm(model, x, labels, epsilon, targets=None):
    lower, upper = attack_box(x, epsilon)
    direction = 1 if targets is None else -1
    with torch.enable_grad():
        point = x.detach().requires_grad_(True)
        loss = F.cross_entropy(model(point), labels if targets is None else targets)
        gradient, = torch.autograd.grad(loss, point)
    adversarial = (point.detach() + direction * float(epsilon) * gradient.sign()).clamp(lower, upper)
    assert_valid(x, adversarial, epsilon)
    return adversarial
