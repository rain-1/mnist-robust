from fractions import Fraction

import torch
from torch import nn

from src.attacks.fgsm import fgsm
from src.attacks.pgd import pgd
from src.attacks.projection import assert_valid


def test_attacks_are_exactly_inside_declared_box():
    x = torch.tensor([[0, 0.02, 0.9, 1.0], [1.0, 0.0, 0.05, 0.95]])
    model = nn.Linear(4, 3)
    y = torch.tensor([0, 1])
    for epsilon in (Fraction(0), Fraction(1, 10), Fraction(3, 100)):
        for attack in (fgsm, pgd):
            kwargs = {"steps": 5, "restarts": 3} if attack is pgd else {}
            for target in (None, torch.tensor([2, 2])):
                result = attack(model, x, y, epsilon, targets=target, **kwargs)
                assert_valid(x, result, epsilon)
                assert (0 <= result).all() and (result <= 1).all()


def test_pgd_finds_and_keeps_a_targeted_counterexample():
    model = nn.Linear(1, 3)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.], [1.], [0.]]))
        model.bias.copy_(torch.tensor([[0., -0.55, -1.]]).flatten())
    x, y = torch.tensor([[0.5]]), torch.tensor([0])
    target = torch.tensor([1])
    point = pgd(model, x, y, 0.1, steps=10, restarts=3, targets=target,
                generator=torch.Generator().manual_seed(42))
    assert model(point).argmax(1).item() == 1
