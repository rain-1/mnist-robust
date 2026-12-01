from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import evaluate


def test_per_digit_rows_preserve_counts_and_empty_labels():
    model = nn.Sequential(nn.Linear(1, 10)).eval()
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.fill_(-5)
        model[0].bias[0] = 0.5
        model[0].bias[1] = 0
        model[0].weight[1, 0] = 1
    x = torch.tensor([[0.2], [0.7], [0.8]])
    y = torch.tensor([0, 0, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    args = SimpleNamespace(quantize_bits=None, seed=42, skip_attacks=False,
                           tolerance=1e-6, steps=2, restarts=2)

    results = evaluate(model, loader, torch.device("cpu"), 0.1, args)

    assert results["counts"]["empirical"] == 2
    assert results["by_digit"]["0"]["counts"]["clean"] == 1
    assert results["by_digit"]["0"]["examples"] == 2
    assert results["by_digit"]["1"]["dual_certified_accuracy"] == 1
    assert results["by_digit"]["9"]["empirical_robust_accuracy"] is None
    assert results["counts"]["dual_attack_conflicts"] == 0
