"""MNIST loaders with a fixed split shared by all experiment seeds."""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

EPSILONS = ("0", "0.01", "0.025", "0.05", "0.075", "0.1", "0.15", "0.2", "0.3")


def mnist(root, train=False, download=True):
    return MNIST(root, train=train, transform=ToTensor(), download=download)


def training_loaders(root, batch_size, seed, workers=0, pin_memory=False):
    train, validation = random_split(
        mnist(root, train=True), [55_000, 5_000], generator=torch.Generator().manual_seed(2026)
    )
    options = dict(batch_size=batch_size, num_workers=workers, pin_memory=pin_memory)
    return (
        DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(seed), **options),
        DataLoader(validation, **options),
    )
