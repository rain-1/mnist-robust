"""Architectures with explicit affine, ReLU and shape-only operations."""

import torch
from torch import nn


def make_model(name: str) -> nn.Sequential:
    match name.lower():
        case "tinymlp":
            return nn.Sequential(nn.Flatten(), nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10))
        case "smallmlp":
            return nn.Sequential(
                nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64),
                nn.ReLU(), nn.Linear(64, 10),
            )
        case "smallcnn":
            return nn.Sequential(
                nn.Conv2d(1, 16, 4, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.ReLU(),
                nn.Flatten(), nn.Linear(32 * 7 * 7, 10),
            )
        case _:
            raise ValueError(f"Unknown architecture: {name}")


def device_for(name: str) -> torch.device:
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model(checkpoint["config"]["architecture"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint
