"""Projected attacks and a single-example command line viewer."""

import argparse
import time
from fractions import Fraction
from pathlib import Path

import torch
from torch.nn import functional as F

from src.attacks.projection import assert_valid, attack_box


def success(logits, labels, targets=None):
    predicted = logits.argmax(1)
    return predicted.ne(labels) if targets is None else predicted.eq(targets)


def pgd(model, x, labels, epsilon, steps=100, restarts=10, step_size=None, targets=None,
        generator=None):
    if steps < 0 or restarts < 1:
        raise ValueError("PGD requires nonnegative steps and at least one restart")
    lower, upper = attack_box(x, epsilon)
    step_size = float(epsilon) / 10 if step_size is None else step_size
    if step_size < 0:
        raise ValueError("step_size must be nonnegative")
    objectives = labels if targets is None else targets
    direction = 1 if targets is None else -1
    best = x.detach()
    with torch.no_grad():
        logits = model(best)
        best_success = success(logits, labels, targets)
        best_score = direction * F.cross_entropy(logits, objectives, reduction="none")
    if epsilon == 0:
        assert_valid(x, best, epsilon)
        return best
    mask_shape = (-1,) + (1,) * (x.ndim - 1)
    for _ in range(restarts):
        random = torch.rand(x.shape, dtype=x.dtype, device=x.device, generator=generator)
        point = (lower + random * (upper - lower)).clamp(lower, upper)
        for step in range(steps + 1):
            with torch.enable_grad():
                point = point.detach().requires_grad_(True)
                logits = model(point)
                scores = direction * F.cross_entropy(logits, objectives, reduction="none")
                if step < steps:
                    gradient, = torch.autograd.grad(scores.sum(), point)
            with torch.no_grad():
                found = success(logits, labels, targets)
                replace = (found & ~best_success) | ((found == best_success) & (scores > best_score))
                best = torch.where(replace.reshape(mask_shape), point, best)
                best_score = torch.where(replace, scores, best_score)
                best_success = torch.where(replace, found, best_success)
                if step < steps:
                    point = (point + step_size * gradient.sign()).clamp(lower, upper)
    assert_valid(x, best, epsilon)
    return best


def main():
    from src.attacks.fgsm import fgsm
    from src.data import mnist
    from src.models import device_for, load_model
    from src.visualise import save_attack

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--epsilon", required=True, type=Fraction)
    parser.add_argument("--method", choices=("fgsm", "pgd"), default="pgd")
    parser.add_argument("--target", type=int, choices=range(10))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--step-size", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = device_for(args.device)
    model, _ = load_model(args.model, device)
    dataset = mnist(args.data)
    if not 0 <= args.index < len(dataset):
        parser.error("index outside the test split")
    image, label = dataset[args.index]
    if args.target == label:
        parser.error("target must differ from the ground-truth label")
    x, y = image[None].to(device), torch.tensor([label], device=device)
    targets = None if args.target is None else torch.tensor([args.target], device=device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    epsilon = args.epsilon
    if args.method == "fgsm":
        adversarial = fgsm(model, x, y, epsilon, targets)
    else:
        adversarial = pgd(model, x, y, epsilon, args.steps, args.restarts, args.step_size,
                          targets, generator)
    assert_valid(x, adversarial, epsilon)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    name = Path(args.model).stem
    radius = str(args.epsilon).replace("/", "_")
    path = args.output or Path(f"artifacts/reports/attacks/{name}_{args.index}_{radius}")
    report = save_attack(
        path, model, x, adversarial, label, args.epsilon, time.perf_counter() - start, args.target
    )
    print(f"{path}.json  {report['status']}")


if __name__ == "__main__":
    main()
