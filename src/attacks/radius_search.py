"""Bracket a test image's exact rational-network robustness radius."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import torch

from src.attacks.pgd import pgd
from src.certificates.export import make_certificate, verify, write_certificate, write_model
from src.certificates.rational import exact_evaluate, model_rows
from src.certificates.schema import exact_json
from src.data import mnist
from src.models import device_for, load_model


def predicted_class(logits):
    return max(range(len(logits)), key=logits.__getitem__)


def radius_search(model, dataset, args, device):
    index = args.index
    label = int(dataset.targets[index])
    pixels = dataset.data[index].flatten().tolist()
    center = [Fraction(v, 255) for v in pixels]
    layers = model_rows(model, args.quantize_bits)
    generated = args.formal / "Generated"
    model_hash = write_model(layers, args.certificates, generated)

    def certify(epsilon):
        return make_certificate(layers, pixels, label, epsilon, index, args.quantize_bits, model_hash)

    best = certify(Fraction(0))
    if best["exact_bound_passed"]:
        cap = certify(args.max_epsilon)
        if cap["exact_bound_passed"]:
            best = cap
        else:
            lo, hi = Fraction(0), args.max_epsilon
            for _ in range(args.rounds):
                mid = (lo + hi) / 2
                candidate = certify(mid)
                if candidate["exact_bound_passed"]:
                    lo, best = mid, candidate
                else:
                    hi = mid

    model.double()
    if args.quantize_bits is not None:
        with torch.no_grad():
            scale = 1 << args.quantize_bits
            for parameter in model.parameters():
                parameter.copy_((parameter * scale).round() / scale)
    x = torch.tensor([float(v) for v in center], dtype=torch.float64, device=device).reshape(1, 1, 28, 28)
    y = torch.tensor([label], device=device)

    def counterexample(test_radius):
        if test_radius == 0:
            return ((Fraction(0), center) if predicted_class(exact_evaluate(layers, center)) != label
                    else None)
        generator = torch.Generator(device=device).manual_seed(args.seed)
        proxy_radius = max(Fraction(0), test_radius - Fraction(1, 2**50))
        attack = pgd(model, x, y, float(proxy_radius), args.steps, args.restarts, generator=generator)
        exact = [Fraction(v) for v in attack.detach().cpu().flatten().tolist()]
        distortion = max(abs(a - b) for a, b in zip(center, exact, strict=True))
        if distortion > test_radius or any(not 0 <= pixel <= 1 for pixel in exact):
            return None
        if predicted_class(exact_evaluate(layers, exact)) != label:
            return distortion, exact
        return None

    found = counterexample(Fraction(0))
    if found is None:
        found = counterexample(args.max_epsilon)
        if found:
            lo, hi = Fraction(0), found[0]
            for _ in range(args.rounds):
                mid = (lo + hi) / 2
                candidate = counterexample(mid)
                if candidate is None:
                    lo = mid
                else:
                    found = candidate
                    hi = found[0]
    lower = best["epsilon"] if best["exact_bound_passed"] else None
    if lower is not None and found is not None and found[0] <= lower:
        raise RuntimeError("Exact attack contradicts a certificate for the same network and image")
    result = {
        "dataset": "MNIST", "split": "test", "index": index, "label": label,
        "model_sha256": model_hash, "rounds": args.rounds, "attack_steps": args.steps,
        "attack_restarts": args.restarts, "attack_seed": args.seed, "max_epsilon": args.max_epsilon,
        "certified_lower_bound": lower, "attack_upper_bound": found[0] if found else None,
        "lean_status": "unrequested" if lower is not None else "bound_inconclusive",
    }
    if lower is not None:
        path, module, theorem = write_certificate(best, args.certificates, generated)
        result.update(certificate=str(path), theorem=theorem)
        if args.verify:
            log = args.proofs / f"{module.stem}.log"
            verification = verify(module, args.formal, args.timeout, log)
            result["verification"] = verification
            result["lean_status"] = verification["status"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if found:
        np.savez(args.output.with_suffix(".npz"),
                 original=np.asarray(pixels, dtype=np.uint8).reshape(28, 28),
                 adversarial=np.asarray(list(map(float, found[1]))).reshape(28, 28))
        result["exact_adversarial"] = found[1]
    args.output.write_text(json.dumps(exact_json(result), indent=2) + "\n")
    print(f"{args.output}  lower={lower}  upper={found[0] if found else None}  "
          f"Lean={result['lean_status']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--output", type=Path, default=Path("artifacts/reports/radius.json"))
    parser.add_argument("--data", default="data")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--max-epsilon", type=Fraction, default=Fraction(3, 10))
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quantize-bits", type=int, choices=range(31))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--formal", type=Path, default=Path("formal"))
    parser.add_argument("--certificates", type=Path, default=Path("artifacts/certificates"))
    parser.add_argument("--proofs", type=Path, default=Path("artifacts/proofs"))
    args = parser.parse_args()
    if args.max_epsilon < 0 or args.rounds < 0:
        parser.error("expected nonnegative max-epsilon and rounds")
    torch.set_num_threads(args.threads)
    data = mnist(args.data)
    if not 0 <= args.index < len(data):
        parser.error("index outside the test split")
    device = device_for(args.device)
    model, _ = load_model(args.model, device)
    radius_search(model, data, args, device)


if __name__ == "__main__":
    main()
