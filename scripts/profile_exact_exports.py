"""Profile exact backward-bound generation over a prefix of the MNIST test set."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
import time

from src.certificates.export import make_certificate
from src.certificates.rational import model_rows
from src.certificates.schema import digest
from src.data import mnist
from src.models import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--epsilon", type=Fraction, default=Fraction(1, 10))
    parser.add_argument("--quantize-bits", type=int, choices=range(31), default=10)
    parser.add_argument("--output", type=Path, default=Path("artifacts/reports/exact-export-profile.json"))
    args = parser.parse_args()
    dataset = mnist(args.data)
    if not 0 < args.limit <= len(dataset):
        parser.error("--limit must select a nonempty prefix of the test set")
    model, _ = load_model(args.model)
    layers = model_rows(model, args.quantize_bits)
    model_hash = digest(layers)
    examples = []
    start = time.perf_counter()
    for index in range(args.limit):
        start_example = time.perf_counter()
        certificate = make_certificate(layers, dataset.data[index].flatten().tolist(),
                                       int(dataset.targets[index]), args.epsilon, index,
                                       args.quantize_bits, model_hash)
        examples.append({"index": index, "bound_passed": certificate["exact_bound_passed"],
                         "seconds": time.perf_counter() - start_example})
        if (index + 1) % 10 == 0:
            print(f"{index + 1}/{args.limit} exact certificates generated", flush=True)
    result = {
        "dataset": "MNIST", "split": "test", "epsilon": str(args.epsilon),
        "model_sha256": model_hash, "quantisation_bits": args.quantize_bits,
        "examples": examples, "exact_bound_passed": sum(row["bound_passed"] for row in examples),
        "generation_seconds": time.perf_counter() - start,
        "median_example_seconds": median(row["seconds"] for row in examples),
        "lean_checks": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
