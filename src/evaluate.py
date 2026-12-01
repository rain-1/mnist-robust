"""Evaluate one or more checkpoints under common attacks and bound methods."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Subset

from .attacks.fgsm import fgsm
from .attacks.pgd import pgd
from .bounds import backward, ibp
from .data import EPSILONS, mnist
from .models import device_for, load_model


def evaluate(model, loader, device, epsilon, args):
    fields = ("examples", "clean", "fgsm", "pgd", "empirical", "ibp", "dual",
              "stable", "relus", "ibp_attack_conflicts", "dual_attack_conflicts")
    counts = torch.zeros((10, len(fields)), dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    start = time.perf_counter()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if args.quantize_bits is not None:
            x = (x.double() * 255).round() / 255
        with torch.no_grad():
            clean = model(x).argmax(1).eq(y)
            lower, upper = ibp.input_box(x, epsilon)
            trace = ibp.intervals(model, lower, upper)
            i = (ibp.upper_margins(model, lower, upper, y, trace) < -args.tolerance).all(1)
            d = (backward.upper_margins(model, lower, upper, y, trace) < -args.tolerance).all(1)
            stable, total = ibp.stability_per_example(model, trace)
        fgsm_survived, pgd_survived = clean, clean
        if not args.skip_attacks and epsilon:
            fast = fgsm(model, x, y, epsilon)
            projected = pgd(model, x, y, epsilon, args.steps, args.restarts, generator=generator)
            with torch.no_grad():
                fgsm_survived = clean & model(fast).argmax(1).eq(y)
                pgd_survived = clean & model(projected).argmax(1).eq(y)
        robust = fgsm_survived & pgd_survived
        batch = torch.stack((
            torch.ones_like(y), clean, fgsm_survived, pgd_survived, robust, i, d,
            stable, torch.full_like(y, total), i & ~robust, d & ~robust,
        ), dim=1)
        counts.index_add_(0, y, batch)

    def summarize(values):
        stat = dict(zip(fields, values, strict=True))
        n = stat["examples"]
        rates = {}
        for key, metric in (
            ("clean", "clean_accuracy"), ("fgsm", "fgsm_robust_accuracy"),
            ("pgd", "pgd_robust_accuracy"), ("empirical", "empirical_robust_accuracy"),
            ("ibp", "ibp_certified_accuracy"), ("dual", "dual_certified_accuracy"),
        ):
            disabled = args.skip_attacks and key in {"fgsm", "pgd", "empirical"}
            rates[metric] = stat[key] / n if n and not disabled else None
            if disabled:
                stat[key] = None
        if args.skip_attacks:
            stat["ibp_attack_conflicts"] = stat["dual_attack_conflicts"] = None
        return {
            "examples": n, **rates, "counts": stat,
            "stable_relu_fraction": stat["stable"] / stat["relus"] if stat["relus"] else None,
        }

    return {
        "epsilon": epsilon, **summarize(counts.sum(0).tolist()),
        "by_digit": {str(digit): summarize(row) for digit, row in enumerate(counts.tolist())},
        "formally_verified_accuracy": None, "seconds": time.perf_counter() - start,
    }


def evaluate_formally(model, dataset, count, epsilon, args, model_name):
    from .certificates.export import make_certificate, verify, write_certificate, write_model
    from .certificates.rational import model_rows

    cpu_model = model.cpu()
    layers = model_rows(cpu_model, args.quantize_bits)
    generated = args.formal_directory / "Generated"
    start = time.perf_counter()
    model_hash = write_model(layers, args.certificate_directory, generated)
    model_export_seconds = time.perf_counter() - start
    statuses = []
    for index in range(count):
        start = time.perf_counter()
        certificate = make_certificate(
            layers, dataset.data[index].flatten().tolist(), int(dataset.targets[index]),
            epsilon, index, args.quantize_bits, model_hash,
        )
        path, module, theorem = write_certificate(certificate, args.certificate_directory, generated)
        generation_seconds = time.perf_counter() - start
        result = {"status": "bound_inconclusive"}
        if module:
            result = verify(module, args.formal_directory, args.formal_timeout,
                            args.proof_directory / f"{module.stem}.log")
        entry = {"index": index, "certificate": str(path), "theorem": theorem,
                 "generation_seconds": generation_seconds, **result}
        statuses.append(entry)
        progress = {"model": model_name, "model_sha256": model_hash, "epsilon": str(epsilon), **entry}
        with args.output.with_suffix(".formal.jsonl").open("a") as ledger:
            ledger.write(json.dumps(progress) + "\n")
        print(f"{model_name}  ε={epsilon}  example {index + 1}/{count}  {result['status']}",
              flush=True)
    return {
        "formally_verified_accuracy": sum(row["status"] == "verified" for row in statuses) / count,
        "formal_examples": count, "formal_results": statuses, "formal_model_sha256": model_hash,
        "formal_model_export_seconds": model_export_seconds,
    }


def main():
    from .visualise import plot_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, nargs="+")
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--model-directory", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", type=Path, default=Path("artifacts/reports/comparison.json"))
    parser.add_argument("--epsilons", nargs="+", type=Fraction, default=list(map(Fraction, EPSILONS)))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--skip-attacks", action="store_true")
    parser.add_argument("--quantize-bits", type=int, choices=range(31))
    parser.add_argument("--formal", action="store_true",
                        help="Export and check each included example independently in Lean")
    parser.add_argument("--formal-limit", type=int, help="Independently limit Lean checking to a test prefix")
    parser.add_argument("--formal-directory", type=Path, default=Path("formal"))
    parser.add_argument("--certificate-directory", type=Path, default=Path("artifacts/certificates"))
    parser.add_argument("--proof-directory", type=Path, default=Path("artifacts/proofs"))
    parser.add_argument("--formal-timeout", type=float, default=600)
    args = parser.parse_args()
    models = sorted(args.model_directory.glob("*.pt")) if args.all_models else args.model
    if not models:
        parser.error("supply --model or use --all-models with saved checkpoints")
    if args.tolerance < 0 or (args.limit is not None and args.limit < 1):
        parser.error("expected nonnegative tolerance and positive sample limit")
    if args.formal_limit is not None and (not args.formal or args.formal_limit < 1):
        parser.error("--formal-limit requires --formal and a positive count")
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = mnist(args.data)
    count = len(dataset) if args.limit is None else min(args.limit, len(dataset))
    formal_count = count if args.formal_limit is None else min(count, args.formal_limit)
    loader = DataLoader(Subset(dataset, range(count)), batch_size=args.batch_size)
    report = {
        "dataset": "MNIST", "split": "test", "selection": f"indices 0 through {count - 1}",
        "epsilon_radii": [str(radius) for radius in args.epsilons], "device": str(device),
        "attack_seed": args.seed, "attack_steps": args.steps, "attack_restarts": args.restarts,
        "batch_size": args.batch_size,
        "attack_step_size": "epsilon / 10", "numeric_margin_tolerance": args.tolerance,
        "quantisation_bits": args.quantize_bits, "models": {}, "training_configs": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.formal:
        args.output.with_suffix(".formal.jsonl").write_text("")
    for path in models:
        model, checkpoint = load_model(path, device)
        report["training_configs"][path.stem] = checkpoint["config"]
        if args.quantize_bits is not None:
            with torch.no_grad():
                factor = 2 ** args.quantize_bits
                model.double()
                for param in model.parameters():
                    param.copy_((factor * param).round() / factor)
        rows = report["models"][path.stem] = []
        for epsilon in args.epsilons:
            result = evaluate(model, loader, device, float(epsilon), args)
            if args.formal:
                if checkpoint["config"]["architecture"].lower() == "smallcnn":
                    result["formal_status"] = "unsupported_architecture"
                else:
                    result.update(evaluate_formally(model, dataset, formal_count, epsilon, args, path.stem))
                    model.to(device)
            rows.append(result)
            summary = {key: value for key, value in result.items() if key != "by_digit"}
            print(path.stem, json.dumps(summary), flush=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    plot_report(report, args.output.with_suffix(".png"))


if __name__ == "__main__":
    main()
