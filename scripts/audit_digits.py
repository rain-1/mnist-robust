"""Audit a fixed, label-stratified set of MNIST test examples."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
import json
import math

import numpy as np
import torch

from src.attacks.fgsm import fgsm
from src.attacks.pgd import pgd
from src.bounds import backward, ibp, lp
from src.certificates.export import make_certificate, verify, write_certificate, write_model
from src.certificates.rational import model_rows
from src.data import mnist
from src.models import device_for, load_model


def select_examples(targets, per_digit):
    groups = [(targets == digit).nonzero().flatten()[:per_digit].tolist() for digit in range(10)]
    if any(len(group) != per_digit for group in groups):
        raise ValueError("Each digit must have enough test examples")
    return [index for group in groups for index in group]


def save(path, contents):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sample_cases(model, x, y, epsilon, seed, steps, restarts):
    radius = float(epsilon)
    device = x.device
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        trace = ibp.intervals(model, *ibp.input_box(x, radius))
        box = trace[0]
        outcomes = {"clean": model(x)}
        upper_i = ibp.upper_margins(model, *box, y, trace)
        upper_d = backward.upper_margins(model, *box, y, trace)
        targets = ibp.competitors(y, 10)
    candidates = {
        "fgsm": fgsm(model, x, y, epsilon),
        "pgd": pgd(model, x, y, epsilon, steps, restarts, generator=generator),
    }
    # Batch the nine target classes for each input and keep every result.
    repeated = x.repeat_interleave(9, dim=0)
    targeted = pgd(model, repeated, y.repeat_interleave(9), epsilon, steps, restarts,
                   targets=targets.flatten(), generator=generator)
    with torch.no_grad():
        outcomes.update({name: model(candidate) for name, candidate in candidates.items()})
        targeted_logits = model(targeted).unflatten(0, (-1, 9))
    targeted_answers = targeted_logits.argmax(2).cpu().tolist()
    output = {name: logits.cpu().tolist() for name, logits in outcomes.items()}
    arrays = {name: candidate.cpu().numpy() for name, candidate in candidates.items()}
    arrays.update(original=x.cpu().numpy(), targets=targets.cpu().numpy(),
                  targeted=targeted.unflatten(0, (-1, 9)).cpu().numpy())
    rows = []
    for j, digit in enumerate(y.cpu().tolist()):
        row = {f"{name}_prediction": max(range(10), key=logits[j].__getitem__)
               for name, logits in output.items()}
        row["targeted_predictions"] = dict(zip(targets[j].cpu().tolist(), targeted_answers[j], strict=True))
        row["targeted_hits"] = [target for target, prediction in row["targeted_predictions"].items()
                               if target == prediction]
        row["targeted_wrong_targets"] = sum(prediction != digit for prediction in targeted_answers[j])
        row["ibp_worst_upper"] = float(upper_i[j].max())
        row["dual_worst_upper"] = float(upper_d[j].max())
        row["pgd_linf"] = float((candidates["pgd"][j].double() - x[j].double()).abs().max())
        rows.append(row)
    return rows, arrays


@torch.no_grad()
def lp_cases(model, x, y, epsilon, tolerance):
    x = (x.cpu().double() * 255).round() / 255
    model = model.cpu().double()
    y = y.cpu()
    lower, upper = ibp.input_box(x, float(epsilon))
    i = ibp.upper_margins(model, lower, upper, y)
    d = backward.upper_margins(model, lower, upper, y)
    for j, digit in enumerate(y.tolist()):
        relaxation = lp.encode(model, lower[j:j + 1], upper[j:j + 1])
        scores = [relaxation.solve(digit, competitor)[0]
                  for competitor in ibp.competitors(y[j:j + 1], 10)[0].tolist()]
        worst_excess = max(value - min(float(i[j, k]), float(d[j, k]))
                           for k, value in enumerate(scores))
        yield {"lp_objectives": scores, "lp_worst_upper": max(scores),
               "lp_max_excess": worst_excess, "lp_agrees": worst_excess <= tolerance}


def run_cases(args, dataset, indices):
    x = torch.stack([dataset[index][0] for index in indices])
    y = dataset.targets[indices]
    device = device_for(args.device)
    report = {"selection": "First held-out indices per digit", "indices": indices,
              "epsilon": str(args.epsilon), "steps": args.steps, "restarts": args.restarts,
              "seed": args.seed, "device": str(device), "lp_tolerance": 1e-7, "models": {}}
    for path in args.models:
        model, _ = load_model(path, device)
        entries, arrays = sample_cases(model, x.to(device), y.to(device), args.epsilon,
                                       args.seed, args.steps, args.restarts)
        np.savez_compressed(args.output / f"{path.stem}-cases.npz", indices=indices,
                            labels=y.numpy(), **arrays)
        for row, index, digit, lp_info in zip(entries, indices, y.tolist(),
                                              lp_cases(model, x, y, args.epsilon, 1e-7), strict=True):
            row.update(index=index, digit=digit, **lp_info)
        report["models"][path.stem] = entries
        save(args.output / "cases.json", report)
        print(f"{path.stem}  {len(entries)} examples and {9 * len(entries)} LP objectives", flush=True)
    if any(not row["lp_agrees"] for entries in report["models"].values() for row in entries):
        raise SystemExit("LP objective exceeded a propagated upper bound")


def run_formal(args, dataset, indices):
    report = {"selection": "First held-out indices per digit", "indices": indices,
              "epsilon": str(args.epsilon), "quantisation_bits": args.quantize_bits,
              "timeout_seconds": args.timeout, "models": {}}
    ledger = args.output / "formal.json"
    prior = {}
    if args.resume and ledger.is_file():
        previous = json.loads(ledger.read_text())
        for name, rows in previous["models"].items():
            for entry in rows:
                if entry["status"] == "verified" and Path(entry["log"]).is_file():
                    prior[name, entry["index"], entry["certificate"], entry["theorem"]] = entry
    pending = []
    destination = args.output / "certificates"
    proof_sources = args.formal / "AuditGenerated"
    proof_sources.mkdir(parents=True, exist_ok=True)
    for path in args.models:
        model, _ = load_model(path)
        layers = model_rows(model, args.quantize_bits)
        model_hash = write_model(layers, destination, args.formal / "Generated")
        entries = []
        for index in indices:
            label = int(dataset.targets[index])
            cert = make_certificate(layers, dataset.data[index].flatten().tolist(), label,
                                    args.epsilon, index, args.quantize_bits, model_hash)
            source, module, theorem = write_certificate(
                cert, destination, proof_sources, split_checks=len(layers) == 2
            )
            entry = {"index": index, "digit": label, "model_sha256": model_hash,
                     "certificate": str(source), "theorem": theorem,
                     "worst_margin_upper": float(max(w["upper_bound"] for w in cert["class_certificates"])),
                     "status": "queued" if module else "bound_inconclusive"}
            existing = prior.get((path.stem, index, str(source), theorem))
            if existing:
                entry = existing
            entries.append(entry)
            if module and not existing:
                pending.append((path.stem, module, entry))
        report["models"][path.stem] = entries
        print(f"{path.stem}  {sum(e['theorem'] is not None for e in entries)}/{len(entries)} exact bounds passed",
              flush=True)
        save(ledger, report)
    seen = Counter()

    def attempt_order(job):
        model, _, row = job
        key = (model, row["digit"])
        seen[key] += 1
        return seen[key], model, row["digit"]

    pending.sort(key=attempt_order)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tasks = {pool.submit(verify, module, args.formal, args.timeout,
                             args.output / "proofs" / f"{module.stem}.log"): (name, entry)
                 for name, module, entry in pending}
        for future in as_completed(tasks):
            name, entry = tasks[future]
            entry.update(future.result())
            save(ledger, report)
            print(f"{name}  digit {entry['digit']} index {entry['index']}  {entry['status']}",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cases", "formal"))
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", type=Path, default=Path("artifacts/reports/digit-audit"))
    parser.add_argument("--per-digit", type=int, default=2)
    parser.add_argument("--epsilon", type=Fraction, default=Fraction(1, 10))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--formal", type=Path, default=Path("formal"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse recorded successful Lean checks for unchanged certificates")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--quantize-bits", type=int, choices=range(31), default=10)
    args = parser.parse_args()
    if args.per_digit < 1 or args.epsilon < 0 or args.jobs < 1 or args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("expected positive counts and a finite time limit")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = mnist(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    indices = select_examples(dataset.targets, args.per_digit)
    if args.stage == "cases":
        run_cases(args, dataset, indices)
    else:
        run_formal(args, dataset, indices)


if __name__ == "__main__":
    main()
