"""Produce an exact certificate and Lean source for an MNIST test example."""

import argparse
from fractions import Fraction
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from . import lean_codegen as lean
from .rational import ONE, ZERO, backward_margin, box_at, forward_bounds, model_rows
from .schema import FORMAT_VERSION, digest, save_json


def make_certificate(layers, pixels, label, epsilon, index, bits=None, model_hash=None, method="backward_linear_bound"):
    if len(pixels) != 784 or not 0 <= label < 10 or len(layers[-1]) != 10:
        raise ValueError("Expected a 784-pixel MNIST image and ten logits")
    center = [Fraction(int(v), 255) for v in pixels]
    box = box_at(center, epsilon)
    trace = forward_bounds(layers, box)
    slopes = [[ONE if upper >= -lower else ZERO for lower, upper in layer] for layer in trace]
    if method == "lp_dual_residual":
        from .lp_witness import make_lp_witnesses
        classes = make_lp_witnesses(layers, box, trace, label)
    elif method == "backward_linear_bound":
        classes = []
        for competitor in range(10):
            if competitor != label:
                upper, _ = backward_margin(layers, box, trace, slopes, label, competitor)
                classes.append({"competitor": competitor, "upper_bound": upper})
    else:
        raise ValueError(f"Unsupported certificate method: {method}")
    return {
        "format_version": FORMAT_VERSION, "model_sha256": model_hash or digest(layers),
        "weight_mode": "float32-dyadic" if bits is None else "quantised-dyadic",
        "quantisation_bits": bits, "dataset": "MNIST", "split": "test", "image_index": index,
        "label": label, "image": center, "epsilon": epsilon, "method": method,
        "input_bounds": box, "layer_bounds": trace, "relaxation_parameters": slopes,
        "class_certificates": classes,
        "exact_bound_passed": all(cls["upper_bound"] < 0 for cls in classes if not cls.get("skipped")),
    }


def write_model(layers, output, generated):
    model_hash = digest(layers)
    save_json(output / f"model_{model_hash}.json", {
        "format_version": FORMAT_VERSION, "model_sha256": model_hash, "layers": layers,
    })
    generated.mkdir(parents=True, exist_ok=True)
    namespace, source = lean.model_module(layers, model_hash)
    path = generated / f"{namespace}.lean"
    if not path.exists() or path.read_text() != source:
        path.write_text(source)
    return model_hash


def write_certificate(doc, output, generated, *, split_checks=False):
    cert_hash = digest(doc)
    name = f"mnist_test_{doc['image_index']:05d}_robust"
    path = output / f"certificate_{cert_hash}.json"
    save_json(path, doc)
    if not doc["exact_bound_passed"]:
        return path, None, None
    namespace, source = lean.proof_module(doc, cert_hash, name, split_checks)
    module = generated / f"{namespace}.lean"
    if not module.exists() or module.read_text() != source:
        module.write_text(source)
    return path, module, f"CertifiedMNIST.{namespace}.{name}"


def verify(module, formal, timeout, proof_log):
    start = time.perf_counter()
    driver = Path(__file__).resolve().with_name("lean_build.py")
    command = [sys.executable, str(driver), "--formal", str(formal), "--file",
               str(module.relative_to(formal))]
    axioms = []
    status = "failed"
    try:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, start_new_session=os.name == "posix") as process:
            try:
                output, _ = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                status = "timeout"
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                output, _ = process.communicate()
                output += f"\nLean verification exceeded the {timeout:g}-second timeout.\n"
            allowed = {"propext", "Classical.choice", "Quot.sound"}
            reports = re.findall(r"depends on axioms:\s*\[([^\]]*)\]", output)
            axioms = sorted({axiom.strip() for report in reports for axiom in report.split(",")
                             if axiom.strip()})
            if process.returncode == 0 and reports and set(axioms) <= allowed:
                status = "verified"
    except OSError as error:
        output = str(error)
    proof_log.parent.mkdir(parents=True, exist_ok=True)
    proof_log.write_text(output)
    return {"status": status, "seconds": time.perf_counter() - start, "log": str(proof_log),
            "axioms": axioms}


def main():
    from src.data import mnist
    from src.models import load_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--epsilon", type=Fraction, required=True)
    parser.add_argument("--quantize-bits", type=int, choices=range(31))
    parser.add_argument("--method", choices=("backward_linear_bound", "lp_dual_residual"),
                        default="backward_linear_bound")
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", type=Path, default=Path("artifacts/certificates"))
    parser.add_argument("--formal", type=Path, default=Path("formal"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    dataset = mnist(args.data)
    if not 0 <= args.index < len(dataset):
        parser.error("index outside the test split")
    model, _ = load_model(args.model)
    layers = model_rows(model, args.quantize_bits)
    generated = args.formal / "Generated"
    model_hash = write_model(layers, args.output, generated)
    doc = make_certificate(layers, dataset.data[args.index].flatten().tolist(),
                           int(dataset.targets[args.index]), args.epsilon, args.index,
                           args.quantize_bits, model_hash, args.method)
    path, module, name = write_certificate(doc, args.output, generated)
    print(f"{path}  exact bounds {'passed' if module else 'inconclusive'}")
    if module:
        print(f"{module}  {name}")
        if args.verify:
            result = verify(module, args.formal, args.timeout,
                            Path("artifacts/proofs") / f"{module.stem}.log")
            print(result)
            if result["status"] != "verified":
                raise SystemExit(1)


if __name__ == "__main__":
    main()
