"""Regenerate and kernel-check a certificate from model and certificate JSON."""

import argparse
import json
from pathlib import Path

from .export import verify, write_certificate, write_model
from .schema import FORMAT_VERSION, digest, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Exact model JSON")
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--formal", type=Path, default=Path("formal"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/certificates"))
    parser.add_argument("--proofs", type=Path, default=Path("artifacts/proofs"))
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    model = read_json(args.model)
    certificate = read_json(args.certificate)
    if any(obj.get("format_version") != FORMAT_VERSION for obj in (model, certificate)):
        parser.error("unsupported format version")
    model_hash = digest(model["layers"])
    if any(obj.get("model_sha256") != model_hash for obj in (model, certificate)):
        parser.error("the model and certificate digests differ")
    if (type(certificate["image_index"]) is not int or certificate["image_index"] < 0
            or type(certificate["label"]) is not int or not 0 <= certificate["label"] < 10
            or certificate["method"] not in {"backward_linear_bound", "lp_dual_residual"}):
        parser.error("invalid certificate identifier, label or method")
    generated = args.formal / "Generated"
    write_model(model["layers"], args.output, generated)
    _, module, theorem = write_certificate(certificate, args.output, generated)
    if module is None:
        raise SystemExit("Exact certificate marked inconclusive")
    result = verify(module, args.formal, args.timeout, args.proofs / f"{module.stem}.log")
    print(json.dumps({"theorem": theorem, **result}, indent=2))
    if result["status"] != "verified":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
