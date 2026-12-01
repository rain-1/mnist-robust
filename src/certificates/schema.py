"""Deterministic, versioned JSON serialization."""

from fractions import Fraction
import hashlib
import json

FORMAT_VERSION = 1


def exact_json(value):
    if isinstance(value, Fraction):
        return {"numerator": str(value.numerator), "denominator": str(value.denominator)}
    if isinstance(value, (list, tuple)):
        return [exact_json(item) for item in value]
    if isinstance(value, dict):
        return {key: exact_json(item) for key, item in value.items()}
    return value


def canonical_bytes(value):
    return json.dumps(exact_json(value), sort_keys=True, separators=(",", ":")).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(value) + b"\n")


def read_json(path):
    """Load exact rationals without accepting decimal or binary floating-point tokens."""
    import re

    def object_hook(obj):
        if obj.keys() == {"numerator", "denominator"}:
            numerator, denominator = obj["numerator"], obj["denominator"]
            if (not isinstance(numerator, str) or not isinstance(denominator, str)
                    or re.fullmatch(r"-?(0|[1-9][0-9]*)", numerator) is None
                    or re.fullmatch(r"[1-9][0-9]*", denominator) is None):
                raise ValueError("Invalid rational numerator or positive denominator")
            return Fraction(int(numerator), int(denominator))
        return obj

    def reject_float(token):
        raise ValueError(f"Unexpected non-integer JSON token: {token}")

    return json.loads(path.read_text(), object_hook=object_hook, parse_float=reject_float,
                      parse_constant=reject_float)
