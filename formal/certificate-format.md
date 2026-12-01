# Exact certificate format v1

The exporter writes a model JSON file, a certificate JSON file, a Lean model module, and a Lean theorem module for each passing proposed certificate. Every rational is an object with decimal integer strings `numerator` and `denominator`. The denominator is positive. The exporter uses reduced fractions.

## Model JSON

`layers` is an ordered array of affine layers. Each layer contains rows of the form `[weights, bias]`. A ReLU follows every layer except the last. Inputs and coefficients use row-major lists. MNIST uses 784 input coordinates and ten output rows.

`model_sha256` hashes the ASCII serialization of `layers` with sorted object keys, compact JSON separators and no trailing newline. This identifies an artifact. The theorem uses the actual weights declared in the Lean module. The certificate hash similarly identifies the serialized certificate document. The exported JSON files add a newline after the hashed representation.

## Certificate JSON

| Field | Contents |
| --- | --- |
| `format_version` | Integer 1 |
| `model_sha256` | Digest of the referenced weights and biases |
| `weight_mode`, `quantisation_bits` | Lossless dyadic or fixed-denominator quantization |
| `dataset`, `split`, `image_index`, `label` | Reference example metadata |
| `image`, `epsilon` | Exact center and radius |
| `method` | `backward_linear_bound` or `lp_dual_residual` |
| `input_bounds` | One `[lower, upper]` pair per input coordinate |
| `layer_bounds` | Preactivation interval pairs for each hidden layer |
| `relaxation_parameters` | One candidate lower slope per preactivation |
| `class_certificates` | Computed Python upper margins, with multipliers in LP mode |
| `exact_bound_passed` | Whether Python found a strictly negative upper bound for every competitor |

The structured checker derives upper lines from verified intervals. It validates lower slopes in [0, 1] and recomputes the affine substitutions and signs. Proposed preactivation intervals must enclose recomputed IBP intervals. Python's upper margins and status are diagnostic. Lean verifies the clipped box against the exact center and radius, independently checks the witnesses, and proves strict separation from each competing logit.

In LP mode the class list is indexed by the ten classes, with an unused entry at the true label. Each multiplier is matched to an inequality in the order emitted by `Network.lpRows`. The coefficient matrix uses unrestricted variables. Bounds are explicit and equalities occupy two opposite rows. Lean recomputes the corrected bound using the residual and the independently verified full variable box. `checkDual` and `weak_duality` also support exact coefficient equality.

## Recheck JSON

```bash
python -m src.certificates.check --model artifacts/certificates/model_HASH.json \
  --certificate artifacts/certificates/certificate_HASH.json
```

This command verifies identifiers, regenerates the Lean data, runs Lean, and saves the output of `#print axioms`. You can also build the exported Lean files directly. The check relies on Lean's kernel and the reported standard axioms `propext`, `Classical.choice`, and `Quot.sound`. PyTorch, HiGHS, Python and the exporter propose data for the checker.
