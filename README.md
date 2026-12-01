# Certified MNIST

Train MNIST classifiers with clean cross-entropy, PGD, interval bound propagation, or differentiable backward bounds. Evaluate each checkpoint with the same attacks and bounds, export exact certificates, and check them in Lean 4.

Lean proved that the TinyMLP trained with backward bounds assigns MNIST test image 0 to class 7 throughout its clipped ε = 0.1 box. The proof passed for both the lossless float32-weight export and the 10-bit quantized export. A second check of the quantized model established a certified radius of 459/2560, approximately 0.17930. All three theorems concern real-valued inputs and exact real evaluation of the exported network. [Run results and theorem logs](experiments/results.md)

## Set up

Use Python 3.10 or later and Elan. Install a PyTorch and torchvision build compatible with your CUDA driver if you plan to train on a GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
(cd formal && lake build CertifiedMNIST Tests)
```

Torchvision downloads standard MNIST to `data/` by default. Use `--data /path/to/data` to reuse an existing `MNIST/raw` directory. A fixed split seed reserves 5,000 of the 60,000 training images for validation. Every test command uses the held-out split. This workspace has the dataset and a machine-local offline `.venv` staged for immediate use.

## Train and compare

```bash
python -m src.train --config configs/baseline.yaml
python -m src.train --config configs/pgd.yaml
python -m src.train --config configs/ibp.yaml
python -m src.train --config configs/dual.yaml
python -m src.evaluate --model artifacts/models/{baseline,pgd,ibp,dual}.pt
```

The default SmallMLP has 109,386 parameters. The `configs/tiny-*.yaml` configurations train the 25,450-parameter TinyMLP with a shorter schedule for proof development. Pass `--architecture SmallCNN` to train or evaluate the strided convolutional extension after creating a matching checkpoint.

Training picks checkpoints by validation clean accuracy for baseline and PGD, and by validation certified accuracy at the target radius for IBP and dual. It records the optimizer state, resolved configuration, epoch metrics, times, and peak allocated GPU memory. View runs with `tensorboard --logdir artifacts/runs`. Use `--no-tensorboard` to log to JSONL alone.

The default training batches of 128 for baseline and 64 for robust training are starting configurations for an RTX 2060 6 GB. Use `--device cuda` to require a GPU, `--device cpu` for CPU, or the default auto-detection. On an RTX 4080 16 GB, `--batch-size` lets you test larger batches. GPU memory figures are recorded at runtime. Run the full seed matrix with `scripts/train_matrix.sh SmallMLP --device cuda`.

Evaluation sweeps ε over 0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, and 0.3. It writes JSON and plots with clean accuracy, attack-survival accuracy, numerical IBP and dual-certified rates, and the stable ReLU fraction. The default attack combines FGSM with 100-step, 10-restart PGD at step size ε/10. Sample counts and attack settings are recorded alongside the results. The full-strength per-digit audit covers eight checkpoints and 20 paired cases. [Digit audit report](experiments/digit-audit.md)

## Inspect an attack

```bash
python -m src.attacks.pgd --model artifacts/models/tiny-baseline.pt --index 0 --epsilon 1/10
python -m src.attacks.pgd --model artifacts/models/tiny-dual.pt --index 0 --epsilon 1/10 --target 3
```

Use `--method fgsm` for FGSM. Each run saves the original and modified arrays as an NPZ, a four-panel PNG, and JSON with predictions, probabilities, logits, distortion and runtime. The empirical robust accuracy measures survival under the attacks that were run.

## Export and check a proof

```bash
python -m src.certificates.export --model artifacts/models/tiny-dual.pt \
  --index 0 --epsilon 1/10 --verify
(cd formal && lake build)
```

The default export preserves the exact dyadic values of float32 weights. Pass `--quantize-bits 10` to round to the nearest multiple of 2⁻¹⁰, with ties to even. Evaluate this model separately with `src.evaluate --quantize-bits 10`. Use `--method lp_dual_residual` to export HiGHS multipliers with an exact residual correction. The structured backward checker is the default. Both paths support dense MLPs.

The generated theorem contains the exact model and reference image. The input center uses the MNIST byte values divided by 255. Lean checks the clipped box and forward-enclosed intermediate intervals, reconstructs each backward margin, and requires all nine upper bounds to be strictly negative. The LP checker proves feasibility of the network trace in the encoded relaxation before using the dual witness. The proof commands use `decide +kernel` and print their axiom dependencies. The floating-point implementation has its own numerical and empirical measurements.

The [certificate format](formal/certificate-format.md) describes how to inspect the files or rerun checks from JSON. An existing offline Mathlib build for the pinned Lean version can be selected via `CERTIFIED_MNIST_MATHLIB_BUILD`. Set it to the Mathlib project directory containing `.lake/build/lib/lean` and its dependency builds, then use `python -m src.certificates.lean_build` in place of Lake. The run in this workspace used that route.

To measure a fixed formal subset while retaining the full numerical test set, use `--formal --formal-limit 100` in evaluation. The report includes both denominators. Exact bounds that fail, Lean errors, and timeouts count as unverified, and each example has a recorded status. Exact checking can take minutes per image on CPU.

For an independent HiGHS comparison on one example, run `python -m src.bounds.lp --model artifacts/models/tiny-dual.pt --index 0 --epsilon 1/10`. To profile exact bound generation separately from kernel checking, run `python -m scripts.profile_exact_exports --model artifacts/models/tiny-dual.pt --limit 100`.

## Estimate a robustness radius

```bash
python -m src.attacks.radius_search --model artifacts/models/tiny-dual.pt \
  --index 0 --quantize-bits 10 --max-epsilon 3/10 --verify
```

The lower endpoint comes from exact rational backward bounds. The upper endpoint comes from a saved candidate whose classification and displacement are rechecked in exact arithmetic. The JSON leaves the upper endpoint empty when the search finds no counterexample.

## Implementation

- `src/bounds` contains differentiable IBP and backward bounds and the separate sparse reference LP encoder. The backward method follows the convex outer relaxation of ReLUs. [Wong and Kolter, ICML 2018](https://proceedings.mlr.press/v80/wong18a.html)
- `formal/CertifiedMNIST` contains real semantics, interval and ReLU lemmas, sign-aware substitution, structured certificate soundness, and exact and residual-aware weak duality.
- `tests` checks exact one-dimensional activation-region enumeration, sampled margins, HiGHS comparisons, gradients, zero radius and attack validity. `formal/Tests` rejects invalid bounds, slopes, labels, ties, mutated networks and dual witnesses.
