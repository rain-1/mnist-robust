# MNIST experiment results

The comparison used the full 10,000-image MNIST test split, seed 42 checkpoints, and the same attack settings for each method. The models trained on CPU with deterministic PyTorch operations because this run exposed no CUDA devices. SmallMLP used the default 30-epoch baseline and 60-epoch robust schedules. TinyMLP used the eight-epoch configurations. SmallMLP baseline runs also exercised seeds 43 and 44 and TensorBoard logging. PGD training used a seven-step inner attack and the same radius and loss-weight schedules as certified training. The PGD checkpoints were trained with float32 box projection before endpoint rounding was tightened. The reported attacks used the stricter projection.

## ε = 0.1

Untargeted empirical accuracy uses both FGSM and 100-step PGD with 10 random restarts. All entries are percentages.

| Architecture | Training | Clean | Empirical robust | IBP-certified | Dual-certified | Stable ReLUs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TinyMLP | Baseline | 95.86 | 2.69 | 0.00 | 0.09 | 24.10 |
| TinyMLP | PGD | 95.07 | 77.89 | 0.00 | 56.67 | 53.91 |
| TinyMLP | IBP | 90.26 | 75.37 | 70.73 | 68.85 | 83.67 |
| TinyMLP | Dual | 90.73 | 73.82 | 0.00 | 70.83 | 87.77 |
| SmallMLP | Baseline | 97.95 | 1.56 | 0.00 | 0.00 | 5.21 |
| SmallMLP | PGD | 98.57 | 89.08 | 0.00 | 0.00 | 26.87 |
| SmallMLP | IBP | 96.14 | 88.73 | 84.92 | 73.60 | 89.36 |
| SmallMLP | Dual | 96.48 | 87.97 | 0.00 | 83.98 | 81.75 |

The dual-trained SmallMLP improved dual-certified accuracy by 83.98 percentage points over its conventional baseline. The IBP-trained SmallMLP gave the highest IBP-certified accuracy. Both certified-training methods substantially increased the stable-ReLU fraction over their baselines.

[Full-strength TinyMLP data](../artifacts/reports/tiny-epsilon-01-strong-pgd.json) · [Full-strength SmallMLP data](../artifacts/reports/small-epsilon-01-strong-pgd.json)

The full nine-radius sweeps used 10-step PGD with two restarts. [TinyMLP sweep data](../artifacts/reports/tiny-sweep.json) · [TinyMLP plot](../artifacts/reports/tiny-sweep.png) · [SmallMLP sweep data](../artifacts/reports/small-sweep.json) · [SmallMLP plot](../artifacts/reports/small-sweep.png)

## Formal verification

The following theorem checks use TinyMLP trained with the dual loss, test image 0, and label 7.

| Weights | Proved radius | Lean proof |
| --- | ---: | --- |
| Lossless float32 dyadics | 1/10 | [Source](../formal/Generated/Example_90fbea5f9249ed09494189bbc70b92c9fee4444417563a802aa75579fe42d44a.lean) · [Axiom log](../artifacts/proofs/mnist-test-00000-float32-kernel.log) |
| Quantized to 10 bits | 1/10 | [Source](../formal/Generated/Example_5652e670e2c2b2214320190bc81c658860427d998c5dd1fcb03180b5e1cce758.lean) · [Axiom log](../artifacts/proofs/mnist-test-00000-kernel.log) |
| Quantized to 10 bits | 459/2560 | [Source](../formal/Generated/Example_a79881cb8db16f5befa0fe59c6e1fa78382ff16965234ea003d795f4ba931c6d.lean) · [Search results](../artifacts/reports/tiny-dual-mnist-00000-radius.json) |

`#print axioms` reported `propext`, `Classical.choice`, and `Quot.sound`. The first ε = 0.1 checks took approximately 299 seconds for lossless weights and 120 seconds for quantized weights, including concurrent work on this CPU. The radius search bounded the quantized model's radius between 0.17930 and approximately 0.20859. The upper endpoint is the measured distortion of an exact-validated adversarial candidate.

A separate comparison checked test index 0 at ε = 0.1 for the four 10-bit TinyMLP checkpoints. The PGD-, IBP-, and dual-trained networks passed the kernel check. The baseline's exact backward bound was inconclusive. The formal denominator was one image per checkpoint. The dual-trained quantized model also has a full numerical sweep. [Formal prefix comparison](../artifacts/reports/tiny-quantised10-formal-prefix.json) · [Quantized sweep](../artifacts/reports/tiny-dual-quantised10.json)

The kernel proof covers the exact rational-weight network on every real-valued input in the box. Formal rates use the examples explicitly selected for Lean checking. Full-test formal rates remain unmeasured. The comparison tables report the numerical certified rates supported by their respective floating-point implementations.

[Baseline attack figure](../artifacts/reports/attacks/tiny-baseline-mnist-00000.png) · [Baseline exact arrays](../artifacts/reports/attacks/tiny-baseline-mnist-00000.npz) · [Dual-trained attack figure](../artifacts/reports/attacks/tiny-dual-mnist-00000.png)

## Independent LP cross-check

HiGHS solved all nine margins for TinyMLP test image 0 at ε = 0.1. The relaxation had 858 variables and 1,869 explicit inequalities. Each LP optimum lay below both numerical upper bounds within the configured 10⁻⁷ tolerance. The Lean residual-dual tests passed, including a complete synthetic network theorem replayed from JSON and invalid witness checks. A separate residual LP proof attempt for the trained TinyMLP reached its 480-second time limit. [HiGHS comparison](../artifacts/reports/tiny-dual-mnist-00000-lp.json) · [Lean tests](../artifacts/proofs/checker-tests.log) · [Synthetic JSON replay](../artifacts/proofs/synthetic-lp-json-replay.log) · [Timed LP attempt](../artifacts/proofs/mnist-test-00000-lp-attempt.log)

Exact backward-bound generation for the 10-bit dual-trained TinyMLP at ε = 0.1 produced 69 passing candidates among the first 100 images in 17.5 seconds, and 665 among the first 1,000 images in 174.6 seconds. These profiles measure exact certificate generation. Kernel checks were run on the single test index described above. [100-example profile](../artifacts/reports/exact-export-profile.json) · [1,000-example profile](../artifacts/reports/exact-export-profile-1000.json)

## Environment

The run used Python 3.12.13, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132, NumPy 2.5.4, SciPy 1.18.1, Matplotlib 3.11.2, Lean 4.34.0, and Mathlib commit `0f013e018ef811dbba0bdf51ab8c73f75b8225e7`. Lake's download could not resolve GitHub. Verification used the cached build of the pinned Mathlib revision. [Lake output](../artifacts/proofs/lake-offline-attempt.log)

The IDX checksums use the extracted MNIST files.

| File | SHA-256 |
| --- | --- |
| `train-images-idx3-ubyte` | `ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db` |
| `train-labels-idx1-ubyte` | `65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5` |
| `t10k-images-idx3-ubyte` | `0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7` |
| `t10k-labels-idx1-ubyte` | `ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2` |
