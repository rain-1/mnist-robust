# MNIST robustness by digit

This evaluation covers all 10,000 held-out MNIST images on eight seed-42 checkpoints. It compares the clean-trained baseline with PGD-, IBP-, and dual-trained controls for TinyMLP and SmallMLP. At ε = 0.1, dual training improved empirical robust accuracy for every digit on both architectures. Digit 8 had the lowest empirical and dual-certified accuracy on both dual-trained models. [Full test data](../artifacts/reports/digit-audit/full-test.json)

## Full test results at ε = 0.1

All entries are percentages. Empirical robust accuracy counts images classified correctly on the original input and after both untargeted attacks. IBP and dual results use their respective numerical upper bounds on all nine incorrect-class margins.

| Architecture | Training | Clean | FGSM robust | Empirical robust | IBP-certified | Dual-certified | Stable ReLUs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TinyMLP | Baseline | 95.86 | 6.97 | 2.70 | 0.00 | 0.09 | 24.10 |
| TinyMLP | PGD | 95.07 | 80.31 | 77.88 | 0.00 | 56.67 | 53.91 |
| TinyMLP | IBP | 90.26 | 76.78 | 75.36 | 70.73 | 68.85 | 83.67 |
| TinyMLP | Dual | 90.73 | 74.45 | 73.84 | 0.00 | 70.83 | 87.77 |
| SmallMLP | Baseline | 97.95 | 18.74 | 1.54 | 0.00 | 0.00 | 5.21 |
| SmallMLP | PGD | 98.57 | 91.27 | 89.09 | 0.00 | 0.00 | 26.87 |
| SmallMLP | IBP | 96.14 | 90.56 | 88.78 | 84.92 | 73.60 | 89.36 |
| SmallMLP | Dual | 96.48 | 88.91 | 87.94 | 0.00 | 83.98 | 81.75 |

The PGD-trained SmallMLP had the highest measured attack survival. The IBP-trained SmallMLP reached 84.92% under IBP and the dual-trained SmallMLP reached 83.98% under the backward bound. The fixed-slope backward bound and IBP can rank differently on the same checkpoint. [All metrics by digit](../artifacts/reports/digit-audit/by-digit.png) · [Nine-radius sweeps](../artifacts/reports/digit-audit/radius-sweeps.png)

## Results for every digit

Each accuracy cell shows baseline → dual-trained. The image count is the full-test denominator for that digit. The two test indices are the cases selected for the individual audit.

| Digit | Images | Case indices | TinyMLP empirical | TinyMLP dual-certified | SmallMLP empirical | SmallMLP dual-certified |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 980 | 3, 10 | 13.67 → 84.29% | 0.41 → 80.71% | 11.22 → 96.73% | 0.00 → 94.49% |
| 1 | 1,135 | 2, 5 | 0.00 → 95.77% | 0.00 → 95.15% | 0.00 → 97.44% | 0.00 → 96.83% |
| 2 | 1,032 | 1, 35 | 4.36 → 72.38% | 0.48 → 69.38% | 1.94 → 87.79% | 0.00 → 83.53% |
| 3 | 1,010 | 18, 30 | 1.49 → 67.33% | 0.00 → 63.07% | 0.89 → 84.06% | 0.00 → 79.60% |
| 4 | 982 | 4, 6 | 0.00 → 71.18% | 0.00 → 69.55% | 0.00 → 88.59% | 0.00 → 85.85% |
| 5 | 892 | 8, 15 | 2.69 → 64.91% | 0.00 → 61.43% | 0.56 → 84.08% | 0.00 → 77.24% |
| 6 | 958 | 11, 21 | 4.91 → 76.93% | 0.00 → 73.07% | 0.94 → 89.56% | 0.00 → 85.70% |
| 7 | 1,028 | 0, 17 | 0.10 → 76.07% | 0.00 → 73.93% | 0.10 → 87.55% | 0.00 → 84.92% |
| 8 | 974 | 61, 84 | 0.41 → 55.24% | 0.00 → 50.00% | 0.00 → 80.39% | 0.00 → 72.90% |
| 9 | 1,009 | 7, 9 | 0.00 → 70.27% | 0.00 → 67.49% | 0.00 → 81.67% | 0.00 → 76.41% |

## Twenty individual cases

The first two occurrences of each true digit in test order were selected before inspecting model outcomes. Every checkpoint was tested on the same cases. Targeted PGD tried each of the nine incorrect classes. The table counts attacks on inputs the model classified correctly before perturbation. The requested-target column counts image and target pairs.

| Architecture | Training | Initially correct | Changed by untargeted PGD | Changed by any targeted PGD | Reached requested target |
| --- | --- | ---: | ---: | ---: | ---: |
| TinyMLP | Baseline | 19/20 | 19 | 19 | 119/171 |
| TinyMLP | PGD | 20/20 | 6 | 6 | 11/180 |
| TinyMLP | IBP | 20/20 | 5 | 5 | 11/180 |
| TinyMLP | Dual | 17/20 | 5 | 5 | 9/153 |
| SmallMLP | Baseline | 20/20 | 20 | 20 | 165/180 |
| SmallMLP | PGD | 20/20 | 3 | 2 | 3/180 |
| SmallMLP | IBP | 20/20 | 5 | 5 | 5/180 |
| SmallMLP | Dual | 20/20 | 3 | 3 | 5/180 |

For example, untargeted PGD changed SmallMLP's prediction on digit 8 at index 61 from 8 to 2 for both baseline and dual training. At index 84, the baseline predicted 6 after its perturbation and the dual-trained model still predicted 8 after its own perturbation. The saved arrays retain the attack inputs at their original floating-point precision. Every saved candidate passed an independent check against its declared [0, 1] pixel range and ε = 0.1 displacement. [TinyMLP examples](../artifacts/reports/digit-audit/tinymlp-cases.png) · [SmallMLP examples](../artifacts/reports/digit-audit/smallmlp-cases.png) · [Case and LP data](../artifacts/reports/digit-audit/cases.json)

## Cross-checks

HiGHS solved all 1,440 reference LP objectives from the 20 cases, eight checkpoints, and nine competing classes. The largest LP objective excess over the tighter numerical bound was 1.91 × 10⁻¹⁴, within the 10⁻⁷ comparison tolerance. No conflict was found between attack outcomes and either numerical certificate across the 720,000 model, radius, and image combinations. Replaying all 1,760 saved attack candidates reproduced the recorded predictions. The test suite passed all 26 tests. [Attack replay](../artifacts/reports/digit-audit/replay.log) · [Case and LP data](../artifacts/reports/digit-audit/cases.json) · [Test log](../artifacts/reports/digit-audit/pytest.log)

## Lean verification on the fixed sample

The formal comparison used the 10-bit exact exports of the TinyMLP baseline and dual-trained checkpoints at ε = 0.1. The input centers were the raw MNIST bytes divided by 255, and the proofs quantify over real inputs. The baseline did not produce a strictly negative exact bound on any of the 20 cases. The dual-trained model produced 12 passing exact bounds. Lean verified **0/20 baseline cases** and **12/20 dual-trained cases**, with completed dual-trained proofs covering **8 digits**. The formal denominator is the fixed two-per-digit sample. [Formal results and per-example logs](../artifacts/reports/digit-audit/formal.json)

| Digit | Baseline verified | Dual exact bounds passed | Dual Lean verified | Verified test indices |
| ---: | ---: | ---: | ---: | --- |
| 0 | 0/2 | 2/2 | 2/2 | 3, 10 |
| 1 | 0/2 | 2/2 | 2/2 | 2, 5 |
| 2 | 0/2 | 1/2 | 1/2 | 35 |
| 3 | 0/2 | 1/2 | 1/2 | 30 |
| 4 | 0/2 | 2/2 | 2/2 | 4, 6 |
| 5 | 0/2 | 0/2 | 0/2 | — |
| 6 | 0/2 | 1/2 | 1/2 | 21 |
| 7 | 0/2 | 2/2 | 2/2 | 0, 17 |
| 8 | 0/2 | 0/2 | 0/2 | — |
| 9 | 0/2 | 1/2 | 1/2 | 9 |

Completed checks took a median of 118 seconds per proof. Lean reported only `propext`, `Classical.choice`, and `Quot.sound`. The kernel checked each margin separately. [Checker tests](../artifacts/reports/digit-audit/lean-checker-tests.log)

Two earlier parallel attempts reached their shared 4 GiB memory limit and were stopped inside that scope. A single worker verified the first case within the 4 GiB limit. The resumed checks used two workers with a shared 8 GiB limit. The available previous-boot logs did not establish the cause of the host restart. [Capped attempts](../artifacts/reports/digit-audit/formal-monolithic.json) · [First successful check](../artifacts/reports/digit-audit/lean-serial-run.log) · [Resumed checks](../artifacts/reports/digit-audit/lean-resume-run.log)

## Evaluation settings

The full test sweeps used the RTX 4080, one FGSM attack, and untargeted PGD with 100 steps, 10 restarts, and step size ε/10. The same budget was used for each targeted run in the case audit. The nine radii were 0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, and 0.3. Numerical certificate results require the worst margin upper bound to be below −10⁻⁶. The primary sweeps used the saved float32 checkpoints and the full test batch size was 2,048. The two interrupted sweeps were rerun with the same settings. [Run metadata](../artifacts/reports/digit-audit/full-test.json)

```bash
models=(artifacts/models/{tiny-baseline,tiny-pgd,tiny-ibp,tiny-dual,baseline,pgd,ibp,dual}.pt)
python -m src.evaluate --model "${models[@]}" --device cuda --batch-size 2048 \
  --threads 2 --output artifacts/reports/digit-audit/full-test.json
python -m scripts.audit_digits cases --device cuda --models "${models[@]}"
python -m scripts.plot_digit_audit
export CERTIFIED_MNIST_MATHLIB_BUILD="$PWD/formal/.lake/cached-mathlib"
systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=512M \
  python -m scripts.audit_digits formal --models artifacts/models/{tiny-baseline,tiny-dual}.pt \
  --jobs 1 --timeout 300
```
