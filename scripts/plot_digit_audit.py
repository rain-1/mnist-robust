"""Check the digit-audit artifacts and plot the measured outcomes."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ("baseline", "pgd", "ibp", "dual")
MEASURES = (
    ("clean_accuracy", "Clean"),
    ("empirical_robust_accuracy", "Empirical robust"),
    ("ibp_certified_accuracy", "IBP-certified"),
    ("dual_certified_accuracy", "Dual-certified"),
)
ARCHITECTURES = (("TinyMLP", "tiny-"), ("SmallMLP", ""))


def at_radius(full, model, radius):
    return next(row for row in full["models"][model] if row["epsilon"] == radius)


def validate(full, cases):
    expected = {prefix + method for _, prefix in ARCHITECTURES for method in METHODS}
    if set(full["models"]) != expected or set(cases["models"]) != expected:
        raise ValueError("Missing checkpoint results")
    digit_set = {str(d) for d in range(10)}
    for name, rows in full["models"].items():
        if len(rows) != len(full["epsilon_radii"]) or len({row["epsilon"] for row in rows}) != len(rows):
            raise ValueError(f"{name} has an incomplete radius sweep")
        for row in rows:
            digits = row["by_digit"]
            if set(digits) != digit_set or row["examples"] != 10_000:
                raise ValueError(f"{name} has incomplete digit coverage")
            for key, value in row["counts"].items():
                if sum(digit["counts"][key] for digit in digits.values()) != value:
                    raise ValueError(f"{name} totals disagree on {key}")
    for name, rows in cases["models"].items():
        counts = Counter(row["digit"] for row in rows)
        if (set(counts) != set(range(10)) or len(set(counts.values())) != 1
                or [row["index"] for row in rows] != cases["indices"]):
            raise ValueError(f"{name} has inconsistent case selection")


def plot_rates(full, path, radius):
    fig, axes = plt.subplots(2, 4, figsize=(13, 7), layout="constrained", sharey=True)
    fig.suptitle(f"MNIST test accuracy by digit at ε = {radius:g}", fontsize=16)
    for arch_index, (arch, prefix) in enumerate(ARCHITECTURES):
        rows = [at_radius(full, prefix + method, radius)["by_digit"] for method in METHODS]
        for metric_index, (key, title) in enumerate(MEASURES):
            ax = axes[arch_index, metric_index]
            values = np.array([[100 * row[str(d)][key] for row in rows] for d in range(10)])
            image = ax.imshow(values, vmin=0, vmax=100, cmap="Blues", aspect="auto")
            ax.set_title(title)
            ax.set_xticks(range(4), ("Base", "PGD", "IBP", "Dual"))
            ax.set_yticks(range(10), range(10))
            if metric_index == 0:
                ax.set_ylabel(f"{arch}\nTrue digit", fontweight="bold")
            for digit, row in enumerate(values):
                for col, value in enumerate(row):
                    color = "white" if value >= 60 else "#172b4d"
                    shown = f"{value:.0f}" if value >= 0.5 or value == 0 else f"{value:.1f}"
                    ax.text(col, digit, shown, ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(image, ax=axes, label="Accuracy (%)", shrink=0.85)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_sweeps(full, path):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained",
                             sharey=True, sharex=True)
    fig.suptitle("MNIST test robustness across perturbation radii", fontsize=16)
    for arch_index, (arch, prefix) in enumerate(ARCHITECTURES):
        for metric_index, (key, title) in enumerate(MEASURES[1:]):
            ax = axes[arch_index, metric_index]
            for method in METHODS:
                rows = full["models"][prefix + method]
                ax.plot([row["epsilon"] for row in rows], [100 * row[key] for row in rows],
                        marker="o", markersize=3, label=method.upper() if method != "baseline" else "Baseline")
            ax.set_title(title)
            ax.set_ylim(-2, 102)
            ax.grid(alpha=0.22)
            if metric_index == 0:
                ax.set_ylabel(f"{arch} accuracy (%)")
            if arch_index == 1:
                ax.set_xlabel("Perturbation radius ε")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def case_arrays(directory, model, rows, epsilon):
    with np.load(directory / f"{model}-cases.npz") as data:
        arrays = {name: data[name] for name in data.files}
    original = arrays["original"]
    if arrays["indices"].tolist() != [row["index"] for row in rows]:
        raise ValueError(f"{model} array indices disagree")
    if arrays["labels"].tolist() != [row["digit"] for row in rows]:
        raise ValueError(f"{model} array labels disagree")
    for key in ("fgsm", "pgd", "targeted"):
        opponent = arrays[key].astype(np.float64)
        center = original[:, None] if key == "targeted" else original
        if not ((opponent >= 0).all() and (opponent <= 1).all()
                and np.max(np.abs(opponent - center)) <= epsilon):
            raise ValueError(f"{model} has an out-of-box saved {key} candidate")
    return arrays


def plot_cases(cases, directory, arrays):
    for arch, prefix in ARCHITECTURES:
        baseline, dual = prefix + "baseline", prefix + "dual"
        base, control = cases["models"][baseline], cases["models"][dual]
        digits = Counter(row["digit"] for row in base)
        count = digits[0]
        fig, axes = plt.subplots(10, 3 * count, figsize=(3.9 * count, 12),
                                 layout="constrained", squeeze=False)
        fig.suptitle(f"{arch} PGD examples at ε = {float(Fraction(cases['epsilon'])):g}",
                     fontsize=15)
        for j, (a, b) in enumerate(zip(base, control, strict=True)):
            row, offset = a["digit"], 3 * (j % count)
            origin = arrays[baseline]["original"][j].squeeze()
            images = (origin, arrays[baseline]["pgd"][j].squeeze(),
                      arrays[dual]["pgd"][j].squeeze())
            subtitles = (f"Index {a['index']}", f"Predicted {a['pgd_prediction']}",
                         f"Predicted {b['pgd_prediction']}")
            for n, (image, subtitle) in enumerate(zip(images, subtitles, strict=True)):
                ax = axes[row, offset + n]
                ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                method_name = ("Original", "Baseline", "Dual-trained")[n]
                ax.set_title(f"{method_name}\n{subtitle}" if row == 0 else subtitle, fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_frame_on(False)
                if offset == 0 and n == 0:
                    ax.set_ylabel(str(row), rotation=0, fontsize=12, fontweight="bold", labelpad=8)
        fig.savefig(directory / f"{arch.lower()}-cases.png", dpi=165)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("artifacts/reports/digit-audit"))
    args = parser.parse_args()
    full = json.loads((args.directory / "full-test.json").read_text())
    cases = json.loads((args.directory / "cases.json").read_text())
    validate(full, cases)
    radius = float(Fraction(cases["epsilon"]))
    arrays = {name: case_arrays(args.directory, name, rows, radius)
              for name, rows in cases["models"].items()}
    plot_rates(full, args.directory / "by-digit.png", radius)
    plot_sweeps(full, args.directory / "radius-sweeps.png")
    plot_cases(cases, args.directory, arrays)


if __name__ == "__main__":
    main()
