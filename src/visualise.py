"""PNG figures paired with numerical attack and experiment data."""

import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch


def save_attack(path, model, x, adversarial, label, epsilon, seconds, target=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    original, changed = (v.detach().cpu().numpy().reshape(28, 28) for v in (x, adversarial))
    delta = changed.astype(np.float64) - original.astype(np.float64)
    with torch.no_grad():
        logits = model(torch.cat((x, adversarial))).cpu()
        prediction = logits.argmax(1).tolist()
        scores = logits.softmax(1).tolist()
    status = (
        "original_misclassified" if prediction[0] != label else
        "counterexample" if prediction[1] != label
        else "no_counterexample_found"
    )
    linf = float(np.abs(delta).max())
    report = {
        "status": status, "label": label, "target": target, "epsilon": str(epsilon),
        "target_reached": None if target is None else prediction[1] == target,
        "original_prediction": prediction[0], "adversarial_prediction": prediction[1],
        "original_logits": logits[0].tolist(), "adversarial_logits": logits[1].tolist(),
        "original_probabilities": scores[0], "adversarial_probabilities": scores[1],
        "original_confidence": scores[0][prediction[0]],
        "adversarial_confidence": scores[1][prediction[1]],
        "linf": linf, "max_absolute_pixel_change": linf, "l2": float(np.linalg.norm(delta)),
        "mean_absolute_change": float(np.abs(delta).mean()),
        "rms": float(np.sqrt(np.square(delta).mean())),
        "changed_pixels": int(np.count_nonzero(delta)), "attack_seconds": seconds,
    }
    np.savez(path.with_suffix(".npz"), original=original, adversarial=changed, perturbation=delta)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    fig, axes = plt.subplots(1, 4, figsize=(11, 4), layout="constrained")
    for image, subtitle, ax in zip(
        [original, changed], [f"Original · {prediction[0]}", f"Modified · {prediction[1]}"], axes
    ):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(subtitle)
    scale = max(float(epsilon), 1e-12)
    heatmap = axes[2].imshow(delta, cmap="RdBu_r", vmin=-scale, vmax=scale)
    axes[2].set_title("Perturbation")
    fig.colorbar(heatmap, ax=axes[2], orientation="horizontal", shrink=0.8)
    axes[3].imshow(delta * 5, cmap="RdBu_r", vmin=-scale, vmax=scale)
    axes[3].set_title("Perturbation ×5")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"Label {label}    L∞ {linf:.4f}    L2 {report['l2']:.3f}    "
                 f"Mean absolute change {report['mean_absolute_change']:.4f}")
    fig.savefig(path.with_suffix(".png"), dpi=160)
    plt.close(fig)
    return report


def plot_report(report, path):
    series = [
        ("empirical_robust_accuracy", "Empirical robust accuracy"),
        ("ibp_certified_accuracy", "IBP-certified accuracy"),
        ("dual_certified_accuracy", "Dual-certified accuracy"),
        ("formally_verified_accuracy", "Lean-verified accuracy"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, (key, label) in zip(axes.flat, series):
        for name, rows in report["models"].items():
            points = [(row["epsilon"], 100 * row[key]) for row in rows if row[key] is not None]
            if points:
                ax.plot(*zip(*points), marker="o", label=name)
        ax.set(title=label, xlabel="Perturbation radius", ylabel="Accuracy (%)", ylim=(0, 101))
        if ax.lines:
            ax.legend(fontsize="small")
        else:
            ax.text(0.5, 0.5, "No measurements", ha="center", va="center", transform=ax.transAxes)
        ax.grid(alpha=0.2)
    fig.savefig(path, dpi=160)
    plt.close(fig)
