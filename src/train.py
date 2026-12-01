"""Reproducible clean, adversarial, IBP and backward-bound training."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.attacks.pgd import pgd
from src.bounds import backward, ibp
from src.bounds.losses import robust_cross_entropy
from src.data import training_loaders
from src.models import device_for, make_model


def schedule(epoch, config):
    progress = min(1.0, max(0, epoch + 1 - config["warmup"]) / max(1, config["ramp"]))
    return config["epsilon"] * progress, config["robust_weight"] * progress


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def validate(model, loader, device, epsilon, method):
    count, correct, certified, loss, robust_loss = 0, 0, 0, 0.0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        count += len(y)
        loss += float(F.cross_entropy(logits, y, reduction="sum"))
        correct += int(logits.argmax(1).eq(y).sum())
        if method is not None:
            margins = method.upper_margins(model, *ibp.input_box(x, epsilon), y)
            certified += int((margins < 0).all(1).sum())
            robust_loss += float(robust_cross_entropy(margins)) * len(y)
    result = {"validation_loss": loss / count, "clean_accuracy": correct / count}
    if method is not None:
        result.update(certified_accuracy=certified / count, validation_certified_loss=robust_loss / count)
    return result


def train(config, device, data, output, log_dir=None):
    seed_run(config["seed"])
    model = make_model(config["architecture"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    train_loader, validation = training_loaders(
        data, config["batch_size"], config["seed"], config["workers"], device.type == "cuda"
    )
    method = config["method"]
    certifier = {"ibp": ibp, "dual": backward}.get(method)
    if method not in {"baseline", "pgd", "ibp", "dual"}:
        raise ValueError(f"Unknown training method: {method}")
    writer = None
    if log_dir is not None:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(log_dir))
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = output.with_suffix(".jsonl")
    config_path = output.with_suffix(".config.json")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    start = time.perf_counter()
    best = (-1.0, -1.0)
    parameter_count = sum(p.numel() for p in model.parameters())
    try:
        with log_path.open("w") as log:
            for epoch in range(config["epochs"]):
                model.train()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                epsilon, weight = schedule(epoch, config) if method != "baseline" else (0.0, 0.0)
                running_loss, examples = 0.0, 0
                for x, y in train_loader:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    clean = F.cross_entropy(model(x), y)
                    loss = clean
                    if weight > 0:
                        if certifier is not None:
                            margins = certifier.upper_margins(model, *ibp.input_box(x, epsilon), y)
                            robust = robust_cross_entropy(margins)
                        else:
                            candidate = pgd(model, x, y, epsilon, steps=config["pgd_steps"],
                                            restarts=1, step_size=epsilon / 4)
                            robust = F.cross_entropy(model(candidate), y)
                        loss = (1 - weight) * clean + weight * robust
                    loss.backward()
                    optimizer.step()
                    running_loss += float(loss.detach()) * len(y)
                    examples += len(y)
                model.eval()
                target = config["epsilon"] if method != "baseline" else 0.0
                metrics = validate(model, validation, device, target, certifier)
                metrics.update(
                    epoch=epoch + 1, epsilon=epsilon, robust_weight=weight,
                    train_loss=running_loss / examples, runtime_seconds=time.perf_counter() - start,
                    parameters=parameter_count, peak_gpu_bytes=(
                        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
                    ),
                )
                line = json.dumps(metrics)
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()
                if writer is not None:
                    for key, value in metrics.items():
                        if key != "epoch":
                            writer.add_scalar(key, value, epoch + 1)
                score = (metrics.get("certified_accuracy", metrics["clean_accuracy"]),
                         metrics["clean_accuracy"])
                if score > best:
                    best = score
                    temporary = output.with_suffix(".tmp")
                    torch.save({
                        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "config": config, "metrics": metrics,
                    }, temporary)
                    temporary.replace(output)
    finally:
        if writer is not None:
            writer.close()


def main():
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--architecture", choices=("TinyMLP", "SmallMLP", "SmallCNN"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--no-tensorboard", action="store_true")
    args = parser.parse_args()
    source = args.config.read_text()
    try:
        config = json.loads(source)
    except json.JSONDecodeError:
        import yaml
        config = yaml.safe_load(source)
    for key in ("architecture", "seed", "epochs", "batch_size"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if min(config["epochs"], config["batch_size"], args.threads) < 1:
        parser.error("epochs, batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    config["runtime"] = {"device": str(device), "threads": args.threads,
                         "torch": str(torch.__version__)}
    output = args.output or Path(f"artifacts/models/{config['method']}.pt")
    runs = None if args.no_tensorboard else Path("artifacts/runs") / output.stem
    train(config, device, args.data, output, runs)


if __name__ == "__main__":
    main()
