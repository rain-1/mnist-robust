"""Independent sparse HiGHS encoder for the same triangle relaxation."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from torch import nn

from .ibp import intervals


@dataclass
class Relaxation:
    matrix: object
    rhs: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    output: np.ndarray

    def solve(self, label, competitor):
        objective = np.zeros(len(self.lower))
        objective[self.output[competitor]] = 1
        objective[self.output[label]] = -1
        result = linprog(-objective, A_ub=self.matrix, b_ub=self.rhs,
                         bounds=(None, None), method="highs")
        if not result.success:
            raise RuntimeError(f"HiGHS failed: {result.message}")
        return -float(result.fun), -result.ineqlin.marginals, objective


def encode(model, lower, upper):
    """Encode one input box, using only inequalities over unrestricted variables."""
    if lower.shape != upper.shape or lower.shape[0] != 1:
        raise ValueError("The reference encoder expects one input box")
    trace = intervals(model, lower, upper)
    bounds_lo, bounds_hi, rhs, row_idx, col_idx, entries = [], [], [], [], [], []

    def inequality(terms, bound):
        for index, coeff in terms:
            if coeff:
                row_idx.append(len(rhs))
                col_idx.append(int(index))
                entries.append(float(coeff))
        rhs.append(float(bound))

    def equality(terms, bound):
        inequality(terms, bound)
        inequality([(index, -coeff) for index, coeff in terms], -bound)

    def allocate(endpoints):
        lo, hi = (t.detach().cpu().double().numpy().reshape(-1) for t in endpoints)
        block = np.arange(len(bounds_lo), len(bounds_lo) + len(lo))
        for index, left, right in zip(block, lo, hi):
            inequality([(index, 1)], right)
            inequality([(index, -1)], -left)
        bounds_lo.extend(lo)
        bounds_hi.extend(hi)
        return block

    previous = allocate(trace[0]).reshape(lower.shape[1:])
    for index, layer in enumerate(model):
        shape = trace[index + 1][0].shape[1:]
        if isinstance(layer, nn.Flatten):
            previous = previous.reshape(shape)
            continue
        current = allocate(trace[index + 1]).reshape(shape)
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            weights = layer.weight.detach().cpu().double().numpy()
            biases = (np.zeros(len(weights)) if layer.bias is None
                      else layer.bias.detach().cpu().double().numpy())
            for location in np.ndindex(*shape):
                channel = location[0]
                if isinstance(layer, nn.Linear):
                    sources = zip(previous, weights[channel])
                else:
                    _, height, width = location
                    in_per_group = weights.shape[1]
                    group = channel // (layer.out_channels // layer.groups)
                    sources = []
                    for k, i, j in np.ndindex(weights[channel].shape):
                        h = height * layer.stride[0] + i * layer.dilation[0] - layer.padding[0]
                        w = width * layer.stride[1] + j * layer.dilation[1] - layer.padding[1]
                        if 0 <= h < previous.shape[1] and 0 <= w < previous.shape[2]:
                            sources.append((previous[group * in_per_group + k, h, w],
                                            weights[channel, k, i, j]))
                terms = [(current[location], 1)] + [(key, -val) for key, val in sources]
                equality(terms, biases[channel])
        elif isinstance(layer, nn.ReLU):
            for a, z in zip(current.flat, previous.flat):
                lower_z, upper_z = bounds_lo[z], bounds_hi[z]
                if upper_z <= 0:
                    equality([(a, 1)], 0)
                elif lower_z >= 0:
                    equality([(a, 1), (z, -1)], 0)
                else:
                    slope = upper_z / (upper_z - lower_z)
                    inequality([(a, -1)], 0)
                    inequality([(z, 1), (a, -1)], 0)
                    inequality([(a, 1), (z, -slope)], -slope * lower_z)
        else:
            raise TypeError(f"Unsupported layer: {layer!r}")
        previous = current
    matrix = coo_matrix((entries, (row_idx, col_idx)), shape=(len(rhs), len(bounds_lo))).tocsr()
    return Relaxation(matrix, np.array(rhs), np.array(bounds_lo), np.array(bounds_hi), previous)


def main():
    import argparse
    from fractions import Fraction
    import json
    from pathlib import Path

    import torch

    from src.data import mnist
    from src.models import load_model
    from . import backward, ibp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--epsilon", type=Fraction, default=Fraction(1, 10))
    parser.add_argument("--data", default="data")
    parser.add_argument("--tolerance", type=float, default=1e-7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dataset = mnist(args.data)
    if not 0 <= args.index < len(dataset) or args.tolerance < 0:
        parser.error("expected a valid test index and nonnegative tolerance")
    torch.set_num_threads(2)
    model, _ = load_model(args.model)
    model.double()
    x = dataset.data[args.index].double().reshape(1, 1, 28, 28) / 255
    label = int(dataset.targets[args.index])
    y = torch.tensor([label])
    box = ibp.input_box(x, float(args.epsilon))
    with torch.no_grad():
        relaxation = encode(model, *box)
        dual = backward.upper_margins(model, *box, y)[0].tolist()
        interval = ibp.upper_margins(model, *box, y)[0].tolist()
    rows = []
    for k, competitor in enumerate(ibp.competitors(y, 10)[0].tolist()):
        optimum, _, _ = relaxation.solve(label, competitor)
        rows.append({"competitor": competitor, "lp_upper": optimum, "dual_upper": dual[k],
                     "ibp_upper": interval[k],
                     "agrees": optimum <= min(dual[k], interval[k]) + args.tolerance})
    report = {"index": args.index, "label": label, "epsilon": str(args.epsilon),
              "tolerance": args.tolerance, "inequalities": relaxation.matrix.shape[0],
              "variables": relaxation.matrix.shape[1], "margins": rows}
    serialized = json.dumps(report, indent=2) + "\n"
    print(serialized, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized)
    if any(not row["agrees"] for row in rows):
        raise SystemExit("An LP objective exceeds a propagated upper bound")


if __name__ == "__main__":
    main()
