"""Approximate HiGHS duals with exact residual corrections against the Lean LP layout."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .rational import ONE, ZERO, affine_interval, rational


def encode(layers, box, preactivation):
    inequalities, variable_box = [], []

    def add(terms, rhs):
        inequalities.append(({i: c for i, c in terms.items() if c}, rhs))

    def equality(terms, rhs):
        add(terms, rhs)
        add({i: -c for i, c in terms.items()}, -rhs)

    def bounds(intervals):
        for lo, hi in intervals:
            i = len(variable_box)
            variable_box.append((lo, hi))
            add({i: ONE}, hi)
            add({i: -ONE}, -lo)

    for layer_index, rows in enumerate(layers):
        base = len(variable_box)
        n = len(box)
        last = layer_index == len(layers) - 1
        pre = ([affine_interval(row, box) for row in rows] if last
               else preactivation[layer_index])
        bounds(box)
        bounds(pre)
        for i, (weights, bias) in enumerate(rows):
            z = base + n + i
            equality({z: ONE, **{base + j: -w for j, w in enumerate(weights)}}, bias)
        if last:
            return inequalities, variable_box, list(range(base + n, base + n + len(rows)))
        for i, (lo, hi) in enumerate(pre):
            z = base + n + i
            a = len(variable_box) + i
            if hi <= 0:
                equality({a: ONE}, ZERO)
            elif lo >= 0:
                equality({a: ONE, z: -ONE}, ZERO)
            else:
                slope = hi / (hi - lo)
                add({a: -ONE}, ZERO)
                add({z: ONE, a: -ONE}, ZERO)
                add({a: ONE, z: -slope}, -lo * slope)
        box = [(max(ZERO, lo), max(ZERO, hi)) for lo, hi in pre]
    raise ValueError("The network must have at least one affine layer")


def make_lp_witnesses(layers, input_box, trace, label):
    rows, box, outputs = encode(layers, input_box, trace)
    coeffs, row_indexes, column_indexes = [], [], []
    for row_index, (coefficients, _) in enumerate(rows):
        for col_index, coefficient in coefficients.items():
            coeffs.append(float(coefficient))
            row_indexes.append(row_index)
            column_indexes.append(col_index)
    matrix = coo_matrix((coeffs, (row_indexes, column_indexes)),
                        shape=(len(rows), len(box))).tocsr()
    rhs = np.array([float(bound) for _, bound in rows])
    witnesses = []
    for competitor, output in enumerate(outputs):
        if competitor == label:
            witnesses.append({"competitor": competitor, "multipliers": [], "upper_bound": ZERO,
                              "skipped": True})
            continue
        exact_objective = {output: ONE, outputs[label]: -ONE}
        objective = np.zeros(len(box))
        for index, coefficient in exact_objective.items():
            objective[index] = coefficient
        solution = linprog(-objective, A_ub=matrix, b_ub=rhs, bounds=(None, None), method="highs")
        if not solution.success:
            raise RuntimeError(f"HiGHS failed to propose a dual: {solution.message}")
        multipliers = [rational(max(0, -float(x)), 24) for x in solution.ineqlin.marginals]
        residual = [exact_objective.get(i, ZERO) for i in range(len(box))]
        bound = ZERO
        for multiplier, (coefficients, b) in zip(multipliers, rows, strict=True):
            if multiplier:
                bound += multiplier * b
                for index, coefficient in coefficients.items():
                    residual[index] -= multiplier * coefficient
        bound += affine_interval((residual, ZERO), box)[1]
        witnesses.append({"competitor": competitor, "multipliers": multipliers,
                          "upper_bound": bound, "skipped": False})
    return witnesses
